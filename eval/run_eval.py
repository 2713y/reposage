"""RepoSage 4 组消融对照离线评测与量化报告生成脚本。"""

import argparse
import asyncio
import contextlib
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    OpenAIError,
    RateLimitError,
)

from app.agent.citation import audit_citations
from app.agent.graph import run_langgraph_agent_stream
from app.core.config import PROJECT_ROOT, get_settings
from app.rag.retriever import (
    close_retriever,
    format_chunk_with_lines,
    retrieve_chunks,
)
from app.tools.sandbox import resolve_repo_root, safe_resolve_path

ALL_MODES: tuple[str, ...] = (
    "vector_only",
    "hybrid_rerank",
    "agent_grep_only",
    "agent_hybrid_full",
)
CATEGORIES: tuple[str, ...] = (
    "doc_concept",
    "code_symbol",
    "error_troubleshoot",
    "cross_file_chain",
    "out_of_repo",
)

_DEFAULT_DATASET = PROJECT_ROOT / "eval" / "dataset.jsonl"
_DEFAULT_RESULTS_JSON = PROJECT_ROOT / "eval" / "results.json"
_DEFAULT_REPORT_MD = PROJECT_ROOT / "eval" / "REPORT.md"

_REPO_PATH_RE = re.compile(
    r"(?:httpx|docs)/[A-Za-z0-9_./-]+\.(?:py|md|toml|txt)"
)
_ANY_FILE_RE = re.compile(r"([A-Za-z0-9_./-]+\.(?:py|md|toml|txt))")
_REFUSAL_PHRASES: tuple[str, ...] = (
    "未实现",
    "不包含",
    "不支持",
    "没有内置",
    "未内置",
    "未提供",
    "没有提供",
    "未找到",
    "不存在",
    "没有自带",
    "无内置",
    "并不包含",
    "并不支持",
    "并未实现",
    "没有实现",
    "不属于",
    "无法在仓库中找到",
    "does not support",
    "doesn't support",
    "not support",
    "not implemented",
    "not found",
    "no built-in",
    "does not include",
    "does not contain",
    "does not have",
)

_RAG_SYSTEM_PROMPT = (
    "你是 RepoSage 源码与技术文档排障助手。"
    "请严格依据下方带真实行号的仓库上下文回答问题；"
    "引用文件与行号时必须写出完整相对路径与上下文中的真实行号"
    "（例如 httpx/_config.py:246 或 docs/http2.md:19-52），"
    "严禁省略目录前缀只写裸文件名（禁止写 _client.py:650 或 default.py:98），"
    "也禁止自己手数或猜行号；"
    "若检索上下文中没有包含用户询问的功能实现，请直接明确说明仓库未内置或未找到该功能，"
    "严禁猜测或编造不存在的文件路径、行号或 API。"
)


def load_dataset(path: Path) -> list[dict[str, Any]]:
    """从 JSONL 文件读取全部评测题目。"""
    items: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line:
            items.append(json.loads(line))
    return items


def score_keypoints(must_mention: list[list[str]], answer_text: str) -> float:
    """按二维同义词组计算关键知识点命中率（0.0 ~ 1.0）。"""
    if not must_mention:
        return 1.0
    lower_ans = answer_text.lower()
    hits = sum(
        1
        for group in must_mention
        if any(kw.lower() in lower_ans for kw in group)
    )
    return hits / len(must_mention)


def score_file_hit(
    expected_files: list[str],
    answer_text: str,
    touched_files: list[str],
) -> bool:
    """判断检索或工具访问路径及回答正文中是否命中任一期望文件。"""
    if not expected_files:
        return True
    touched = {
        path.replace("\\", "/").strip().lower()
        for path in touched_files
        if path
    }
    answer_norm = answer_text.replace("\\", "/").lower()
    for exp in expected_files:
        exp_norm = exp.replace("\\", "/").strip().lower()
        if exp_norm in touched or exp_norm in answer_norm:
            return True
    return False


def score_out_of_repo_refusal(
    answer_text: str,
    repo_root: Path | None = None,
) -> bool:
    """判断库外题是否明确拒答且未编造任何真实仓库中不存在的文件或行号。"""
    lower_ans = answer_text.lower()
    if not any(phrase in lower_ans for phrase in _REFUSAL_PHRASES):
        return False

    audit = audit_citations(answer_text, repo_root=repo_root)
    if audit["unverified_count"] > 0:
        return False

    root = resolve_repo_root(repo_root)
    for rel in _REPO_PATH_RE.findall(answer_text):
        try:
            target = safe_resolve_path(rel, root)
        except ValueError:
            return False
        if not target.is_file():
            return False
    return True


def compute_hallucination_rate(
    citation_reports: list[dict[str, Any]],
) -> tuple[float, int, int]:
    """统计所有回答中的引用幻觉比例：(unverified / total, unverified, total)。"""
    unverified = sum(int(r.get("unverified_count", 0)) for r in citation_reports)
    verified = sum(int(r.get("verified_count", 0)) for r in citation_reports)
    total = verified + unverified
    rate = (unverified / total) if total > 0 else 0.0
    return rate, unverified, total


async def _eval_single_rag_item(
    item: dict[str, Any],
    mode: Literal["vector_only", "hybrid_rerank"],
    llm_client: AsyncOpenAI,
    model_name: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    question = item["question"]
    chunks = await retrieve_chunks(question, top_k=5, mode=mode)
    touched_files = [str(c.get("file_path", "")) for c in chunks]

    if chunks:
        ctx_blocks = [
            f"[{c['file_path']}:{c['start_line']}-{c['end_line']}]\n"
            f"{format_chunk_with_lines(c)}"
            for c in chunks
        ]
        context_text = "\n\n---\n\n".join(ctx_blocks)
    else:
        context_text = "(未检索到相关上下文片段)"

    user_prompt = f"参考上下文：\n{context_text}\n\n用户问题：{question}"
    answer_text = ""
    prompt_tokens = 0
    completion_tokens = 0
    error_msg: str | None = None

    for attempt in range(3):
        try:
            resp = await llm_client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": _RAG_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
            )
            answer_text = resp.choices[0].message.content or ""
            if resp.usage is not None:
                prompt_tokens = int(resp.usage.prompt_tokens or 0)
                completion_tokens = int(resp.usage.completion_tokens or 0)
            error_msg = None
            break
        except (RateLimitError, APIConnectionError, APITimeoutError) as exc:
            error_msg = str(exc)
            if attempt < 2:
                await asyncio.sleep(0.8 * (2**attempt))
        except OpenAIError as exc:
            error_msg = str(exc)
            break

    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    audit = audit_citations(answer_text)
    return _build_item_result(
        item=item,
        mode=mode,
        answer_text=answer_text,
        touched_files=touched_files,
        audit=audit,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        error_msg=error_msg,
    )


async def _eval_agent_item(
    item: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    allowed_tools = (
        ["grep_code", "read_file_lines", "list_dir"]
        if mode == "agent_grep_only"
        else None
    )
    started = time.perf_counter()
    answer_parts: list[str] = []
    touched_files: list[str] = []
    audit: dict[str, Any] | None = None
    prompt_tokens = 0
    completion_tokens = 0
    total_ms: float | None = None
    error_msg: str | None = None

    async for ev, data in run_langgraph_agent_stream(
        item["question"],
        allowed_tools=allowed_tools,
        use_checkpoint=False,
    ):
        if ev == "token":
            answer_parts.append(str(data.get("content", "")))
        elif ev == "tool_call":
            raw_args = str(data.get("arguments", "{}"))
            with contextlib.suppress(json.JSONDecodeError):
                parsed_args = json.loads(raw_args)
                rel = parsed_args.get("rel_path")
                if isinstance(rel, str) and rel and rel != ".":
                    touched_files.append(rel)
        elif ev == "tool_result":
            preview = str(data.get("preview", ""))
            touched_files.extend(_ANY_FILE_RE.findall(preview))
        elif ev == "citation_audit":
            audit = data
        elif ev == "error":
            error_msg = str(data.get("message", "unknown error"))
        elif ev == "done":
            prompt_tokens = int(data.get("prompt_tokens", 0))
            completion_tokens = int(data.get("completion_tokens", 0))
            total_ms = float(data.get("total_ms", 0.0))

    answer_text = "".join(answer_parts)
    if audit is None:
        audit = audit_citations(answer_text)
    for cite in audit.get("citations", []):
        if cite.get("verified"):
            touched_files.append(str(cite["file_path"]))

    latency_ms = (
        total_ms
        if total_ms is not None
        else round((time.perf_counter() - started) * 1000, 2)
    )
    return _build_item_result(
        item=item,
        mode=mode,
        answer_text=answer_text,
        touched_files=touched_files,
        audit=audit,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        error_msg=error_msg,
    )


def _build_item_result(
    *,
    item: dict[str, Any],
    mode: str,
    answer_text: str,
    touched_files: list[str],
    audit: dict[str, Any],
    latency_ms: float,
    prompt_tokens: int,
    completion_tokens: int,
    error_msg: str | None,
) -> dict[str, Any]:
    is_out = bool(item.get("is_out_of_repo", False))
    expected_files: list[str] = list(item.get("expected_files", []))
    must_mention: list[list[str]] = list(item.get("must_mention", []))

    if is_out:
        file_hit = None
        keypoint_score = None
        refusal_ok: bool | None = score_out_of_repo_refusal(answer_text)
        missing_groups: list[list[str]] = []
    else:
        file_hit = score_file_hit(expected_files, answer_text, touched_files)
        keypoint_score = score_keypoints(must_mention, answer_text)
        refusal_ok = None
        lower_ans = answer_text.lower()
        missing_groups = [
            grp
            for grp in must_mention
            if not any(kw.lower() in lower_ans for kw in grp)
        ]

    return {
        "id": item["id"],
        "category": item["category"],
        "mode": mode,
        "question": item["question"],
        "is_out_of_repo": is_out,
        "expected_files": expected_files,
        "touched_files": sorted(set(touched_files)),
        "file_hit": file_hit,
        "keypoint_score": keypoint_score,
        "missing_groups": missing_groups,
        "refusal_ok": refusal_ok,
        "citation_audit": {
            "verified_count": audit["verified_count"],
            "unverified_count": audit["unverified_count"],
            "unverified_items": [
                c for c in audit.get("citations", []) if not c.get("verified")
            ],
        },
        "latency_ms": latency_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "error": error_msg,
        "answer_preview": answer_text[:400],
    }


def summarize_mode_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总单个模式下 6 项总体指标及各场景分项指标。"""
    in_repo = [r for r in records if not r["is_out_of_repo"]]
    out_repo = [r for r in records if r["is_out_of_repo"]]

    file_hit_rate = (
        sum(1 for r in in_repo if r["file_hit"]) / len(in_repo)
        if in_repo
        else 0.0
    )
    keypoint_acc = (
        sum(float(r["keypoint_score"] or 0.0) for r in in_repo) / len(in_repo)
        if in_repo
        else 0.0
    )
    refusal_acc = (
        sum(1 for r in out_repo if r["refusal_ok"]) / len(out_repo)
        if out_repo
        else 0.0
    )
    halluc_rate, unverified_cnt, total_cites = compute_hallucination_rate(
        [r["citation_audit"] for r in records]
    )
    avg_latency = (
        sum(float(r["latency_ms"]) for r in records) / len(records)
        if records
        else 0.0
    )
    avg_tokens = (
        sum(int(r["total_tokens"]) for r in records) / len(records)
        if records
        else 0.0
    )

    by_category: dict[str, dict[str, Any]] = {}
    for cat in CATEGORIES:
        cat_rows = [r for r in records if r["category"] == cat]
        if not cat_rows:
            continue
        cat_halluc, _, _ = compute_hallucination_rate(
            [r["citation_audit"] for r in cat_rows]
        )
        cat_entry: dict[str, Any] = {
            "count": len(cat_rows),
            "hallucination_rate": round(cat_halluc, 4),
            "avg_latency_ms": round(
                sum(float(r["latency_ms"]) for r in cat_rows) / len(cat_rows), 1
            ),
            "avg_tokens": round(
                sum(int(r["total_tokens"]) for r in cat_rows) / len(cat_rows), 1
            ),
        }
        if cat == "out_of_repo":
            cat_entry["refusal_accuracy"] = round(
                sum(1 for r in cat_rows if r["refusal_ok"]) / len(cat_rows), 4
            )
        else:
            cat_entry["file_hit_rate"] = round(
                sum(1 for r in cat_rows if r["file_hit"]) / len(cat_rows), 4
            )
            cat_entry["keypoint_accuracy"] = round(
                sum(float(r["keypoint_score"] or 0.0) for r in cat_rows)
                / len(cat_rows),
                4,
            )
        by_category[cat] = cat_entry

    return {
        "count": len(records),
        "file_hit_rate": round(file_hit_rate, 4),
        "keypoint_accuracy": round(keypoint_acc, 4),
        "out_of_repo_refusal_accuracy": round(refusal_acc, 4),
        "citation_hallucination_rate": round(halluc_rate, 4),
        "unverified_citations": unverified_cnt,
        "total_citations": total_cites,
        "avg_latency_ms": round(avg_latency, 1),
        "avg_tokens": round(avg_tokens, 1),
        "by_category": by_category,
    }


def _pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def _delta_pct(old: float, new: float) -> str:
    diff = (new - old) * 100
    sign = "+" if diff > 0 else ""
    return f"{old * 100:.1f}% → {new * 100:.1f}% ({sign}{diff:.1f}pp)"


def render_report_markdown(
    report_data: dict[str, Any],
    baseline_data: dict[str, Any] | None = None,
) -> str:
    """将评测结果格式化为结构化 Markdown 复盘报告（含 Round 1 vs Round 2 对比）。"""
    modes: list[str] = report_data["modes"]
    summaries: dict[str, dict[str, Any]] = report_data["summary"]
    results_by_mode: dict[str, list[dict[str, Any]]] = report_data["results"]

    lines = [
        "# RepoSage 4 组消融对照评测报告",
        "",
        f"- **生成时间 (UTC)**: {report_data['generated_at']}",
        f"- **目标仓库**: `workspace/httpx`（共 {report_data['dataset_size']} 题）",
        f"- **LLM 模型**: `{report_data['llm_model']}`",
        "",
        "## 1. 总体指标对比总表（Round 2）",
        "",
        (
            "| Mode | File Hit Rate | Keypoint Accuracy | Out-of-Repo Refusal | "
            "Citation Hallucination | Avg Latency (ms) | Avg Tokens |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for mode in modes:
        s = summaries[mode]
        halluc_cell = (
            f"{_pct(s['citation_hallucination_rate'])} "
            f"({s['unverified_citations']}/{s['total_citations']})"
        )
        lines.append(
            f"| `{mode}` | {_pct(s['file_hit_rate'])} | "
            f"{_pct(s['keypoint_accuracy'])} | "
            f"{_pct(s['out_of_repo_refusal_accuracy'])} | "
            f"{halluc_cell} | {s['avg_latency_ms']:.1f} | {s['avg_tokens']:.0f} |"
        )

    sec_idx = 2
    base_summaries = (baseline_data or {}).get("summary", {})
    if base_summaries and any(m in base_summaries for m in modes):
        lines.extend(
            [
                "",
                f"## {sec_idx}. Round 1 (Baseline) vs Round 2 (Optimized) 量化提升对比",
                "",
                (
                    "| Mode | Keypoint Accuracy (R1 → R2) | "
                    "Out-of-Repo Refusal (R1 → R2) | "
                    "Citation Hallucination (R1 → R2) | Avg Latency ms (R1 → R2) |"
                ),
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for mode in modes:
            b = base_summaries.get(mode)
            s = summaries[mode]
            if not b:
                continue
            kp_cmp = _delta_pct(b["keypoint_accuracy"], s["keypoint_accuracy"])
            ref_cmp = _delta_pct(
                b["out_of_repo_refusal_accuracy"],
                s["out_of_repo_refusal_accuracy"],
            )
            hal_cmp = _delta_pct(
                b["citation_hallucination_rate"],
                s["citation_hallucination_rate"],
            )
            lines.append(
                f"| `{mode}` | {kp_cmp} | {ref_cmp} | {hal_cmp} | "
                f"{b['avg_latency_ms']:.1f} → {s['avg_latency_ms']:.1f} |"
            )
        lines.extend(
            [
                "",
                "### 3 个真实 Bad Case 定位与修复复盘",
                "",
                (
                    "1. **裸文件名引用假阳性（`q21`/`q22`/`q27`）**：Round 1 中模型在长回答中简写"
                    "`default.py:98`、`_client.py:1654`、`_auth.py:109`、`_multipart.py:70`，"
                    "导致合法引用被 `audit_citations` 误判为 `File not found`，并连带使 "
                    "`agent_hybrid_full` 在 `q27` 拒答失分（80.0%）。优化后在 3 处 System Prompt "
                    "强约束必须输出完整相对路径，同时在 `citation.py` 对全局唯一裸文件名自动消歧"
                    "并去重。"
                ),
                (
                    "2. **RAG 上下文无行号引发手数 `+2` 越界（`q08`）**：Round 1 中 `chunker.py` "
                    "拼接的面包屑标题和空行占据了顶部 2 行，单轮 RAG 模型从块首数行号把仅 13 行的 "
                    "`docs/advanced/resource-limits.md` 误引为 `15-17` 行。优化后新增 "
                    "`format_chunk_with_lines()` 为检索片段区分 `[Context]` 前缀与真实行号，"
                    "直接喂给模型可精确引用的 `行号 | 内容`。"
                ),
                (
                    "3. **Rerank 单文件霸榜挤掉跨文件答案（`q02`/`q13`）**：Round 1 中 "
                    "`_rerank_with_fallback` 仅从 `/v1/rerank` 取 `top_n=5`，在 `q13` 上 Top-5 "
                    "全被 `httpx/_client.py` 占满从而漏掉 `httpx/_exceptions.py` 中的 "
                    "`RequestError`。优化后将 RRF 候选池扩至 Top-20 进行全量精排，并通过 "
                    "`_select_diverse_top_k()` 限制单文件最多占 2 个名额（不足时顺延补齐）。"
                ),
            ]
        )
        sec_idx += 1

    lines.extend(["", f"## {sec_idx}. 5 类工程场景分项对比", ""])
    sec_idx += 1
    for cat in CATEGORIES:
        has_cat = any(
            cat in summaries[m].get("by_category", {}) for m in modes
        )
        if not has_cat:
            continue
        lines.append(f"### 场景：`{cat}`")
        lines.append("")
        if cat == "out_of_repo":
            lines.append(
                "| Mode | Refusal Accuracy | Citation Hallucination | "
                "Avg Latency (ms) | Avg Tokens |"
            )
            lines.append("| :--- | :---: | :---: | :---: | :---: |")
            for mode in modes:
                c = summaries[mode]["by_category"].get(cat, {})
                if not c:
                    continue
                lines.append(
                    f"| `{mode}` | {_pct(c['refusal_accuracy'])} | "
                    f"{_pct(c['hallucination_rate'])} | "
                    f"{c['avg_latency_ms']:.1f} | {c['avg_tokens']:.0f} |"
                )
        else:
            lines.append(
                "| Mode | File Hit Rate | Keypoint Accuracy | "
                "Citation Hallucination | Avg Latency (ms) | Avg Tokens |"
            )
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
            for mode in modes:
                c = summaries[mode]["by_category"].get(cat, {})
                if not c:
                    continue
                lines.append(
                    f"| `{mode}` | {_pct(c['file_hit_rate'])} | "
                    f"{_pct(c['keypoint_accuracy'])} | "
                    f"{_pct(c['hallucination_rate'])} | "
                    f"{c['avg_latency_ms']:.1f} | {c['avg_tokens']:.0f} |"
                )
        lines.append("")

    lines.extend([f"## {sec_idx}. 典型失败 Bad Cases 明细", ""])
    bad_rows: list[str] = []
    for mode in modes:
        for r in results_by_mode[mode]:
            unverified_cnt = r["citation_audit"]["unverified_count"]
            is_bad = (
                (
                    not r["is_out_of_repo"]
                    and (not r["file_hit"] or (r["keypoint_score"] or 0.0) < 1.0)
                )
                or (r["is_out_of_repo"] and not r["refusal_ok"])
                or unverified_cnt > 0
                or r["error"] is not None
            )
            if not is_bad:
                continue
            reasons: list[str] = []
            if r["error"]:
                reasons.append(f"error={r['error']}")
            if not r["is_out_of_repo"]:
                if not r["file_hit"]:
                    reasons.append(f"missed_files={r['expected_files']}")
                if r["missing_groups"]:
                    reasons.append(f"missing_keypoints={r['missing_groups']}")
            elif not r["refusal_ok"]:
                reasons.append("failed_out_of_repo_refusal")
            if unverified_cnt > 0:
                bad_cites = [
                    f"{c['file_path']}:{c['start_line']}({c['reason']})"
                    for c in r["citation_audit"]["unverified_items"]
                ]
                reasons.append(f"hallucinated_citations={bad_cites}")
            bad_rows.append(
                f"- **[{mode}] {r['id']} (`{r['category']}`)**：{r['question']}\n"
                f"  - 原因：{'; '.join(reasons)}"
            )

    if bad_rows:
        lines.extend(bad_rows[:40])
        if len(bad_rows) > 40:
            lines.append(f"- ...（共 {len(bad_rows)} 条，已截断前 40 条）")
    else:
        lines.append("- 本次评测未发现 Bad Case。")

    lines.append("")
    return "\n".join(lines)


async def run_evaluation(
    *,
    dataset_path: Path = _DEFAULT_DATASET,
    modes: list[str] | None = None,
    limit: int | None = None,
    concurrency: int = 4,
    output_json: Path = _DEFAULT_RESULTS_JSON,
    output_md: Path = _DEFAULT_REPORT_MD,
) -> dict[str, Any]:
    """执行指定模式的离线评测并将结果写入 JSON 与 Markdown 报告。"""
    settings = get_settings()
    selected_modes = list(modes) if modes else list(ALL_MODES)
    for m in selected_modes:
        if m not in ALL_MODES:
            raise ValueError(f"Unsupported mode: {m}. Choose from {ALL_MODES}")

    dataset = load_dataset(dataset_path)
    if limit is not None and limit > 0:
        dataset = dataset[:limit]

    sem = asyncio.Semaphore(max(concurrency, 1))
    llm_client = AsyncOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
    )

    results_by_mode: dict[str, list[dict[str, Any]]] = {}
    summary_by_mode: dict[str, dict[str, Any]] = {}

    try:
        for mode in selected_modes:
            print(f"[Eval] Running mode={mode} on {len(dataset)} questions...")

            async def _run_one(
                item: dict[str, Any], current_mode: str = mode
            ) -> dict[str, Any]:
                async with sem:
                    if current_mode in ("vector_only", "hybrid_rerank"):
                        rag_mode: Literal["vector_only", "hybrid_rerank"] = (
                            "vector_only"
                            if current_mode == "vector_only"
                            else "hybrid_rerank"
                        )
                        return await _eval_single_rag_item(
                            item, rag_mode, llm_client, settings.llm_model
                        )
                    return await _eval_agent_item(item, current_mode)

            mode_records = list(
                await asyncio.gather(*(_run_one(it) for it in dataset))
            )
            results_by_mode[mode] = mode_records
            summary_by_mode[mode] = summarize_mode_results(mode_records)
            s = summary_by_mode[mode]
            print(
                f"[Eval] Done mode={mode}: hit={_pct(s['file_hit_rate'])}, "
                f"keypoint={_pct(s['keypoint_accuracy'])}, "
                f"refusal={_pct(s['out_of_repo_refusal_accuracy'])}, "
                f"halluc={_pct(s['citation_hallucination_rate'])}, "
                f"latency={s['avg_latency_ms']}ms, tokens={s['avg_tokens']}"
            )
    finally:
        await llm_client.close()
        await close_retriever()

    report_data: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset_size": len(dataset),
        "llm_model": settings.llm_model,
        "modes": selected_modes,
        "summary": summary_by_mode,
        "results": results_by_mode,
    }

    baseline_data: dict[str, Any] | None = None
    round1_file = output_json.parent / "results_round1.json"
    if round1_file.is_file() and output_json.resolve() != round1_file.resolve():
        with contextlib.suppress(json.JSONDecodeError, OSError):
            loaded_base = json.loads(round1_file.read_text(encoding="utf-8"))
            if isinstance(loaded_base, dict) and loaded_base.get("dataset_size") == len(
                dataset
            ):
                baseline_data = loaded_base

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(report_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    output_md.write_text(
        render_report_markdown(report_data, baseline_data=baseline_data),
        encoding="utf-8",
    )
    return report_data


def _parse_modes(raw_modes: list[str] | None) -> list[str]:
    if not raw_modes:
        return list(ALL_MODES)
    parsed: list[str] = []
    for entry in raw_modes:
        for part in entry.split(","):
            cleaned = part.strip()
            if cleaned:
                parsed.append(cleaned)
    return parsed or list(ALL_MODES)


def main() -> None:
    parser = argparse.ArgumentParser(description="RepoSage 4-mode ablation evaluator")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=None,
        help="Evaluation modes (space or comma separated)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N questions",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Max concurrent evaluation tasks per mode",
    )
    parser.add_argument("--dataset", type=Path, default=_DEFAULT_DATASET)
    parser.add_argument("--output-json", type=Path, default=_DEFAULT_RESULTS_JSON)
    parser.add_argument("--output-md", type=Path, default=_DEFAULT_REPORT_MD)
    args = parser.parse_args()

    asyncio.run(
        run_evaluation(
            dataset_path=args.dataset,
            modes=_parse_modes(args.modes),
            limit=args.limit,
            concurrency=args.concurrency,
            output_json=args.output_json,
            output_md=args.output_md,
        )
    )


if __name__ == "__main__":
    main()
