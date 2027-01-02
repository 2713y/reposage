"""混合检索器（Qdrant 向量 + BM25 + RRF 融合 + BGE-Rerank 降级精排）。"""

import asyncio
import inspect
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import httpx
from loguru import logger
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient
from rank_bm25 import BM25Okapi

from app.core.config import get_settings
from app.rag.tokenizer import tokenize_for_bm25

_RRF_K = 60
_RECALL_TOP_N = 20
_RRF_TOP_N = 20
_RERANK_TIMEOUT_S = 5.0
_MAX_CHUNKS_PER_FILE = 2

_qdrant_lock = asyncio.Lock()
_shared_qdrant: AsyncQdrantClient | None = None
_shared_qdrant_path: Path | None = None
_shared_embedder: AsyncOpenAI | None = None
_shared_embedder_cfg: tuple[str, str] | None = None
_bm25_cache: tuple[Path, int, list[dict[str, Any]], BM25Okapi] | None = None


def _has_local_qdrant_data(qdrant_dir: Path) -> bool:
    return qdrant_dir.is_dir() and (
        (qdrant_dir / "meta.json").is_file()
        or (qdrant_dir / "collection").is_dir()
    )


async def _close_obj(client: Any) -> None:
    if client is None:
        return
    close_fn = getattr(client, "close", None)
    if callable(close_fn):
        res = close_fn()
        if inspect.isawaitable(res):
            await res


async def close_retriever() -> None:
    """释放检索器持有的本地 Qdrant 文件锁与 Embedding HTTP 连接池。"""
    global _shared_qdrant, _shared_qdrant_path
    global _shared_embedder, _shared_embedder_cfg, _bm25_cache

    async with _qdrant_lock:
        await _close_obj(_shared_qdrant)
        _shared_qdrant = None
        _shared_qdrant_path = None
        await _close_obj(_shared_embedder)
        _shared_embedder = None
        _shared_embedder_cfg = None
        _bm25_cache = None


async def _get_qdrant_client(qdrant_dir: Path) -> AsyncQdrantClient:
    global _shared_qdrant, _shared_qdrant_path
    async with _qdrant_lock:
        if _shared_qdrant is not None and _shared_qdrant_path == qdrant_dir:
            return _shared_qdrant
        await _close_obj(_shared_qdrant)
        _shared_qdrant = AsyncQdrantClient(path=str(qdrant_dir))
        _shared_qdrant_path = qdrant_dir
        return _shared_qdrant


def _get_embedder(api_key: str, base_url: str) -> AsyncOpenAI:
    global _shared_embedder, _shared_embedder_cfg
    cfg = (api_key, base_url)
    if _shared_embedder is None or _shared_embedder_cfg != cfg:
        _shared_embedder = AsyncOpenAI(api_key=api_key, base_url=base_url)
        _shared_embedder_cfg = cfg
    return _shared_embedder


def _load_bm25(corpus_file: Path) -> tuple[list[dict[str, Any]], BM25Okapi] | None:
    global _bm25_cache
    if not corpus_file.is_file():
        return None
    mtime_ns = corpus_file.stat().st_mtime_ns
    if (
        _bm25_cache is not None
        and _bm25_cache[0] == corpus_file
        and _bm25_cache[1] == mtime_ns
    ):
        return _bm25_cache[2], _bm25_cache[3]

    raw_items: list[dict[str, Any]] = json.loads(
        corpus_file.read_text(encoding="utf-8")
    )
    if not raw_items:
        return None

    tokenized_corpus = [item.get("tokens", []) for item in raw_items]
    payloads = [
        {k: v for k, v in item.items() if k != "tokens"} for item in raw_items
    ]
    bm25 = BM25Okapi(tokenized_corpus)
    _bm25_cache = (corpus_file, mtime_ns, payloads, bm25)
    return payloads, bm25


def _bm25_search(query: str, corpus_file: Path, limit: int) -> list[dict[str, Any]]:
    loaded = _load_bm25(corpus_file)
    if loaded is None:
        return []
    q_tokens = tokenize_for_bm25(query)
    if not q_tokens:
        return []

    payloads, bm25 = loaded
    scores = bm25.get_scores(q_tokens)
    ranked = sorted(
        (idx for idx, score in enumerate(scores) if score > 0),
        key=lambda idx: float(scores[idx]),
        reverse=True,
    )[:limit]
    return [{**payloads[idx], "score": float(scores[idx])} for idx in ranked]


async def _vector_search(
    query: str,
    qdrant: AsyncQdrantClient,
    embedder: AsyncOpenAI,
    col_name: str,
    embedding_model: str,
    limit: int,
) -> list[dict[str, Any]]:
    if not await qdrant.collection_exists(col_name):
        return []
    resp = await embedder.embeddings.create(model=embedding_model, input=[query])
    q_vec = list(resp.data[0].embedding)
    res = await qdrant.query_points(
        collection_name=col_name,
        query=q_vec,
        limit=limit,
        with_payload=True,
    )
    return [
        {**pt.payload, "score": float(pt.score)}
        for pt in res.points
        if pt.payload is not None
    ]


def format_chunk_with_lines(chunk: Mapping[str, Any]) -> str:
    """按真实 start_line 为检索切片逐行标注行号，并区分合成上下文前缀行。"""
    content = str(chunk.get("content", ""))
    raw_lines = content.splitlines()
    if not raw_lines:
        return ""

    start_line = int(chunk.get("start_line", 1))
    end_line = int(chunk.get("end_line", start_line))
    real_span = end_line - start_line + 1
    prefix_count = len(raw_lines) - real_span

    formatted: list[str] = []
    if 0 < real_span < len(raw_lines):
        for line in raw_lines[:prefix_count]:
            if line.strip():
                formatted.append(f"[Context] {line}")
        body_lines = raw_lines[prefix_count:]
    else:
        body_lines = raw_lines

    for idx, line in enumerate(body_lines):
        formatted.append(f"{start_line + idx:>4d} | {line}")
    return "\n".join(formatted)


def _select_diverse_top_k(
    ordered: list[dict[str, Any]],
    top_k: int,
    max_per_file: int = _MAX_CHUNKS_PER_FILE,
) -> list[dict[str, Any]]:
    """限制单文件最多占 max_per_file 个名额；不足 top_k 时按分数顺延补齐。"""
    selected: list[dict[str, Any]] = []
    overflow: list[dict[str, Any]] = []
    file_counts: dict[str, int] = {}

    for item in ordered:
        fpath = str(item.get("file_path", ""))
        cnt = file_counts.get(fpath, 0)
        if cnt < max_per_file:
            selected.append(item)
            file_counts[fpath] = cnt + 1
            if len(selected) >= top_k:
                return selected
        else:
            overflow.append(item)

    for item in overflow:
        selected.append(item)
        if len(selected) >= top_k:
            break
    return selected


async def _rerank_with_fallback(
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    if not candidates:
        return []
    settings = get_settings()
    if not settings.rerank_api_key or "your_" in settings.rerank_api_key:
        logger.warning("RERANK_API_KEY not configured; falling back to RRF results")
        return _select_diverse_top_k(candidates, top_k)

    try:
        async with httpx.AsyncClient(timeout=_RERANK_TIMEOUT_S) as client:
            resp = await client.post(
                settings.rerank_base_url,
                headers={"Authorization": f"Bearer {settings.rerank_api_key}"},
                json={
                    "model": settings.rerank_model,
                    "query": query,
                    "documents": [item["content"] for item in candidates],
                    "top_n": len(candidates),
                },
            )
            resp.raise_for_status()
            payload = resp.json()
    except (httpx.HTTPError, TimeoutError, ValueError) as exc:
        logger.warning("Rerank failed, falling back to RRF results: {}", exc)
        return _select_diverse_top_k(candidates, top_k)

    raw_results = payload.get("results") or []
    reranked: list[dict[str, Any]] = []
    seen: set[int] = set()
    for item in sorted(
        raw_results,
        key=lambda r: float(r.get("relevance_score", 0.0)),
        reverse=True,
    ):
        idx = item.get("index")
        if isinstance(idx, int) and 0 <= idx < len(candidates) and idx not in seen:
            seen.add(idx)
            score = float(item.get("relevance_score", candidates[idx]["score"]))
            reranked.append({**candidates[idx], "score": score})

    ordered = reranked or candidates
    return _select_diverse_top_k(ordered, top_k)


async def retrieve_chunks(
    query: str,
    top_k: int = 5,
    mode: Literal["vector_only", "hybrid_rerank"] = "hybrid_rerank",
    *,
    qdrant_client: AsyncQdrantClient | None = None,
    embedding_client: AsyncOpenAI | None = None,
    corpus_path: Path | None = None,
    collection_name: str | None = None,
) -> list[dict[str, Any]]:
    """按指定检索模式召回与精排切片（支持 vector_only 与 hybrid_rerank）。"""
    cleaned = query.strip()
    if not cleaned:
        return []

    settings = get_settings()
    limit = max(top_k, 1)
    col_name = collection_name or settings.qdrant_collection_name
    corpus_file = corpus_path or settings.resolved_bm25_corpus

    qdrant = qdrant_client
    if qdrant is None and _has_local_qdrant_data(settings.resolved_qdrant_path):
        qdrant = await _get_qdrant_client(settings.resolved_qdrant_path)

    embedder = embedding_client
    if (
        embedder is None
        and qdrant is not None
        and settings.embedding_api_key
        and "your_" not in settings.embedding_api_key
    ):
        embedder = _get_embedder(
            settings.embedding_api_key, settings.embedding_base_url
        )

    if mode == "vector_only":
        if qdrant is None or embedder is None:
            return []
        return await _vector_search(
            cleaned, qdrant, embedder, col_name, settings.embedding_model, limit
        )

    async def _empty_vec() -> list[dict[str, Any]]:
        return []

    vec_coro = (
        _vector_search(
            cleaned,
            qdrant,
            embedder,
            col_name,
            settings.embedding_model,
            _RECALL_TOP_N,
        )
        if qdrant is not None and embedder is not None
        else _empty_vec()
    )
    bm25_coro = asyncio.to_thread(_bm25_search, cleaned, corpus_file, _RECALL_TOP_N)
    vec_results, bm25_results = await asyncio.gather(vec_coro, bm25_coro)

    rrf_scores: dict[str, float] = {}
    payload_map: dict[str, dict[str, Any]] = {}
    for channel in (vec_results, bm25_results):
        for rank, item in enumerate(channel, start=1):
            cid = item["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (_RRF_K + rank)
            payload_map.setdefault(cid, item)

    if not rrf_scores:
        return []

    ranked_ids = sorted(
        rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True
    )[:_RRF_TOP_N]
    rrf_top = [{**payload_map[cid], "score": rrf_scores[cid]} for cid in ranked_ids]
    return await _rerank_with_fallback(cleaned, rrf_top, limit)


async def search_docs(query: str, top_k: int = 5) -> str:
    """混合检索项目文档与源码切片，返回带文件路径与行号范围的结果。"""
    cleaned = query.strip()
    if not cleaned:
        return "Error: Empty search query"

    settings = get_settings()
    if (
        not settings.resolved_bm25_corpus.is_file()
        and not _has_local_qdrant_data(settings.resolved_qdrant_path)
    ):
        return (
            "Error: RAG index is not built yet. "
            "Run 'uv run python -m app.rag.indexer' first, or use grep_code."
        )

    chunks = await retrieve_chunks(
        cleaned, top_k=min(max(top_k, 1), 10), mode="hybrid_rerank"
    )
    if not chunks:
        return f"No relevant docs or code found for: {cleaned}"

    blocks: list[str] = []
    for idx, item in enumerate(chunks, start=1):
        header = (
            f"[{idx}] [{item['file_path']}:{item['start_line']}-{item['end_line']}] "
            f"({item['source_type']} | {item['symbol']} | score={item['score']:.4f})"
        )
        blocks.append(f"{header}\n{format_chunk_with_lines(item)}")
    return "\n\n---\n\n".join(blocks)
