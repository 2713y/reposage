"""后置源码/文档行号引用真实性审计。"""

import re
from pathlib import Path
from typing import Any

from app.tools.sandbox import resolve_repo_root, safe_resolve_path

_CITATION_RE = re.compile(
    r"([A-Za-z0-9_./-]+\.(?:py|md|toml|txt)):(\d+)(?:-(\d+))?"
)
_MAX_SNIPPET_LINES = 5
_IGNORED_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
}
_ALLOWED_SUFFIXES = {".py", ".md", ".toml", ".txt"}


def _build_repo_file_index(root: Path) -> list[str]:
    rel_paths: list[str] = []
    if not root.is_dir():
        return rel_paths

    def _walk(cur: Path) -> None:
        for entry in sorted(cur.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_symlink():
                continue
            if entry.is_dir():
                if entry.name not in _IGNORED_DIRS:
                    _walk(entry)
            elif entry.is_file() and entry.suffix.lower() in _ALLOWED_SUFFIXES:
                rel_paths.append(entry.relative_to(root).as_posix())

    _walk(root)
    return rel_paths


def audit_citations(
    answer_text: str, repo_root: Path | None = None
) -> dict[str, Any]:
    """提取回答中的 file:line[-end] 引用，核验存在性与行号范围并截取真实片段。"""
    root = resolve_repo_root(repo_root)
    line_cache: dict[Path, list[str]] = {}
    repo_index: list[str] | None = None
    seen: set[tuple[str, int, int]] = set()
    resolved_seen: set[tuple[str, int, int]] = set()
    citations: list[dict[str, Any]] = []
    verified_count = 0
    unverified_count = 0

    for match in _CITATION_RE.finditer(answer_text):
        token_start = match.start()
        while (
            token_start > 0
            and not answer_text[token_start - 1].isspace()
            and answer_text[token_start - 1] not in "([\"'<"
        ):
            token_start -= 1
        if "://" in answer_text[token_start : match.start() + 2]:
            continue

        raw_path = match.group(1)
        start_line = int(match.group(2))
        end_line = int(match.group(3)) if match.group(3) else start_line
        key = (raw_path, start_line, end_line)
        if key in seen:
            continue
        seen.add(key)

        item: dict[str, Any] = {
            "file_path": raw_path,
            "start_line": start_line,
            "end_line": end_line,
            "verified": False,
            "snippet": None,
            "reason": None,
        }

        if start_line < 1 or end_line < start_line:
            item["reason"] = f"Invalid line range: {start_line}-{end_line}"
            unverified_count += 1
            citations.append(item)
            continue

        try:
            target = safe_resolve_path(raw_path, root)
        except ValueError as exc:
            item["reason"] = str(exc)
            unverified_count += 1
            citations.append(item)
            continue

        if not target.is_file():
            if repo_index is None:
                repo_index = _build_repo_file_index(root)
            norm_raw = raw_path.replace("\\", "/").lstrip("./")
            matches = [
                rel
                for rel in repo_index
                if rel == norm_raw or rel.endswith(f"/{norm_raw}")
            ]
            if len(matches) == 1:
                target = (root / matches[0]).resolve()
            elif len(matches) > 1:
                item["reason"] = (
                    f"Ambiguous path '{raw_path}' matches {len(matches)} files"
                )
                unverified_count += 1
                citations.append(item)
                continue
            else:
                item["reason"] = f"File not found: {raw_path}"
                unverified_count += 1
                citations.append(item)
                continue

        resolved_rel = target.relative_to(root).as_posix()
        resolved_key = (resolved_rel, start_line, end_line)
        if resolved_key in resolved_seen:
            continue
        resolved_seen.add(resolved_key)

        if target not in line_cache:
            line_cache[target] = target.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
        lines = line_cache[target]
        total = len(lines)

        if total == 0 or end_line > total:
            item["reason"] = (
                f"Line out of range: {start_line}-{end_line} (total {total} lines)"
            )
            unverified_count += 1
            citations.append(item)
            continue

        preview_end = min(end_line, start_line + _MAX_SNIPPET_LINES - 1)
        item["file_path"] = resolved_rel
        item["verified"] = True
        item["snippet"] = "\n".join(
            f"{ln:>4d} | {lines[ln - 1]}"
            for ln in range(start_line, preview_end + 1)
        )
        verified_count += 1
        citations.append(item)

    return {
        "citations": citations,
        "verified_count": verified_count,
        "unverified_count": unverified_count,
    }
