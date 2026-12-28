"""给 Agent 调用的只读源码与文档工具集。"""

import re
from collections.abc import Iterator
from pathlib import Path

from app.tools.sandbox import resolve_repo_root, safe_resolve_path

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
_TEXT_SUFFIXES = {".py", ".md", ".toml", ".txt"}
_MAX_READ_LINES = 120
_MAX_LINE_CHARS = 200


def list_dir(
    rel_path: str = ".",
    max_entries: int = 50,
    repo_root: Path | None = None,
) -> str:
    """列出目标目录下一层内容，按目录优先与名称排序输出。"""
    target = safe_resolve_path(rel_path, repo_root)
    if not target.exists():
        return f"Error: Path not found: {rel_path}"
    if not target.is_dir():
        return f"Error: Not a directory: {rel_path}"

    entries = sorted(
        (p for p in target.iterdir() if p.name not in _IGNORED_DIRS),
        key=lambda p: (not p.is_dir(), p.name.lower()),
    )
    if not entries:
        return f"(Empty directory: {rel_path})"

    limit = max(max_entries, 1)
    lines = [
        f"[{'DIR' if entry.is_dir() else 'FILE'}] {entry.name}"
        for entry in entries[:limit]
    ]
    if len(entries) > limit:
        lines.append(f"... (truncated, showing {limit} of {len(entries)} entries)")
    return "\n".join(lines)


def read_file_lines(
    rel_path: str,
    start_line: int = 1,
    end_line: int = 80,
    repo_root: Path | None = None,
) -> str:
    """按 1-based 行号分页读取文件，单次硬限制最多 120 行。"""
    target = safe_resolve_path(rel_path, repo_root)
    if not target.exists():
        return f"Error: File not found: {rel_path}"
    if not target.is_file():
        return f"Error: Not a file: {rel_path}"

    start = max(start_line, 1)
    end = max(end_line, start)
    clamped = False
    if end - start + 1 > _MAX_READ_LINES:
        end = start + _MAX_READ_LINES - 1
        clamped = True

    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(lines)
    if total == 0:
        return f"(Empty file: {rel_path})"
    if start > total:
        return (
            f"Error: start_line {start} exceeds total lines ({total}) in {rel_path}"
        )

    actual_end = min(end, total)
    output = [
        f"{line_no:>4d} | {lines[line_no - 1]}"
        for line_no in range(start, actual_end + 1)
    ]
    if clamped and actual_end < total:
        output.append(
            f"... (truncated to {_MAX_READ_LINES} lines [{start}-{actual_end} of {total}]; "
            f"set start_line={actual_end + 1} to read next page)"
        )
    return "\n".join(output)


def _iter_text_files(target: Path) -> Iterator[Path]:
    if target.is_file():
        if target.suffix.lower() in _TEXT_SUFFIXES:
            yield target
        return
    if target.is_dir():
        for entry in sorted(target.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_symlink():
                continue
            if entry.is_dir() and entry.name not in _IGNORED_DIRS:
                yield from _iter_text_files(entry)
            elif entry.is_file() and entry.suffix.lower() in _TEXT_SUFFIXES:
                yield entry


def grep_code(
    pattern: str,
    rel_path: str = ".",
    max_results: int = 20,
    repo_root: Path | None = None,
) -> str:
    """在指定目录或文件内递归正则搜索源码与文档行。"""
    root = resolve_repo_root(repo_root)
    target = safe_resolve_path(rel_path, root)
    if not pattern:
        return "Error: Empty regex pattern"
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return f"Error: Invalid regex pattern {pattern!r}: {exc}"
    if not target.exists():
        return f"Error: Path not found: {rel_path}"

    limit = max(max_results, 1)
    matches: list[str] = []
    for file_path in _iter_text_files(target):
        rel = file_path.relative_to(root).as_posix()
        with file_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                if not regex.search(raw_line):
                    continue
                text = raw_line.rstrip("\r\n")
                if len(text) > _MAX_LINE_CHARS:
                    text = text[:_MAX_LINE_CHARS] + "..."
                matches.append(f"{rel}:{line_no}: {text}")
                if len(matches) >= limit:
                    matches.append(
                        f"... (truncated at {limit} matches; "
                        "refine pattern or rel_path)"
                    )
                    return "\n".join(matches)

    if not matches:
        return f"No matches found for pattern: {pattern}"
    return "\n".join(matches)
