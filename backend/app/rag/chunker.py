"""Markdown 标题层级切片与 Python AST 结构化切片器。"""

import ast
import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from app.core.config import get_settings

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_MAX_MD_CHARS = 1200
_LARGE_CLASS_LINES = 80
_FALLBACK_BLOCK_LINES = 80


@dataclass(slots=True)
class Chunk:
    """检索与建库使用的最小文本/代码切片单元。"""

    chunk_id: str
    file_path: str
    start_line: int
    end_line: int
    symbol: str
    source_type: Literal["doc", "code"]
    content: str
    file_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256_short(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()[:16]


def _is_fence_toggle(line: str, fence_char: str | None) -> str | None:
    match = _FENCE_RE.match(line)
    if match is None:
        return fence_char
    marker = match.group(1)
    if fence_char is None:
        return marker[0]
    if marker[0] == fence_char and not line[match.end() :].strip():
        return None
    return fence_char


def _group_markdown_atoms(
    sec_lines: list[tuple[int, str]],
) -> list[list[tuple[int, str]]]:
    groups: list[list[tuple[int, str]]] = []
    fence_char: str | None = None
    fence_buf: list[tuple[int, str]] = []

    for item in sec_lines:
        _, text = item
        next_fence = _is_fence_toggle(text, fence_char)
        if fence_char is None and next_fence is not None:
            fence_char = next_fence
            fence_buf = [item]
        elif fence_char is not None:
            fence_buf.append(item)
            if next_fence is None:
                groups.append(fence_buf)
                fence_buf = []
                fence_char = None
        else:
            groups.append([item])

    if fence_buf:
        groups.append(fence_buf)
    return groups


def chunk_markdown_file(
    file_path: Path,
    repo_root: Path,
    max_chars: int = _MAX_MD_CHARS,
) -> list[Chunk]:
    """按 #/##/### 标题切分 Markdown，超长时按行分段且绝不劈断围栏代码块。"""
    raw = file_path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if not lines:
        return []

    rel_path = file_path.relative_to(repo_root).as_posix()
    file_hash = _sha256_short(raw)

    sections: list[tuple[str, list[tuple[int, str]]]] = []
    headings: dict[int, str] = {}
    current_symbol = file_path.stem
    current_lines: list[tuple[int, str]] = []
    fence_char: str | None = None

    for line_no, line in enumerate(lines, start=1):
        next_fence = _is_fence_toggle(line, fence_char)
        if fence_char is None and next_fence is None:
            heading_match = _HEADING_RE.match(line)
            if heading_match is not None:
                if any(txt.strip() for _, txt in current_lines):
                    sections.append((current_symbol, current_lines))
                level = len(heading_match.group(1))
                headings[level] = f"{heading_match.group(1)} {heading_match.group(2)}"
                for key in [k for k in headings if k > level]:
                    del headings[key]
                current_symbol = " > ".join(
                    headings[k] for k in sorted(headings)
                )
                current_lines = [(line_no, line)]
                continue
        fence_char = next_fence
        current_lines.append((line_no, line))

    if any(txt.strip() for _, txt in current_lines):
        sections.append((current_symbol, current_lines))

    chunks: list[Chunk] = []
    for symbol, sec_lines in sections:
        groups = _group_markdown_atoms(sec_lines)
        segments: list[list[tuple[int, str]]] = []
        buf: list[tuple[int, str]] = []
        buf_len = 0

        for group in groups:
            group_len = sum(len(s) + 1 for _, s in group)
            has_non_empty = any(s.strip() for _, s in buf)
            if has_non_empty and buf_len + group_len > max_chars:
                segments.append(buf)
                buf = []
                buf_len = 0
            buf.extend(group)
            buf_len += group_len

        if buf:
            segments.append(buf)

        for seg in segments:
            while seg and not seg[0][1].strip():
                seg.pop(0)
            while seg and not seg[-1][1].strip():
                seg.pop()
            if not seg:
                continue

            start_line = seg[0][0]
            end_line = seg[-1][0]
            body = "\n".join(item_text for _, item_text in seg)
            first_line = seg[0][1].strip()
            content = (
                body
                if not symbol or first_line == symbol
                else f"{symbol}\n\n{body}"
            )
            chunks.append(
                Chunk(
                    chunk_id=f"{rel_path}:{start_line}-{end_line}",
                    file_path=rel_path,
                    start_line=start_line,
                    end_line=end_line,
                    symbol=symbol,
                    source_type="doc",
                    content=content,
                    file_hash=file_hash,
                )
            )
    return chunks


def _node_start(node: ast.stmt) -> int:
    decorators = getattr(node, "decorator_list", ())
    return min([node.lineno, *(dec.lineno for dec in decorators)])


def _format_class_header(lines: list[str], node: ast.ClassDef) -> str:
    first_body_start = _node_start(node.body[0]) if node.body else node.lineno + 1
    end_idx = max(node.lineno, first_body_start - 1)
    header_parts = [
        line.strip()
        for line in lines[node.lineno - 1 : end_idx]
        if line.strip()
    ]
    return f"# {' '.join(header_parts)}"


def _fallback_line_chunks(
    lines: list[str],
    rel_path: str,
    file_hash: str,
    symbol: str,
    start_offset: int = 1,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for i in range(0, len(lines), _FALLBACK_BLOCK_LINES):
        sub = lines[i : i + _FALLBACK_BLOCK_LINES]
        if not any(s.strip() for s in sub):
            continue
        start_line = start_offset + i
        end_line = start_line + len(sub) - 1
        chunks.append(
            Chunk(
                chunk_id=f"{rel_path}:{start_line}-{end_line}",
                file_path=rel_path,
                start_line=start_line,
                end_line=end_line,
                symbol=symbol,
                source_type="code",
                content="\n".join(sub),
                file_hash=file_hash,
            )
        )
    return chunks


def chunk_python_file(
    file_path: Path,
    repo_root: Path,
    large_class_threshold: int = _LARGE_CLASS_LINES,
) -> list[Chunk]:
    """用 ast 提取顶层函数与类；大类拆分概览块与带类签名的独立方法块。"""
    raw = file_path.read_bytes()
    source = raw.decode("utf-8", errors="replace")
    lines = source.splitlines()
    if not lines:
        return []

    rel_path = file_path.relative_to(repo_root).as_posix()
    file_hash = _sha256_short(raw)

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return _fallback_line_chunks(lines, rel_path, file_hash, "<module>")

    chunks: list[Chunk] = []
    top_misc_span: list[int] | None = None

    def _flush_top_misc() -> None:
        nonlocal top_misc_span
        if top_misc_span is None:
            return
        s_line, e_line = top_misc_span
        top_misc_span = None
        sub = lines[s_line - 1 : e_line]
        if any(item.strip() for item in sub):
            chunks.extend(
                _fallback_line_chunks(
                    sub, rel_path, file_hash, "<module>", start_offset=s_line
                )
            )

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _flush_top_misc()
            start = _node_start(node)
            end = node.end_lineno or node.lineno
            chunks.append(
                Chunk(
                    chunk_id=f"{rel_path}:{start}-{end}",
                    file_path=rel_path,
                    start_line=start,
                    end_line=end,
                    symbol=node.name,
                    source_type="code",
                    content="\n".join(lines[start - 1 : end]),
                    file_hash=file_hash,
                )
            )
            continue

        if isinstance(node, ast.ClassDef):
            _flush_top_misc()
            start = _node_start(node)
            end = node.end_lineno or node.lineno
            if end - start + 1 <= large_class_threshold:
                chunks.append(
                    Chunk(
                        chunk_id=f"{rel_path}:{start}-{end}",
                        file_path=rel_path,
                        start_line=start,
                        end_line=end,
                        symbol=node.name,
                        source_type="code",
                        content="\n".join(lines[start - 1 : end]),
                        file_hash=file_hash,
                    )
                )
                continue

            methods = [
                child
                for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            if not methods:
                chunks.append(
                    Chunk(
                        chunk_id=f"{rel_path}:{start}-{end}",
                        file_path=rel_path,
                        start_line=start,
                        end_line=end,
                        symbol=node.name,
                        source_type="code",
                        content="\n".join(lines[start - 1 : end]),
                        file_hash=file_hash,
                    )
                )
                continue

            class_ctx = _format_class_header(lines, node)
            overview_end = _node_start(methods[0]) - 1
            while overview_end > start and not lines[overview_end - 1].strip():
                overview_end -= 1
            chunks.append(
                Chunk(
                    chunk_id=f"{rel_path}:{start}-{overview_end}",
                    file_path=rel_path,
                    start_line=start,
                    end_line=overview_end,
                    symbol=node.name,
                    source_type="code",
                    content="\n".join(lines[start - 1 : overview_end]),
                    file_hash=file_hash,
                )
            )

            for method in methods:
                m_start = _node_start(method)
                m_end = method.end_lineno or method.lineno
                m_body = "\n".join(lines[m_start - 1 : m_end])
                chunks.append(
                    Chunk(
                        chunk_id=f"{rel_path}:{m_start}-{m_end}",
                        file_path=rel_path,
                        start_line=m_start,
                        end_line=m_end,
                        symbol=f"{node.name}.{method.name}",
                        source_type="code",
                        content=f"{class_ctx}\n{m_body}",
                        file_hash=file_hash,
                    )
                )
            continue

        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue

        n_start = _node_start(node)
        n_end = node.end_lineno or node.lineno
        if top_misc_span is None:
            top_misc_span = [n_start, n_end]
        else:
            top_misc_span[1] = n_end

    _flush_top_misc()
    return chunks


def build_repo_chunks(repo_root: Path | None = None) -> tuple[int, list[Chunk]]:
    """扫描目标仓库的 docs/、README.md 与 httpx/ 生成全部结构化切片。"""
    root = (
        repo_root if repo_root is not None else get_settings().resolved_target_repo
    ).resolve()

    md_files: list[Path] = []
    readme = root / "README.md"
    if readme.is_file():
        md_files.append(readme)
    docs_dir = root / "docs"
    if docs_dir.is_dir():
        md_files.extend(sorted(docs_dir.rglob("*.md"), key=lambda p: p.as_posix()))

    py_files: list[Path] = []
    pkg_dir = root / "httpx"
    if pkg_dir.is_dir():
        py_files.extend(
            sorted(
                (p for p in pkg_dir.rglob("*.py") if "__pycache__" not in p.parts),
                key=lambda p: p.as_posix(),
            )
        )

    chunks: list[Chunk] = []
    for md_path in md_files:
        chunks.extend(chunk_markdown_file(md_path, root))
    for py_path in py_files:
        chunks.extend(chunk_python_file(py_path, root))

    return len(md_files) + len(py_files), chunks
