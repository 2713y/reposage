"""源码沙箱（app.tools.sandbox）与只读工具（app.tools.code_tools）单元测试。"""

from pathlib import Path

import pytest

from app.tools.code_tools import grep_code, list_dir, read_file_lines
from app.tools.sandbox import safe_resolve_path


def test_sandbox_blocks_traversal_and_absolute_paths(tmp_path: Path) -> None:
    outside_abs = str(tmp_path.parent / "outside.txt")

    with pytest.raises(ValueError, match="Access denied"):
        safe_resolve_path("../../.env", repo_root=tmp_path)

    with pytest.raises(ValueError, match="Access denied"):
        safe_resolve_path(r"C:\Windows\win.ini", repo_root=tmp_path)

    with pytest.raises(ValueError, match="Access denied"):
        safe_resolve_path(outside_abs, repo_root=tmp_path)

    with pytest.raises(ValueError, match="Access denied"):
        read_file_lines("../../.env", repo_root=tmp_path)


def test_list_dir_on_real_httpx_repo() -> None:
    output = list_dir(".")
    lines = output.splitlines()

    assert "[DIR] httpx" in lines
    assert "[DIR] docs" in lines
    assert "[FILE] pyproject.toml" in lines
    assert "[DIR] .git" not in lines
    assert "[DIR] __pycache__" not in lines

    truncated = list_dir(".", max_entries=3)
    assert "truncated, showing 3 of" in truncated


def test_grep_code_on_real_httpx_repo_and_invalid_regex() -> None:
    output = grep_code("class AsyncClient")
    assert "httpx/_client.py:1307:" in output
    assert "class AsyncClient(BaseClient):" in output

    bad = grep_code("[unclosed")
    assert bad.startswith("Error: Invalid regex pattern")

    limited = grep_code("def ", rel_path="httpx/_client.py", max_results=3)
    hit_lines = [
        line for line in limited.splitlines() if line.startswith("httpx/_client.py:")
    ]
    assert len(hit_lines) == 3
    assert "truncated at 3 matches" in limited


def test_read_file_lines_on_real_httpx_repo_and_max_lines_clamp() -> None:
    output = read_file_lines("httpx/_client.py", 1, 20)
    lines = output.splitlines()

    assert len(lines) == 20
    assert lines[0] == "   1 | from __future__ import annotations"
    assert lines[19] == "  20 |     Timeout,"

    clamped = read_file_lines("httpx/_client.py", 1, 200)
    assert " 120 | " in clamped
    assert " 121 | " not in clamped
    assert "truncated to 120 lines" in clamped
    assert "start_line=121" in clamped
