"""独立 MCP Server 演示脚本（基于官方 mcp.server.fastmcp）。

架构边界说明：
- RepoSage 主链路采用单进程内异步直接调用工具集，彻底消除本地 Qdrant
  portalocker 文件排他锁冲突；
- 本脚本演示如何将 app.tools.code_tools 中的只读沙箱工具通过 stdio MCP
  协议暴露给 Claude Desktop / Cursor 等外部客户端复用。

运行方式：
    uv run python scratch/mcp_server_demo.py
"""

from mcp.server.fastmcp import FastMCP

from app.tools.code_tools import grep_code, list_dir, read_file_lines

mcp = FastMCP("RepoSage")


@mcp.tool()
def mcp_list_dir(rel_path: str = ".", max_entries: int = 50) -> str:
    """列出目标仓库指定目录下一层子目录与文件（自动过滤噪音目录）。"""
    try:
        return list_dir(rel_path=rel_path, max_entries=max_entries)
    except ValueError as exc:
        return f"Error: {exc}"


@mcp.tool()
def mcp_read_file_lines(
    rel_path: str, start_line: int = 1, end_line: int = 80
) -> str:
    """按 1-based 行号分页读取源码或文档（单次最多 120 行）。"""
    try:
        return read_file_lines(
            rel_path=rel_path, start_line=start_line, end_line=end_line
        )
    except ValueError as exc:
        return f"Error: {exc}"


@mcp.tool()
def mcp_grep_code(
    pattern: str, rel_path: str = ".", max_results: int = 20
) -> str:
    """在目标仓库文本文件中递归正则搜索匹配代码与文档行。"""
    try:
        return grep_code(
            pattern=pattern, rel_path=rel_path, max_results=max_results
        )
    except ValueError as exc:
        return f"Error: {exc}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
