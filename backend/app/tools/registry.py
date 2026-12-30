"""工具注册表与异步超时执行封装。"""

import asyncio
import inspect
import json
from collections.abc import Callable
from typing import Any

from openai import OpenAIError

from app.core.config import get_settings
from app.rag.retriever import search_docs
from app.tools.code_tools import grep_code, list_dir, read_file_lines

CODE_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": (
                "对仓库文档（docs/、README）与源码切片进行向量 + BM25 混合语义检索并精排。"
                "概念原理、使用指南与模糊问题优先调 search_docs；"
                "精确符号定义与调用链追踪配合 grep_code 和 read_file_lines。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "自然语言问题或技术检索关键词",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回最相关切片数（1~10），默认 5",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": (
                "列出指定目录下的子目录与文件。仅在还不了解目录结构时用于初探；"
                "若要查找符号、配置或报错，请优先用 grep_code 定位符号与行号，"
                "再用 read_file_lines 读取上下文。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "rel_path": {
                        "type": "string",
                        "description": "相对仓库根目录的目录路径，默认 '.'",
                        "default": ".",
                    },
                    "max_entries": {
                        "type": "integer",
                        "description": "最多返回条目数，默认 50",
                        "default": 50,
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_code",
            "description": (
                "在仓库文本文件（.py/.md/.toml/.txt）中正则搜索匹配行。"
                "优先用 grep_code 定位符号与行号，再用 read_file_lines 读取上下文。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Python 正则表达式或关键字",
                    },
                    "rel_path": {
                        "type": "string",
                        "description": "限定搜索的相对目录或文件路径，默认 '.'",
                        "default": ".",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "最多返回命中数，默认 20",
                        "default": 20,
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file_lines",
            "description": (
                "按 1-based 行号分页读取源码或文档内容（单次最多 120 行），"
                "输出带行号便于精准引用。配合 grep_code 定位后使用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "rel_path": {
                        "type": "string",
                        "description": "相对仓库根目录的文件路径",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "起始行号（1-based），默认 1",
                        "default": 1,
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "结束行号（含），默认 80",
                        "default": 80,
                    },
                },
                "required": ["rel_path"],
            },
        },
    },
]

_TOOL_MAP: dict[str, Callable[..., Any]] = {
    "search_docs": search_docs,
    "list_dir": list_dir,
    "read_file_lines": read_file_lines,
    "grep_code": grep_code,
}


async def execute_tool(name: str, arguments_json: str) -> str:
    """解析 JSON 参数并安全执行同步/异步工具，统一捕获异常与超时。"""
    func = _TOOL_MAP.get(name)
    if func is None:
        return f"Error: Unknown tool '{name}'"

    try:
        args = json.loads(arguments_json) if arguments_json.strip() else {}
    except json.JSONDecodeError as exc:
        return f"Error: Invalid JSON arguments: {exc}"

    if not isinstance(args, dict):
        return "Error: Invalid JSON arguments: expected a JSON object"

    args.pop("repo_root", None)
    settings = get_settings()
    try:
        coro = (
            func(**args)
            if inspect.iscoroutinefunction(func)
            else asyncio.to_thread(func, **args)
        )
        return await asyncio.wait_for(
            coro,
            timeout=settings.tool_timeout_seconds,
        )
    except TimeoutError:
        return (
            f"Error: Tool '{name}' timed out after "
            f"{settings.tool_timeout_seconds}s"
        )
    except (ValueError, TypeError, OpenAIError, OSError) as exc:
        return f"Error: {exc}"
