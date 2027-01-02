"""原生 AsyncOpenAI 流式 Function Calling 循环。"""

import inspect
import time
from collections.abc import AsyncGenerator
from typing import Any

from openai import AsyncOpenAI, OpenAIError

from app.core.config import get_settings
from app.tools.registry import CODE_TOOLS_SCHEMA, execute_tool

_SYSTEM_PROMPT = (
    "你是 RepoSage 源码与技术文档排障助手，负责分析本地目标代码仓库。"
    "概念原理、使用指南与模糊问题优先调 search_docs；"
    "精确符号定义与调用链追踪配合 grep_code 定位行号，再用 read_file_lines 读取上下文；"
    "仅在目录结构不明时用 list_dir。"
    "回答必须严格基于工具返回的真实代码或文档证据；"
    "引用文件与行号时必须写出相对于仓库根目录的完整相对路径"
    "（例如 httpx/_client.py:650、httpx/_transports/default.py:98、"
    "docs/http2.md:20-35），严禁省略目录前缀只写裸文件名"
    "（禁止写 _client.py:650 或 default.py:98），"
    "严禁猜测或编造未读取到的内容。"
)


def paragraph_gap_prefix(emitted_tail: str, next_text: str) -> str:
    """确保工具调用前后两段流式正文之间至少隔开一个空行，避免标题与前句黏连。"""
    if not emitted_tail or not next_text:
        return ""
    trailing_nl = len(emitted_tail) - len(emitted_tail.rstrip("\n"))
    leading_nl = len(next_text) - len(next_text.lstrip("\n"))
    missing = 2 - (trailing_nl + leading_nl)
    return "\n" * max(missing, 0)


def _create_openai_client() -> AsyncOpenAI:
    settings = get_settings()
    return AsyncOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
    )


async def _consume_stream(
    stream: Any,
    started: float,
    state: dict[str, Any],
) -> AsyncGenerator[tuple[str, dict[str, Any]], None]:
    """消费一次流式响应：实时吐出 token 并汇总本轮文本、工具分片与用量。"""
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, str]] = {}
    turn_prompt = 0
    turn_completion = 0

    async for chunk in stream:
        usage = getattr(chunk, "usage", None)
        if usage is not None:
            turn_prompt = getattr(usage, "prompt_tokens", 0) or 0
            turn_completion = getattr(usage, "completion_tokens", 0) or 0

        choices = getattr(chunk, "choices", None)
        if not choices:
            continue

        delta = choices[0].delta
        if rc := getattr(delta, "reasoning_content", None):
            reasoning_parts.append(rc)

        if delta.content:
            chunk_text = delta.content
            if state.get("needs_paragraph_gap"):
                prefix = paragraph_gap_prefix(
                    state.get("emitted_tail", ""), chunk_text
                )
                if prefix:
                    chunk_text = prefix + chunk_text
                state["needs_paragraph_gap"] = False
            state["emitted_tail"] = (state.get("emitted_tail", "") + chunk_text)[-2:]

            if state["ttft_ms"] is None:
                state["ttft_ms"] = round((time.perf_counter() - started) * 1000, 2)
            content_parts.append(delta.content)
            yield ("token", {"content": chunk_text})

        if delta.tool_calls:
            for tc_delta in delta.tool_calls:
                idx = tc_delta.index
                entry = tool_calls_acc.setdefault(
                    idx, {"id": "", "name": "", "arguments": ""}
                )
                if tc_delta.id:
                    entry["id"] = tc_delta.id
                fn = tc_delta.function
                if fn is not None:
                    if fn.name:
                        entry["name"] += fn.name
                    if fn.arguments:
                        entry["arguments"] += fn.arguments

    state["prompt_tokens"] += turn_prompt
    state["completion_tokens"] += turn_completion
    state["turn_content"] = "".join(content_parts)
    state["turn_reasoning"] = "".join(reasoning_parts)
    state["turn_tool_calls"] = tool_calls_acc


async def run_raw_agent_stream(
    question: str,
    history: list[dict[str, str]] | None = None,
    max_steps: int | None = None,
) -> AsyncGenerator[tuple[str, dict[str, Any]], None]:
    """执行多轮原生 Function Calling 流式对话并依次产出标准事件元组。"""
    started = time.perf_counter()
    settings = get_settings()
    step_limit = max(max_steps if max_steps is not None else settings.max_agent_steps, 1)

    messages: list[dict[str, Any]] = [{"role": "system", "content": _SYSTEM_PROMPT}]
    if history:
        for msg in history:
            if msg.get("role") in ("user", "assistant"):
                messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": question})

    state: dict[str, Any] = {
        "ttft_ms": None,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "turn_content": "",
        "turn_reasoning": "",
        "turn_tool_calls": {},
        "emitted_tail": "",
        "needs_paragraph_gap": False,
    }
    steps_used = 0
    yield ("status", {"step": 0, "message": "正在分析问题..."})

    client = _create_openai_client()
    try:
        for step in range(1, step_limit + 1):
            steps_used = step
            stream = await client.chat.completions.create(
                model=settings.llm_model,
                messages=messages,
                tools=CODE_TOOLS_SCHEMA,
                temperature=0.0,
                stream=True,
                stream_options={"include_usage": True},
            )
            async for event in _consume_stream(stream, started, state):
                yield event

            tool_calls_acc: dict[int, dict[str, str]] = state["turn_tool_calls"]
            if not tool_calls_acc:
                break
            if state["emitted_tail"]:
                state["needs_paragraph_gap"] = True

            assistant_tool_calls = [
                {
                    "id": tc["id"] or f"call_{step}_{idx}",
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": tc["arguments"]},
                }
                for idx, tc in (
                    (i, tool_calls_acc[i]) for i in sorted(tool_calls_acc)
                )
            ]
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": state["turn_content"] or None,
                "tool_calls": assistant_tool_calls,
            }
            if state["turn_reasoning"]:
                assistant_msg["reasoning_content"] = state["turn_reasoning"]
            messages.append(assistant_msg)

            for tc in assistant_tool_calls:
                tc_id = tc["id"]
                fn_name = tc["function"]["name"]
                fn_args = tc["function"]["arguments"]
                yield (
                    "tool_call",
                    {
                        "step": step,
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "arguments": fn_args,
                    },
                )
                result_str = await execute_tool(fn_name, fn_args)
                yield (
                    "tool_result",
                    {
                        "step": step,
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "preview": result_str[:300],
                    },
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": result_str,
                    }
                )
        else:
            yield (
                "status",
                {
                    "step": step_limit,
                    "message": "工具步数已达上限，正在汇总已有源码证据...",
                },
            )
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "工具步数已达上限，请仅基于目前已获取的源码证据总结回答，"
                        "并注明已确认的文件与行号。"
                    ),
                }
            )
            final_stream = await client.chat.completions.create(
                model=settings.llm_model,
                messages=messages,
                temperature=0.0,
                stream=True,
                stream_options={"include_usage": True},
            )
            async for event in _consume_stream(final_stream, started, state):
                yield event
    except (OpenAIError, ValueError, RuntimeError) as exc:
        yield ("error", {"message": str(exc)})
        return
    finally:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            res = close_fn()
            if inspect.isawaitable(res):
                await res

    total_ms = round((time.perf_counter() - started) * 1000, 2)
    yield (
        "done",
        {
            "steps": steps_used,
            "prompt_tokens": state["prompt_tokens"],
            "completion_tokens": state["completion_tokens"],
            "ttft_ms": state["ttft_ms"],
            "total_ms": total_ms,
        },
    )
