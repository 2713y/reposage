"""基于 LangGraph 的 3 节点状态机编排（agent ↔ tools → citation_audit）。"""

import asyncio
import json
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack
from typing import Annotated, Any, Literal, TypedDict

import aiosqlite
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from openai import OpenAIError

from app.agent.citation import audit_citations
from app.agent.raw_loop import paragraph_gap_prefix
from app.core.config import get_settings
from app.tools.registry import CODE_TOOLS_SCHEMA, execute_tool


class AgentState(TypedDict):
    """LangGraph 对话与工具循环状态。"""

    messages: Annotated[list[AnyMessage], add_messages]
    step_count: int
    max_steps: int
    allowed_tools: list[str]
    citation_audit: dict[str, Any] | None


def _create_chat_model() -> BaseChatModel:
    settings = get_settings()
    return ChatOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=0.0,
        stream_usage=True,
    )


def _build_system_prompt(allowed_tools: list[str]) -> str:
    if "search_docs" in allowed_tools:
        tool_guide = (
            "概念原理、使用指南与模糊问题优先调 search_docs；"
            "精确符号定义与调用链追踪配合 grep_code 定位行号，"
            "再用 read_file_lines 读取上下文；仅在目录结构不明时用 list_dir。"
        )
    else:
        tool_guide = (
            "请使用 grep_code 定位关键符号与行号，"
            "再用 read_file_lines 读取上下文核实细节；仅在目录结构不明时用 list_dir。"
        )
    return (
        "你是 RepoSage 源码与技术文档排障助手，负责分析本地目标代码仓库。"
        f"{tool_guide}"
        "回答必须严格基于工具返回的真实代码或文档证据；"
        "引用文件与行号时必须写出相对于仓库根目录的完整相对路径"
        "（例如 httpx/_client.py:650、httpx/_transports/default.py:98、"
        "docs/http2.md:19-52），严禁省略目录前缀只写裸文件名"
        "（禁止写 _client.py:650 或 default.py:98），"
        "严禁猜测或编造未读取到的内容。"
    )


def _content_to_str(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content) if content else ""


async def _agent_node(state: AgentState) -> dict[str, Any]:
    allowed = state["allowed_tools"]
    active_schemas = [
        schema
        for schema in CODE_TOOLS_SCHEMA
        if schema["function"]["name"] in allowed
    ]
    llm_messages: list[AnyMessage] = [
        SystemMessage(content=_build_system_prompt(allowed)),
        *state["messages"],
    ]

    model = _create_chat_model()
    reached_limit = state["step_count"] >= state["max_steps"]
    if reached_limit or not active_schemas:
        if (
            reached_limit
            and state["messages"]
            and isinstance(state["messages"][-1], ToolMessage)
        ):
            llm_messages.append(
                HumanMessage(
                    content=(
                        "工具步数已达上限，请仅基于目前已获取的源码证据总结回答，"
                        "并注明已确认的文件与行号。"
                    )
                )
            )
        response = await model.ainvoke(llm_messages)
    else:
        response = await model.bind_tools(active_schemas).ainvoke(llm_messages)
    return {"messages": [response]}


async def _tools_node(state: AgentState) -> dict[str, Any]:
    last_msg = state["messages"][-1]
    tool_calls = getattr(last_msg, "tool_calls", None) or []
    invalid_calls = getattr(last_msg, "invalid_tool_calls", None) or []
    allowed = set(state["allowed_tools"])

    async def _run_one(tc: dict[str, Any]) -> ToolMessage:
        name = str(tc.get("name", ""))
        tc_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}")
        if name not in allowed:
            result = f"Error: Tool '{name}' is not allowed in current mode"
        else:
            args_json = json.dumps(tc.get("args") or {}, ensure_ascii=False)
            result = await execute_tool(name, args_json)
        return ToolMessage(content=result, tool_call_id=tc_id, name=name)

    tool_msgs = list(await asyncio.gather(*(_run_one(tc) for tc in tool_calls)))
    for idx, itc in enumerate(invalid_calls):
        tool_msgs.append(
            ToolMessage(
                content=(
                    f"Error: Invalid tool arguments: {itc.get('error', 'parse error')}"
                ),
                tool_call_id=str(itc.get("id") or f"invalid_{idx}"),
                name=str(itc.get("name") or "unknown"),
            )
        )
    return {"messages": tool_msgs, "step_count": state["step_count"] + 1}


async def _citation_audit_node(state: AgentState) -> dict[str, Any]:
    answer_text = ""
    for msg in reversed(state["messages"]):
        if isinstance(msg, AIMessage):
            answer_text = _content_to_str(msg.content)
            break
    audit = await asyncio.to_thread(audit_citations, answer_text)
    return {"citation_audit": audit}


def _route_after_agent(state: AgentState) -> Literal["tools", "citation_audit"]:
    last_msg = state["messages"][-1]
    if getattr(last_msg, "tool_calls", None) or getattr(
        last_msg, "invalid_tool_calls", None
    ):
        return "tools"
    return "citation_audit"


def build_agent_graph(checkpointer: Any = None) -> Any:
    """构建并编译 3 节点 LangGraph 状态机。"""
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", _agent_node)
    workflow.add_node("tools", _tools_node)
    workflow.add_node("citation_audit", _citation_audit_node)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        _route_after_agent,
        {"tools": "tools", "citation_audit": "citation_audit"},
    )
    workflow.add_edge("tools", "agent")
    workflow.add_edge("citation_audit", END)
    return workflow.compile(checkpointer=checkpointer)


async def run_langgraph_agent_stream(
    question: str,
    session_id: str | None = None,
    max_steps: int | None = None,
    allowed_tools: list[str] | None = None,
    *,
    use_checkpoint: bool = True,
) -> AsyncGenerator[tuple[str, dict[str, Any]], None]:
    """执行 LangGraph Agent 并实时映射产出统一流式事件元组。"""
    started = time.perf_counter()
    settings = get_settings()
    step_limit = max(
        max_steps if max_steps is not None else settings.max_agent_steps, 1
    )
    all_tool_names = [s["function"]["name"] for s in CODE_TOOLS_SCHEMA]
    selected_tools = (
        list(allowed_tools) if allowed_tools is not None else all_tool_names
    )

    thread_id = session_id or uuid.uuid4().hex
    ttft_ms: float | None = None
    prompt_tokens = 0
    completion_tokens = 0
    llm_steps = 0
    tool_round = 0
    emitted_tail = ""
    needs_paragraph_gap = False

    yield ("status", {"step": 0, "message": "正在分析问题..."})

    try:
        async with AsyncExitStack() as stack:
            saver = None
            if use_checkpoint:
                cp_path = settings.resolved_checkpoint_db
                cp_path.parent.mkdir(parents=True, exist_ok=True)
                saver = await stack.enter_async_context(
                    AsyncSqliteSaver.from_conn_string(str(cp_path))
                )
            graph = build_agent_graph(checkpointer=saver)
            input_state: dict[str, Any] = {
                "messages": [HumanMessage(content=question)],
                "step_count": 0,
                "max_steps": step_limit,
                "allowed_tools": selected_tools,
                "citation_audit": None,
            }
            config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}

            async for ev in graph.astream_events(
                input_state, config=config, version="v2"
            ):
                ev_type = ev["event"]
                if ev_type == "on_chat_model_stream":
                    chunk = ev["data"].get("chunk")
                    text = _content_to_str(getattr(chunk, "content", ""))
                    if text:
                        if needs_paragraph_gap:
                            prefix = paragraph_gap_prefix(emitted_tail, text)
                            if prefix:
                                text = prefix + text
                            needs_paragraph_gap = False
                        emitted_tail = (emitted_tail + text)[-2:]
                        if ttft_ms is None:
                            ttft_ms = round(
                                (time.perf_counter() - started) * 1000, 2
                            )
                        yield ("token", {"content": text})
                    continue

                if ev_type == "on_chat_model_end":
                    llm_steps += 1
                    output = ev["data"].get("output")
                    usage = getattr(output, "usage_metadata", None)
                    if isinstance(usage, dict):
                        prompt_tokens += int(usage.get("input_tokens", 0) or 0)
                        completion_tokens += int(
                            usage.get("output_tokens", 0) or 0
                        )
                    tcs = getattr(output, "tool_calls", None) or []
                    if tcs:
                        tool_round += 1
                        for tc in tcs:
                            args_str = json.dumps(
                                tc.get("args") or {}, ensure_ascii=False
                            )
                            yield (
                                "tool_call",
                                {
                                    "step": tool_round,
                                    "tool_call_id": str(tc.get("id", "")),
                                    "name": str(tc.get("name", "")),
                                    "arguments": args_str,
                                },
                            )
                    continue

                if ev_type == "on_chain_end" and ev["name"] == "tools":
                    if emitted_tail:
                        needs_paragraph_gap = True
                    out = ev["data"].get("output") or {}
                    for tm in out.get("messages") or []:
                        yield (
                            "tool_result",
                            {
                                "step": tool_round,
                                "tool_call_id": str(
                                    getattr(tm, "tool_call_id", "")
                                ),
                                "name": str(getattr(tm, "name", "") or ""),
                                "preview": _content_to_str(
                                    getattr(tm, "content", "")
                                )[:300],
                            },
                        )
                    if tool_round >= step_limit:
                        yield (
                            "status",
                            {
                                "step": tool_round,
                                "message": "工具步数已达上限，正在汇总已有源码证据...",
                            },
                        )
                    continue

                if ev_type == "on_chain_end" and ev["name"] == "citation_audit":
                    out = ev["data"].get("output") or {}
                    audit = out.get("citation_audit")
                    if audit is not None:
                        yield ("citation_audit", audit)
    except (
        OpenAIError,
        aiosqlite.Error,
        OSError,
        ValueError,
        RuntimeError,
        TypeError,
    ) as exc:
        yield ("error", {"message": str(exc)})
        return

    total_ms = round((time.perf_counter() - started) * 1000, 2)
    yield (
        "done",
        {
            "steps": max(llm_steps, 1),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
        },
    )
