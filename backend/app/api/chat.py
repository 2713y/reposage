"""对话流式 SSE 接口与会话/追踪查询路由。"""

import asyncio
import json
import time
import uuid
from collections.abc import AsyncGenerator
from typing import Any, Literal

import aiosqlite
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from loguru import logger
from openai import OpenAIError
from pydantic import BaseModel, Field, field_validator

from app.agent.graph import run_langgraph_agent_stream
from app.agent.raw_loop import run_raw_agent_stream
from app.core.db import (
    add_message,
    ensure_session,
    get_session_messages,
    get_trace,
    save_trace,
)
from app.core.rate_limit import enforce_chat_limits

router = APIRouter(prefix="/api/v1", tags=["chat"])


class ChatStreamRequest(BaseModel):
    """流式问答请求体。"""

    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=128)
    engine: Literal["langgraph", "raw"] = "langgraph"

    @field_validator("question")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be empty")
        return cleaned


def _format_sse(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


@router.post("/chat/stream")
async def chat_stream(
    req: ChatStreamRequest, request: Request
) -> StreamingResponse:
    """流式执行源码排障 Agent 并通过 SSE 推送事件。"""
    await enforce_chat_limits(request)

    session_id = (
        req.session_id.strip()
        if req.session_id and req.session_id.strip()
        else uuid.uuid4().hex
    )
    trace_id = uuid.uuid4().hex

    history: list[dict[str, str]] | None = None
    if req.engine == "raw":
        prior_rows = await get_session_messages(session_id, limit=20)
        history = [
            {"role": row["role"], "content": row["content"]}
            for row in prior_rows
        ]

    await ensure_session(session_id, title=req.question[:50])
    await add_message(session_id, "user", req.question)

    async def event_generator() -> AsyncGenerator[str, None]:
        started = time.perf_counter()
        answer_parts: list[str] = []
        recorded_tool_calls: list[dict[str, Any]] = []
        ttft_ms: float | None = None
        prompt_tokens = 0
        completion_tokens = 0
        status = "ok"
        trace_saved = False

        async def _persist_completion(total_ms: float) -> None:
            nonlocal trace_saved
            if trace_saved:
                return
            answer_text = "".join(answer_parts)
            if answer_text:
                await add_message(session_id, "assistant", answer_text)
            await save_trace(
                trace_id=trace_id,
                session_id=session_id,
                question=req.question,
                total_ms=total_ms,
                ttft_ms=ttft_ms,
                tool_calls=recorded_tool_calls,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                status=status,
            )
            trace_saved = True

        agent_stream = (
            run_raw_agent_stream(req.question, history=history)
            if req.engine == "raw"
            else run_langgraph_agent_stream(req.question, session_id=session_id)
        )

        try:
            async for event, data in agent_stream:
                if await request.is_disconnected():
                    status = "cancelled"
                    break
                if event == "token":
                    answer_parts.append(data.get("content", ""))
                elif event == "tool_call":
                    recorded_tool_calls.append(data)
                elif event == "error":
                    status = "error"
                elif event == "done":
                    ttft_ms = data.get("ttft_ms")
                    prompt_tokens = int(data.get("prompt_tokens", 0))
                    completion_tokens = int(data.get("completion_tokens", 0))
                    total_ms = float(
                        data.get(
                            "total_ms",
                            round((time.perf_counter() - started) * 1000, 2),
                        )
                    )
                    await _persist_completion(total_ms)
                    yield _format_sse(
                        "done",
                        {**data, "trace_id": trace_id, "session_id": session_id},
                    )
                    continue

                yield _format_sse(event, data)
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        except (
            OpenAIError,
            aiosqlite.Error,
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
        ) as exc:
            status = "error"
            logger.exception("Chat stream failed for trace {}", trace_id)
            yield _format_sse("error", {"message": str(exc)})
        finally:
            if not trace_saved:
                elapsed = round((time.perf_counter() - started) * 1000, 2)
                try:
                    await asyncio.shield(_persist_completion(elapsed))
                except (asyncio.CancelledError, aiosqlite.Error, OSError) as exc:
                    logger.warning(
                        "Failed to persist incomplete trace {}: {}", trace_id, exc
                    )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Trace-Id": trace_id,
            "X-Session-Id": session_id,
        },
    )


@router.get("/sessions/{session_id}/messages")
async def session_messages(
    session_id: str,
    limit: int = Query(default=20, ge=1, le=200),
) -> dict[str, Any]:
    """查询指定会话的最近历史消息。"""
    rows = await get_session_messages(session_id, limit=limit)
    return {"session_id": session_id, "messages": rows}


@router.get("/traces/{trace_id}")
async def trace_detail(trace_id: str) -> dict[str, Any]:
    """按 trace_id 查询请求链路追踪详情，未命中返回 404。"""
    record = await get_trace(trace_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Trace not found")
    return record
