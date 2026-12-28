"""
Day 1 手敲练习：最小异步 SSE 流式接口（约 60 行）
目标：脱离 AI 自动补全，独立补全 TODO 1 ~ TODO 4，吃透 Pydantic + async generator + SSE。

启动命令：
    uv run uvicorn mini_sse_todo:app --app-dir scratch --reload --port 8001

测试命令（PowerShell）：
    curl.exe -N -X POST "http://127.0.0.1:8001/mini-chat" -H "Content-Type: application/json" -d '{\"question\": \"你好 RepoSage\"}'
"""

import asyncio
import json
import time
import uuid
from collections.abc import AsyncGenerator

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

app = FastAPI(title="Day 1 Mini SSE Practice")


# TODO 1: 定义请求体 Pydantic 模型 MiniChatRequest
# 要求：包含字段 question: str，限制最小长度 min_length=1，最大长度 max_length=500
class MiniChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)


def format_sse(event: str, data: dict) -> str:
    """将事件名和数据打包成标准 SSE 帧（注意 ensure_ascii=False 和末尾双换行）。"""
    # TODO 2: 返回符合标准 SSE 格式的字符串：
    # event: <event>\ndata: <json_str>\n\n
    json_str = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {json_str}\n\n"


async def mock_stream_generator(question: str, trace_id: str) -> AsyncGenerator[str, None]:
    """模拟异步流式生成器：依次推送 status -> 多个 token -> done。"""
    start = time.perf_counter()

    # TODO 3:
    # 1) 先 yield 一个 status 事件，如 {"trace_id": trace_id, "message": "正在思考..."}
    # 2) 用 await asyncio.sleep(0.2) 模拟异步耗时（注意不要用 time.sleep！）
    # 3) 构造一段回复文本（包含用户的 question），每次切片 2~3 个字符，循环 yield token 事件并 await asyncio.sleep(0.15)
    # 4) 最后 yield 一个 done 事件，带上 trace_id 和 elapsed_ms（保留两位小数）
    yield format_sse("status", {"trace_id": trace_id, "message": "正在思考..."})
    await asyncio.sleep(0.2)

    answer = f"收到你的问题：{question}。这里是 RepoSage 的最小异步 SSE 流式回复。"
    chunk_size = 3
    for i in range(0, len(answer), chunk_size):
        chunk = answer[i : i + chunk_size]
        yield format_sse("token", {"trace_id": trace_id, "content": chunk})
        await asyncio.sleep(0.15)

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    yield format_sse("done", {"trace_id": trace_id, "elapsed_ms": elapsed_ms})


@app.post("/mini-chat")
async def mini_chat(req: MiniChatRequest) -> StreamingResponse:
    trace_id = uuid.uuid4().hex[:12]
    # TODO 4: 返回 StreamingResponse，指定 media_type="text/event-stream"
    # 并在 headers 中加入 {"Cache-Control": "no-cache", "X-Trace-Id": trace_id}
    return StreamingResponse(
        mock_stream_generator(req.question, trace_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Trace-Id": trace_id},
    )
