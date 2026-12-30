"""原生 Function Calling 循环、工具执行器与 SSE 对话接口单元测试。"""

import json
import time
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from httpx import ASGITransport, AsyncClient

from app.agent import raw_loop
from app.agent.raw_loop import run_raw_agent_stream
from app.core.config import get_settings
from app.main import app
from app.tools import registry


class _FakeStream:
    def __init__(self, chunks: list[Any]) -> None:
        self._iter = iter(chunks)

    def __aiter__(self) -> AsyncIterator[Any]:
        return self

    async def __anext__(self) -> Any:
        try:
            return next(self._iter)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


def _make_chunk(
    *,
    content: str | None = None,
    reasoning_content: str | None = None,
    tool_calls: list[Any] | None = None,
    usage: tuple[int, int] | None = None,
) -> Any:
    choices = []
    if content is not None or reasoning_content is not None or tool_calls is not None:
        delta = SimpleNamespace(
            content=content,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls,
        )
        choices = [SimpleNamespace(delta=delta)]
    usage_obj = (
        SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1])
        if usage is not None
        else None
    )
    return SimpleNamespace(choices=choices, usage=usage_obj)


def _make_tc_delta(
    index: int,
    *,
    tc_id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
) -> Any:
    return SimpleNamespace(
        index=index,
        id=tc_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class _FakeClient:
    def __init__(self, turns: list[list[Any]]) -> None:
        self._turns = list(turns)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> _FakeStream:
        self.calls.append(kwargs)
        chunks = self._turns.pop(0)
        return _FakeStream(chunks)

    async def close(self) -> None:
        return None


def _parse_sse_frames(body: str) -> list[tuple[str, dict[str, Any]]]:
    frames: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[7:]
            elif line.startswith("data: "):
                data_raw = line[6:]
        if event_name:
            frames.append((event_name, json.loads(data_raw)))
    return frames


async def test_execute_tool_error_boundaries(monkeypatch: Any) -> None:
    assert (await registry.execute_tool("unknown_tool", "{}")).startswith(
        "Error: Unknown tool"
    )
    assert (await registry.execute_tool("grep_code", "{bad")).startswith(
        "Error: Invalid JSON arguments"
    )
    assert (await registry.execute_tool("grep_code", "[1, 2]")).startswith(
        "Error: Invalid JSON arguments"
    )
    assert (
        await registry.execute_tool("read_file_lines", '{"rel_path": "../../.env"}')
    ).startswith("Error: Access denied")

    def _slow_tool() -> str:
        time.sleep(0.25)
        return "done"

    monkeypatch.setenv("TOOL_TIMEOUT_SECONDS", "0.05")
    get_settings.cache_clear()
    monkeypatch.setitem(registry._TOOL_MAP, "slow_tool", _slow_tool)
    try:
        res = await registry.execute_tool("slow_tool", "{}")
    finally:
        get_settings.cache_clear()

    assert res.startswith("Error: Tool 'slow_tool' timed out")


async def test_raw_agent_multi_step_fragmented_tool_calls(monkeypatch: Any) -> None:
    fake_client = _FakeClient(
        turns=[
            [
                _make_chunk(
                    reasoning_content="先查默认超时配置",
                    tool_calls=[
                        _make_tc_delta(
                            0,
                            tc_id="call_abc",
                            name="grep_",
                            arguments='{"pattern":',
                        )
                    ],
                ),
                _make_chunk(
                    tool_calls=[
                        _make_tc_delta(
                            0,
                            name="code",
                            arguments=' "DEFAULT_TIMEOUT_CONFIG"}',
                        )
                    ]
                ),
                _make_chunk(usage=(100, 20)),
            ],
            [
                _make_chunk(content="默认超时为 5.0 秒，"),
                _make_chunk(content="定义在 httpx/_config.py:246。"),
                _make_chunk(usage=(250, 30)),
            ],
        ]
    )
    monkeypatch.setattr(raw_loop, "_create_openai_client", lambda: fake_client)

    events = [
        item
        async for item in run_raw_agent_stream(
            "AsyncClient 默认超时是多少秒？",
            history=[{"role": "user", "content": "hi"}],
        )
    ]

    assert [name for name, _ in events] == [
        "status",
        "tool_call",
        "tool_result",
        "token",
        "token",
        "done",
    ]
    assert events[1][1]["name"] == "grep_code"
    assert events[1][1]["tool_call_id"] == "call_abc"
    assert "DEFAULT_TIMEOUT_CONFIG" in events[2][1]["preview"]
    assert events[-1][1]["steps"] == 2
    assert events[-1][1]["prompt_tokens"] == 350
    assert events[-1][1]["completion_tokens"] == 50

    second_msgs = fake_client.calls[1]["messages"]
    assert second_msgs[1] == {"role": "user", "content": "hi"}
    assert second_msgs[3]["role"] == "assistant"
    assert second_msgs[3]["reasoning_content"] == "先查默认超时配置"
    assert second_msgs[3]["tool_calls"][0]["id"] == "call_abc"
    assert second_msgs[4]["role"] == "tool"
    assert second_msgs[4]["tool_call_id"] == "call_abc"
    assert "httpx/_config.py:246:" in second_msgs[4]["content"]


async def test_raw_agent_inserts_paragraph_gap_after_tools(
    monkeypatch: Any,
) -> None:
    fake_client = _FakeClient(
        turns=[
            [
                _make_chunk(
                    content="让我先核查仓库配置。",
                    tool_calls=[
                        _make_tc_delta(
                            0,
                            tc_id="call_gap_1",
                            name="grep_code",
                            arguments='{"pattern": "DEFAULT_TIMEOUT_CONFIG"}',
                        )
                    ],
                ),
                _make_chunk(usage=(40, 10)),
            ],
            [
                _make_chunk(content="## 官方默认值"),
                _make_chunk(content="\n见 httpx/_config.py:246。"),
                _make_chunk(usage=(80, 15)),
            ],
        ]
    )
    monkeypatch.setattr(raw_loop, "_create_openai_client", lambda: fake_client)

    tokens = [
        data["content"]
        async for name, data in run_raw_agent_stream("超时默认多少？")
        if name == "token"
    ]
    combined = "".join(tokens)
    assert "让我先核查仓库配置。\n\n## 官方默认值" in combined


async def test_raw_agent_max_steps_circuit_breaker(monkeypatch: Any) -> None:
    fake_client = _FakeClient(
        turns=[
            [
                _make_chunk(
                    tool_calls=[
                        _make_tc_delta(
                            0,
                            tc_id="call_step_1",
                            name="list_dir",
                            arguments='{"rel_path": "."}',
                        )
                    ]
                ),
                _make_chunk(usage=(60, 10)),
            ],
            [
                _make_chunk(
                    tool_calls=[
                        _make_tc_delta(
                            0,
                            tc_id="call_step_2",
                            name="list_dir",
                            arguments='{"rel_path": "httpx"}',
                        )
                    ]
                ),
                _make_chunk(usage=(80, 15)),
            ],
            [
                _make_chunk(content="已汇总现有目录证据。"),
                _make_chunk(usage=(120, 25)),
            ],
        ]
    )
    monkeypatch.setattr(raw_loop, "_create_openai_client", lambda: fake_client)

    events = [
        item
        async for item in run_raw_agent_stream("列出所有细节", max_steps=2)
    ]

    assert len(fake_client.calls) == 3
    assert "tools" in fake_client.calls[0]
    assert "tools" in fake_client.calls[1]
    assert "tools" not in fake_client.calls[2]
    assert "工具步数已达上限" in fake_client.calls[2]["messages"][-1]["content"]

    event_names = [name for name, _ in events]
    assert "token" in event_names
    assert events[-1][0] == "done"
    assert events[-1][1]["steps"] == 2
    assert events[-1][1]["prompt_tokens"] == 260
    assert events[-1][1]["completion_tokens"] == 50


async def test_chat_stream_and_trace_endpoints(
    tmp_path: Path, monkeypatch: Any
) -> None:
    fake_client = _FakeClient(
        turns=[
            [
                _make_chunk(
                    tool_calls=[
                        _make_tc_delta(
                            0,
                            tc_id="call_api_1",
                            name="grep_code",
                            arguments='{"pattern": "DEFAULT_TIMEOUT_CONFIG"}',
                        )
                    ]
                ),
                _make_chunk(usage=(90, 18)),
            ],
            [
                _make_chunk(content="默认超时为 5.0 秒（httpx/_config.py:246）。"),
                _make_chunk(usage=(160, 22)),
            ],
        ]
    )
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "test_api.db"))
    get_settings.cache_clear()
    monkeypatch.setattr(raw_loop, "_create_openai_client", lambda: fake_client)

    try:
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                empty_resp = await client.post(
                    "/api/v1/chat/stream", json={"question": "   "}
                )
                assert empty_resp.status_code == 422

                stream_resp = await client.post(
                    "/api/v1/chat/stream",
                    json={
                        "question": "AsyncClient 默认超时是多少？",
                        "engine": "raw",
                    },
                )
                assert stream_resp.status_code == 200
                assert stream_resp.headers["x-accel-buffering"] == "no"
                trace_id = stream_resp.headers["x-trace-id"]
                session_id = stream_resp.headers["x-session-id"]

                frames = _parse_sse_frames(stream_resp.text)
                assert [name for name, _ in frames] == [
                    "status",
                    "tool_call",
                    "tool_result",
                    "token",
                    "done",
                ]
                assert frames[-1][1]["trace_id"] == trace_id
                assert frames[-1][1]["session_id"] == session_id

                trace_resp = await client.get(f"/api/v1/traces/{trace_id}")
                assert trace_resp.status_code == 200
                trace_data = trace_resp.json()
                assert trace_data["trace_id"] == trace_id
                assert trace_data["question"] == "AsyncClient 默认超时是多少？"
                assert trace_data["status"] == "ok"
                assert trace_data["prompt_tokens"] == 250
                assert trace_data["completion_tokens"] == 40
                assert len(trace_data["tool_calls"]) == 1
                assert trace_data["tool_calls"][0]["name"] == "grep_code"

                missing_resp = await client.get("/api/v1/traces/does-not-exist")
                assert missing_resp.status_code == 404

                msgs_resp = await client.get(
                    f"/api/v1/sessions/{session_id}/messages"
                )
                assert msgs_resp.status_code == 200
                msgs = msgs_resp.json()["messages"]
                assert [m["role"] for m in msgs] == ["user", "assistant"]
                assert "httpx/_config.py:246" in msgs[1]["content"]
    finally:
        get_settings.cache_clear()
