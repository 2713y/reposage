"""3 节点 LangGraph、行号审计、IP 限流与日 Token 预算熔断测试。"""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from httpx import ASGITransport, AsyncClient
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from pydantic import Field

from app.agent import graph as graph_module
from app.agent.citation import audit_citations
from app.agent.graph import run_langgraph_agent_stream
from app.core.config import get_settings
from app.core.db import init_db, save_trace
from app.core.rate_limit import reset_rate_limiter
from app.main import app


class _FakeChatModel(BaseChatModel):
    turns: list[AIMessage]
    recorded_calls: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-chat-model"

    def bind_tools(
        self, tools: Any, **kwargs: Any
    ) -> Runnable[Any, Any]:
        names = [t["function"]["name"] for t in tools]
        return self.bind(bound_tool_names=names)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = self.turns.pop(0)
        self.recorded_calls.append(
            {
                "messages": list(messages),
                "tools": kwargs.get("bound_tool_names"),
            }
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        msg = self.turns.pop(0)
        self.recorded_calls.append(
            {
                "messages": list(messages),
                "tools": kwargs.get("bound_tool_names"),
            }
        )
        chunk = AIMessageChunk(
            content=msg.content,
            tool_calls=msg.tool_calls,
            usage_metadata=msg.usage_metadata,
        )
        yield ChatGenerationChunk(message=chunk)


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


def test_audit_citations_true_and_false_references() -> None:
    answer = (
        "默认超时见 httpx/_config.py:246（重复提及 httpx/_config.py:246）。\n"
        "HTTP/2 启用说明见 docs/http2.md:20-35。\n"
        "无效引用包括 httpx/_config.py:99999、"
        "httpx/no_such_file.py:1 和 ../../.env.txt:1。\n"
        "忽略外部链接 https://example.com/docs/a.md:10。"
    )
    report = audit_citations(answer)

    assert report["verified_count"] == 2
    assert report["unverified_count"] == 3
    citations = report["citations"]
    assert len(citations) == 5

    c0, c1, c2, c3, c4 = citations
    assert c0["file_path"] == "httpx/_config.py"
    assert c0["verified"] is True
    assert " 246 | DEFAULT_TIMEOUT_CONFIG" in c0["snippet"]

    assert c1["file_path"] == "docs/http2.md"
    assert c1["verified"] is True
    assert len(c1["snippet"].splitlines()) == 5

    assert c2["verified"] is False
    assert "out of range" in c2["reason"]

    assert c3["verified"] is False
    assert "File not found" in c3["reason"]

    assert c4["verified"] is False
    assert "Access denied" in c4["reason"]


def test_audit_citations_disambiguates_unique_bare_filename() -> None:
    answer = (
        "AsyncClient 定义见 httpx/_client.py:1307（下文简写 _client.py:1307），\n"
        "HTTPTransport 异常处理在 default.py:98。"
    )
    report = audit_citations(answer)

    assert report["verified_count"] == 2
    assert report["unverified_count"] == 0
    files = [c["file_path"] for c in report["citations"]]
    assert files == ["httpx/_client.py", "httpx/_transports/default.py"]


async def test_langgraph_three_nodes_and_checkpoint_memory(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "reposage.db"))
    get_settings.cache_clear()

    fake_model = _FakeChatModel(
        turns=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "grep_code",
                        "args": {"pattern": "DEFAULT_TIMEOUT_CONFIG"},
                        "id": "call_g1",
                        "type": "tool_call",
                    }
                ],
                usage_metadata={
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "total_tokens": 120,
                },
            ),
            AIMessage(
                content="真实定义见 httpx/_config.py:246，假行号见 httpx/fake.py:10。",
                usage_metadata={
                    "input_tokens": 200,
                    "output_tokens": 30,
                    "total_tokens": 230,
                },
            ),
            AIMessage(
                content="上一轮已核实为 5.0 秒。",
                usage_metadata={
                    "input_tokens": 260,
                    "output_tokens": 15,
                    "total_tokens": 275,
                },
            ),
        ]
    )
    monkeypatch.setattr(graph_module, "_create_chat_model", lambda: fake_model)

    try:
        events_1 = [
            item
            async for item in run_langgraph_agent_stream(
                "AsyncClient 默认超时是多少？", session_id="sess-lg-1"
            )
        ]
        names_1 = [name for name, _ in events_1]
        assert names_1 == [
            "status",
            "tool_call",
            "tool_result",
            "token",
            "citation_audit",
            "done",
        ]
        audit_data = events_1[4][1]
        assert audit_data["verified_count"] == 1
        assert audit_data["unverified_count"] == 1
        assert events_1[5][1]["prompt_tokens"] == 300
        assert events_1[5][1]["completion_tokens"] == 50

        events_2 = [
            item
            async for item in run_langgraph_agent_stream(
                "还记得是多少秒吗？", session_id="sess-lg-1"
            )
        ]
        assert events_2[-1][0] == "done"
        call2_contents = [m.content for m in fake_model.recorded_calls[2]["messages"]]
        assert any("AsyncClient 默认超时是多少？" in str(c) for c in call2_contents)
        assert any("httpx/_config.py:246" in str(c) for c in call2_contents)
    finally:
        get_settings.cache_clear()


async def test_langgraph_inserts_paragraph_gap_after_tools(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "reposage.db"))
    get_settings.cache_clear()

    fake_model = _FakeChatModel(
        turns=[
            AIMessage(
                content="我先检索文档定位依据。",
                tool_calls=[
                    {
                        "name": "grep_code",
                        "args": {"pattern": "DEFAULT_TIMEOUT_CONFIG"},
                        "id": "call_gap_lg",
                        "type": "tool_call",
                    }
                ],
                usage_metadata={
                    "input_tokens": 50,
                    "output_tokens": 10,
                    "total_tokens": 60,
                },
            ),
            AIMessage(
                content="## 核实结论\n\n默认值定义于 httpx/_config.py:246。",
                usage_metadata={
                    "input_tokens": 90,
                    "output_tokens": 15,
                    "total_tokens": 105,
                },
            ),
        ]
    )
    monkeypatch.setattr(graph_module, "_create_chat_model", lambda: fake_model)

    try:
        tokens = [
            data["content"]
            async for name, data in run_langgraph_agent_stream(
                "默认超时？", session_id="sess-gap"
            )
            if name == "token"
        ]
        combined = "".join(tokens)
        assert "我先检索文档定位依据。\n\n## 核实结论" in combined
    finally:
        get_settings.cache_clear()


async def test_langgraph_allowed_tools_and_max_steps(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "reposage.db"))
    get_settings.cache_clear()

    fake_model = _FakeChatModel(
        turns=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "grep_code",
                        "args": {"pattern": "DEFAULT_TIMEOUT_CONFIG"},
                        "id": "call_step1",
                        "type": "tool_call",
                    }
                ],
                usage_metadata={
                    "input_tokens": 80,
                    "output_tokens": 15,
                    "total_tokens": 95,
                },
            ),
            AIMessage(
                content="已达步数上限，依据已获取证据总结：httpx/_config.py:246。",
                usage_metadata={
                    "input_tokens": 160,
                    "output_tokens": 25,
                    "total_tokens": 185,
                },
            ),
        ]
    )
    monkeypatch.setattr(graph_module, "_create_chat_model", lambda: fake_model)

    try:
        events = [
            item
            async for item in run_langgraph_agent_stream(
                "定位超时配置",
                session_id="sess-limit",
                max_steps=1,
                allowed_tools=["grep_code", "read_file_lines"],
            )
        ]
        assert fake_model.recorded_calls[0]["tools"] == [
            "grep_code",
            "read_file_lines",
        ]
        assert fake_model.recorded_calls[1]["tools"] is None
        last_human = fake_model.recorded_calls[1]["messages"][-1]
        assert "工具步数已达上限" in str(last_human.content)
        assert [name for name, _ in events] == [
            "status",
            "tool_call",
            "tool_result",
            "status",
            "token",
            "citation_audit",
            "done",
        ]
    finally:
        get_settings.cache_clear()


async def test_chat_api_default_langgraph_and_429_ip_rate_limit(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "api_ip.db"))
    monkeypatch.setenv("RATE_LIMIT_PER_HOUR", "2")
    get_settings.cache_clear()
    reset_rate_limiter()

    fake_model = _FakeChatModel(
        turns=[
            AIMessage(
                content="定义在 httpx/_config.py:246。",
                usage_metadata={
                    "input_tokens": 50,
                    "output_tokens": 10,
                    "total_tokens": 60,
                },
            ),
            AIMessage(
                content="定义在 httpx/_config.py:246。",
                usage_metadata={
                    "input_tokens": 50,
                    "output_tokens": 10,
                    "total_tokens": 60,
                },
            ),
        ]
    )
    monkeypatch.setattr(graph_module, "_create_chat_model", lambda: fake_model)

    try:
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                r1 = await client.post(
                    "/api/v1/chat/stream", json={"question": "Q1"}
                )
                assert r1.status_code == 200
                frames1 = _parse_sse_frames(r1.text)
                assert [n for n, _ in frames1] == [
                    "status",
                    "token",
                    "citation_audit",
                    "done",
                ]
                assert frames1[2][1]["verified_count"] == 1

                r2 = await client.post(
                    "/api/v1/chat/stream", json={"question": "Q2"}
                )
                assert r2.status_code == 200

                r3 = await client.post(
                    "/api/v1/chat/stream", json={"question": "Q3"}
                )
                assert r3.status_code == 429
                assert "Rate limit exceeded" in r3.json()["detail"]
    finally:
        reset_rate_limiter()
        get_settings.cache_clear()


async def test_chat_api_429_daily_token_budget(
    tmp_path: Path, monkeypatch: Any
) -> None:
    db_file = tmp_path / "api_budget.db"
    monkeypatch.setenv("SQLITE_DB_PATH", str(db_file))
    monkeypatch.setenv("DAILY_TOKEN_BUDGET", "10000")
    monkeypatch.setenv("RATE_LIMIT_PER_HOUR", "20")
    get_settings.cache_clear()
    reset_rate_limiter()

    try:
        await init_db(db_file)
        await save_trace(
            trace_id="t-heavy",
            session_id="s-heavy",
            question="heavy",
            total_ms=100.0,
            prompt_tokens=6000,
            completion_tokens=4500,
            db_path=db_file,
        )

        transport = ASGITransport(app=app)
        async with AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/chat/stream", json={"question": "还能继续问吗？"}
            )
            assert resp.status_code == 429
            assert "Daily token budget exhausted" in resp.json()["detail"]
    finally:
        reset_rate_limiter()
        get_settings.cache_clear()
