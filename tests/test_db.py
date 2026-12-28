"""SQLite 异步持久化层（app.core.db）单元测试。"""

from pathlib import Path

import aiosqlite

from app.core.db import (
    add_message,
    ensure_session,
    get_session_messages,
    get_trace,
    init_db,
    save_trace,
)


async def test_init_db_enables_wal_and_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "reposage.db"
    await init_db(db_path)
    await init_db(db_path)

    assert db_path.exists()
    async with aiosqlite.connect(db_path) as db:
        cursor = await db.execute("PRAGMA journal_mode;")
        row = await cursor.fetchone()

    assert row is not None
    assert str(row[0]).lower() == "wal"


async def test_ensure_session_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "reposage.db"
    await init_db(db_path)

    await ensure_session("sess-001", "初始标题", db_path=db_path)
    await ensure_session("sess-001", "二次标题", db_path=db_path)

    async with aiosqlite.connect(db_path) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute("SELECT id, title FROM sessions")
        rows = await cursor.fetchall()

    assert len(rows) == 1
    assert rows[0]["id"] == "sess-001"
    assert rows[0]["title"] == "初始标题"


async def test_get_session_messages_latest_chronological_order(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "reposage.db"
    await init_db(db_path)
    await ensure_session("sess-main", "主会话", db_path=db_path)
    await ensure_session("sess-other", "干扰会话", db_path=db_path)

    inserted_ids: list[int] = []
    for idx in range(1, 6):
        role = "user" if idx % 2 == 1 else "assistant"
        msg_id = await add_message("sess-main", role, f"msg-{idx}", db_path=db_path)
        inserted_ids.append(msg_id)
    await add_message("sess-other", "user", "other-msg", db_path=db_path)

    assert inserted_ids == sorted(inserted_ids)
    assert len(set(inserted_ids)) == 5

    messages = await get_session_messages("sess-main", limit=3, db_path=db_path)
    assert len(messages) == 3
    assert [m["content"] for m in messages] == ["msg-3", "msg-4", "msg-5"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert [m["id"] for m in messages] == inserted_ids[-3:]


async def test_trace_save_and_get_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "reposage.db"
    await init_db(db_path)

    assert await get_trace("missing-trace", db_path=db_path) is None

    tool_calls = [{"name": "grep_code", "args": {"pattern": "AsyncClient"}}]
    await save_trace(
        trace_id="trace-001",
        session_id="sess-001",
        question="AsyncClient 怎么配置超时？",
        total_ms=840.2,
        ttft_ms=125.5,
        tool_calls=tool_calls,
        prompt_tokens=320,
        completion_tokens=150,
        status="ok",
        db_path=db_path,
    )

    record = await get_trace("trace-001", db_path=db_path)
    assert record is not None
    assert record["trace_id"] == "trace-001"
    assert record["session_id"] == "sess-001"
    assert record["question"] == "AsyncClient 怎么配置超时？"
    assert record["ttft_ms"] == 125.5
    assert record["total_ms"] == 840.2
    assert record["tool_calls"] == tool_calls
    assert "tool_calls_json" not in record
    assert record["prompt_tokens"] == 320
    assert record["completion_tokens"] == 150
    assert record["status"] == "ok"
    assert record["created_at"]
