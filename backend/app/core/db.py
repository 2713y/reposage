"""RepoSage SQLite 异步持久化层（aiosqlite）。

管理三张表：
- sessions：会话元信息
- messages：会话消息明细
- traces：单次请求的可观测性与成本数据
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite

from app.core.config import get_settings

_CREATE_SESSIONS_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""

_CREATE_MESSAGES_SQL = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""

_CREATE_MESSAGES_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id)"
)

_CREATE_TRACES_SQL = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    question TEXT NOT NULL,
    ttft_ms REAL,
    total_ms REAL NOT NULL,
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ok',
    created_at TEXT NOT NULL
)
"""


def _utc_now() -> str:
    """返回 UTC ISO 时间字符串。"""
    return datetime.now(UTC).isoformat()


def _resolve_db_path(db_path: Path | None) -> Path:
    return db_path if db_path is not None else get_settings().resolved_sqlite_db


async def init_db(db_path: Path | None = None) -> None:
    """确保数据库父目录存在，开启 WAL 模式，创建三张表与索引并提交。"""
    path = _resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(path) as db:
        await db.execute("PRAGMA journal_mode=WAL;")
        await db.execute(_CREATE_SESSIONS_SQL)
        await db.execute(_CREATE_MESSAGES_SQL)
        await db.execute(_CREATE_MESSAGES_INDEX_SQL)
        await db.execute(_CREATE_TRACES_SQL)
        await db.commit()


async def ensure_session(
    session_id: str, title: str, db_path: Path | None = None
) -> None:
    """幂等创建会话；会话已存在时不做任何改动。"""
    path = _resolve_db_path(db_path)
    async with aiosqlite.connect(path) as db:
        await db.execute(
            "INSERT OR IGNORE INTO sessions (id, title, created_at) VALUES (?, ?, ?)",
            (session_id, title, _utc_now()),
        )
        await db.commit()


async def add_message(
    session_id: str, role: str, content: str, db_path: Path | None = None
) -> int:
    """插入一条消息并返回自增主键。"""
    path = _resolve_db_path(db_path)
    async with aiosqlite.connect(path) as db:
        cursor = await db.execute(
            "INSERT INTO messages (session_id, role, content, created_at) "
            "VALUES (?, ?, ?, ?)",
            (session_id, role, content, _utc_now()),
        )
        row_id = cursor.lastrowid
        await db.commit()
    return int(row_id)


async def get_session_messages(
    session_id: str, limit: int = 20, db_path: Path | None = None
) -> list[dict[str, Any]]:
    """取该会话最近 limit 条消息，按时间正序（旧 → 新）返回。

    先按 id 倒序取最新 limit 条，再在外层按 id 升序排回正序。
    """
    path = _resolve_db_path(db_path)
    async with aiosqlite.connect(path) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT * FROM ("
            "    SELECT id, session_id, role, content, created_at "
            "    FROM messages "
            "    WHERE session_id = ? "
            "    ORDER BY id DESC "
            "    LIMIT ?"
            ") ORDER BY id ASC",
            (session_id, max(limit, 0)),
        )
        rows = await cursor.fetchall()
    return [dict(row) for row in rows]


async def save_trace(
    trace_id: str,
    session_id: str,
    question: str,
    total_ms: float,
    ttft_ms: float | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    status: str = "ok",
    db_path: Path | None = None,
) -> None:
    """写入一次请求的链路追踪与 token 成本记录。"""
    path = _resolve_db_path(db_path)
    tool_calls_json = json.dumps(tool_calls or [], ensure_ascii=False)
    async with aiosqlite.connect(path) as db:
        await db.execute(
            "INSERT INTO traces ("
            "    trace_id, session_id, question, ttft_ms, total_ms, tool_calls_json, "
            "    prompt_tokens, completion_tokens, status, created_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                trace_id,
                session_id,
                question,
                ttft_ms,
                total_ms,
                tool_calls_json,
                prompt_tokens,
                completion_tokens,
                status,
                _utc_now(),
            ),
        )
        await db.commit()


async def get_trace(
    trace_id: str, db_path: Path | None = None
) -> dict[str, Any] | None:
    """按 trace_id 查询追踪记录，并将 tool_calls_json 解析为 tool_calls 字段。"""
    path = _resolve_db_path(db_path)
    async with aiosqlite.connect(path) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT * FROM traces WHERE trace_id = ?", (trace_id,)
        )
        row = await cursor.fetchone()
    if row is None:
        return None
    record = dict(row)
    record["tool_calls"] = json.loads(record.pop("tool_calls_json"))
    return record


async def get_daily_token_usage(
    date_prefix: str | None = None, db_path: Path | None = None
) -> int:
    """统计指定 UTC 日期（YYYY-MM-DD）累计消耗的 prompt + completion tokens。"""
    path = _resolve_db_path(db_path)
    if not path.is_file():
        return 0
    prefix = date_prefix or datetime.now(UTC).strftime("%Y-%m-%d")
    async with aiosqlite.connect(path) as db:
        cursor = await db.execute(
            "SELECT COALESCE(SUM(prompt_tokens + completion_tokens), 0) "
            "FROM traces WHERE created_at LIKE ?",
            (f"{prefix}%",),
        )
        row = await cursor.fetchone()
    return int(row[0]) if row and row[0] is not None else 0
