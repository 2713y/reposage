"""生产环境启动脚本：按需构建本地 RAG 索引并拉起 FastAPI 服务。"""

import asyncio
import os
import sys
from pathlib import Path

import uvicorn
from loguru import logger
from openai import OpenAIError

_ROOT_DIR = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _ROOT_DIR / "backend"


def _ensure_backend_on_path() -> None:
    backend_str = str(_BACKEND_DIR)
    if backend_str not in sys.path:
        sys.path.insert(0, backend_str)


async def _ensure_rag_index() -> None:
    from app.core.config import get_settings
    from app.rag.indexer import build_index
    from app.rag.retriever import _has_local_qdrant_data

    settings = get_settings()
    if (
        settings.resolved_bm25_corpus.is_file()
        and _has_local_qdrant_data(settings.resolved_qdrant_path)
    ):
        logger.info("RAG index already exists; skipping auto-indexing.")
        return

    if (
        not settings.embedding_api_key
        or "your_" in settings.embedding_api_key
    ):
        logger.warning(
            "EMBEDDING_API_KEY not configured; starting in code-tools-only mode."
        )
        return

    if not settings.resolved_target_repo.is_dir():
        logger.warning(
            "Target repo directory {} missing; skipping auto-indexing.",
            settings.resolved_target_repo,
        )
        return

    logger.info(
        "Building RAG index for {} on startup...", settings.resolved_target_repo
    )
    try:
        stats = await build_index()
        logger.info(
            "Startup RAG index ready: files={}, chunks={}, dim={}, elapsed={}s",
            stats["files"],
            stats["chunks"],
            stats["dimension"],
            stats["elapsed_s"],
        )
    except (OpenAIError, OSError, ValueError, RuntimeError) as exc:
        logger.warning(
            "Startup RAG indexing failed (falling back to code tools): {}", exc
        )


def main() -> None:
    _ensure_backend_on_path()
    asyncio.run(_ensure_rag_index())
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(
        "app.main:app",
        app_dir=str(_BACKEND_DIR),
        host="0.0.0.0",
        port=port,
    )


if __name__ == "__main__":
    main()
