"""RepoSage FastAPI 应用入口。"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.core.config import get_settings
from app.core.db import init_db
from app.core.rate_limit import reset_rate_limiter
from app.rag.retriever import close_retriever


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """应用启动时初始化 SQLite，退出时释放本地 Qdrant 文件锁。"""
    reset_rate_limiter()
    await init_db()
    try:
        yield
    finally:
        await close_retriever()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description=(
            "Agentic RAG backend for codebase & technical documentation "
            "troubleshooting."
        ),
        lifespan=lifespan,
    )
    app.include_router(chat_router)

    @app.get("/api/v1/health", tags=["system"])
    async def health_check() -> dict[str, object]:
        return {
            "status": "ok",
            "app": settings.app_name,
            "env": settings.app_env,
            "target_repo_exists": settings.resolved_target_repo.exists(),
            "llm_configured": bool(
                settings.llm_api_key
                and settings.llm_api_key != "your_llm_api_key_here"
            ),
        }

    return app


app = create_app()
