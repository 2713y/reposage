"""RepoSage FastAPI 应用入口。"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.chat import router as chat_router
from app.core.config import get_settings
from app.core.db import init_db
from app.core.rate_limit import reset_rate_limiter
from app.rag.retriever import close_retriever

STATIC_DIR = Path(__file__).resolve().parents[1] / "static"
INDEX_HTML = STATIC_DIR / "index.html"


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
    if STATIC_DIR.is_dir():
        app.mount(
            "/static", StaticFiles(directory=str(STATIC_DIR)), name="static"
        )

    @app.get("/", include_in_schema=False)
    async def index_page() -> FileResponse:
        if not INDEX_HTML.is_file():
            raise HTTPException(status_code=404, detail="Frontend not found")
        return FileResponse(INDEX_HTML)

    @app.get("/api/v1/health", tags=["system"])
    async def health_check() -> dict[str, object]:
        return {
            "status": "ok",
            "app": settings.app_name,
            "env": settings.app_env,
            "target_repo_exists": settings.resolved_target_repo.exists(),
            "rag_index_ready": settings.resolved_bm25_corpus.is_file(),
            "llm_configured": bool(
                settings.llm_api_key
                and settings.llm_api_key != "your_llm_api_key_here"
            ),
        }

    return app


app = create_app()
