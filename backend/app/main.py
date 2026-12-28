"""RepoSage FastAPI 应用入口。"""

from fastapi import FastAPI

from app.core.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="Agentic RAG backend for codebase & technical documentation troubleshooting.",
    )

    @app.get("/api/v1/health", tags=["system"])
    async def health_check() -> dict[str, object]:
        return {
            "status": "ok",
            "app": settings.app_name,
            "env": settings.app_env,
            "target_repo_exists": settings.resolved_target_repo.exists(),
            "llm_configured": bool(
                settings.llm_api_key and settings.llm_api_key != "your_llm_api_key_here"
            ),
        }

    return app


app = create_app()
