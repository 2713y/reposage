"""Day 1 基础烟雾测试：验证配置加载与 FastAPI 健康检查接口。"""

from httpx import ASGITransport, AsyncClient

from app.core.config import get_settings
from app.main import app


def test_settings_defaults() -> None:
    settings = get_settings()
    assert settings.app_name == "RepoSage"
    assert settings.max_agent_steps >= 1
    assert settings.resolved_target_repo.is_absolute()


async def test_health_endpoint() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/v1/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["app"] == "RepoSage"
    assert "target_repo_exists" in body
    assert "rag_index_ready" in body
    assert "llm_configured" in body


async def test_index_html_served() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/")

    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "RepoSage" in resp.text
