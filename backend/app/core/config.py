"""RepoSage 全局配置模块（基于 pydantic-settings，集中管理环境变量与路径解析）."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """应用运行配置，自动从项目根目录 .env 文件及系统环境变量加载。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "RepoSage"
    app_env: str = "development"

    # LLM 配置
    llm_api_key: str = Field(default="", description="OpenAI 兼容接口 API Key")
    llm_base_url: str = Field(default="https://api.deepseek.com/v1")
    llm_model: str = Field(default="deepseek-chat")

    # Embedding & Rerank 配置
    embedding_api_key: str = Field(default="")
    embedding_base_url: str = Field(default="https://api.siliconflow.cn/v1")
    embedding_model: str = Field(default="BAAI/bge-m3")

    rerank_api_key: str = Field(default="")
    rerank_base_url: str = Field(default="https://api.siliconflow.cn/v1/rerank")
    rerank_model: str = Field(default="BAAI/bge-reranker-v2-m3")

    # 路径配置
    target_repo_path: Path = Field(default=Path("./workspace/httpx"))
    sqlite_db_path: Path = Field(default=Path("./data/reposage.db"))
    qdrant_local_path: Path = Field(default=Path("./data/qdrant_data"))
    bm25_corpus_path: Path = Field(default=Path("./data/bm25_corpus.json"))
    qdrant_collection_name: str = Field(default="reposage_chunks")

    # Agent 护栏与防刷预算
    max_agent_steps: int = Field(default=6, ge=1, le=20)
    tool_timeout_seconds: float = Field(default=10.0, gt=0)
    rate_limit_per_hour: int = Field(default=20, ge=1)
    daily_token_budget: int = Field(default=3_000_000, ge=10_000)

    def resolve_path(self, path: Path) -> Path:
        """将相对路径统一解析为基于项目根目录的绝对路径。"""
        if path.is_absolute():
            return path.resolve()
        return (PROJECT_ROOT / path).resolve()

    @property
    def resolved_target_repo(self) -> Path:
        return self.resolve_path(self.target_repo_path)

    @property
    def resolved_sqlite_db(self) -> Path:
        return self.resolve_path(self.sqlite_db_path)

    @property
    def resolved_qdrant_path(self) -> Path:
        return self.resolve_path(self.qdrant_local_path)

    @property
    def resolved_bm25_corpus(self) -> Path:
        return self.resolve_path(self.bm25_corpus_path)

    @property
    def resolved_checkpoint_db(self) -> Path:
        return self.resolved_sqlite_db.parent / "langgraph_checkpoints.db"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
