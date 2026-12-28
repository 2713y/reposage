"""验证 .env 中的 LLM API 配置是否能正常进行异步流式调用。"""

import asyncio
import sys
import time
from pathlib import Path

# 确保可以导入 backend/app
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from langchain_openai import ChatOpenAI

from app.core.config import get_settings


async def main() -> None:
    settings = get_settings()
    if not settings.llm_api_key or settings.llm_api_key == "your_llm_api_key_here":
        print("❌ 尚未配置 LLM_API_KEY：请先复制 .env.example 为 .env 并填入你的真实 Key。")
        sys.exit(1)

    print(f"🔌 正在连接 {settings.llm_base_url} | 模型: {settings.llm_model}")
    llm = ChatOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=0.0,
        streaming=True,
    )

    start = time.perf_counter()
    first_token_ms: float | None = None

    print("🤖 流式回复: ", end="", flush=True)
    async for chunk in llm.astream("用一句话说明 FastAPI 中 SSE 流式输出的核心作用。"):
        if first_token_ms is None:
            first_token_ms = (time.perf_counter() - start) * 1000
        print(chunk.content, end="", flush=True)

    total_ms = (time.perf_counter() - start) * 1000
    print(f"\n\n✅ 连通成功！TTFT: {first_token_ms:.1f} ms | 总耗时: {total_ms:.1f} ms")


if __name__ == "__main__":
    asyncio.run(main())
