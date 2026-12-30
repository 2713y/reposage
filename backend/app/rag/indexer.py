"""批量向量化入库本地 Qdrant 并生成 BM25 JSON 语料库。"""

import asyncio
import inspect
import json
import time
import uuid
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, RateLimitError
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.core.config import get_settings
from app.rag.chunker import build_repo_chunks
from app.rag.tokenizer import tokenize_for_bm25

_MAX_EMBED_CHARS = 6000
_UPSERT_BATCH = 64


async def _embed_batch_with_retry(
    client: AsyncOpenAI,
    model: str,
    texts: list[str],
    max_retries: int = 3,
) -> list[list[float]]:
    for attempt in range(max_retries):
        try:
            resp = await client.embeddings.create(model=model, input=texts)
            ordered = sorted(resp.data, key=lambda item: item.index)
            return [list(item.embedding) for item in ordered]
        except (RateLimitError, APIConnectionError, APITimeoutError):
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(0.5 * (2**attempt))
    return []


async def _close_if_owned(client: Any, owned: bool) -> None:
    if not owned or client is None:
        return
    close_fn = getattr(client, "close", None)
    if callable(close_fn):
        res = close_fn()
        if inspect.isawaitable(res):
            await res


async def build_index(
    repo_root: Path | None = None,
    *,
    qdrant_client: AsyncQdrantClient | None = None,
    embedding_client: AsyncOpenAI | None = None,
    corpus_path: Path | None = None,
    collection_name: str | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """扫描仓库切片，生成 Embedding 写入 Qdrant 并落盘 BM25 JSON 语料。"""
    started = time.perf_counter()
    settings = get_settings()
    total_files, chunks = build_repo_chunks(repo_root)
    if not chunks:
        raise ValueError("No indexable markdown or Python files found in target repo")

    owns_embedder = embedding_client is None
    if owns_embedder:
        if (
            not settings.embedding_api_key
            or "your_" in settings.embedding_api_key
        ):
            raise ValueError("EMBEDDING_API_KEY is not configured in .env")
        embedder = AsyncOpenAI(
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
        )
    else:
        embedder = embedding_client

    owns_qdrant = qdrant_client is None
    if owns_qdrant:
        qdrant_dir = settings.resolved_qdrant_path
        qdrant_dir.mkdir(parents=True, exist_ok=True)
        qdrant = AsyncQdrantClient(path=str(qdrant_dir))
    else:
        qdrant = qdrant_client

    col_name = collection_name or settings.qdrant_collection_name
    corpus_file = corpus_path or settings.resolved_bm25_corpus

    try:
        vectors: list[list[float]] = []
        step = max(batch_size, 1)
        for idx in range(0, len(chunks), step):
            batch = chunks[idx : idx + step]
            texts = [c.content[:_MAX_EMBED_CHARS] for c in batch]
            batch_vecs = await _embed_batch_with_retry(
                embedder, settings.embedding_model, texts
            )
            vectors.extend(batch_vecs)

        dim = len(vectors[0])
        if not await qdrant.collection_exists(col_name):
            await qdrant.create_collection(
                collection_name=col_name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id)),
                vector=vec,
                payload=chunk.to_dict(),
            )
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        for idx in range(0, len(points), _UPSERT_BATCH):
            await qdrant.upsert(
                collection_name=col_name,
                points=points[idx : idx + _UPSERT_BATCH],
            )

        corpus_file.parent.mkdir(parents=True, exist_ok=True)
        corpus_records = [
            {
                **chunk.to_dict(),
                "tokens": tokenize_for_bm25(
                    f"{chunk.file_path} {chunk.symbol} {chunk.content}"
                ),
            }
            for chunk in chunks
        ]
        corpus_file.write_text(
            json.dumps(corpus_records, ensure_ascii=False),
            encoding="utf-8",
        )
    finally:
        await _close_if_owned(qdrant, owns_qdrant)
        await _close_if_owned(embedder, owns_embedder)

    elapsed_s = round(time.perf_counter() - started, 2)
    return {
        "files": total_files,
        "chunks": len(chunks),
        "dimension": dim,
        "elapsed_s": elapsed_s,
    }


def main() -> None:
    """命令行建库入口：uv run python -m app.rag.indexer。"""
    settings = get_settings()
    stats = asyncio.run(build_index())
    print(
        f"Indexed {settings.resolved_target_repo} -> "
        f"files={stats['files']}, chunks={stats['chunks']}, "
        f"dim={stats['dimension']}, elapsed={stats['elapsed_s']}s"
    )


if __name__ == "__main__":
    main()
