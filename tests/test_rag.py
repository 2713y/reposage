"""混合检索 RAG（分词、切片、RRF 融合与 Rerank 降级）单元测试。"""

import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.core.config import get_settings
from app.rag.chunker import chunk_markdown_file, chunk_python_file
from app.rag.retriever import (
    _select_diverse_top_k,
    close_retriever,
    format_chunk_with_lines,
    retrieve_chunks,
    search_docs,
)
from app.rag.tokenizer import tokenize_for_bm25


class _FakeEmbedder:
    def __init__(self) -> None:
        self.embeddings = SimpleNamespace(create=self._create)

    async def _create(self, *, model: str, input: list[str]) -> Any:
        data = []
        for idx, text in enumerate(input):
            low = text.lower()
            vec = [
                1.0 if ("http2" in low or "http/2" in low or "h2" in low) else 0.05,
                1.0 if "proxy" in low else 0.05,
                1.0 if "timeout" in low else 0.05,
                0.2,
            ]
            data.append(SimpleNamespace(index=idx, embedding=vec))
        return SimpleNamespace(data=data)


def test_tokenize_for_bm25_identifiers_and_chinese() -> None:
    assert tokenize_for_bm25("AsyncClient") == ["asyncclient", "async", "client"]
    assert tokenize_for_bm25("send_handling_auth") == [
        "send_handling_auth",
        "send",
        "handling",
        "auth",
    ]
    assert tokenize_for_bm25("默认超时") == [
        "默",
        "认",
        "超",
        "时",
        "默认",
        "认超",
        "超时",
    ]

    mixed = tokenize_for_bm25("AsyncClient 默认超时")
    assert "async" in mixed
    assert "client" in mixed
    assert "默认" in mixed
    assert "超时" in mixed


def test_chunker_markdown_fence_and_python_ast_large_class(
    tmp_path: Path,
) -> None:
    long_code = "\n".join(
        [f"value_{i} = 'x' * 30" for i in range(50)]
    )
    md_text = (
        "# Title\n\n"
        "Intro line.\n\n"
        "## Setup\n\n"
        "Before fence.\n\n"
        "```python\n"
        "# comment inside code fence should not split section\n"
        f"{long_code}\n"
        "```\n\n"
        "After fence paragraph.\n"
    )
    md_path = tmp_path / "docs" / "guide.md"
    md_path.parent.mkdir(parents=True)
    md_path.write_text(md_text, encoding="utf-8")

    md_chunks = chunk_markdown_file(md_path, tmp_path, max_chars=400)
    assert len(md_chunks) >= 3
    assert all(
        "comment inside code fence" not in c.symbol for c in md_chunks
    )
    fence_chunks = [c for c in md_chunks if "```python" in c.content]
    assert len(fence_chunks) == 1
    assert fence_chunks[0].content.count("```") == 2
    assert fence_chunks[0].symbol == "# Title > ## Setup"

    orig_md_lines = md_text.splitlines()
    for chunk in md_chunks:
        assert orig_md_lines[chunk.end_line - 1].strip() != ""

    repo_root = get_settings().resolved_target_repo
    client_py = repo_root / "httpx" / "_client.py"
    orig_py_lines = client_py.read_text(encoding="utf-8").splitlines()
    py_chunks = chunk_python_file(client_py, repo_root)

    overview = [c for c in py_chunks if c.symbol == "AsyncClient"]
    assert len(overview) == 1
    assert "class AsyncClient(BaseClient):" in overview[0].content

    get_chunks = [c for c in py_chunks if c.symbol == "AsyncClient.get"]
    assert len(get_chunks) == 1
    get_chunk = get_chunks[0]
    chunk_lines = get_chunk.content.splitlines()
    assert chunk_lines[0] == "# class AsyncClient(BaseClient):"
    assert chunk_lines[1] == orig_py_lines[get_chunk.start_line - 1]
    assert chunk_lines[-1] == orig_py_lines[get_chunk.end_line - 1]


async def test_retrieve_chunks_rrf_rerank_and_fallback(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("QDRANT_LOCAL_PATH", str(tmp_path / "empty_qdrant"))
    monkeypatch.setenv("BM25_CORPUS_PATH", str(tmp_path / "empty_bm25.json"))
    monkeypatch.setenv("RERANK_API_KEY", "test-rerank-key")
    get_settings.cache_clear()

    qdrant = AsyncQdrantClient(location=":memory:")
    embedder = _FakeEmbedder()
    col_name = "test_chunks"
    corpus_file = tmp_path / "bm25_corpus.json"

    docs = [
        {
            "chunk_id": "docs/http2.md:20-38",
            "file_path": "docs/http2.md",
            "start_line": 20,
            "end_line": 38,
            "symbol": "# HTTP/2 > ## Enabling HTTP/2",
            "source_type": "doc",
            "content": "Install pip install httpx[http2] and set http2=True.",
            "file_hash": "hash1",
        },
        {
            "chunk_id": "docs/proxies.md:1-15",
            "file_path": "docs/proxies.md",
            "start_line": 1,
            "end_line": 15,
            "symbol": "# Proxies",
            "source_type": "doc",
            "content": "Configure HTTP proxy URLs via proxy argument.",
            "file_hash": "hash2",
        },
        {
            "chunk_id": "httpx/_config.py:246-248",
            "file_path": "httpx/_config.py",
            "start_line": 246,
            "end_line": 248,
            "symbol": "<module>",
            "source_type": "code",
            "content": "DEFAULT_TIMEOUT_CONFIG = Timeout(timeout=5.0)",
            "file_hash": "hash3",
        },
    ]

    try:
        not_built = await search_docs("HTTP/2 怎么开启？")
        assert "not built yet" in not_built

        emb_resp = await embedder._create(
            model="test", input=[d["content"] for d in docs]
        )
        await qdrant.create_collection(
            collection_name=col_name,
            vectors_config=VectorParams(size=4, distance=Distance.COSINE),
        )
        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, doc["chunk_id"])),
                vector=item.embedding,
                payload=doc,
            )
            for doc, item in zip(docs, emb_resp.data, strict=True)
        ]
        await qdrant.upsert(collection_name=col_name, points=points)

        corpus_records = [
            {
                **doc,
                "tokens": tokenize_for_bm25(
                    f"{doc['file_path']} {doc['symbol']} {doc['content']}"
                ),
            }
            for doc in docs
        ]
        corpus_file.write_text(
            json.dumps(corpus_records, ensure_ascii=False), encoding="utf-8"
        )

        vec_only = await retrieve_chunks(
            "http2 support",
            top_k=2,
            mode="vector_only",
            qdrant_client=qdrant,
            embedding_client=embedder,
            corpus_path=corpus_file,
            collection_name=col_name,
        )
        assert len(vec_only) == 2
        assert vec_only[0]["file_path"] == "docs/http2.md"

        async def _fake_rerank_ok(
            self: Any, url: str, **kwargs: Any
        ) -> httpx.Response:
            payload = {
                "results": [
                    {"index": 1, "relevance_score": 0.99},
                    {"index": 0, "relevance_score": 0.85},
                ]
            }
            return httpx.Response(
                200,
                json=payload,
                request=httpx.Request("POST", url),
            )

        monkeypatch.setattr(httpx.AsyncClient, "post", _fake_rerank_ok)
        reranked = await retrieve_chunks(
            "http2 dependency",
            top_k=2,
            mode="hybrid_rerank",
            qdrant_client=qdrant,
            embedding_client=embedder,
            corpus_path=corpus_file,
            collection_name=col_name,
        )
        assert len(reranked) == 2
        assert reranked[0]["score"] == 0.99

        async def _fake_rerank_timeout(
            self: Any, url: str, **kwargs: Any
        ) -> httpx.Response:
            raise httpx.ConnectTimeout("simulated timeout")

        monkeypatch.setattr(httpx.AsyncClient, "post", _fake_rerank_timeout)
        fallback = await retrieve_chunks(
            "pip install httpx[http2] http2=True",
            top_k=2,
            mode="hybrid_rerank",
            qdrant_client=qdrant,
            embedding_client=embedder,
            corpus_path=corpus_file,
            collection_name=col_name,
        )
        assert len(fallback) == 2
        assert fallback[0]["file_path"] == "docs/http2.md"
        assert fallback[0]["score"] > 0
    finally:
        await close_retriever()
        await qdrant.close()
        get_settings.cache_clear()


def test_format_chunk_with_lines_and_diverse_top_k() -> None:
    md_chunk = {
        "start_line": 1,
        "end_line": 3,
        "content": "# Limits\n\nline one\nline two\nline three",
    }
    md_text = format_chunk_with_lines(md_chunk)
    assert md_text.splitlines() == [
        "[Context] # Limits",
        "   1 | line one",
        "   2 | line two",
        "   3 | line three",
    ]

    py_chunk = {
        "start_line": 635,
        "end_line": 636,
        "content": "# class AsyncClient(BaseClient):\ndef __init__(self):\n    pass",
    }
    py_text = format_chunk_with_lines(py_chunk)
    assert py_text.splitlines() == [
        "[Context] # class AsyncClient(BaseClient):",
        " 635 | def __init__(self):",
        " 636 |     pass",
    ]

    candidates = [
        {"chunk_id": "a1", "file_path": "a.py", "score": 0.99},
        {"chunk_id": "a2", "file_path": "a.py", "score": 0.95},
        {"chunk_id": "a3", "file_path": "a.py", "score": 0.90},
        {"chunk_id": "b1", "file_path": "b.py", "score": 0.85},
        {"chunk_id": "c1", "file_path": "c.py", "score": 0.80},
    ]
    picked = _select_diverse_top_k(candidates, top_k=4, max_per_file=2)
    assert [c["chunk_id"] for c in picked] == ["a1", "a2", "b1", "c1"]

    picked_fill = _select_diverse_top_k(candidates[:4], top_k=4, max_per_file=2)
    assert [c["chunk_id"] for c in picked_fill] == ["a1", "a2", "b1", "a3"]
