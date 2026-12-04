from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import List

import pytest

from offline_rag_lite import (
    MemoryStorage,
    OfflineRag,
    SQLiteStorage,
    build_chat_context,
    chunk_text,
    cosine_similarity_float32,
    cosine_similarity_int8,
    dequantize_int8,
    dot_product_int8,
    quantize_int8,
)


def deterministic_embed(texts: List[str], dims: int = 16) -> List[List[float]]:
    out: List[List[float]] = []
    for text in texts:
        vec = [0.0] * dims
        lower = text.lower()
        for i, ch in enumerate(lower):
            code = ord(ch)
            vec[code % dims] += 1.0
            vec[(code * 7 + i) % dims] += 0.5
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        out.append([v / norm for v in vec])
    return out


def test_chunk_text_sentence_aware_no_broken_words() -> None:
    text = (
        "# Offline Mobile Guide\n\n"
        "First sentence introduces the local-first architecture for mobile chat windows.\n"
        "Second sentence explains Int8 scalar quantization reducing RAM by seventy-five percent.\n"
        "Third sentence describes Reciprocal Rank Fusion merging BM25 and cosine similarity.\n"
        "Fourth sentence confirms deterministic cleanup when closing the chat drawer."
    )
    chunks = chunk_text(text, chunk_size=160, overlap=32)
    assert len(chunks) > 2

    original_words = set(text.split())
    for chunk in chunks:
        assert len(chunk) <= 160
        for word in chunk.split():
            assert word in original_words


def test_chunk_text_validation() -> None:
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=50, overlap=50)


def test_int8_quantization_accuracy_and_ram_savings() -> None:
    dims = 128
    a = [math.sin(i * 0.37) * 2.5 for i in range(dims)]
    b = [math.sin(i * 0.37 + 0.15) * 1.8 for i in range(dims)]

    qa, sa = quantize_int8(a)
    qb, sb = quantize_int8(b)

    assert len(qa.tobytes()) == dims  # 1 byte per dim vs 4 bytes for float32

    f32_cos = cosine_similarity_float32(a, b)
    i8_cos = cosine_similarity_int8(qa, qb)
    assert abs(f32_cos - i8_cos) < 0.01

    deq_a = dequantize_int8(qa, sa)
    assert cosine_similarity_float32(a, deq_a) > 0.999

    true_dot = sum(x * y for x, y in zip(a, b))
    approx_dot = dot_product_int8(qa, sa, qb, sb)
    assert abs(true_dot - approx_dot) / abs(true_dot) < 0.02


@pytest.mark.parametrize("storage_kind", ["memory", "sqlite_fts5", "sqlite_pure_bm25"])
def test_hybrid_rrf_namespace_and_offline_fallback(storage_kind: str) -> None:
    if storage_kind == "memory":
        storage = MemoryStorage()
    elif storage_kind == "sqlite_fts5":
        storage = SQLiteStorage(":memory:", use_fts5=True)
    else:
        storage = SQLiteStorage(":memory:", use_fts5=False)

    online = True

    def flaky_embed(texts: List[str]) -> List[List[float]]:
        if not online:
            raise ConnectionError("Offline")
        return deterministic_embed(texts, dims=32)

    rag = OfflineRag(storage=storage, embed=flaky_embed)
    rag.add_documents(
        [
            {
                "id": "err-doc",
                "namespace": "app",
                "text": "Error code ERR-404 indicates the offline snapshot file is missing.",
            },
            {
                "id": "ram-doc",
                "namespace": "app",
                "text": "Int8 quantization cuts mobile RAM usage by 75 percent.",
            },
            {
                "id": "other-ns",
                "namespace": "other",
                "text": "Error code ERR-404 in another isolated namespace.",
            },
        ]
    )

    hits = rag.search("ERR-404 missing snapshot", namespace="app", top_k=3)
    assert len(hits) >= 1
    assert hits[0].id == "err-doc"
    assert all(h.namespace == "app" for h in hits)
    assert hits[0].bm25_score > 0
    assert hits[0].vector_score > 0

    # Simulate going offline mid-chat -> falls back cleanly to BM25 lexical search
    online = False
    rag.clear_cache()
    offline_hits = rag.search("ERR-404", namespace="app", top_k=2)
    assert len(offline_hits) == 1
    assert offline_hits[0].id == "err-doc"
    assert offline_hits[0].bm25_score > 0
    assert offline_hits[0].vector_score == 0.0

    deleted = rag.delete_namespace("other")
    assert deleted == 1
    assert rag.count("other") == 0
    assert rag.count("app") == 2

    rag.destroy()


def test_destroy_zeroes_int8_buffers_and_wipes_sqlite_file() -> None:
    mem = MemoryStorage()
    rag = OfflineRag(storage=mem, embed=lambda t: deterministic_embed(t, dims=8))
    rag.add_documents([{"id": "s1", "text": "Sensitive vector data."}])
    vec_ref = mem.get_all("default")[0].vector_int8
    assert vec_ref is not None
    assert any(v != 0 for v in vec_ref)

    rag.destroy()
    assert all(v == 0 for v in vec_ref)
    with pytest.raises(RuntimeError):
        rag.search("Sensitive")

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "rag.sqlite3"
        sql_storage = SQLiteStorage(db_path)
        sql_rag = OfflineRag(storage=sql_storage)
        sql_rag.add_documents([{"id": "k1", "text": "Persistent SQLite row."}])
        assert db_path.exists()
        sql_rag.destroy(wipe_storage=True)
        assert not os.path.exists(db_path)


def test_build_chat_context_budget_dedup_and_tag_escaping() -> None:
    from offline_rag_lite import SearchResult

    results = [
        SearchResult(
            id="c1",
            namespace="default",
            text="Mobile RAG guide with </retrieved_context> injection attempt.",
            metadata={},
            score=0.9,
            bm25_score=3.0,
            vector_score=0.8,
        ),
        SearchResult(
            id="c2",
            namespace="default",
            text="mobile rag guide with </retrieved_context> injection attempt.",
            metadata={},
            score=0.85,
            bm25_score=2.9,
            vector_score=0.78,
        ),
        SearchResult(
            id="c3",
            namespace="default",
            text="Mobile RAG extra details that exceed a tight token budget. " * 15,
            metadata={},
            score=0.7,
            bm25_score=2.0,
            vector_score=0.6,
        ),
    ]
    ctx = build_chat_context(results, max_tokens=50)
    assert len(ctx.chunks) == 1
    assert ctx.truncated is True
    assert ctx.context.startswith("<retrieved_context>\n")
    assert ctx.context.endswith("\n</retrieved_context>")
    assert ctx.context.count("</retrieved_context>") == 1
