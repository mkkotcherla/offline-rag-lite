from __future__ import annotations

import json
import uuid
from array import array
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Sequence

from .bm25 import score_bm25, tokenize
from .chunker import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, chunk_text
from .context import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_SEPARATOR,
    DEFAULT_TAG_NAME,
    build_chat_context,
)
from .quantize import cosine_similarity_float32, cosine_similarity_int8, quantize_int8
from .snapshot import decode_snapshot, encode_snapshot
from .storage import MemoryStorage, StorageAdapter
from .types import ChatContextResult, EmbedFunction, SearchResult, StoredChunk

DEFAULT_RRF_K = 60


class _LRUCache:
    def __init__(self, max_entries: int = 100) -> None:
        self._max_entries = max(0, max_entries)
        self._data: OrderedDict[str, List[SearchResult]] = OrderedDict()

    def get(self, key: str) -> Optional[List[SearchResult]]:
        if self._max_entries == 0 or key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def set(self, key: str, value: List[SearchResult]) -> None:
        if self._max_entries == 0:
            return
        if key in self._data:
            self._data.move_to_end(key)
        elif len(self._data) >= self._max_entries:
            self._data.popitem(last=False)
        self._data[key] = value

    def clear(self) -> None:
        self._data.clear()


def _matches_filter(metadata: Dict[str, Any], flt: Optional[Dict[str, Any]]) -> bool:
    if not flt:
        return True
    for k, expected in flt.items():
        if metadata.get(k) != expected:
            return False
    return True


class OfflineRag:
    """Zero-dependency hybrid BM25 + Int8 vector RAG engine."""

    def __init__(
        self,
        storage: Optional[StorageAdapter] = None,
        embed: Optional[EmbedFunction] = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_OVERLAP,
        quantization: str = "int8",
        max_cache_entries: int = 100,
        default_namespace: str = "default",
        fallback_to_lexical: bool = True,
    ) -> None:
        if quantization not in ("int8", "float32"):
            raise ValueError(f"Unsupported quantization mode: {quantization}")
        self._storage: StorageAdapter = storage if storage is not None else MemoryStorage()
        self._embed = embed
        self._chunk_size = chunk_size
        self._overlap = overlap
        self._quantization = quantization
        self._default_namespace = default_namespace
        self._fallback_to_lexical = fallback_to_lexical
        self._cache = _LRUCache(max_cache_entries)
        self._tracked_int8: List[array] = []
        self._destroyed = False

    def _assert_alive(self) -> None:
        if self._destroyed:
            raise RuntimeError("OfflineRag instance has been destroyed")

    def _try_embed(self, texts: List[str]) -> Optional[Sequence[Sequence[float]]]:
        if self._embed is None or not texts:
            return None
        try:
            return self._embed(texts)
        except Exception:
            if self._fallback_to_lexical:
                return None
            raise

    def add_documents(self, docs: Sequence[Dict[str, Any]]) -> List[str]:
        """Chunk, tokenize, optionally embed, and store documents."""
        self._assert_alive()
        if not docs:
            return []

        pending: List[Dict[str, Any]] = []
        for idx, doc in enumerate(docs):
            text = str(doc["text"])
            ns = str(doc.get("namespace", self._default_namespace))
            base_id = str(doc["id"]) if doc.get("id") else f"doc-{uuid.uuid4().hex[:8]}-{idx}"
            base_meta = dict(doc.get("metadata") or {})

            pieces = chunk_text(text, chunk_size=self._chunk_size, overlap=self._overlap)
            for c_idx, piece in enumerate(pieces):
                pending.append(
                    {
                        "id": base_id if len(pieces) == 1 else f"{base_id}#{c_idx}",
                        "namespace": ns,
                        "text": piece,
                        "metadata": {
                            **base_meta,
                            "sourceId": base_id,
                            "chunkIndex": c_idx,
                            "chunkCount": len(pieces),
                        },
                    }
                )

        if not pending:
            return []

        vectors = self._try_embed([p["text"] for p in pending])
        stored: List[StoredChunk] = []

        for idx, p in enumerate(pending):
            chunk = StoredChunk(
                id=p["id"],
                namespace=p["namespace"],
                text=p["text"],
                metadata=p["metadata"],
                bm25_tokens=tokenize(p["text"]),
            )
            if vectors is not None and idx < len(vectors) and len(vectors[idx]) > 0:
                vec = vectors[idx]
                if self._quantization == "int8":
                    q_vec, scale = quantize_int8(vec)
                    self._tracked_int8.append(q_vec)
                    chunk.vector_int8 = q_vec
                    chunk.vector_scale = scale
                else:
                    chunk.vector_float32 = array("f", vec)
            stored.append(chunk)

        self._storage.upsert(stored)
        self._cache.clear()
        return [c.id for c in stored]

    def search(
        self,
        query: str,
        top_k: int = 5,
        namespace: Optional[str] = None,
        rrf_k: int = DEFAULT_RRF_K,
        metadata_filter: Optional[Dict[str, Any]] = None,
        mode: str = "hybrid",
    ) -> List[SearchResult]:
        """Run hybrid BM25 + Int8 vector RRF search strictly scoped to a namespace."""
        self._assert_alive()
        if top_k <= 0 or not query.strip():
            return []

        ns = namespace if namespace is not None else self._default_namespace
        cache_key = json.dumps(
            {
                "query": query,
                "top_k": top_k,
                "namespace": ns,
                "rrf_k": rrf_k,
                "filter": metadata_filter,
                "mode": mode,
            },
            sort_keys=True,
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            return list(cached)

        all_in_ns = self._storage.get_all(ns)
        candidates = (
            [c for c in all_in_ns if _matches_filter(c.metadata, metadata_filter)]
            if metadata_filter
            else all_in_ns
        )
        if not candidates:
            return []

        candidate_ids = {c.id for c in candidates}

        # 1. Lexical BM25 scoring (SQLite FTS5 if available, otherwise pure-Python BM25)
        bm25_scores: Dict[str, float] = {}
        if mode != "vector":
            backend_scores = self._storage.lexical_search(query, ns)
            if backend_scores is not None:
                bm25_scores = {
                    cid: sc for cid, sc in backend_scores.items() if cid in candidate_ids
                }
            else:
                bm25_scores = score_bm25(query, [(c.id, c.bm25_tokens) for c in candidates])

        # 2. Vector similarity scoring (Int8 or Float32)
        vector_scores: Dict[str, float] = {}
        if mode != "lexical":
            has_any_vectors = any(
                (c.vector_int8 is not None and len(c.vector_int8) > 0)
                or (c.vector_float32 is not None and len(c.vector_float32) > 0)
                for c in candidates
            )
            if has_any_vectors:
                embedded = self._try_embed([query])
                if embedded is not None and len(embedded) > 0 and len(embedded[0]) > 0:
                    q_vec = embedded[0]
                    q_int8, _ = quantize_int8(q_vec)
                    q_f32 = array("f", q_vec)
                    for c in candidates:
                        if c.vector_int8 is not None and len(c.vector_int8) == len(q_int8):
                            vector_scores[c.id] = cosine_similarity_int8(q_int8, c.vector_int8)
                        elif c.vector_float32 is not None and len(c.vector_float32) == len(q_f32):
                            vector_scores[c.id] = cosine_similarity_float32(q_f32, c.vector_float32)
                    # Zero temporary query buffer
                    for i in range(len(q_int8)):
                        q_int8[i] = 0

        # 3. Reciprocal Rank Fusion (RRF)
        bm25_ranked = [cid for cid, _ in sorted(bm25_scores.items(), key=lambda kv: -kv[1])]
        vector_ranked = [cid for cid, _ in sorted(vector_scores.items(), key=lambda kv: -kv[1])]

        rrf_scores: Dict[str, float] = {}
        if bm25_ranked and vector_ranked:
            for rank, cid in enumerate(bm25_ranked, start=1):
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            for rank, cid in enumerate(vector_ranked, start=1):
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
        elif bm25_ranked:
            for rank, cid in enumerate(bm25_ranked, start=1):
                rrf_scores[cid] = 1.0 / (rrf_k + rank)
        elif vector_ranked:
            for rank, cid in enumerate(vector_ranked, start=1):
                rrf_scores[cid] = 1.0 / (rrf_k + rank)
        else:
            return []

        by_id = {c.id: c for c in candidates}
        ordered = sorted(
            rrf_scores.items(),
            key=lambda kv: (
                -kv[1],
                -(bm25_scores.get(kv[0], 0.0) + vector_scores.get(kv[0], 0.0)),
            ),
        )[:top_k]

        results = [
            SearchResult(
                id=by_id[cid].id,
                namespace=by_id[cid].namespace,
                text=by_id[cid].text,
                metadata=by_id[cid].metadata,
                score=score,
                bm25_score=bm25_scores.get(cid, 0.0),
                vector_score=vector_scores.get(cid, 0.0),
            )
            for cid, score in ordered
        ]

        self._cache.set(cache_key, results)
        return list(results)

    def build_chat_context(
        self,
        query: str,
        top_k: int = 5,
        namespace: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        estimate_tokens: Optional[Callable[[str], int]] = None,
        separator: str = DEFAULT_SEPARATOR,
        tag_name: str = DEFAULT_TAG_NAME,
    ) -> ChatContextResult:
        """Search and wrap top-K deduplicated chunks into a token-budgeted <retrieved_context>."""
        results = self.search(query=query, top_k=top_k, namespace=namespace)
        return build_chat_context(
            results,
            max_tokens=max_tokens,
            estimate_tokens=estimate_tokens,
            separator=separator,
            tag_name=tag_name,
        )

    def export_snapshot(
        self,
        namespace: Optional[str] = None,
        quantization: Optional[str] = None,
    ) -> bytes:
        """Export the index to a portable `.rag` binary snapshot."""
        self._assert_alive()
        chunks = self._storage.get_all(namespace)
        return encode_snapshot(chunks, quantization=quantization or self._quantization)

    def import_snapshot(self, data: bytes | bytearray | memoryview, replace: bool = False) -> int:
        """Import a portable `.rag` binary snapshot (verifying SHA-256 checksum)."""
        self._assert_alive()
        decoded = decode_snapshot(data)
        if replace:
            self._storage.clear()
        for c in decoded.chunks:
            if c.vector_int8 is not None:
                self._tracked_int8.append(c.vector_int8)
        self._storage.upsert(decoded.chunks)
        self._cache.clear()
        return len(decoded.chunks)

    def clear_cache(self) -> None:
        self._cache.clear()

    def delete_namespace(self, namespace: str) -> int:
        self._assert_alive()
        deleted = self._storage.delete_namespace(namespace)
        self._cache.clear()
        return deleted

    def count(self, namespace: Optional[str] = None) -> int:
        self._assert_alive()
        return self._storage.count(namespace)

    def destroy(self, wipe_storage: bool = False) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        self._cache.clear()
        for buf in self._tracked_int8:
            for i in range(len(buf)):
                buf[i] = 0
        self._tracked_int8.clear()
        self._storage.destroy(wipe_storage=wipe_storage)
