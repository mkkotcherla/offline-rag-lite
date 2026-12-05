from __future__ import annotations

import json
import math
import operator
import uuid
from array import array
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

from .bm25 import score_bm25, tokenize
from .chunker import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, chunk_text
from .context import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_SEPARATOR,
    DEFAULT_TAG_NAME,
    build_chat_context,
)
from .quantize import (
    compute_float32_norm,
    compute_int8_norm,
    cosine_similarity_float32,
    cosine_similarity_int8,
    quantize_int8,
)
from .snapshot import (
    DEFAULT_MAX_SNAPSHOT_BYTES,
    HotSnapshotIndex,
    decode_snapshot,
    encode_snapshot,
)
from .storage import MemoryStorage, StorageAdapter
from .types import ChatContextResult, EmbedFunction, SearchResult, StoredChunk

DEFAULT_RRF_K = 60
_BM25_K1 = 1.5
_BM25_B = 0.75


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


def _zero_hot_index(hot: HotSnapshotIndex) -> None:
    for buf in (hot.scales, hot.norms, hot.vectors_int8, hot.vectors_float32):
        if buf is not None:
            for i in range(len(buf)):
                buf[i] = 0


class OfflineRag:
    """Zero-dependency hybrid BM25 + Int8 quantized vector RAG engine."""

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
        max_snapshot_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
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
        self._max_snapshot_bytes = max_snapshot_bytes
        self._cache = _LRUCache(max_cache_entries)
        self._tracked_arrays: List[array] = []
        self._hot_index: Optional[HotSnapshotIndex] = None
        self._deleted_hot_namespaces: Set[str] = set()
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

    def _search_hot_index(
        self,
        hot: HotSnapshotIndex,
        query: str,
        top_k: int,
        namespace: str,
        rrf_k: int,
        metadata_filter: Optional[Dict[str, Any]],
        mode: str,
        query_embedding: Optional[Sequence[float]],
    ) -> List[SearchResult]:
        if namespace in self._deleted_hot_namespaces or namespace not in hot.namespaces:
            return []
        target_ns_id = hot.namespaces.index(namespace)
        n_chunks = hot.chunk_count
        dims = hot.dims

        # 1. Namespace-filtered BM25 over precompiled Sections 0x04 & 0x05
        bm25_scores: Dict[int, float] = {}
        if mode != "vector":
            q_tokens = list(dict.fromkeys(tokenize(query)))
            if q_tokens and hot.vocab_map:
                ns_doc_count = 0
                ns_total_len = 0
                ns_ids = hot.chunk_namespace_ids
                doc_lens = hot.doc_lengths
                for i in range(n_chunks):
                    if ns_ids[i] == target_ns_id:
                        ns_doc_count += 1
                        ns_total_len += doc_lens[i]
                avgdl = (
                    (ns_total_len / ns_doc_count)
                    if ns_doc_count > 0 and ns_total_len > 0
                    else (hot.avg_doc_length or 1.0)
                )

                for q_tok in q_tokens:
                    term_id = hot.vocab_map.get(q_tok)
                    if term_id is None:
                        continue
                    p_start = hot.posting_offsets[term_id]
                    p_end = hot.posting_offsets[term_id + 1]
                    df = 0
                    for p in range(p_start, p_end):
                        if ns_ids[hot.chunk_indices[p]] == target_ns_id:
                            df += 1
                    if df == 0:
                        continue
                    idf = math.log(1.0 + (ns_doc_count - df + 0.5) / (df + 0.5))
                    for p in range(p_start, p_end):
                        c_idx = hot.chunk_indices[p]
                        if ns_ids[c_idx] != target_ns_id:
                            continue
                        tf = hot.term_freqs[p]
                        dl = doc_lens[c_idx]
                        num = tf * (_BM25_K1 + 1.0)
                        den = tf + _BM25_K1 * (1.0 - _BM25_B + _BM25_B * (dl / avgdl))
                        bm25_scores[c_idx] = bm25_scores.get(c_idx, 0.0) + idf * (num / den)

        # 2. Namespace-filtered exact quantized cosine similarity over Section 0x03 + precomputed norms
        vector_scores: Dict[int, float] = {}
        if mode != "lexical" and dims > 0:
            q_vec: Optional[Sequence[float]] = query_embedding
            if q_vec is None:
                embedded = self._try_embed([query])
                if embedded is not None and len(embedded) > 0:
                    q_vec = embedded[0]

            if q_vec is not None and len(q_vec) == dims:
                ns_ids = hot.chunk_namespace_ids
                norms = hot.norms
                if hot.quantization == "int8" and hot.vectors_int8 is not None:
                    q_int8, _ = quantize_int8(q_vec)
                    q_norm = compute_int8_norm(q_int8)
                    if q_norm > 0.0:
                        mat = hot.vectors_int8
                        q_list = list(q_int8)
                        mul = operator.mul
                        inv_q_norm = 1.0 / q_norm
                        for i in range(n_chunks):
                            if ns_ids[i] != target_ns_id:
                                continue
                            doc_norm = norms[i]
                            if doc_norm == 0.0:
                                continue
                            base = i * dims
                            dot = sum(map(mul, q_list, mat[base : base + dims]))
                            vector_scores[i] = (dot * inv_q_norm) / doc_norm
                    for i in range(len(q_int8)):
                        q_int8[i] = 0
                elif hot.quantization == "float32" and hot.vectors_float32 is not None:
                    q_f32 = list(q_vec)
                    q_norm = compute_float32_norm(q_f32)
                    if q_norm > 0.0:
                        mat_f = hot.vectors_float32
                        mul = operator.mul
                        inv_q_norm = 1.0 / q_norm
                        for i in range(n_chunks):
                            if ns_ids[i] != target_ns_id:
                                continue
                            doc_norm = norms[i]
                            if doc_norm == 0.0:
                                continue
                            base = i * dims
                            dot_f = sum(map(mul, q_f32, mat_f[base : base + dims]))
                            vector_scores[i] = (dot_f * inv_q_norm) / doc_norm

        # 3. Reciprocal Rank Fusion (k = 60)
        bm25_ranked = [idx for idx, _ in sorted(bm25_scores.items(), key=lambda kv: (-kv[1], kv[0]))]
        vector_ranked = [
            idx for idx, _ in sorted(vector_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        ]

        rrf_scores: Dict[int, float] = {}
        if bm25_ranked and vector_ranked:
            for rank, idx in enumerate(bm25_ranked, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
            for rank, idx in enumerate(vector_ranked, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
        elif bm25_ranked:
            for rank, idx in enumerate(bm25_ranked, start=1):
                rrf_scores[idx] = 1.0 / (rrf_k + rank)
        elif vector_ranked:
            for rank, idx in enumerate(vector_ranked, start=1):
                rrf_scores[idx] = 1.0 / (rrf_k + rank)
        else:
            return []

        ordered = sorted(
            rrf_scores.items(),
            key=lambda kv: (
                -kv[1],
                -(bm25_scores.get(kv[0], 0.0) + vector_scores.get(kv[0], 0.0)),
                kv[0],
            ),
        )
        fetch_limit = len(ordered) if metadata_filter else min(top_k, len(ordered))
        to_fetch = ordered[:fetch_limit]
        keys = [(namespace, hot.chunk_ids[idx]) for idx, _ in to_fetch]
        cold_map = self._storage.get_cold_by_keys(keys)

        results: List[SearchResult] = []
        for idx, score in to_fetch:
            cid = hot.chunk_ids[idx]
            cold = cold_map.get((namespace, cid))
            if cold is None:
                continue
            if metadata_filter and not _matches_filter(cold.metadata, metadata_filter):
                continue
            results.append(
                SearchResult(
                    id=cold.id,
                    namespace=cold.namespace,
                    text=cold.text,
                    metadata=cold.metadata,
                    score=score,
                    bm25_score=bm25_scores.get(idx, 0.0),
                    vector_score=vector_scores.get(idx, 0.0),
                )
            )
            if len(results) >= top_k:
                break
        return results

    def add_documents(self, docs: Sequence[Dict[str, Any]]) -> List[str]:
        """Chunk, tokenize, optionally embed, and store documents."""
        self._assert_alive()
        if not docs:
            return []
        if self._hot_index is not None:
            _zero_hot_index(self._hot_index)
            self._hot_index = None
            self._deleted_hot_namespaces.clear()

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
                    self._tracked_arrays.append(q_vec)
                    chunk.vector_int8 = q_vec
                    chunk.vector_scale = scale
                    chunk.vector_norm = compute_int8_norm(q_vec)
                else:
                    f32_vec = array("f", vec)
                    self._tracked_arrays.append(f32_vec)
                    chunk.vector_float32 = f32_vec
                    chunk.vector_scale = 1.0
                    chunk.vector_norm = compute_float32_norm(f32_vec)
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
        query_embedding: Optional[Sequence[float]] = None,
    ) -> List[SearchResult]:
        """Run namespace-filtered hybrid BM25 + quantized vector RRF search."""
        self._assert_alive()
        if top_k <= 0 or not query.strip():
            return []

        ns = namespace if namespace is not None else self._default_namespace
        can_cache = query_embedding is None
        cache_key = (
            json.dumps(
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
            if can_cache
            else ""
        )
        if can_cache:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return list(cached)

        if self._hot_index is not None:
            results = self._search_hot_index(
                self._hot_index,
                query,
                top_k,
                ns,
                rrf_k,
                metadata_filter,
                mode,
                query_embedding,
            )
            if can_cache:
                self._cache.set(cache_key, results)
            return list(results)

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

        # 2. Vector similarity scoring (exact quantized Int8 cosine or Float32 cosine)
        vector_scores: Dict[str, float] = {}
        if mode != "lexical":
            has_any_vectors = any(
                (c.vector_int8 is not None and len(c.vector_int8) > 0)
                or (c.vector_float32 is not None and len(c.vector_float32) > 0)
                for c in candidates
            )
            if has_any_vectors:
                q_vec: Optional[Sequence[float]] = query_embedding
                if q_vec is None:
                    embedded = self._try_embed([query])
                    if embedded is not None and len(embedded) > 0:
                        q_vec = embedded[0]
                if q_vec is not None and len(q_vec) > 0:
                    q_int8, _ = quantize_int8(q_vec)
                    q_int8_norm = compute_int8_norm(q_int8)
                    q_f32 = array("f", q_vec)
                    q_f32_norm = compute_float32_norm(q_f32)
                    for c in candidates:
                        if c.vector_int8 is not None and len(c.vector_int8) == len(q_int8):
                            doc_norm = (
                                c.vector_norm
                                if c.vector_norm > 0.0
                                else compute_int8_norm(c.vector_int8)
                            )
                            vector_scores[c.id] = cosine_similarity_int8(
                                q_int8, c.vector_int8, q_int8_norm, doc_norm
                            )
                        elif c.vector_float32 is not None and len(c.vector_float32) == len(q_f32):
                            doc_norm = (
                                c.vector_norm
                                if c.vector_norm > 0.0
                                else compute_float32_norm(c.vector_float32)
                            )
                            vector_scores[c.id] = cosine_similarity_float32(
                                q_f32, c.vector_float32, q_f32_norm, doc_norm
                            )
                    for i in range(len(q_int8)):
                        q_int8[i] = 0

        # 3. Reciprocal Rank Fusion (RRF)
        bm25_ranked = [cid for cid, _ in sorted(bm25_scores.items(), key=lambda kv: (-kv[1], kv[0]))]
        vector_ranked = [
            cid for cid, _ in sorted(vector_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        ]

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
                kv[0],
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

        if can_cache:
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
        """Search and wrap top-K deduplicated chunks in structural <retrieved_context> delimiters."""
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
        """Export the index to a portable v2 `.rag` binary snapshot."""
        self._assert_alive()
        chunks = self._storage.get_all(namespace)
        return encode_snapshot(chunks, quantization=quantization or self._quantization)

    def import_snapshot(
        self,
        data: bytes | bytearray | memoryview,
        replace: bool = False,
        max_snapshot_bytes: Optional[int] = None,
    ) -> int:
        """Import a portable v2 `.rag` binary snapshot (verifying SHA-256 integrity before mounting)."""
        self._assert_alive()
        limit = max_snapshot_bytes if max_snapshot_bytes is not None else self._max_snapshot_bytes
        decoded = decode_snapshot(data, max_snapshot_bytes=limit)
        existing_count = self._storage.count()

        if replace:
            self._storage.clear()
        for c in decoded.chunks:
            if c.vector_int8 is not None:
                self._tracked_arrays.append(c.vector_int8)
            if c.vector_float32 is not None:
                self._tracked_arrays.append(c.vector_float32)

        self._storage.upsert(decoded.chunks)
        if replace or existing_count == 0:
            if self._hot_index is not None:
                _zero_hot_index(self._hot_index)
            self._hot_index = decoded.hot_index
            self._deleted_hot_namespaces.clear()
        else:
            if self._hot_index is not None:
                _zero_hot_index(self._hot_index)
                self._hot_index = None

        self._cache.clear()
        return len(decoded.chunks)

    def clear_cache(self) -> None:
        self._cache.clear()

    def delete_namespace(self, namespace: str) -> int:
        self._assert_alive()
        if self._hot_index is not None:
            self._deleted_hot_namespaces.add(namespace)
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
        if self._hot_index is not None:
            _zero_hot_index(self._hot_index)
            self._hot_index = None
        for buf in self._tracked_arrays:
            for i in range(len(buf)):
                buf[i] = 0
        self._tracked_arrays.clear()
        self._storage.destroy(wipe_storage=wipe_storage)
