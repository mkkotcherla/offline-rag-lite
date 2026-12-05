from __future__ import annotations

import json
import os
import sqlite3
from abc import ABC, abstractmethod
from array import array
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .bm25 import tokenize
from .types import ColdChunkRecord, StoredChunk


def _zero_array(buf: Optional[array]) -> None:
    if buf is None:
        return
    for i in range(len(buf)):
        buf[i] = 0


class StorageAdapter(ABC):
    @abstractmethod
    def upsert(self, chunks: Sequence[StoredChunk]) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_all(self, namespace: Optional[str] = None) -> List[StoredChunk]:
        raise NotImplementedError

    def get_cold_by_keys(
        self, keys: Sequence[Tuple[str, str]]
    ) -> Dict[Tuple[str, str], ColdChunkRecord]:
        return {}

    @abstractmethod
    def delete_namespace(self, namespace: str) -> int:
        raise NotImplementedError

    @abstractmethod
    def clear(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def count(self, namespace: Optional[str] = None) -> int:
        raise NotImplementedError

    @abstractmethod
    def destroy(self, wipe_storage: bool = False) -> None:
        raise NotImplementedError

    def lexical_search(self, query: str, namespace: str) -> Optional[Dict[str, float]]:
        """Optional backend-accelerated BM25 search (e.g. SQLite FTS5).
        Returns None to fall back to pure-Python BM25.
        """
        return None


class MemoryStorage(StorageAdapter):
    """In-memory StorageAdapter with deterministic Int8 / Float32 buffer zeroing on destroy()."""

    def __init__(self) -> None:
        self._store: Dict[Tuple[str, str], StoredChunk] = {}

    def upsert(self, chunks: Sequence[StoredChunk]) -> None:
        for chunk in chunks:
            self._store[(chunk.namespace, chunk.id)] = chunk

    def get_all(self, namespace: Optional[str] = None) -> List[StoredChunk]:
        if namespace is None:
            return list(self._store.values())
        return [c for c in self._store.values() if c.namespace == namespace]

    def get_cold_by_keys(
        self, keys: Sequence[Tuple[str, str]]
    ) -> Dict[Tuple[str, str], ColdChunkRecord]:
        out: Dict[Tuple[str, str], ColdChunkRecord] = {}
        for k in keys:
            c = self._store.get(k)
            if c is not None:
                out[k] = ColdChunkRecord(
                    id=c.id, namespace=c.namespace, text=c.text, metadata=c.metadata
                )
        return out

    def delete_namespace(self, namespace: str) -> int:
        keys = [k for k in self._store if k[0] == namespace]
        for k in keys:
            chunk = self._store.pop(k)
            _zero_array(chunk.vector_int8)
            _zero_array(chunk.vector_float32)
        return len(keys)

    def clear(self) -> None:
        for chunk in self._store.values():
            _zero_array(chunk.vector_int8)
            _zero_array(chunk.vector_float32)
        self._store.clear()

    def count(self, namespace: Optional[str] = None) -> int:
        if namespace is None:
            return len(self._store)
        return sum(1 for k in self._store if k[0] == namespace)

    def destroy(self, wipe_storage: bool = False) -> None:
        self.clear()


class SQLiteStorage(StorageAdapter):
    """SQLite StorageAdapter using stdlib sqlite3 + FTS5 when available, with pure-Python BM25 fallback."""

    def __init__(self, path: str | Path = ":memory:", use_fts5: bool = True) -> None:
        self._path = str(path)
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._fts5_enabled = False
        self._init_schema(use_fts5=use_fts5)

    @property
    def fts5_enabled(self) -> bool:
        return self._fts5_enabled

    def _init_schema(self, use_fts5: bool) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    namespace TEXT NOT NULL,
                    id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    bm25_tokens_json TEXT NOT NULL,
                    vector_int8 BLOB,
                    vector_scale REAL NOT NULL DEFAULT 0.0,
                    vector_norm REAL NOT NULL DEFAULT 0.0,
                    vector_float32 BLOB,
                    PRIMARY KEY (namespace, id)
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_namespace ON chunks(namespace)"
            )

        if use_fts5:
            try:
                with self._conn:
                    self._conn.execute(
                        """
                        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                            namespace UNINDEXED,
                            id UNINDEXED,
                            tokens,
                            tokenize = 'unicode61'
                        )
                        """
                    )
                self._fts5_enabled = True
            except sqlite3.OperationalError:
                self._fts5_enabled = False

    def upsert(self, chunks: Sequence[StoredChunk]) -> None:
        if not chunks:
            return
        with self._conn:
            for c in chunks:
                v_int8 = c.vector_int8.tobytes() if c.vector_int8 is not None else None
                v_f32 = c.vector_float32.tobytes() if c.vector_float32 is not None else None
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO chunks
                    (namespace, id, text, metadata_json, bm25_tokens_json, vector_int8, vector_scale, vector_norm, vector_float32)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        c.namespace,
                        c.id,
                        c.text,
                        json.dumps(c.metadata, ensure_ascii=False),
                        json.dumps(c.bm25_tokens, ensure_ascii=False),
                        v_int8,
                        float(c.vector_scale),
                        float(c.vector_norm),
                        v_f32,
                    ),
                )
                if self._fts5_enabled:
                    self._conn.execute(
                        "DELETE FROM chunks_fts WHERE namespace = ? AND id = ?",
                        (c.namespace, c.id),
                    )
                    self._conn.execute(
                        "INSERT INTO chunks_fts (namespace, id, tokens) VALUES (?, ?, ?)",
                        (c.namespace, c.id, " ".join(c.bm25_tokens)),
                    )

    def get_cold_by_keys(
        self, keys: Sequence[Tuple[str, str]]
    ) -> Dict[Tuple[str, str], ColdChunkRecord]:
        out: Dict[Tuple[str, str], ColdChunkRecord] = {}
        for ns, cid in keys:
            row = self._conn.execute(
                "SELECT text, metadata_json FROM chunks WHERE namespace = ? AND id = ?",
                (ns, cid),
            ).fetchone()
            if row is not None:
                out[(ns, cid)] = ColdChunkRecord(
                    id=cid,
                    namespace=ns,
                    text=row[0],
                    metadata=json.loads(row[1]),
                )
        return out

    def get_all(self, namespace: Optional[str] = None) -> List[StoredChunk]:
        if namespace is None:
            rows = self._conn.execute(
                "SELECT namespace, id, text, metadata_json, bm25_tokens_json, vector_int8, vector_scale, vector_norm, vector_float32 FROM chunks"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT namespace, id, text, metadata_json, bm25_tokens_json, vector_int8, vector_scale, vector_norm, vector_float32 FROM chunks WHERE namespace = ?",
                (namespace,),
            ).fetchall()

        out: List[StoredChunk] = []
        for ns, cid, text, meta_json, tok_json, v_int8_blob, v_scale, v_norm, v_f32_blob in rows:
            v_int8: Optional[array] = None
            if v_int8_blob is not None:
                v_int8 = array("b")
                v_int8.frombytes(v_int8_blob)
            v_f32: Optional[array] = None
            if v_f32_blob is not None:
                v_f32 = array("f")
                v_f32.frombytes(v_f32_blob)
            out.append(
                StoredChunk(
                    id=cid,
                    namespace=ns,
                    text=text,
                    metadata=json.loads(meta_json),
                    bm25_tokens=json.loads(tok_json),
                    vector_int8=v_int8,
                    vector_scale=float(v_scale),
                    vector_norm=float(v_norm),
                    vector_float32=v_f32,
                )
            )
        return out

    def lexical_search(self, query: str, namespace: str) -> Optional[Dict[str, float]]:
        if not self._fts5_enabled:
            return None
        query_tokens = list(dict.fromkeys(tokenize(query)))
        if not query_tokens:
            return {}
        fts_query = " OR ".join('"' + tok.replace('"', '""') + '"' for tok in query_tokens)
        try:
            rows = self._conn.execute(
                """
                SELECT id, bm25(chunks_fts) AS rank
                FROM chunks_fts
                WHERE chunks_fts MATCH ? AND namespace = ?
                """,
                (fts_query, namespace),
            ).fetchall()
        except sqlite3.OperationalError:
            return None

        scores: Dict[str, float] = {}
        for cid, rank in rows:
            scores[str(cid)] = (
                -float(rank) + 1e-6 if float(rank) <= 0 else 1.0 / (1.0 + float(rank))
            )
        return scores

    def delete_namespace(self, namespace: str) -> int:
        with self._conn:
            cur = self._conn.execute("DELETE FROM chunks WHERE namespace = ?", (namespace,))
            if self._fts5_enabled:
                self._conn.execute("DELETE FROM chunks_fts WHERE namespace = ?", (namespace,))
            return cur.rowcount

    def clear(self) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM chunks")
            if self._fts5_enabled:
                self._conn.execute("DELETE FROM chunks_fts")

    def count(self, namespace: Optional[str] = None) -> int:
        if namespace is None:
            row = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE namespace = ?", (namespace,)
            ).fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        self._conn.close()

    def destroy(self, wipe_storage: bool = False) -> None:
        self._conn.close()
        if wipe_storage and self._path != ":memory:" and os.path.exists(self._path):
            os.remove(self._path)
