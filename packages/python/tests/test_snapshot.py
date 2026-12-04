from __future__ import annotations

import pytest

from offline_rag_lite import (
    SNAPSHOT_HEADER_BYTES,
    SNAPSHOT_MAGIC,
    SNAPSHOT_VERSION,
    OfflineRag,
    SQLiteStorage,
    SnapshotError,
    decode_snapshot,
)


def simple_embed(texts: list[str]) -> list[list[float]]:
    out = []
    for t in texts:
        v = [0.0] * 8
        for i, ch in enumerate(t):
            v[i % 8] += ((ord(ch) % 19) - 9) * 0.1
        out.append(v)
    return out


def test_snapshot_round_trip_int8_float32_and_lexical() -> None:
    rag = OfflineRag(embed=simple_embed, quantization="int8")
    rag.add_documents(
        [
            {"id": "p1", "namespace": "kb", "text": "Offline snapshot test one."},
            {"id": "p2", "namespace": "kb", "text": "Second chunk with ERR-503."},
        ]
    )

    snap_int8 = rag.export_snapshot()
    assert len(snap_int8) > SNAPSHOT_HEADER_BYTES
    assert snap_int8[:4] == SNAPSHOT_MAGIC
    assert snap_int8[4] == SNAPSHOT_VERSION
    assert snap_int8[5] == 1  # int8

    decoded = decode_snapshot(snap_int8)
    assert decoded.dims == 8
    assert decoded.quantization == "int8"
    assert len(decoded.chunks) == 2

    # Import into fresh SQLiteStorage instance
    target = OfflineRag(storage=SQLiteStorage(":memory:"), embed=simple_embed)
    assert target.import_snapshot(snap_int8) == 2
    hits = target.search("ERR-503", namespace="kb")
    assert hits[0].id == "p2"
    assert hits[0].vector_score > 0.0

    # Float32 export/import
    snap_f32 = rag.export_snapshot(quantization="float32")
    assert snap_f32[5] == 0
    dec_f32 = decode_snapshot(snap_f32)
    assert dec_f32.quantization == "float32"
    assert dec_f32.chunks[0].vector_float32 is not None
    assert len(dec_f32.chunks[0].vector_float32) == 8

    # Lexical-only snapshot
    lex = OfflineRag()
    lex.add_documents([{"id": "l1", "text": "Pure BM25 lexical index."}])
    dec_lex = decode_snapshot(lex.export_snapshot())
    assert dec_lex.dims == 0
    assert len(dec_lex.chunks) == 1
    assert dec_lex.chunks[0].vector_int8 is None


def test_snapshot_sha256_tamper_detection() -> None:
    rag = OfflineRag(embed=simple_embed)
    rag.add_documents([{"id": "t1", "text": "Verify SHA-256 tamper protection."}])
    snap = rag.export_snapshot()

    # Flip 1 bit in payload
    tampered = bytearray(snap)
    tampered[SNAPSHOT_HEADER_BYTES + 1] ^= 0x01
    with pytest.raises(SnapshotError, match="SHA-256"):
        decode_snapshot(bytes(tampered))

    # Corrupt magic bytes
    bad_magic = bytearray(snap)
    bad_magic[0] = ord("X")
    with pytest.raises(SnapshotError, match="magic"):
        decode_snapshot(bytes(bad_magic))

    # Truncated buffer
    with pytest.raises(SnapshotError, match="truncated"):
        decode_snapshot(snap[:20])
