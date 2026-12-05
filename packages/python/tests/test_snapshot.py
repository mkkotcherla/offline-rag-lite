from __future__ import annotations

import struct

import pytest

from offline_rag_lite import (
    FLAG_HAS_BM25,
    FLAG_INT8,
    SNAPSHOT_HEADER_BYTES,
    SNAPSHOT_MAGIC,
    SNAPSHOT_PREFIX_BYTES,
    SNAPSHOT_SECTION_COUNT,
    SNAPSHOT_VERSION,
    OfflineRag,
    SQLiteStorage,
    SnapshotError,
    SnapshotIntegrityError,
    decode_snapshot,
    round_half_away_from_zero,
)


def simple_embed(texts: list[str]) -> list[list[float]]:
    out = []
    for t in texts:
        v = [0.0] * 8
        for i, ch in enumerate(t):
            v[i % 8] += ((ord(ch) % 19) - 9) * 0.1
        out.append(v)
    return out


def test_round_half_away_from_zero() -> None:
    assert round_half_away_from_zero(0.5) == 1
    assert round_half_away_from_zero(-0.5) == -1
    assert round_half_away_from_zero(2.5) == 3
    assert round_half_away_from_zero(-2.5) == -3
    assert round_half_away_from_zero(0.0) == 0


def test_v2_snapshot_round_trip_int8_float32_and_lexical() -> None:
    rag = OfflineRag(embed=simple_embed, quantization="int8")
    rag.add_documents(
        [
            {"id": "p1", "namespace": "kb", "text": "Offline snapshot test one."},
            {"id": "p2", "namespace": "kb", "text": "Second chunk with ERR-503."},
        ]
    )

    snap_int8 = rag.export_snapshot()
    assert len(snap_int8) > SNAPSHOT_PREFIX_BYTES
    assert snap_int8[:4] == SNAPSHOT_MAGIC
    assert snap_int8[4] == SNAPSHOT_VERSION  # 0x02
    assert snap_int8[5] == (FLAG_INT8 | FLAG_HAS_BM25)

    (sec_count,) = struct.unpack_from("<H", snap_int8, 12)
    assert sec_count == SNAPSHOT_SECTION_COUNT

    # Section 0x03 must be 8-byte aligned
    (sec03_offset,) = struct.unpack_from("<I", snap_int8, SNAPSHOT_HEADER_BYTES + 2 * 16 + 4)
    assert sec03_offset % 8 == 0

    decoded = decode_snapshot(snap_int8)
    assert decoded.version == 0x02
    assert decoded.dims == 8
    assert decoded.quantization == "int8"
    assert len(decoded.chunks) == 2
    assert decoded.hot_index.norms[0] > 0.0
    assert "err-503" in decoded.hot_index.vocab_map

    # Import into fresh SQLiteStorage instance
    target = OfflineRag(storage=SQLiteStorage(":memory:"), embed=simple_embed)
    assert target.import_snapshot(snap_int8, replace=True) == 2
    hits = target.search("ERR-503", namespace="kb")
    assert hits[0].id == "p2"
    assert hits[0].vector_score > 0.0

    # Float32 export/import
    snap_f32 = rag.export_snapshot(quantization="float32")
    assert (snap_f32[5] & FLAG_INT8) == 0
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


def test_v2_snapshot_defensive_validation_and_integrity() -> None:
    rag = OfflineRag(embed=simple_embed)
    rag.add_documents([{"id": "t1", "text": "Verify SHA-256 integrity verification."}])
    snap = rag.export_snapshot()

    # Oversized snapshot rejection
    with pytest.raises(SnapshotError, match="max_snapshot_bytes"):
        decode_snapshot(snap, max_snapshot_bytes=len(snap) - 1)

    # Flip 1 bit in payload -> SnapshotIntegrityError
    tampered = bytearray(snap)
    tampered[-5] ^= 0x01
    with pytest.raises(SnapshotIntegrityError, match="SHA-256"):
        decode_snapshot(bytes(tampered))

    # Overlapping section directory entries
    overlapping = bytearray(snap)
    struct.pack_into("<I", overlapping, SNAPSHOT_HEADER_BYTES + 2 * 16 + 4, 160)
    with pytest.raises(SnapshotError, match="Overlapping"):
        decode_snapshot(bytes(overlapping))

    # Corrupt magic bytes
    bad_magic = bytearray(snap)
    bad_magic[0] = ord("X")
    with pytest.raises(SnapshotError, match="magic"):
        decode_snapshot(bytes(bad_magic))

    # Unsupported version
    bad_ver = bytearray(snap)
    bad_ver[4] = 0x01
    with pytest.raises(SnapshotError, match="version"):
        decode_snapshot(bytes(bad_ver))

    # Truncated buffer
    with pytest.raises(SnapshotError, match="truncated"):
        decode_snapshot(snap[:64])
