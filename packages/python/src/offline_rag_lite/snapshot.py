from __future__ import annotations

import hashlib
import hmac
import json
import struct
from array import array
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .quantize import compute_float32_norm, compute_int8_norm, dequantize_int8, quantize_int8
from .types import ColdChunkRecord, StoredChunk

SNAPSHOT_MAGIC = b"ORAG"
SNAPSHOT_VERSION = 0x02
SNAPSHOT_HEADER_BYTES = 32
SNAPSHOT_SECTION_COUNT = 6
SNAPSHOT_SECTION_ENTRY_BYTES = 16
SNAPSHOT_DIRECTORY_BYTES = SNAPSHOT_SECTION_COUNT * SNAPSHOT_SECTION_ENTRY_BYTES  # 96
SNAPSHOT_PREFIX_BYTES = SNAPSHOT_HEADER_BYTES + SNAPSHOT_DIRECTORY_BYTES  # 128

FLAG_INT8 = 0x01
FLAG_HAS_BM25 = 0x02

SECTION_SHA256 = 0x01
SECTION_SCALES_NORMS = 0x02
SECTION_VECTOR_MATRIX = 0x03
SECTION_BM25_DICT = 0x04
SECTION_BM25_POSTINGS = 0x05
SECTION_COLD_METADATA = 0x06

DEFAULT_MAX_SNAPSHOT_BYTES = 100 * 1024 * 1024  # 100 MiB

# 32-byte header: magic(4s), version(B), flags(B), dims(H), chunk_count(I),
# section_count(H), reserved2(2s), payload_len(I), reserved12(12s)
_HEADER_STRUCT = struct.Struct("<4sBBHIH2sI12s")
_SECTION_ENTRY_STRUCT = struct.Struct("<IIII")


class SnapshotError(ValueError):
    """Raised when a .rag snapshot is malformed, unsupported, oversized, or truncated."""


class SnapshotIntegrityError(SnapshotError):
    """Raised when SHA-256 integrity verification against corruption fails on import."""


@dataclass
class SectionDirectoryEntry:
    section_type: int
    byte_offset: int
    byte_length: int
    element_count: int


@dataclass
class HotSnapshotIndex:
    version: int
    quantization: str
    dims: int
    chunk_count: int
    scales: array
    norms: array
    vectors_int8: Optional[array]
    vectors_float32: Optional[array]
    avg_doc_length: float
    vocab_map: Dict[str, int]
    doc_freqs: array
    doc_lengths: array
    posting_offsets: array
    chunk_indices: array
    term_freqs: array
    namespaces: List[str]
    chunk_namespace_ids: array
    chunk_ids: List[str]


@dataclass
class DecodedSnapshot:
    version: int
    quantization: str
    dims: int
    chunks: List[StoredChunk]
    hot_index: HotSnapshotIndex


def _align_to(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def encode_snapshot(chunks: Sequence[StoredChunk], quantization: str = "int8") -> bytes:
    """Encode chunks into the deterministic 7-section v2 `.rag` binary wire format.
    Produces byte-for-byte identical output to TypeScript's `encodeSnapshot()`.
    """
    if quantization not in ("int8", "float32"):
        raise SnapshotError(f"Unsupported quantization mode: {quantization}")

    is_int8 = quantization == "int8"
    n_chunks = len(chunks)

    # 1. Determine uniform embedding dimensionality d
    dims = 0
    for c in chunks:
        has_i8 = c.vector_int8 is not None and len(c.vector_int8) > 0
        has_f32 = c.vector_float32 is not None and len(c.vector_float32) > 0
        if not has_i8 and not has_f32:
            continue
        vec_len = len(c.vector_int8) if has_i8 else len(c.vector_float32)  # type: ignore[arg-type]
        if dims == 0:
            dims = vec_len
        elif dims != vec_len:
            raise SnapshotError(f"Inconsistent vector dimensions: expected {dims}, got {vec_len}")
    if dims > 0xFFFF:
        raise SnapshotError(f"Embedding dimensions {dims} exceed uint16 maximum (65535)")

    # 2. Prepare Section 0x02 (scales + norms) and Section 0x03 (vector matrix)
    scales = array("f", [0.0]) * n_chunks
    norms = array("f", [0.0]) * n_chunks
    matrix_int8 = array("b", [0]) * (n_chunks * dims) if is_int8 else None
    matrix_f32 = array("f", [0.0]) * (n_chunks * dims) if not is_int8 else None

    for i, c in enumerate(chunks):
        has_i8 = c.vector_int8 is not None and len(c.vector_int8) > 0
        has_f32 = c.vector_float32 is not None and len(c.vector_float32) > 0
        if not has_i8 and not has_f32:
            continue

        base = i * dims
        if is_int8:
            if has_i8:
                vec_i8 = c.vector_int8  # type: ignore[assignment]
                matrix_int8[base : base + dims] = vec_i8  # type: ignore[index]
                scales[i] = float(c.vector_scale)
                norms[i] = float(c.vector_norm) if c.vector_norm > 0.0 else compute_int8_norm(vec_i8)  # type: ignore[arg-type]
            else:
                q_vec, scale = quantize_int8(c.vector_float32)  # type: ignore[arg-type]
                matrix_int8[base : base + dims] = q_vec  # type: ignore[index]
                scales[i] = float(scale)
                norms[i] = compute_int8_norm(q_vec)
        else:
            if has_f32:
                f32_vec = c.vector_float32  # type: ignore[assignment]
            else:
                f32_vec = dequantize_int8(c.vector_int8, float(c.vector_scale))  # type: ignore[arg-type]
            matrix_f32[base : base + dims] = f32_vec  # type: ignore[index]
            scales[i] = 1.0
            norms[i] = compute_float32_norm(f32_vec)  # type: ignore[arg-type]

    # 3. Build Precompiled BM25 Dictionary (Section 0x04) & Posting Lists (Section 0x05)
    doc_lengths = array("H", [0]) * n_chunks
    total_tokens = 0
    postings_map: Dict[str, List[Tuple[int, int]]] = {}

    for i, c in enumerate(chunks):
        tokens = c.bm25_tokens
        dl = min(len(tokens), 0xFFFF)
        doc_lengths[i] = dl
        total_tokens += dl

        tf_map: Dict[str, int] = {}
        for tok in tokens:
            tf_map[tok] = tf_map.get(tok, 0) + 1
        for term, freq in tf_map.items():
            postings_map.setdefault(term, []).append((i, min(freq, 0xFFFF)))

    avg_doc_length = (total_tokens / n_chunks) if n_chunks > 0 else 0.0

    # Sort vocabulary deterministically by UTF-8 bytes
    sorted_terms: List[Tuple[str, bytes]] = sorted(
        ((t, t.encode("utf-8")) for t in postings_map.keys()),
        key=lambda item: item[1],
    )
    vocab_size = len(sorted_terms)
    total_postings = sum(len(postings_map[t]) for t, _ in sorted_terms)

    # Serialize Section 0x04
    sec04 = bytearray()
    sec04.extend(struct.pack("<dI", avg_doc_length, vocab_size))
    term_offsets = array("I")
    doc_freqs = array("I")
    term_bytes_buf = bytearray()
    cur_term_off = 0
    for term, t_bytes in sorted_terms:
        term_offsets.append(cur_term_off)
        doc_freqs.append(len(postings_map[term]))
        term_bytes_buf.extend(t_bytes)
        cur_term_off += len(t_bytes)
    term_offsets.append(cur_term_off)

    sec04.extend(struct.pack(f"<{vocab_size + 1}I", *term_offsets))
    if vocab_size > 0:
        sec04.extend(struct.pack(f"<{vocab_size}I", *doc_freqs))
    sec04.extend(term_bytes_buf)

    # Serialize Section 0x05
    sec05 = bytearray()
    if n_chunks > 0:
        sec05.extend(struct.pack(f"<{n_chunks}H", *doc_lengths))
    if (n_chunks * 2) % 4 != 0:
        sec05.extend(b"\x00\x00")

    posting_offsets = array("I")
    chunk_indices = array("I")
    term_freqs = array("H")
    cur_post = 0
    for term, _ in sorted_terms:
        posting_offsets.append(cur_post)
        for c_idx, tf in postings_map[term]:
            chunk_indices.append(c_idx)
            term_freqs.append(tf)
            cur_post += 1
    posting_offsets.append(cur_post)

    sec05.extend(struct.pack(f"<{vocab_size + 1}I", *posting_offsets))
    if total_postings > 0:
        sec05.extend(struct.pack(f"<{total_postings}I", *chunk_indices))
        sec05.extend(struct.pack(f"<{total_postings}H", *term_freqs))

    # 4. Serialize Section 0x06 (Cold Metadata & Independently Addressable Text Blocks)
    sorted_ns = sorted(
        ((ns, ns.encode("utf-8")) for ns in {c.namespace for c in chunks}),
        key=lambda item: item[1],
    )
    ns_to_id = {ns: idx for idx, (ns, _) in enumerate(sorted_ns)}

    sec06 = bytearray()
    sec06.extend(struct.pack("<I", len(sorted_ns)))
    for _, ns_bytes in sorted_ns:
        sec06.extend(struct.pack("<H", len(ns_bytes)))
        sec06.extend(ns_bytes)
    ns_pad = _align_to(len(sec06), 4) - len(sec06)
    if ns_pad:
        sec06.extend(b"\x00" * ns_pad)

    if n_chunks > 0:
        sec06.extend(struct.pack(f"<{n_chunks}H", *(ns_to_id[c.namespace] for c in chunks)))
    if (n_chunks * 2) % 4 != 0:
        sec06.extend(b"\x00\x00")

    record_offsets = array("I")
    records_buf = bytearray()
    rec_off = 0
    for c in chunks:
        id_b = c.id.encode("utf-8")
        if len(id_b) > 0xFFFF:
            raise SnapshotError(f"Chunk ID byte length exceeds uint16 max: {c.id}")
        text_b = c.text.encode("utf-8")
        meta_b = json.dumps(
            c.metadata if isinstance(c.metadata, dict) else {},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        record_offsets.append(rec_off)
        records_buf.extend(struct.pack("<HII", len(id_b), len(text_b), len(meta_b)))
        records_buf.extend(id_b)
        records_buf.extend(text_b)
        records_buf.extend(meta_b)
        rec_off += 10 + len(id_b) + len(text_b) + len(meta_b)
    record_offsets.append(rec_off)

    sec06.extend(struct.pack(f"<{n_chunks + 1}I", *record_offsets))
    sec06.extend(records_buf)

    # 5. Compute deterministic aligned section offsets
    sec01_offset = SNAPSHOT_PREFIX_BYTES  # 128
    sec01_len = 32

    sec02_offset = sec01_offset + sec01_len  # 160 (8-byte aligned)
    sec02_len = n_chunks * 8

    sec03_offset = _align_to(sec02_offset + sec02_len, 8)
    sec03_len = n_chunks * dims if is_int8 else n_chunks * dims * 4

    sec04_offset = _align_to(sec03_offset + sec03_len, 8)
    sec04_len = len(sec04)

    sec05_offset = _align_to(sec04_offset + sec04_len, 4)
    sec05_len = len(sec05)

    sec06_offset = _align_to(sec05_offset + sec05_len, 4)
    sec06_len = len(sec06)

    total_bytes = sec06_offset + sec06_len

    # Assemble payload sections 0x02..0x06
    body = bytearray(total_bytes - sec02_offset)

    # Section 0x02
    if n_chunks > 0:
        scales_bytes = struct.pack(f"<{n_chunks}f", *scales)
        norms_bytes = struct.pack(f"<{n_chunks}f", *norms)
        body[0 : n_chunks * 4] = scales_bytes
        body[n_chunks * 4 : n_chunks * 8] = norms_bytes

    # Section 0x03
    rel03 = sec03_offset - sec02_offset
    if sec03_len > 0:
        if is_int8:
            body[rel03 : rel03 + sec03_len] = matrix_int8.tobytes()  # type: ignore[union-attr]
        else:
            body[rel03 : rel03 + sec03_len] = struct.pack(f"<{n_chunks * dims}f", *matrix_f32)  # type: ignore[arg-type]

    # Sections 0x04, 0x05, 0x06
    rel04 = sec04_offset - sec02_offset
    body[rel04 : rel04 + sec04_len] = sec04
    rel05 = sec05_offset - sec02_offset
    body[rel05 : rel05 + sec05_len] = sec05
    rel06 = sec06_offset - sec02_offset
    body[rel06 : rel06 + sec06_len] = sec06

    # Section 0x01: SHA-256 over sections 0x02..0x06
    digest = hashlib.sha256(body).digest()

    flags = (FLAG_INT8 if is_int8 else 0) | FLAG_HAS_BM25
    header = _HEADER_STRUCT.pack(
        SNAPSHOT_MAGIC,
        SNAPSHOT_VERSION,
        flags,
        dims,
        n_chunks,
        SNAPSHOT_SECTION_COUNT,
        b"\x00\x00",
        total_bytes - SNAPSHOT_PREFIX_BYTES,
        b"\x00" * 12,
    )

    directory = bytearray()
    for s_type, s_off, s_len, s_cnt in (
        (SECTION_SHA256, sec01_offset, sec01_len, 1),
        (SECTION_SCALES_NORMS, sec02_offset, sec02_len, n_chunks),
        (SECTION_VECTOR_MATRIX, sec03_offset, sec03_len, n_chunks * dims),
        (SECTION_BM25_DICT, sec04_offset, sec04_len, vocab_size),
        (SECTION_BM25_POSTINGS, sec05_offset, sec05_len, total_postings),
        (SECTION_COLD_METADATA, sec06_offset, sec06_len, n_chunks),
    ):
        directory.extend(_SECTION_ENTRY_STRUCT.pack(s_type, s_off, s_len, s_cnt))

    return header + bytes(directory) + digest + bytes(body)


def _validate_envelope(
    buf: memoryview,
    max_snapshot_bytes: int,
) -> Tuple[int, str, int, int, Dict[int, SectionDirectoryEntry], bytes, int, int]:
    if len(buf) > max_snapshot_bytes:
        raise SnapshotError(
            f"Snapshot size ({len(buf)} bytes) exceeds max_snapshot_bytes limit ({max_snapshot_bytes} bytes)"
        )
    if len(buf) < SNAPSHOT_PREFIX_BYTES:
        raise SnapshotError("Snapshot truncated: smaller than 128-byte header + section directory")

    magic, version, flags, dims, chunk_count, section_count, _res2, payload_len, _res12 = (
        _HEADER_STRUCT.unpack_from(buf, 0)
    )
    if magic != SNAPSHOT_MAGIC:
        raise SnapshotError(f'Invalid snapshot magic bytes: expected b"ORAG", got {magic!r}')
    if version != SNAPSHOT_VERSION:
        raise SnapshotError(f"Unsupported snapshot protocol version: 0x{version:02x} (expected 0x02)")
    if section_count != SNAPSHOT_SECTION_COUNT:
        raise SnapshotError(
            f"Invalid section directory count: expected {SNAPSHOT_SECTION_COUNT}, got {section_count}"
        )
    if SNAPSHOT_PREFIX_BYTES + payload_len != len(buf):
        raise SnapshotError(
            f"Snapshot payload length mismatch: header declares {payload_len} bytes, actual {len(buf) - SNAPSHOT_PREFIX_BYTES}"
        )

    sections: Dict[int, SectionDirectoryEntry] = {}
    ordered: List[SectionDirectoryEntry] = []
    dir_off = SNAPSHOT_HEADER_BYTES
    for _ in range(section_count):
        s_type, s_off, s_len, s_cnt = _SECTION_ENTRY_STRUCT.unpack_from(buf, dir_off)
        dir_off += SNAPSHOT_SECTION_ENTRY_BYTES
        if s_type in sections:
            raise SnapshotError(f"Duplicate section type 0x{s_type:02x}")
        if s_off < SNAPSHOT_PREFIX_BYTES or s_off + s_len > len(buf):
            raise SnapshotError(
                f"Section 0x{s_type:02x} out of bounds ({s_off}..{s_off + s_len} vs {len(buf)})"
            )
        entry = SectionDirectoryEntry(s_type, s_off, s_len, s_cnt)
        sections[s_type] = entry
        ordered.append(entry)

    for req in range(SECTION_SHA256, SECTION_COLD_METADATA + 1):
        if req not in sections:
            raise SnapshotError(f"Missing required section 0x{req:02x}")

    ordered.sort(key=lambda e: e.byte_offset)
    for i in range(1, len(ordered)):
        if ordered[i - 1].byte_offset + ordered[i - 1].byte_length > ordered[i].byte_offset:
            raise SnapshotError(
                f"Overlapping sections 0x{ordered[i - 1].section_type:02x} and 0x{ordered[i].section_type:02x}"
            )

    is_int8 = (flags & FLAG_INT8) != 0
    sec01 = sections[SECTION_SHA256]
    sec02 = sections[SECTION_SCALES_NORMS]
    sec03 = sections[SECTION_VECTOR_MATRIX]
    sec06 = sections[SECTION_COLD_METADATA]

    if sec01.byte_length != 32:
        raise SnapshotError(f"Invalid SHA-256 section length: expected 32, got {sec01.byte_length}")
    if sec02.byte_length != chunk_count * 8:
        raise SnapshotError(
            f"Invalid Section 0x02 length: expected {chunk_count * 8}, got {sec02.byte_length}"
        )
    expected_sec03 = chunk_count * dims if is_int8 else chunk_count * dims * 4
    if sec03.byte_length != expected_sec03:
        raise SnapshotError(
            f"Invalid Section 0x03 length: expected {expected_sec03}, got {sec03.byte_length}"
        )
    if sec03.byte_offset % 8 != 0:
        raise SnapshotError(f"Section 0x03 vector matrix is not 8-byte aligned (offset {sec03.byte_offset})")

    expected_digest = bytes(buf[sec01.byte_offset : sec01.byte_offset + 32])
    quantization = "int8" if is_int8 else "float32"
    return (
        version,
        quantization,
        dims,
        chunk_count,
        sections,
        expected_digest,
        sec02.byte_offset,
        sec06.byte_offset + sec06.byte_length,
    )


def decode_snapshot(
    data: bytes | bytearray | memoryview,
    max_snapshot_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
) -> DecodedSnapshot:
    """Decode and strictly verify a v2 `.rag` binary snapshot.
    Validates bounds, non-overlapping sections, and SHA-256 integrity before allocating buffers.
    """
    buf = memoryview(data)
    (
        version,
        quantization,
        dims,
        n_chunks,
        sections,
        expected_digest,
        span_start,
        span_end,
    ) = _validate_envelope(buf, max_snapshot_bytes)

    actual_digest = hashlib.sha256(buf[span_start:span_end]).digest()
    if not hmac.compare_digest(expected_digest, actual_digest):
        raise SnapshotIntegrityError(
            "Snapshot integrity verification failed: SHA-256 digest mismatch"
        )

    # Section 0x02: scales + norms
    sec02 = sections[SECTION_SCALES_NORMS]
    scales = array("f")
    norms = array("f")
    if n_chunks > 0:
        scales.extend(struct.unpack_from(f"<{n_chunks}f", buf, sec02.byte_offset))
        norms.extend(struct.unpack_from(f"<{n_chunks}f", buf, sec02.byte_offset + n_chunks * 4))

    # Section 0x03: vector matrix
    sec03 = sections[SECTION_VECTOR_MATRIX]
    vectors_int8: Optional[array] = None
    vectors_f32: Optional[array] = None
    if quantization == "int8":
        vectors_int8 = array("b")
        if sec03.byte_length > 0:
            vectors_int8.frombytes(bytes(buf[sec03.byte_offset : sec03.byte_offset + sec03.byte_length]))
    else:
        vectors_f32 = array("f")
        if n_chunks * dims > 0:
            vectors_f32.extend(struct.unpack_from(f"<{n_chunks * dims}f", buf, sec03.byte_offset))

    # Section 0x04: BM25 Dictionary
    sec04 = sections[SECTION_BM25_DICT]
    if sec04.byte_length < 16:
        raise SnapshotError("Section 0x04 BM25 dictionary truncated")
    avg_doc_length, vocab_size = struct.unpack_from("<dI", buf, sec04.byte_offset)
    term_offsets_start = sec04.byte_offset + 12
    doc_freqs_start = term_offsets_start + (vocab_size + 1) * 4
    term_bytes_start = doc_freqs_start + vocab_size * 4
    if term_bytes_start > sec04.byte_offset + sec04.byte_length:
        raise SnapshotError("Section 0x04 BM25 dictionary table out of bounds")

    term_offsets = struct.unpack_from(f"<{vocab_size + 1}I", buf, term_offsets_start)
    doc_freqs = array("I")
    if vocab_size > 0:
        doc_freqs.extend(struct.unpack_from(f"<{vocab_size}I", buf, doc_freqs_start))
    vocab_map: Dict[str, int] = {}
    for i in range(vocab_size):
        t_start = term_bytes_start + term_offsets[i]
        t_end = term_bytes_start + term_offsets[i + 1]
        vocab_map[bytes(buf[t_start:t_end]).decode("utf-8")] = i

    # Section 0x05: BM25 Postings
    sec05 = sections[SECTION_BM25_POSTINGS]
    doc_lengths = array("H")
    if n_chunks > 0:
        doc_lengths.extend(struct.unpack_from(f"<{n_chunks}H", buf, sec05.byte_offset))
    doc_len_bytes = n_chunks * 2
    doc_len_pad = 0 if doc_len_bytes % 4 == 0 else 2
    post_offsets_start = sec05.byte_offset + doc_len_bytes + doc_len_pad
    total_postings = sec05.element_count
    chunk_idx_start = post_offsets_start + (vocab_size + 1) * 4
    term_freq_start = chunk_idx_start + total_postings * 4
    if term_freq_start + total_postings * 2 != sec05.byte_offset + sec05.byte_length:
        raise SnapshotError("Section 0x05 BM25 postings length mismatch")

    posting_offsets = array("I", struct.unpack_from(f"<{vocab_size + 1}I", buf, post_offsets_start))
    chunk_indices = array("I")
    term_freqs = array("H")
    if total_postings > 0:
        chunk_indices.extend(struct.unpack_from(f"<{total_postings}I", buf, chunk_idx_start))
        term_freqs.extend(struct.unpack_from(f"<{total_postings}H", buf, term_freq_start))

    # Section 0x06: Cold Metadata & Text
    sec06 = sections[SECTION_COLD_METADATA]
    base = sec06.byte_offset
    (ns_count,) = struct.unpack_from("<I", buf, base)
    namespaces: List[str] = []
    ns_off = 4
    for _ in range(ns_count):
        (ns_len,) = struct.unpack_from("<H", buf, base + ns_off)
        ns_off += 2
        namespaces.append(bytes(buf[base + ns_off : base + ns_off + ns_len]).decode("utf-8"))
        ns_off += ns_len
    ns_table_padded = _align_to(ns_off, 4)

    chunk_ns_ids = array("H")
    if n_chunks > 0:
        chunk_ns_ids.extend(struct.unpack_from(f"<{n_chunks}H", buf, base + ns_table_padded))
    ns_ids_pad = 0 if (n_chunks * 2) % 4 == 0 else 2
    rec_offsets_start = base + ns_table_padded + n_chunks * 2 + ns_ids_pad
    rec_data_start = rec_offsets_start + (n_chunks + 1) * 4
    rec_offsets = struct.unpack_from(f"<{n_chunks + 1}I", buf, rec_offsets_start)

    # Reconstruct per-chunk tokens for StoredChunk compatibility
    chunk_tokens: List[List[str]] = [[] for _ in range(n_chunks)]
    for term, term_id in vocab_map.items():
        p_start = posting_offsets[term_id]
        p_end = posting_offsets[term_id + 1]
        for p in range(p_start, p_end):
            c_idx = chunk_indices[p]
            tf = term_freqs[p]
            chunk_tokens[c_idx].extend([term] * tf)

    chunk_ids: List[str] = []
    chunks: List[StoredChunk] = []
    for i in range(n_chunks):
        rec_start = rec_data_start + rec_offsets[i]
        id_len, text_len, meta_len = struct.unpack_from("<HII", buf, rec_start)
        pos = rec_start + 10
        cid = bytes(buf[pos : pos + id_len]).decode("utf-8")
        pos += id_len
        text = bytes(buf[pos : pos + text_len]).decode("utf-8")
        pos += text_len
        meta_str = bytes(buf[pos : pos + meta_len]).decode("utf-8")
        metadata = json.loads(meta_str) if meta_str else {}
        ns = namespaces[chunk_ns_ids[i]]
        chunk_ids.append(cid)

        chunk = StoredChunk(
            id=cid,
            namespace=ns,
            text=text,
            metadata=metadata if isinstance(metadata, dict) else {},
            bm25_tokens=chunk_tokens[i],
        )
        if dims > 0 and (norms[i] > 0.0 or scales[i] > 0.0):
            if quantization == "int8" and vectors_int8 is not None:
                chunk.vector_int8 = array("b", vectors_int8[i * dims : (i + 1) * dims])
                chunk.vector_scale = float(scales[i])
                chunk.vector_norm = float(norms[i])
            elif quantization == "float32" and vectors_f32 is not None:
                chunk.vector_float32 = array("f", vectors_f32[i * dims : (i + 1) * dims])
                chunk.vector_scale = 1.0
                chunk.vector_norm = float(norms[i])
        chunks.append(chunk)

    hot = HotSnapshotIndex(
        version=version,
        quantization=quantization,
        dims=dims,
        chunk_count=n_chunks,
        scales=scales,
        norms=norms,
        vectors_int8=vectors_int8,
        vectors_float32=vectors_f32,
        avg_doc_length=avg_doc_length,
        vocab_map=vocab_map,
        doc_freqs=doc_freqs,
        doc_lengths=doc_lengths,
        posting_offsets=posting_offsets,
        chunk_indices=chunk_indices,
        term_freqs=term_freqs,
        namespaces=namespaces,
        chunk_namespace_ids=chunk_ns_ids,
        chunk_ids=chunk_ids,
    )

    return DecodedSnapshot(
        version=version,
        quantization=quantization,
        dims=dims,
        chunks=chunks,
        hot_index=hot,
    )
