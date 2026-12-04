from __future__ import annotations

import hashlib
import hmac
import json
import struct
from array import array
from dataclasses import dataclass
from typing import List, Sequence

from .quantize import dequantize_int8, quantize_int8
from .types import StoredChunk

SNAPSHOT_MAGIC = b"ORAG"
SNAPSHOT_VERSION = 0x01
SNAPSHOT_HEADER_BYTES = 44

QUANT_FLOAT32 = 0
QUANT_INT8 = 1

_HEADER_STRUCT = struct.Struct("<4sBBHI32s")


class SnapshotError(ValueError):
    """Raised when a .rag snapshot is invalid, corrupted, or fails SHA-256 verification."""


@dataclass
class DecodedSnapshot:
    version: int
    quantization: str
    dims: int
    chunks: List[StoredChunk]


def encode_snapshot(chunks: Sequence[StoredChunk], quantization: str = "int8") -> bytes:
    """Encode chunks into the cross-platform portable `.rag` v1 binary format."""
    if quantization not in ("int8", "float32"):
        raise SnapshotError(f"Unsupported quantization mode: {quantization}")
    quant_byte = QUANT_INT8 if quantization == "int8" else QUANT_FLOAT32
    chunk_count = len(chunks)

    dims = 0
    presence_mask = bytearray(chunk_count)
    prepared_int8: List[tuple[array, float]] = []
    prepared_float32: List[array] = []

    for i, chunk in enumerate(chunks):
        has_int8 = chunk.vector_int8 is not None and len(chunk.vector_int8) > 0
        has_float32 = chunk.vector_float32 is not None and len(chunk.vector_float32) > 0
        if not has_int8 and not has_float32:
            presence_mask[i] = 0
            continue

        vec_len = len(chunk.vector_int8) if has_int8 else len(chunk.vector_float32)  # type: ignore[arg-type]
        if dims == 0:
            dims = vec_len
        elif dims != vec_len:
            raise SnapshotError(
                f"Inconsistent vector dimensions in snapshot: expected {dims}, got {vec_len}"
            )

        if dims > 0xFFFF:
            raise SnapshotError(f"Embedding dimensions {dims} exceed uint16 maximum (65535)")

        presence_mask[i] = 1
        if quant_byte == QUANT_INT8:
            if has_int8:
                prepared_int8.append((chunk.vector_int8, float(chunk.vector_scale)))  # type: ignore[arg-type]
            else:
                q_vec, scale = quantize_int8(chunk.vector_float32)  # type: ignore[arg-type]
                prepared_int8.append((q_vec, scale))
        else:
            if has_float32:
                prepared_float32.append(chunk.vector_float32)  # type: ignore[arg-type]
            else:
                prepared_float32.append(
                    dequantize_int8(chunk.vector_int8, float(chunk.vector_scale))  # type: ignore[arg-type]
                )

    meta_list = [
        {
            "id": c.id,
            "namespace": c.namespace,
            "text": c.text,
            "metadata": c.metadata,
            "bm25Tokens": c.bm25_tokens,
        }
        for c in chunks
    ]
    meta_bytes = json.dumps(meta_list, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    payload = bytearray()
    payload.extend(presence_mask)

    if quant_byte == QUANT_INT8:
        for vec, _ in prepared_int8:
            payload.extend(vec.tobytes())
        for _, scale in prepared_int8:
            payload.extend(struct.pack("<f", scale))
    else:
        for vec in prepared_float32:
            payload.extend(struct.pack(f"<{dims}f", *vec))

    payload.extend(struct.pack("<I", len(meta_bytes)))
    payload.extend(meta_bytes)

    digest = hashlib.sha256(payload).digest()
    header = _HEADER_STRUCT.pack(
        SNAPSHOT_MAGIC,
        SNAPSHOT_VERSION,
        quant_byte,
        dims,
        chunk_count,
        digest,
    )
    return header + bytes(payload)


def decode_snapshot(data: bytes | bytearray | memoryview) -> DecodedSnapshot:
    """Decode and verify a `.rag` v1 binary snapshot (including SHA-256 integrity check)."""
    buf = memoryview(data)
    if len(buf) < SNAPSHOT_HEADER_BYTES:
        raise SnapshotError("Snapshot truncated: smaller than 44-byte header")

    magic, version, quant_byte, dims, chunk_count, expected_digest = _HEADER_STRUCT.unpack_from(
        buf, 0
    )

    if magic != SNAPSHOT_MAGIC:
        raise SnapshotError(f'Invalid snapshot magic bytes: expected b"ORAG", got {magic!r}')
    if version != SNAPSHOT_VERSION:
        raise SnapshotError(f"Unsupported snapshot version: {version}")
    if quant_byte not in (QUANT_FLOAT32, QUANT_INT8):
        raise SnapshotError(f"Invalid quantization mode byte: {quant_byte}")

    quantization = "int8" if quant_byte == QUANT_INT8 else "float32"
    payload = buf[SNAPSHOT_HEADER_BYTES:]

    actual_digest = hashlib.sha256(payload).digest()
    if not hmac.compare_digest(expected_digest, actual_digest):
        raise SnapshotError("Snapshot integrity check failed: SHA-256 checksum mismatch")

    offset = SNAPSHOT_HEADER_BYTES
    if offset + chunk_count > len(buf):
        raise SnapshotError("Snapshot truncated while reading vector presence mask")

    presence_mask = bytes(buf[offset : offset + chunk_count])
    offset += chunk_count

    vector_count = 0
    for i, flag in enumerate(presence_mask):
        if flag not in (0, 1):
            raise SnapshotError(f"Invalid presence mask value {flag} at chunk {i}")
        vector_count += flag

    vector_bytes_len = (
        vector_count * dims if quant_byte == QUANT_INT8 else vector_count * dims * 4
    )
    scales_bytes_len = vector_count * 4 if quant_byte == QUANT_INT8 else 0

    if offset + vector_bytes_len + scales_bytes_len + 4 > len(buf):
        raise SnapshotError("Snapshot truncated while reading vector matrix")

    int8_vectors: List[array] = []
    int8_scales: List[float] = []
    float32_vectors: List[array] = []

    if quant_byte == QUANT_INT8:
        for _ in range(vector_count):
            vec = array("b")
            vec.frombytes(bytes(buf[offset : offset + dims]))
            int8_vectors.append(vec)
            offset += dims
        for _ in range(vector_count):
            (scale,) = struct.unpack_from("<f", buf, offset)
            int8_scales.append(scale)
            offset += 4
    else:
        fmt = f"<{dims}f"
        step = dims * 4
        for _ in range(vector_count):
            values = struct.unpack_from(fmt, buf, offset)
            float32_vectors.append(array("f", values))
            offset += step

    (meta_byte_len,) = struct.unpack_from("<I", buf, offset)
    offset += 4

    if offset + meta_byte_len != len(buf):
        raise SnapshotError(
            f"Snapshot length mismatch: metadata claims {meta_byte_len} bytes, remaining {len(buf) - offset}"
        )

    try:
        meta_list = json.loads(bytes(buf[offset : offset + meta_byte_len]).decode("utf-8"))
    except Exception as exc:
        raise SnapshotError(f"Failed to parse snapshot metadata JSON: {exc}") from exc

    if not isinstance(meta_list, list) or len(meta_list) != chunk_count:
        raise SnapshotError("Snapshot metadata array length does not match header chunk count")

    chunks: List[StoredChunk] = []
    vec_idx = 0
    for i, meta in enumerate(meta_list):
        has_vec = presence_mask[i] == 1
        chunk = StoredChunk(
            id=str(meta["id"]),
            namespace=str(meta.get("namespace", "default")),
            text=str(meta["text"]),
            metadata=meta.get("metadata") if isinstance(meta.get("metadata"), dict) else {},
            bm25_tokens=[str(t) for t in meta.get("bm25Tokens", [])],
        )
        if has_vec:
            if quant_byte == QUANT_INT8:
                chunk.vector_int8 = int8_vectors[vec_idx]
                chunk.vector_scale = int8_scales[vec_idx]
            else:
                chunk.vector_float32 = float32_vectors[vec_idx]
            vec_idx += 1
        chunks.append(chunk)

    return DecodedSnapshot(
        version=version,
        quantization=quantization,
        dims=dims,
        chunks=chunks,
    )
