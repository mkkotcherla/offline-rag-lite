from __future__ import annotations

import math
from array import array
from typing import Optional, Sequence, Tuple


def round_half_away_from_zero(x: float) -> int:
    """Deterministic round-half-away-from-zero matching JS
    `Math.sign(x) * Math.floor(Math.abs(x) + 0.5)` for byte-for-byte cross-runtime parity.
    """
    if x == 0.0:
        return 0
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


def compute_int8_norm(vec: Sequence[int]) -> float:
    """Compute exact L2 norm of a quantized Int8 vector: sqrt(sum(q_j^2))."""
    sum_sq = 0
    for v in vec:
        sum_sq += v * v
    return math.sqrt(sum_sq)


def compute_float32_norm(vec: Sequence[float]) -> float:
    """Compute L2 norm of a float vector."""
    sum_sq = 0.0
    for v in vec:
        sum_sq += v * v
    return math.sqrt(sum_sq)


def quantize_int8(vec: Sequence[float]) -> Tuple[array, float]:
    """Symmetric Int8 scalar quantization mapping floats into [-127, 127]
    using round-half-away-from-zero for exact Python <-> TypeScript byte parity.

    Returns (array('b'), scale). Reduces vector matrix memory by ~75% vs float32.
    """
    n = len(vec)
    out = array("b", [0]) * n
    if n == 0:
        return out, 0.0

    max_abs = 0.0
    for v in vec:
        av = abs(v)
        if av > max_abs:
            max_abs = av

    if max_abs == 0.0:
        return out, 0.0

    scale = max_abs / 127.0
    inv_scale = 127.0 / max_abs
    for i, v in enumerate(vec):
        q = round_half_away_from_zero(v * inv_scale)
        if q > 127:
            q = 127
        elif q < -127:
            q = -127
        out[i] = q

    return out, scale


def dequantize_int8(vec: Sequence[int], scale: float) -> array:
    """Reconstruct approximate float32 vector from Int8 values and scale factor."""
    return array("f", (v * scale for v in vec))


def dot_product_int8(
    a: Sequence[int],
    scale_a: float,
    b: Sequence[int],
    scale_b: float,
) -> float:
    """Approximate dot product of two Int8 quantized vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} vs {len(b)}")
    dot = 0
    for av, bv in zip(a, b):
        dot += av * bv
    return dot * scale_a * scale_b


def cosine_similarity_int8(
    a: Sequence[int],
    b: Sequence[int],
    norm_a: Optional[float] = None,
    norm_b: Optional[float] = None,
) -> float:
    """Exact quantized cosine similarity using optional precomputed integer L2 norms:
        S_cos(i) = sum(q_u[j] * q_i[j]) / (||q_u||_2 * ||q_i||_2)
    Handles zero-norm vectors safely without NaN.
    """
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} vs {len(b)}")

    if norm_a is not None and norm_b is not None:
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        dot = 0
        for av, bv in zip(a, b):
            dot += av * bv
        return dot / (norm_a * norm_b)

    dot = 0
    sum_sq_a = 0
    sum_sq_b = 0
    for av, bv in zip(a, b):
        dot += av * bv
        sum_sq_a += av * av
        sum_sq_b += bv * bv
    if sum_sq_a == 0 or sum_sq_b == 0:
        return 0.0
    return dot / math.sqrt(sum_sq_a * sum_sq_b)


def cosine_similarity_float32(
    a: Sequence[float],
    b: Sequence[float],
    norm_a: Optional[float] = None,
    norm_b: Optional[float] = None,
) -> float:
    """Cosine similarity on float vectors (with optional precomputed norms)."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} vs {len(b)}")

    if norm_a is not None and norm_b is not None:
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        dot = 0.0
        for av, bv in zip(a, b):
            dot += av * bv
        return dot / (norm_a * norm_b)

    dot = 0.0
    sum_sq_a = 0.0
    sum_sq_b = 0.0
    for av, bv in zip(a, b):
        dot += av * bv
        sum_sq_a += av * av
        sum_sq_b += bv * bv
    if sum_sq_a == 0.0 or sum_sq_b == 0.0:
        return 0.0
    return dot / math.sqrt(sum_sq_a * sum_sq_b)
