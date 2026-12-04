from __future__ import annotations

import math
from array import array
from typing import Sequence, Tuple


def quantize_int8(vec: Sequence[float]) -> Tuple[array, float]:
    """Symmetric Int8 scalar quantization mapping floats into [-127, 127].

    Returns (array('b'), scale). Reduces vector RAM by ~75% vs float32.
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
        # Match JS Math.round (round half toward +inf) for cross-language determinism
        q = int(math.floor(v * inv_scale + 0.5))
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


def cosine_similarity_int8(a: Sequence[int], b: Sequence[int]) -> float:
    """Cosine similarity directly on Int8 vectors (scale factors cancel out)."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} vs {len(b)}")
    dot = 0
    norm_a = 0
    norm_b = 0
    for av, bv in zip(a, b):
        dot += av * bv
        norm_a += av * av
        norm_b += bv * bv
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / math.sqrt(norm_a * norm_b)


def cosine_similarity_float32(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity on float vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} vs {len(b)}")
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for av, bv in zip(a, b):
        dot += av * bv
        norm_a += av * av
        norm_b += bv * bv
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / math.sqrt(norm_a * norm_b)
