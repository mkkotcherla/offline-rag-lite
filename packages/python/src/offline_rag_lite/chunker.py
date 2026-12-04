from __future__ import annotations

import re
from typing import List

DEFAULT_CHUNK_SIZE = 512
DEFAULT_OVERLAP = 64

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n{2,}")
_WHITESPACE_RE = re.compile(r"\s+")


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> List[str]:
    """Split text or Markdown into sentence- and paragraph-aware chunks without breaking words."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    units = _split_into_units(normalized, chunk_size)
    chunks: List[str] = []
    current = ""

    for unit in units:
        candidate = _join_units(current, unit) if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current.strip())

        tail = _extract_overlap_tail(current, overlap) if overlap > 0 and current else ""
        with_overlap = _join_units(tail, unit) if tail else unit

        if len(with_overlap) <= chunk_size:
            current = with_overlap
        else:
            current = unit

    if current.strip():
        chunks.append(current.strip())

    return chunks


def _join_units(a: str, b: str) -> str:
    if a.endswith("\n") or b.startswith("\n"):
        return a + b
    return f"{a} {b}"


def _split_into_units(text: str, max_len: int) -> List[str]:
    units: List[str] = []
    paragraphs = _PARAGRAPH_SPLIT_RE.split(text)

    for raw_para in paragraphs:
        para = raw_para.strip()
        if not para:
            continue
        if len(para) <= max_len:
            units.append(para)
            continue

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        for sentence in sentences:
            if len(sentence) <= max_len:
                units.append(sentence)
            else:
                units.extend(_split_by_words(sentence, max_len))

    return units


def _split_by_words(text: str, max_len: int) -> List[str]:
    words = [w for w in _WHITESPACE_RE.split(text) if w]
    segments: List[str] = []
    buf = ""

    for word in words:
        if not buf:
            buf = word
            continue
        if len(buf) + 1 + len(word) <= max_len:
            buf = f"{buf} {word}"
        else:
            segments.append(buf)
            buf = word

    if buf:
        segments.append(buf)
    return segments


def _extract_overlap_tail(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return text.strip()
    start = len(text) - overlap
    slice_text = text[start:]
    if start > 0 and text[start - 1].isspace():
        return slice_text.strip()
    match = re.search(r"\s", slice_text)
    if not match:
        return ""
    return slice_text[match.start() + 1 :].strip()
