from __future__ import annotations

import math
import re
from typing import Callable, List, Optional, Sequence

from .types import ChatContextResult, SearchResult

DEFAULT_MAX_TOKENS = 1500
DEFAULT_SEPARATOR = "\n\n---\n\n"
DEFAULT_TAG_NAME = "retrieved_context"

_WS_RE = re.compile(r"\s+")


def _default_estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def _normalize_for_dedup(text: str) -> str:
    return _WS_RE.sub(" ", text.lower()).strip()


def _is_duplicate_or_heavily_overlapping(candidate: str, existing: Sequence[str]) -> bool:
    norm_cand = _normalize_for_dedup(candidate)
    if not norm_cand:
        return True

    cand_words = set(norm_cand.split(" "))
    for prev in existing:
        norm_prev = _normalize_for_dedup(prev)
        if norm_cand == norm_prev or norm_cand in norm_prev:
            return True
        prev_words = set(norm_prev.split(" "))
        union = len(cand_words | prev_words)
        if union > 0 and (len(cand_words & prev_words) / union) >= 0.85:
            return True
    return False


def _trim_leading_overlap(
    text: str, previous_texts: Sequence[str], min_overlap_chars: int = 24
) -> str:
    for prev in previous_texts:
        max_check = min(len(prev), len(text), 256)
        for overlap_len in range(max_check, min_overlap_chars - 1, -1):
            if prev.endswith(text[:overlap_len]):
                trimmed = text[overlap_len:].lstrip()
                if trimmed:
                    return trimmed
    return text


def _sanitize_boundary_tag(text: str, tag_name: str) -> str:
    """Escape closing delimiter tags to preserve structural framing (not a complete prompt-injection defense)."""
    pattern = re.compile(rf"</{re.escape(tag_name)}>", re.IGNORECASE)
    return pattern.sub(f"<\\/{tag_name}>", text)


def build_chat_context(
    results: Sequence[SearchResult],
    max_tokens: int = DEFAULT_MAX_TOKENS,
    estimate_tokens: Optional[Callable[[str], int]] = None,
    separator: str = DEFAULT_SEPARATOR,
    tag_name: str = DEFAULT_TAG_NAME,
) -> ChatContextResult:
    """Select top-K chunks within a token budget, deduplicate overlaps, and wrap in structural context delimiters."""
    estimator = estimate_tokens or _default_estimate_tokens
    open_tag = f"<{tag_name}>"
    close_tag = f"</{tag_name}>"
    wrapper_tokens = estimator(f"{open_tag}\n\n{close_tag}")
    sep_tokens = estimator(separator)

    selected: List[SearchResult] = []
    selected_texts: List[str] = []
    used_tokens = wrapper_tokens
    truncated = False

    for result in results:
        safe_raw = _sanitize_boundary_tag(result.text, tag_name)
        if _is_duplicate_or_heavily_overlapping(safe_raw, selected_texts):
            continue

        safe_text = _trim_leading_overlap(safe_raw, selected_texts)
        chunk_tokens = estimator(safe_text) + (sep_tokens if selected else 0)

        if used_tokens + chunk_tokens > max_tokens:
            truncated = True
            continue

        used_tokens += chunk_tokens
        selected.append(
            SearchResult(
                id=result.id,
                namespace=result.namespace,
                text=safe_text,
                metadata=result.metadata,
                score=result.score,
                bm25_score=result.bm25_score,
                vector_score=result.vector_score,
            )
        )
        selected_texts.append(safe_text)

    body = separator.join(selected_texts)
    context = f"{open_tag}\n{body}\n{close_tag}" if body else f"{open_tag}{close_tag}"

    return ChatContextResult(
        context=context,
        chunks=selected,
        estimated_tokens=used_tokens if body else estimator(context),
        truncated=truncated,
    )
