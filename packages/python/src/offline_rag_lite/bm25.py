from __future__ import annotations

import math
import re
from typing import Dict, List, Sequence, Tuple

# Matches Unicode word/digit sequences including hyphen/underscore identifiers (e.g. ERR-404, SKU_123)
_TOKEN_RE = re.compile(r"[^\W_]+(?:[-_][^\W_]+)*", re.UNICODE)


def tokenize(text: str) -> List[str]:
    """Tokenize text while preserving exact codes, IDs, and their sub-parts."""
    matches = _TOKEN_RE.findall(text.lower())
    if not matches:
        return []

    tokens: List[str] = []
    for m in matches:
        tokens.append(m)
        if "-" in m or "_" in m:
            parts = [p for p in re.split(r"[-_]+", m) if p]
            if len(parts) > 1:
                tokens.extend(parts)
    return tokens


def score_bm25(
    query: str,
    docs: Sequence[Tuple[str, Sequence[str]]],
    k1: float = 1.5,
    b: float = 0.75,
) -> Dict[str, float]:
    """Compute Okapi BM25 scores for a query against tokenized documents."""
    scores: Dict[str, float] = {}
    query_tokens = tokenize(query)
    if not query_tokens or not docs:
        return scores

    unique_query_tokens = list(dict.fromkeys(query_tokens))
    n_docs = len(docs)

    total_len = 0
    doc_freq: Dict[str, int] = {}
    for _, tokens in docs:
        total_len += len(tokens)
        for tok in set(tokens):
            doc_freq[tok] = doc_freq.get(tok, 0) + 1

    avgdl = (total_len / n_docs) if total_len > 0 else 1.0

    for doc_id, tokens in docs:
        dl = len(tokens)
        if dl == 0:
            continue

        tf: Dict[str, int] = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0) + 1

        score = 0.0
        for q_tok in unique_query_tokens:
            freq = tf.get(q_tok, 0)
            if freq == 0:
                continue
            df = doc_freq.get(q_tok, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            numerator = freq * (k1 + 1.0)
            denominator = freq + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * (numerator / denominator)

        if score > 0.0:
            scores[doc_id] = score

    return scores
