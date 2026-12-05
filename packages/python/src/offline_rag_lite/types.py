from __future__ import annotations

from array import array
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

EmbedFunction = Callable[[List[str]], Sequence[Sequence[float]]]


@dataclass
class StoredChunk:
    id: str
    namespace: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    bm25_tokens: List[str] = field(default_factory=list)
    vector_int8: Optional[array] = None
    vector_scale: float = 0.0
    vector_norm: float = 0.0
    vector_float32: Optional[array] = None


@dataclass
class ColdChunkRecord:
    id: str
    namespace: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    id: str
    namespace: str
    text: str
    metadata: Dict[str, Any]
    score: float
    bm25_score: float
    vector_score: float


@dataclass
class ChatContextResult:
    context: str
    chunks: List[SearchResult]
    estimated_tokens: int
    truncated: bool
