"""offline-rag-lite: Zero-dependency hybrid BM25 + Int8 vector RAG engine."""

from .bm25 import score_bm25, tokenize
from .chunker import chunk_text
from .context import build_chat_context
from .engine import OfflineRag
from .quantize import (
    cosine_similarity_float32,
    cosine_similarity_int8,
    dequantize_int8,
    dot_product_int8,
    quantize_int8,
)
from .snapshot import (
    QUANT_FLOAT32,
    QUANT_INT8,
    SNAPSHOT_HEADER_BYTES,
    SNAPSHOT_MAGIC,
    SNAPSHOT_VERSION,
    DecodedSnapshot,
    SnapshotError,
    decode_snapshot,
    encode_snapshot,
)
from .storage import MemoryStorage, SQLiteStorage, StorageAdapter
from .types import ChatContextResult, EmbedFunction, SearchResult, StoredChunk

__version__ = "0.1.0"

__all__ = [
    "OfflineRag",
    "chunk_text",
    "build_chat_context",
    "MemoryStorage",
    "SQLiteStorage",
    "StorageAdapter",
    "encode_snapshot",
    "decode_snapshot",
    "DecodedSnapshot",
    "SnapshotError",
    "SNAPSHOT_MAGIC",
    "SNAPSHOT_VERSION",
    "SNAPSHOT_HEADER_BYTES",
    "QUANT_FLOAT32",
    "QUANT_INT8",
    "quantize_int8",
    "dequantize_int8",
    "dot_product_int8",
    "cosine_similarity_int8",
    "cosine_similarity_float32",
    "tokenize",
    "score_bm25",
    "StoredChunk",
    "SearchResult",
    "ChatContextResult",
    "EmbedFunction",
    "__version__",
]
