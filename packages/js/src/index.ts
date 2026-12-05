export { createOfflineRag } from './engine.js';
export { chunkText } from './chunker.js';
export { buildChatContext } from './context.js';
export { MemoryStorage } from './storage/memory.js';
export { IndexedDBStorage, StorageQuotaError } from './storage/indexeddb.js';
export type { IndexedDBStorageOptions } from './storage/indexeddb.js';
export {
  encodeSnapshot,
  decodeSnapshot,
  hydrateSnapshotStreaming,
  canonicalJsonStringify,
  SnapshotError,
  SnapshotIntegrityError,
  SNAPSHOT_MAGIC,
  SNAPSHOT_VERSION,
  SNAPSHOT_HEADER_BYTES,
  SNAPSHOT_SECTION_COUNT,
  SNAPSHOT_SECTION_ENTRY_BYTES,
  SNAPSHOT_DIRECTORY_BYTES,
  SNAPSHOT_PREFIX_BYTES,
  FLAG_INT8,
  FLAG_HAS_BM25,
  SECTION_SHA256,
  SECTION_SCALES_NORMS,
  SECTION_VECTOR_MATRIX,
  SECTION_BM25_DICT,
  SECTION_BM25_POSTINGS,
  SECTION_COLD_METADATA,
  DEFAULT_MAX_SNAPSHOT_BYTES,
} from './snapshot.js';
export type {
  DecodedSnapshot,
  DecodeSnapshotOptions,
  HotSnapshotIndex,
  SectionDirectoryEntry,
} from './snapshot.js';
export {
  roundHalfAwayFromZero,
  computeInt8Norm,
  computeFloat32Norm,
  quantizeInt8,
  dequantizeInt8,
  dotProductInt8,
  cosineSimilarityInt8,
  cosineSimilarityFloat32,
} from './quantize.js';
export type { QuantizedInt8 } from './quantize.js';
export { tokenize, scoreBM25 } from './tokenizer.js';
export type { BM25Document, BM25Options } from './tokenizer.js';
export { LRUCache } from './cache.js';
export { sha256, sha256Async, timingSafeEqual } from './sha256.js';
export type {
  VectorLike,
  EmbedFunction,
  QuantizationMode,
  ChunkOptions,
  DocumentInput,
  StoredChunk,
  ColdChunkRecord,
  SearchOptions,
  SearchResult,
  ChatContextOptions,
  ChatContextResult,
  DestroyOptions,
  StorageAdapter,
  OfflineRagOptions,
  SnapshotExportOptions,
  SnapshotImportOptions,
  OfflineRagInstance,
} from './types.js';
