export { createOfflineRag } from './engine.js';
export { chunkText } from './chunker.js';
export { buildChatContext } from './context.js';
export { MemoryStorage } from './storage/memory.js';
export { IndexedDBStorage, StorageQuotaError } from './storage/indexeddb.js';
export type { IndexedDBStorageOptions } from './storage/indexeddb.js';
export {
  encodeSnapshot,
  decodeSnapshot,
  SnapshotError,
  SNAPSHOT_MAGIC,
  SNAPSHOT_VERSION,
  SNAPSHOT_HEADER_BYTES,
  QUANT_FLOAT32,
  QUANT_INT8,
} from './snapshot.js';
export type { DecodedSnapshot } from './snapshot.js';
export {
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
export { sha256, timingSafeEqual } from './sha256.js';
export type {
  VectorLike,
  EmbedFunction,
  QuantizationMode,
  ChunkOptions,
  DocumentInput,
  StoredChunk,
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
