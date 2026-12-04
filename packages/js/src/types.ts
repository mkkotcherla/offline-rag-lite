export type VectorLike = Float32Array | number[];

export type EmbedFunction = (texts: string[]) => Promise<VectorLike[]> | VectorLike[];

export type QuantizationMode = 'int8' | 'float32';

export interface ChunkOptions {
  /** Maximum characters per chunk. Defaults to 512. */
  chunkSize?: number;
  /** Overlap characters between adjacent chunks. Defaults to 64. */
  overlap?: number;
}

export interface DocumentInput {
  /** Optional stable ID. Auto-generated if omitted. */
  id?: string;
  /** Raw document text or Markdown. */
  text: string;
  /** Logical isolation namespace. Defaults to "default". */
  namespace?: string;
  /** Arbitrary JSON-serializable metadata. */
  metadata?: Record<string, unknown>;
}

export interface StoredChunk {
  id: string;
  namespace: string;
  text: string;
  metadata: Record<string, unknown>;
  bm25Tokens: string[];
  /** Quantized Int8 vector (if quantization === 'int8'). */
  vectorInt8?: Int8Array | null;
  /** Per-vector scale factor for Int8 quantization. */
  vectorScale?: number;
  /** Raw Float32 vector (if quantization === 'float32'). */
  vectorFloat32?: Float32Array | null;
}

export interface SearchOptions {
  /** Maximum results to return. Defaults to 5. */
  topK?: number;
  /** Namespace filter. Defaults to "default". */
  namespace?: string;
  /** RRF constant k. Defaults to 60. */
  rrfK?: number;
  /** Optional metadata equality filter. */
  filter?: Record<string, unknown>;
  /** Override mode: 'hybrid' (default), 'lexical', or 'vector'. */
  mode?: 'hybrid' | 'lexical' | 'vector';
}

export interface SearchResult {
  id: string;
  namespace: string;
  text: string;
  metadata: Record<string, unknown>;
  /** Final fused score (RRF or single-modality score). */
  score: number;
  /** BM25 lexical score (0 if not matched lexically). */
  bm25Score: number;
  /** Vector cosine similarity (-1..1, or 0 if unavailable). */
  vectorScore: number;
}

export interface ChatContextOptions {
  /** Maximum approximate tokens in the returned context. Defaults to 1500. */
  maxTokens?: number;
  /** Custom token estimator. Defaults to Math.ceil(text.length / 4). */
  estimateTokens?: (text: string) => number;
  /** Separator inserted between chunks. Defaults to "\n\n---\n\n". */
  separator?: string;
  /** Boundary XML-like tag name. Defaults to "retrieved_context". */
  tagName?: string;
}

export interface ChatContextResult {
  /** Formatted string wrapped in <retrieved_context>...</retrieved_context>. */
  context: string;
  /** Selected, deduplicated chunks included in the context. */
  chunks: SearchResult[];
  /** Estimated tokens used by the selected chunks. */
  estimatedTokens: number;
  /** Whether any candidate chunks were omitted due to budget. */
  truncated: boolean;
}

export interface DestroyOptions {
  /** If true, also wipes persistent storage (e.g. IndexedDB). Defaults to false. */
  wipeStorage?: boolean;
}

export interface StorageAdapter {
  /** Optional async initialization hook. */
  init?(): Promise<void>;
  /** Insert or update chunks. */
  upsert(chunks: StoredChunk[]): Promise<void>;
  /** Return all chunks in a given namespace, or all chunks if namespace is undefined. */
  getAll(namespace?: string): Promise<StoredChunk[]>;
  /** Delete all chunks in a namespace. Returns number of deleted chunks. */
  deleteNamespace(namespace: string): Promise<number>;
  /** Delete all chunks across all namespaces. */
  clear(): Promise<void>;
  /** Return total chunk count (optionally scoped to a namespace). */
  count(namespace?: string): Promise<number>;
  /** Zero sensitive buffers and optionally wipe backing storage. */
  destroy(options?: DestroyOptions): Promise<void>;
}

export interface OfflineRagOptions {
  /** Storage backend. Defaults to new MemoryStorage(). */
  storage?: StorageAdapter;
  /** Optional embedder function. If omitted (or fails offline), falls back to BM25 lexical search. */
  embed?: EmbedFunction;
  /** Default chunking options used by addDocuments(). */
  chunkOptions?: ChunkOptions;
  /** Quantization mode for stored vectors & snapshots. Defaults to 'int8'. */
  quantization?: QuantizationMode;
  /** Bounded LRU query cache capacity. Defaults to 100. Set 0 to disable. */
  maxCacheEntries?: number;
  /** Default namespace when not specified. Defaults to "default". */
  defaultNamespace?: string;
  /** Fall back to BM25-only search if embed() throws (e.g. offline). Defaults to true. */
  fallbackToLexical?: boolean;
}

export interface SnapshotExportOptions {
  /** Export only a specific namespace, or all namespaces if omitted. */
  namespace?: string;
  /** Quantization mode for the snapshot. Defaults to the engine's quantization mode ('int8'). */
  quantization?: QuantizationMode;
}

export interface SnapshotImportOptions {
  /** If true, replaces existing chunks before importing. Defaults to false (merge/upsert). */
  replace?: boolean;
}

export interface OfflineRagInstance {
  /** Add and chunk documents, embedding them if an embedder is available. */
  addDocuments(docs: DocumentInput[]): Promise<string[]>;
  /** Add pre-chunked records directly. */
  addChunks(chunks: Omit<StoredChunk, 'bm25Tokens'>[]): Promise<void>;
  /** Run hybrid BM25 + Int8 vector RRF search. */
  search(query: string, options?: SearchOptions): Promise<SearchResult[]>;
  /** Search and format results into a token-budgeted <retrieved_context> block. */
  buildChatContext(
    query: string,
    searchOptions?: SearchOptions,
    contextOptions?: ChatContextOptions
  ): Promise<ChatContextResult>;
  /** Export the index as a portable binary .rag snapshot. */
  exportSnapshot(options?: SnapshotExportOptions): Promise<Uint8Array>;
  /** Import a portable binary .rag snapshot (verifies SHA-256 integrity). */
  importSnapshot(data: Uint8Array, options?: SnapshotImportOptions): Promise<number>;
  /** Clear the bounded LRU query cache. */
  clearCache(): void;
  /** Delete all chunks in a namespace and invalidate cache. */
  deleteNamespace(namespace: string): Promise<number>;
  /** Count chunks (optionally in a specific namespace). */
  count(namespace?: string): Promise<number>;
  /** Deterministically zero Int8 buffers, clear caches, and optionally wipe storage. */
  destroy(options?: DestroyOptions): Promise<void>;
}
