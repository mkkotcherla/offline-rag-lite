import { LRUCache } from './cache.js';
import { chunkText } from './chunker.js';
import { buildChatContext as formatChatContext } from './context.js';
import { cosineSimilarityFloat32, cosineSimilarityInt8, quantizeInt8 } from './quantize.js';
import { decodeSnapshot, encodeSnapshot } from './snapshot.js';
import { MemoryStorage } from './storage/memory.js';
import { scoreBM25, tokenize } from './tokenizer.js';
import type {
  ChatContextOptions,
  ChatContextResult,
  DestroyOptions,
  DocumentInput,
  OfflineRagInstance,
  OfflineRagOptions,
  SearchOptions,
  SearchResult,
  SnapshotExportOptions,
  SnapshotImportOptions,
  StorageAdapter,
  StoredChunk,
  VectorLike,
} from './types.js';

const DEFAULT_RRF_K = 60;

function matchesFilter(
  metadata: Record<string, unknown>,
  filter?: Record<string, unknown>
): boolean {
  if (!filter) return true;
  for (const [key, expected] of Object.entries(filter)) {
    if (metadata[key] !== expected) return false;
  }
  return true;
}

function generateId(prefix: string, index: number): string {
  const rand =
    typeof globalThis.crypto?.randomUUID === 'function'
      ? globalThis.crypto.randomUUID().slice(0, 8)
      : Math.random().toString(36).slice(2, 10);
  return `${prefix}-${rand}-${index}`;
}

/**
 * Creates a zero-dependency hybrid BM25 + Int8 vector RAG engine instance.
 */
export function createOfflineRag(options: OfflineRagOptions = {}): OfflineRagInstance {
  const storage: StorageAdapter = options.storage ?? new MemoryStorage();
  const embedFn = options.embed;
  const chunkOptions = options.chunkOptions;
  const quantization = options.quantization ?? 'int8';
  const defaultNamespace = options.defaultNamespace ?? 'default';
  const fallbackToLexical = options.fallbackToLexical ?? true;
  const queryCache = new LRUCache<string, SearchResult[]>(options.maxCacheEntries ?? 100);

  // Track active in-memory Int8Array references for deterministic zeroing on destroy()
  const trackedInt8Buffers = new Set<Int8Array>();
  let destroyed = false;
  let initialized = false;

  function assertAlive(): void {
    if (destroyed) {
      throw new Error('OfflineRag instance has been destroyed');
    }
  }

  async function ensureInit(): Promise<void> {
    assertAlive();
    if (!initialized) {
      initialized = true;
      if (storage.init) {
        await storage.init();
      }
    }
  }

  async function tryEmbed(texts: string[]): Promise<VectorLike[] | null> {
    if (!embedFn || texts.length === 0) return null;
    try {
      const vectors = await embedFn(texts);
      return vectors;
    } catch (err) {
      if (fallbackToLexical) {
        return null;
      }
      throw err;
    }
  }

  const instance: OfflineRagInstance = {
    async addDocuments(docs: DocumentInput[]): Promise<string[]> {
      await ensureInit();
      if (docs.length === 0) return [];

      const pending: Array<{
        id: string;
        namespace: string;
        text: string;
        metadata: Record<string, unknown>;
      }> = [];

      for (let d = 0; d < docs.length; d++) {
        const doc = docs[d]!;
        const ns = doc.namespace ?? defaultNamespace;
        const baseId = doc.id ?? generateId('doc', d);
        const pieces = chunkText(doc.text, chunkOptions);

        for (let c = 0; c < pieces.length; c++) {
          const piece = pieces[c]!;
          pending.push({
            id: pieces.length === 1 ? baseId : `${baseId}#${c}`,
            namespace: ns,
            text: piece,
            metadata: {
              ...(doc.metadata ?? {}),
              sourceId: baseId,
              chunkIndex: c,
              chunkCount: pieces.length,
            },
          });
        }
      }

      if (pending.length === 0) return [];

      const vectors = await tryEmbed(pending.map((p) => p.text));
      const storedChunks: StoredChunk[] = pending.map((p, idx) => {
        const chunk: StoredChunk = {
          id: p.id,
          namespace: p.namespace,
          text: p.text,
          metadata: p.metadata,
          bm25Tokens: tokenize(p.text),
        };
        const vec = vectors?.[idx];
        if (vec && vec.length > 0) {
          if (quantization === 'int8') {
            const q = quantizeInt8(vec);
            trackedInt8Buffers.add(q.vector);
            chunk.vectorInt8 = q.vector;
            chunk.vectorScale = q.scale;
          } else {
            chunk.vectorFloat32 = vec instanceof Float32Array ? new Float32Array(vec) : new Float32Array(vec);
          }
        }
        return chunk;
      });

      await storage.upsert(storedChunks);
      queryCache.clear();
      return storedChunks.map((c) => c.id);
    },

    async addChunks(chunks: Omit<StoredChunk, 'bm25Tokens'>[]): Promise<void> {
      await ensureInit();
      if (chunks.length === 0) return;

      const stored: StoredChunk[] = chunks.map((c) => {
        if (c.vectorInt8) {
          trackedInt8Buffers.add(c.vectorInt8);
        }
        return {
          ...c,
          namespace: c.namespace || defaultNamespace,
          bm25Tokens: tokenize(c.text),
        };
      });

      await storage.upsert(stored);
      queryCache.clear();
    },

    async search(query: string, searchOptions: SearchOptions = {}): Promise<SearchResult[]> {
      await ensureInit();
      const topK = searchOptions.topK ?? 5;
      if (topK <= 0 || !query.trim()) return [];

      const namespace = searchOptions.namespace ?? defaultNamespace;
      const rrfK = searchOptions.rrfK ?? DEFAULT_RRF_K;
      const mode = searchOptions.mode ?? 'hybrid';
      const filter = searchOptions.filter;

      const cacheKey = JSON.stringify({ query, topK, namespace, rrfK, mode, filter });
      const cached = queryCache.get(cacheKey);
      if (cached) {
        return cached.map((r) => ({ ...r }));
      }

      const allInNs = await storage.getAll(namespace);
      const candidates = filter
        ? allInNs.filter((c) => matchesFilter(c.metadata, filter))
        : allInNs;

      if (candidates.length === 0) {
        return [];
      }

      // 1. Lexical BM25 scoring
      const bm25Scores =
        mode === 'vector'
          ? new Map<string, number>()
          : scoreBM25(
              query,
              candidates.map((c) => ({ id: c.id, tokens: c.bm25Tokens }))
            );

      // 2. Vector similarity scoring (Int8 or Float32)
      const vectorScores = new Map<string, number>();
      if (mode !== 'lexical') {
        const hasAnyVectors = candidates.some(
          (c) => (c.vectorInt8 && c.vectorInt8.length > 0) || (c.vectorFloat32 && c.vectorFloat32.length > 0)
        );
        if (hasAnyVectors) {
          const embedded = await tryEmbed([query]);
          const qVec = embedded?.[0];
          if (qVec && qVec.length > 0) {
            const qInt8 = quantizeInt8(qVec);
            const qFloat32 = qVec instanceof Float32Array ? qVec : new Float32Array(qVec);

            for (const c of candidates) {
              if (c.vectorInt8 && c.vectorInt8.length === qInt8.vector.length) {
                vectorScores.set(c.id, cosineSimilarityInt8(qInt8.vector, c.vectorInt8));
              } else if (c.vectorFloat32 && c.vectorFloat32.length === qFloat32.length) {
                vectorScores.set(c.id, cosineSimilarityFloat32(qFloat32, c.vectorFloat32));
              }
            }
            // Zero temporary query Int8 buffer
            qInt8.vector.fill(0);
          }
        }
      }

      // 3. Reciprocal Rank Fusion (RRF)
      const bm25Ranked = Array.from(bm25Scores.entries())
        .sort((a, b) => b[1] - a[1])
        .map(([id]) => id);
      const vectorRanked = Array.from(vectorScores.entries())
        .sort((a, b) => b[1] - a[1])
        .map(([id]) => id);

      const rrfScores = new Map<string, number>();

      if (bm25Ranked.length > 0 && vectorRanked.length > 0) {
        for (let i = 0; i < bm25Ranked.length; i++) {
          const id = bm25Ranked[i]!;
          rrfScores.set(id, (rrfScores.get(id) ?? 0) + 1 / (rrfK + i + 1));
        }
        for (let i = 0; i < vectorRanked.length; i++) {
          const id = vectorRanked[i]!;
          rrfScores.set(id, (rrfScores.get(id) ?? 0) + 1 / (rrfK + i + 1));
        }
      } else if (bm25Ranked.length > 0) {
        for (let i = 0; i < bm25Ranked.length; i++) {
          const id = bm25Ranked[i]!;
          rrfScores.set(id, 1 / (rrfK + i + 1));
        }
      } else if (vectorRanked.length > 0) {
        for (let i = 0; i < vectorRanked.length; i++) {
          const id = vectorRanked[i]!;
          rrfScores.set(id, 1 / (rrfK + i + 1));
        }
      } else {
        return [];
      }

      const byId = new Map(candidates.map((c) => [c.id, c]));
      const results: SearchResult[] = Array.from(rrfScores.entries())
        .sort((a, b) => {
          if (b[1] !== a[1]) return b[1] - a[1];
          // Deterministic tie-breaker: higher BM25 + vector score
          const tieA = (bm25Scores.get(a[0]) ?? 0) + (vectorScores.get(a[0]) ?? 0);
          const tieB = (bm25Scores.get(b[0]) ?? 0) + (vectorScores.get(b[0]) ?? 0);
          return tieB - tieA;
        })
        .slice(0, topK)
        .map(([id, score]) => {
          const chunk = byId.get(id)!;
          return {
            id: chunk.id,
            namespace: chunk.namespace,
            text: chunk.text,
            metadata: chunk.metadata,
            score,
            bm25Score: bm25Scores.get(id) ?? 0,
            vectorScore: vectorScores.get(id) ?? 0,
          };
        });

      queryCache.set(cacheKey, results);
      return results.map((r) => ({ ...r }));
    },

    async buildChatContext(
      query: string,
      searchOptions: SearchOptions = {},
      contextOptions: ChatContextOptions = {}
    ): Promise<ChatContextResult> {
      const results = await instance.search(query, searchOptions);
      return formatChatContext(results, contextOptions);
    },

    async exportSnapshot(exportOptions: SnapshotExportOptions = {}): Promise<Uint8Array> {
      await ensureInit();
      const chunks = await storage.getAll(exportOptions.namespace);
      return encodeSnapshot(chunks, exportOptions.quantization ?? quantization);
    },

    async importSnapshot(
      data: Uint8Array,
      importOptions: SnapshotImportOptions = {}
    ): Promise<number> {
      await ensureInit();
      const decoded = decodeSnapshot(data);
      if (importOptions.replace) {
        await storage.clear();
      }
      for (const chunk of decoded.chunks) {
        if (chunk.vectorInt8) {
          trackedInt8Buffers.add(chunk.vectorInt8);
        }
      }
      await storage.upsert(decoded.chunks);
      queryCache.clear();
      return decoded.chunks.length;
    },

    clearCache(): void {
      queryCache.clear();
    },

    async deleteNamespace(namespace: string): Promise<number> {
      await ensureInit();
      const deleted = await storage.deleteNamespace(namespace);
      queryCache.clear();
      return deleted;
    },

    async count(namespace?: string): Promise<number> {
      await ensureInit();
      return storage.count(namespace);
    },

    async destroy(destroyOptions: DestroyOptions = {}): Promise<void> {
      if (destroyed) return;
      destroyed = true;
      queryCache.clear();
      for (const buf of trackedInt8Buffers) {
        buf.fill(0);
      }
      trackedInt8Buffers.clear();
      await storage.destroy(destroyOptions);
    },
  };

  return instance;
}
