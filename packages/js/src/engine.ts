import { LRUCache } from './cache.js';
import { chunkText } from './chunker.js';
import { buildChatContext as formatChatContext } from './context.js';
import {
  computeFloat32Norm,
  computeInt8Norm,
  cosineSimilarityFloat32,
  cosineSimilarityInt8,
  quantizeInt8,
} from './quantize.js';
import {
  DEFAULT_MAX_SNAPSHOT_BYTES,
  decodeSnapshot,
  encodeSnapshot,
  hydrateSnapshotStreaming,
} from './snapshot.js';
import type { HotSnapshotIndex } from './snapshot.js';
import { MemoryStorage } from './storage/memory.js';
import { scoreBM25, tokenize } from './tokenizer.js';
import type {
  ChatContextOptions,
  ChatContextResult,
  ColdChunkRecord,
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
const BM25_K1 = 1.5;
const BM25_B = 0.75;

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

function zeroHotIndex(hot: HotSnapshotIndex): void {
  hot.scales.fill(0);
  hot.norms.fill(0);
  if (hot.vectorsInt8) hot.vectorsInt8.fill(0);
  if (hot.vectorsFloat32) hot.vectorsFloat32.fill(0);
}

/**
 * Creates a zero-dependency hybrid BM25 + Int8 quantized vector RAG engine instance
 * with hot/cold tiering, namespace logical partitioning, and deterministic buffer zeroing.
 */
export function createOfflineRag(options: OfflineRagOptions = {}): OfflineRagInstance {
  const storage: StorageAdapter = options.storage ?? new MemoryStorage();
  const embedFn = options.embed;
  const chunkOptions = options.chunkOptions;
  const quantization = options.quantization ?? 'int8';
  const defaultNamespace = options.defaultNamespace ?? 'default';
  const fallbackToLexical = options.fallbackToLexical ?? true;
  const defaultMaxSnapshotBytes = options.maxSnapshotBytes ?? DEFAULT_MAX_SNAPSHOT_BYTES;
  const queryCache = new LRUCache<string, SearchResult[]>(options.maxCacheEntries ?? 100);

  // Track active in-memory TypedArray views for deterministic zeroing on destroy()
  const trackedInt8Buffers = new Set<Int8Array>();
  const trackedFloat32Buffers = new Set<Float32Array>();

  // Precompiled hot-tier index hydrated from Section 0x02..0x05 of a .rag v2 snapshot
  let hotIndex: HotSnapshotIndex | null = null;
  // Deleted logical namespaces when operating in hot-index mode
  const deletedHotNamespaces = new Set<string>();

  let destroyed = false;
  let initialized = false;

  // Clear bounded LRU query cache when the browser tab is backgrounded (visibilitychange)
  let visibilityHandler: (() => void) | null = null;
  if (typeof globalThis.document !== 'undefined' && typeof globalThis.document.addEventListener === 'function') {
    visibilityHandler = () => {
      if (globalThis.document.hidden) {
        queryCache.clear();
      }
    };
    globalThis.document.addEventListener('visibilitychange', visibilityHandler);
  }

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
      return await embedFn(texts);
    } catch (err) {
      if (fallbackToLexical) {
        return null;
      }
      throw err;
    }
  }

  /**
   * Fast hot-tier search directly over Sections 0x02..0x05 (zero full-corpus string materialization).
   * Cold text/metadata is fetched from storage only for the final top-K winning chunk IDs.
   */
  async function searchHotIndex(
    hot: HotSnapshotIndex,
    query: string,
    searchOptions: SearchOptions
  ): Promise<SearchResult[]> {
    const topK = searchOptions.topK ?? 5;
    const namespace = searchOptions.namespace ?? defaultNamespace;
    const rrfK = searchOptions.rrfK ?? DEFAULT_RRF_K;
    const mode = searchOptions.mode ?? 'hybrid';
    const filter = searchOptions.filter;

    if (deletedHotNamespaces.has(namespace)) return [];
    const targetNsId = hot.namespaces.indexOf(namespace);
    if (targetNsId === -1) return [];

    const N = hot.chunkCount;
    const dims = hot.dims;

    // 1. Namespace-filtered BM25 over precompiled posting lists (Sections 0x04 & 0x05)
    const bm25Scores = new Map<number, number>();
    if (mode !== 'vector') {
      const qTokens = Array.from(new Set(tokenize(query)));
      if (qTokens.length > 0 && hot.vocabMap.size > 0) {
        // Compute namespace corpus size & avgdl for exact BM25 scoring
        let nsDocCount = 0;
        let nsTotalLen = 0;
        for (let i = 0; i < N; i++) {
          if (hot.chunkNamespaceIds[i] === targetNsId) {
            nsDocCount++;
            nsTotalLen += hot.docLengths[i]!;
          }
        }
        const avgdl = nsDocCount > 0 && nsTotalLen > 0 ? nsTotalLen / nsDocCount : hot.avgDocLength || 1;

        for (const qTok of qTokens) {
          const termId = hot.vocabMap.get(qTok);
          if (termId === undefined) continue;
          const pStart = hot.postingOffsets[termId]!;
          const pEnd = hot.postingOffsets[termId + 1]!;

          // Compute namespace-scoped df
          let df = 0;
          for (let p = pStart; p < pEnd; p++) {
            const cIdx = hot.chunkIndices[p]!;
            if (hot.chunkNamespaceIds[cIdx] === targetNsId) df++;
          }
          if (df === 0) continue;

          const idf = Math.log(1 + (nsDocCount - df + 0.5) / (df + 0.5));
          for (let p = pStart; p < pEnd; p++) {
            const cIdx = hot.chunkIndices[p]!;
            if (hot.chunkNamespaceIds[cIdx] !== targetNsId) continue;
            const tf = hot.termFreqs[p]!;
            const dl = hot.docLengths[cIdx]!;
            const num = tf * (BM25_K1 + 1);
            const den = tf + BM25_K1 * (1 - BM25_B + BM25_B * (dl / avgdl));
            bm25Scores.set(cIdx, (bm25Scores.get(cIdx) ?? 0) + idf * (num / den));
          }
        }
      }
    }

    // 2. Namespace-filtered exact quantized cosine similarity over Section 0x03 + precomputed norms (Section 0x02)
    const vectorScores = new Map<number, number>();
    if (mode !== 'lexical' && dims > 0) {
      let qVec: VectorLike | undefined = searchOptions.queryEmbedding;
      if (!qVec) {
        const embedded = await tryEmbed([query]);
        qVec = embedded?.[0];
      }

      if (qVec && qVec.length === dims) {
        if (hot.quantization === 'int8' && hot.vectorsInt8) {
          const qInt8 = quantizeInt8(qVec);
          const qNorm = qInt8.norm;
          if (qNorm > 0) {
            const qArr = qInt8.vector;
            const mat = hot.vectorsInt8;
            const norms = hot.norms;
            for (let i = 0; i < N; i++) {
              if (hot.chunkNamespaceIds[i] !== targetNsId) continue;
              const docNorm = norms[i]!;
              if (docNorm === 0) continue;
              let dot = 0;
              const base = i * dims;
              for (let d = 0; d < dims; d++) {
                dot += qArr[d]! * mat[base + d]!;
              }
              vectorScores.set(i, dot / (qNorm * docNorm));
            }
          }
          qInt8.vector.fill(0);
        } else if (hot.quantization === 'float32' && hot.vectorsFloat32) {
          const qF32 = qVec instanceof Float32Array ? qVec : new Float32Array(qVec);
          const qNorm = computeFloat32Norm(qF32);
          if (qNorm > 0) {
            const mat = hot.vectorsFloat32;
            const norms = hot.norms;
            for (let i = 0; i < N; i++) {
              if (hot.chunkNamespaceIds[i] !== targetNsId) continue;
              const docNorm = norms[i]!;
              if (docNorm === 0) continue;
              let dot = 0;
              const base = i * dims;
              for (let d = 0; d < dims; d++) {
                dot += qF32[d]! * mat[base + d]!;
              }
              vectorScores.set(i, dot / (qNorm * docNorm));
            }
          }
        }
      }
    }

    // 3. Reciprocal Rank Fusion (k = 60)
    const bm25Ranked = Array.from(bm25Scores.entries())
      .sort((a, b) => (b[1] !== a[1] ? b[1] - a[1] : a[0] - b[0]))
      .map(([idx]) => idx);
    const vectorRanked = Array.from(vectorScores.entries())
      .sort((a, b) => (b[1] !== a[1] ? b[1] - a[1] : a[0] - b[0]))
      .map(([idx]) => idx);

    const rrfScores = new Map<number, number>();
    if (bm25Ranked.length > 0 && vectorRanked.length > 0) {
      for (let i = 0; i < bm25Ranked.length; i++) {
        const idx = bm25Ranked[i]!;
        rrfScores.set(idx, (rrfScores.get(idx) ?? 0) + 1 / (rrfK + i + 1));
      }
      for (let i = 0; i < vectorRanked.length; i++) {
        const idx = vectorRanked[i]!;
        rrfScores.set(idx, (rrfScores.get(idx) ?? 0) + 1 / (rrfK + i + 1));
      }
    } else if (bm25Ranked.length > 0) {
      for (let i = 0; i < bm25Ranked.length; i++) {
        rrfScores.set(bm25Ranked[i]!, 1 / (rrfK + i + 1));
      }
    } else if (vectorRanked.length > 0) {
      for (let i = 0; i < vectorRanked.length; i++) {
        rrfScores.set(vectorRanked[i]!, 1 / (rrfK + i + 1));
      }
    } else {
      return [];
    }

    const sortedCandidates = Array.from(rrfScores.entries()).sort((a, b) => {
      if (b[1] !== a[1]) return b[1] - a[1];
      const tieA = (bm25Scores.get(a[0]) ?? 0) + (vectorScores.get(a[0]) ?? 0);
      const tieB = (bm25Scores.get(b[0]) ?? 0) + (vectorScores.get(b[0]) ?? 0);
      if (tieB !== tieA) return tieB - tieA;
      return a[0] - b[0];
    });

    // Fetch only the top-K winners from cold storage (or a slightly larger window if metadata filter is set)
    const fetchLimit = filter ? sortedCandidates.length : Math.min(topK, sortedCandidates.length);
    const toFetch = sortedCandidates.slice(0, fetchLimit);
    const keys = toFetch.map(([idx]) => ({ namespace, id: hot.chunkIds[idx]! }));

    let coldMap: Map<string, ColdChunkRecord>;
    if (storage.getColdByKeys) {
      coldMap = await storage.getColdByKeys(keys);
    } else {
      const all = await storage.getAll(namespace);
      coldMap = new Map(
        all.map((c) => [
          `${c.namespace}\u0000${c.id}`,
          { id: c.id, namespace: c.namespace, text: c.text, metadata: c.metadata },
        ])
      );
    }

    const results: SearchResult[] = [];
    for (const [idx, score] of toFetch) {
      const id = hot.chunkIds[idx]!;
      const cold = coldMap.get(`${namespace}\u0000${id}`);
      if (!cold) continue;
      if (filter && !matchesFilter(cold.metadata, filter)) continue;
      results.push({
        id: cold.id,
        namespace: cold.namespace,
        text: cold.text,
        metadata: cold.metadata,
        score,
        bm25Score: bm25Scores.get(idx) ?? 0,
        vectorScore: vectorScores.get(idx) ?? 0,
      });
      if (results.length >= topK) break;
    }

    return results;
  }

  /**
   * Materializes any hot-index chunks back into full StoredChunk records when mutating
   * after a streaming snapshot import.
   */
  async function materializeHotIndexIfNeeded(): Promise<void> {
    if (!hotIndex) return;
    const hot = hotIndex;
    hotIndex = null;

    const existingFull = await storage.getAll();
    const hasVectorsInStorage = existingFull.some(
      (c) => (c.vectorInt8 && c.vectorInt8.length > 0) || (c.vectorFloat32 && c.vectorFloat32.length > 0)
    );
    if (!hasVectorsInStorage && hot.chunkCount > 0) {
      const keys = Array.from({ length: hot.chunkCount }, (_, i) => ({
        namespace: hot.namespaces[hot.chunkNamespaceIds[i]!]!,
        id: hot.chunkIds[i]!,
      }));
      const coldMap = storage.getColdByKeys
        ? await storage.getColdByKeys(keys)
        : new Map(
            existingFull.map((c) => [
              `${c.namespace}\u0000${c.id}`,
              { id: c.id, namespace: c.namespace, text: c.text, metadata: c.metadata },
            ])
          );

      const rebuilt: StoredChunk[] = [];
      for (let i = 0; i < hot.chunkCount; i++) {
        const ns = hot.namespaces[hot.chunkNamespaceIds[i]!]!;
        if (deletedHotNamespaces.has(ns)) continue;
        const id = hot.chunkIds[i]!;
        const cold = coldMap.get(`${ns}\u0000${id}`);
        if (!cold) continue;
        const chunk: StoredChunk = {
          id: cold.id,
          namespace: cold.namespace,
          text: cold.text,
          metadata: cold.metadata,
          bm25Tokens: tokenize(cold.text),
        };
        if (hot.dims > 0 && (hot.norms[i]! > 0 || hot.scales[i]! > 0)) {
          if (hot.quantization === 'int8' && hot.vectorsInt8) {
            const vec = hot.vectorsInt8.slice(i * hot.dims, (i + 1) * hot.dims);
            trackedInt8Buffers.add(vec);
            chunk.vectorInt8 = vec;
            chunk.vectorScale = hot.scales[i]!;
            chunk.vectorNorm = hot.norms[i]!;
          } else if (hot.quantization === 'float32' && hot.vectorsFloat32) {
            const vec = hot.vectorsFloat32.slice(i * hot.dims, (i + 1) * hot.dims);
            trackedFloat32Buffers.add(vec);
            chunk.vectorFloat32 = vec;
            chunk.vectorScale = 1;
            chunk.vectorNorm = hot.norms[i]!;
          }
        }
        rebuilt.push(chunk);
      }
      if (rebuilt.length > 0) {
        await storage.upsert(rebuilt);
      }
    }
    zeroHotIndex(hot);
    deletedHotNamespaces.clear();
  }

  const instance: OfflineRagInstance = {
    async addDocuments(docs: DocumentInput[]): Promise<string[]> {
      await ensureInit();
      if (docs.length === 0) return [];
      await materializeHotIndexIfNeeded();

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
            chunk.vectorNorm = q.norm;
          } else {
            const f32 = vec instanceof Float32Array ? new Float32Array(vec) : new Float32Array(vec);
            trackedFloat32Buffers.add(f32);
            chunk.vectorFloat32 = f32;
            chunk.vectorScale = 1;
            chunk.vectorNorm = computeFloat32Norm(f32);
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
      await materializeHotIndexIfNeeded();

      const stored: StoredChunk[] = chunks.map((c) => {
        let norm = c.vectorNorm;
        if (c.vectorInt8) {
          trackedInt8Buffers.add(c.vectorInt8);
          if (norm === undefined) norm = computeInt8Norm(c.vectorInt8);
        }
        if (c.vectorFloat32) {
          trackedFloat32Buffers.add(c.vectorFloat32);
          if (norm === undefined) norm = computeFloat32Norm(c.vectorFloat32);
        }
        return {
          ...c,
          vectorNorm: norm,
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

      // Skip cache key collision when explicit queryEmbedding is passed
      const canCache = searchOptions.queryEmbedding === undefined;
      const cacheKey = canCache
        ? JSON.stringify({ query, topK, namespace, rrfK, mode, filter })
        : '';

      if (canCache) {
        const cached = queryCache.get(cacheKey);
        if (cached) {
          return cached.map((r) => ({ ...r }));
        }
      }

      if (hotIndex) {
        const results = await searchHotIndex(hotIndex, query, searchOptions);
        if (canCache) queryCache.set(cacheKey, results);
        return results.map((r) => ({ ...r }));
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

      // 2. Vector similarity scoring (exact quantized Int8 cosine or Float32 cosine)
      const vectorScores = new Map<string, number>();
      if (mode !== 'lexical') {
        const hasAnyVectors = candidates.some(
          (c) =>
            (c.vectorInt8 && c.vectorInt8.length > 0) ||
            (c.vectorFloat32 && c.vectorFloat32.length > 0)
        );
        if (hasAnyVectors) {
          let qVec: VectorLike | undefined = searchOptions.queryEmbedding;
          if (!qVec) {
            const embedded = await tryEmbed([query]);
            qVec = embedded?.[0];
          }
          if (qVec && qVec.length > 0) {
            const qInt8 = quantizeInt8(qVec);
            const qFloat32 = qVec instanceof Float32Array ? qVec : new Float32Array(qVec);
            const qFloat32Norm = computeFloat32Norm(qFloat32);

            for (const c of candidates) {
              if (c.vectorInt8 && c.vectorInt8.length === qInt8.vector.length) {
                const docNorm = c.vectorNorm ?? computeInt8Norm(c.vectorInt8);
                vectorScores.set(
                  c.id,
                  cosineSimilarityInt8(qInt8.vector, c.vectorInt8, qInt8.norm, docNorm)
                );
              } else if (c.vectorFloat32 && c.vectorFloat32.length === qFloat32.length) {
                const docNorm = c.vectorNorm ?? computeFloat32Norm(c.vectorFloat32);
                vectorScores.set(
                  c.id,
                  cosineSimilarityFloat32(qFloat32, c.vectorFloat32, qFloat32Norm, docNorm)
                );
              }
            }
            qInt8.vector.fill(0);
          }
        }
      }

      // 3. Reciprocal Rank Fusion (RRF)
      const bm25Ranked = Array.from(bm25Scores.entries())
        .sort((a, b) => (b[1] !== a[1] ? b[1] - a[1] : a[0].localeCompare(b[0])))
        .map(([id]) => id);
      const vectorRanked = Array.from(vectorScores.entries())
        .sort((a, b) => (b[1] !== a[1] ? b[1] - a[1] : a[0].localeCompare(b[0])))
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
          rrfScores.set(bm25Ranked[i]!, 1 / (rrfK + i + 1));
        }
      } else if (vectorRanked.length > 0) {
        for (let i = 0; i < vectorRanked.length; i++) {
          rrfScores.set(vectorRanked[i]!, 1 / (rrfK + i + 1));
        }
      } else {
        return [];
      }

      const byId = new Map(candidates.map((c) => [c.id, c]));
      const results: SearchResult[] = Array.from(rrfScores.entries())
        .sort((a, b) => {
          if (b[1] !== a[1]) return b[1] - a[1];
          const tieA = (bm25Scores.get(a[0]) ?? 0) + (vectorScores.get(a[0]) ?? 0);
          const tieB = (bm25Scores.get(b[0]) ?? 0) + (vectorScores.get(b[0]) ?? 0);
          if (tieB !== tieA) return tieB - tieA;
          return a[0].localeCompare(b[0]);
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

      if (canCache) queryCache.set(cacheKey, results);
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
      await materializeHotIndexIfNeeded();
      const chunks = await storage.getAll(exportOptions.namespace);
      return encodeSnapshot(chunks, exportOptions.quantization ?? quantization);
    },

    async importSnapshot(
      data: Uint8Array,
      importOptions: SnapshotImportOptions = {}
    ): Promise<number> {
      await ensureInit();
      const maxSnapshotBytes = importOptions.maxSnapshotBytes ?? defaultMaxSnapshotBytes;
      const coldBatchSize = importOptions.coldBatchSize ?? 500;
      const existingCount = await storage.count();

      // Use zero-full-corpus-in-RAM streaming hydration when replacing or importing into an empty store
      if ((importOptions.replace || existingCount === 0) && storage.putColdBatch) {
        if (hotIndex) {
          zeroHotIndex(hotIndex);
          hotIndex = null;
        }
        if (importOptions.replace) {
          await storage.clear();
        }
        deletedHotNamespaces.clear();

        const putCold = storage.putColdBatch.bind(storage);
        const hydrated = await hydrateSnapshotStreaming(data, putCold, {
          maxSnapshotBytes,
          coldBatchSize,
        });
        hotIndex = hydrated;
        queryCache.clear();
        return hydrated.chunkCount;
      }

      // Merge mode into an already-populated store
      await materializeHotIndexIfNeeded();
      const decoded = decodeSnapshot(data, { maxSnapshotBytes });
      if (importOptions.replace) {
        await storage.clear();
      }
      for (const chunk of decoded.chunks) {
        if (chunk.vectorInt8) trackedInt8Buffers.add(chunk.vectorInt8);
        if (chunk.vectorFloat32) trackedFloat32Buffers.add(chunk.vectorFloat32);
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
      if (hotIndex) {
        deletedHotNamespaces.add(namespace);
      }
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

      if (visibilityHandler && typeof globalThis.document !== 'undefined') {
        globalThis.document.removeEventListener('visibilitychange', visibilityHandler);
        visibilityHandler = null;
      }

      if (hotIndex) {
        zeroHotIndex(hotIndex);
        hotIndex = null;
      }
      for (const buf of trackedInt8Buffers) {
        buf.fill(0);
      }
      trackedInt8Buffers.clear();
      for (const buf of trackedFloat32Buffers) {
        buf.fill(0);
      }
      trackedFloat32Buffers.clear();

      await storage.destroy(destroyOptions);
    },
  };

  return instance;
}
