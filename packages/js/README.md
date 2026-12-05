# offline-rag-lite

Zero-runtime-dependency hybrid RAG engine (BM25 + Int8 quantized vector search + RRF) for browser IndexedDB, mobile chat windows, and Python SQLite with portable `.rag` binary snapshots.

[![npm version](https://img.shields.io/npm/v/offline-rag-lite.svg?color=cb3837&logo=npm)](https://www.npmjs.com/package/offline-rag-lite)
[![PyPI version](https://img.shields.io/pypi/v/offline-rag-lite.svg?color=3775a9&logo=pypi&logoColor=white)](https://pypi.org/project/offline-rag-lite/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](#why-offline-rag-lite)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.x-3178c6.svg?logo=typescript&logoColor=white)](https://github.com/mkkotcherla/offline-rag-lite)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776ab.svg?logo=python&logoColor=white)](https://pypi.org/project/offline-rag-lite/)

## Table of Contents

- [Install](#install)
- [Architecture](#architecture)
- [Why `offline-rag-lite`?](#why-offline-rag-lite)
- [How It Works Under the Hood](#how-it-works-under-the-hood)
- [Quick Start & End-to-End Recipes](#quick-start--end-to-end-recipes)
- [Complete API Reference](#complete-api-reference)
- [When NOT to Use (Non-Goals)](#when-not-to-use-non-goals)
- [License](#license)

---

## Install

```bash
npm install offline-rag-lite
```

- **Zero runtime dependencies** (`dependencies: {}`, `sideEffects: false`)
- **Dual ESM + CJS + TypeScript declarations** (`.mjs`, `.cjs`, `.d.mts`, `.d.cts`)
- **Tree-shakable subpath exports:** `.`, `./worker`, `./react`, `./vue`, `./angular`

---

## Architecture

Pre-build an index in Python (or Node.js) into a single `.rag` snapshot and hydrate mobile browser `IndexedDB` inside a non-blocking Web Worker:

```mermaid
flowchart LR
  subgraph Build["1. Offline Index Pre-Building (Python or JS)"]
    Raw["Raw Docs & Markdown"] --> Chunk["chunkText (512 chars, 64 overlap)"]
    Chunk --> Embed["External embed() Callback"]
    Chunk --> Tok["BM25 Tokenizer (codes, IDs, terms)"]
    Embed --> Quant["quantizeInt8 (~75% less RAM)"]
    Quant --> Pack["encodeSnapshot"]
    Tok --> Pack
    Pack --> Snap[("knowledge.rag (ORAG v1 + SHA-256)")]
  end

  subgraph Runtime["2. Mobile / Browser Runtime (IndexedDB + Web Worker)"]
    Snap --> Verify["decodeSnapshot (Magic + SHA-256 Check)"]
    Verify --> IDB[("IndexedDBStorage (persist + quota guard)")]
    Verify --> Worker["Web Worker RAM (Hot Int8Array + BM25 + LRU Cache)"]
    Query["User Chat Query"] --> Worker
    Worker --> RRF["Reciprocal Rank Fusion (k = 60) + Namespace Filter"]
    IDB --> RRF
    RRF --> Ctx["buildChatContext (maxTokens + Dedup + Boundary Tags)"]
  end
```

---

## Why `offline-rag-lite`?

Mobile PWAs and browser chat windows face strict RAM, bundle-size, and offline constraints:

- **Multi-MB WASM databases (`PGlite` / SQLite-WASM) crash mobile Safari/Android tabs** and stall initial page loads.
- **Vector-only JS libraries miss exact codes and IDs** (`ERR-404`, `SKU_123`) and break completely when an embedding API is unreachable offline.
- **Incompatible Python/JS index formats** force teams to re-embed on the client or maintain ad-hoc JSON exports without integrity checks.

| Capability | `offline-rag-lite` | Heavy WASM Vector DBs | Vector-Only JS Libraries | Cloud Vector Databases |
| --- | --- | --- | --- | --- |
| **Runtime Dependencies** | `0` (pure TypeScript) | Multi-MB WASM runtime | External ML/math deps | Network SDK + SaaS |
| **Mobile RAM Footprint** | Very low (`Int8Array` saves ~75% vs `Float32`) | High (WASM heap + DB cache) | High (`Float32Array`) | Low client, server required |
| **Offline Resilience** | 100% offline; auto-falls back to BM25 if `embed()` fails | Offline storage, heavy boot | Fails without embedder | Requires connectivity |
| **Cross-Language Portability** | Shared `.rag` v1 binary (Python ↔ IndexedDB) + SHA-256 | Engine-specific dumps | JS-only JSON | API-bound |

---

## How It Works Under the Hood

- **Hybrid BM25 + Exact Quantized Cosine + RRF:** `quantizeInt8()` maps `Float32` embeddings to signed `Int8Array` (`[-127, 127]`) using `roundHalfAwayFromZero` for byte-for-byte Python ↔ TypeScript parity and precomputes each vector's integer L2 norm $\|q_i\|_2$ (stored in Section `0x02`). Cosine similarity runs directly over `Int8Array` views, cutting vector matrix RAM by ~75% vs `Float32`. Exact terms/codes are scored via precompiled Okapi BM25 (`k1 = 1.5`, `b = 0.75`), fused via Reciprocal Rank Fusion (`rrfK = 60`), and automatically degraded to BM25-only when `queryEmbedding` / `embed()` is unavailable offline (`fallbackToLexical: true`).
- **Portable `.rag` v2 7-Section Wire Protocol:** 32-byte Little-Endian `"ORAG"` v2 header + 96-byte section directory (`6 × 16` bytes) covering `0x01` SHA-256 digest (integrity verification against corruption, verified via `crypto.subtle.digest` with pure-TS fallback; throws `SnapshotIntegrityError` on mismatch), `0x02` scales & norms, `0x03` 8-byte-aligned vector matrix, `0x04` BM25 dictionary, `0x05` BM25 posting lists, and `0x06` offset-indexed cold metadata/text. Pre-allocation validation enforces `maxSnapshotBytes` (default `100 MiB`) and non-overlapping section bounds.
- **Cold-Tier Lazy Materialization & Mobile Guards:** `importSnapshot()` streams Section `0x06` into `IndexedDBStorage` in bounded batches (`coldBatchSize: 500`) without holding the full raw text corpus in JS heap, fetching cold text only for the final top-$K$ winning IDs. `IndexedDBStorage` auto-requests `navigator.storage.persist()` and checks `navigator.storage.estimate()` before large writes. Logical namespace partitioning filters candidates inside the scoring loop (not cryptographic tenant isolation). The bounded LRU cache (`maxCacheEntries: 100`) clears on `visibilitychange` (`document.hidden`), and `destroy({ wipeStorage })` zeroes all tracked `Int8Array` and `Float32Array` views (`.fill(0)`).
- **Chat Context Token Budgeting (`buildChatContext`):** Caps selected chunks to `maxTokens` (default `1500`), deduplicates overlapping chunks, escapes embedded `</retrieved_context>` tags, and wraps output in `<retrieved_context>...</retrieved_context>` structural context delimiters (not a complete prompt-injection defense).

---

## Quick Start & End-to-End Recipes

### Recipe 1: Pre-Build `knowledge.rag` in Python (Companion Package)

```python
from pathlib import Path
from offline_rag_lite import OfflineRag, SQLiteStorage

rag = OfflineRag(storage=SQLiteStorage("knowledge.sqlite3"), embed=my_embedder, quantization="int8")
rag.add_documents([
    {"id": "faq-1", "namespace": "support", "text": "Error code ERR-404 means the local snapshot is missing."}
])
Path("knowledge.rag").write_bytes(rag.export_snapshot(namespace="support"))
```

### Recipe 2: Hydrate `knowledge.rag` into `IndexedDBStorage` & Query via Web Worker

```ts
// rag.worker.ts
import { IndexedDBStorage } from 'offline-rag-lite';
import { attachRagWorkerHost } from 'offline-rag-lite/worker';

attachRagWorkerHost(self, {
  storage: new IndexedDBStorage({ dbName: 'mobile-chat-rag' }),
  maxCacheEntries: 100,
  fallbackToLexical: true,
});
```

```ts
// main.ts
import { createRagWorker } from 'offline-rag-lite/worker';

const worker = new Worker(new URL('./rag.worker.ts', import.meta.url), { type: 'module' });
const rag = createRagWorker(worker);

// Hydrate Python-built snapshot (verifies "ORAG" header + SHA-256 checksum)
const bytes = new Uint8Array(await (await fetch('/assets/knowledge.rag')).arrayBuffer());
await rag.importSnapshot(bytes, { replace: true });

// Retrieve and format token-budgeted chat context
const { context, chunks, estimatedTokens, truncated } = await rag.buildChatContext(
  'How do I fix ERR-404?',
  { namespace: 'support', topK: 5 },
  { maxTokens: 1500 }
);

console.log(context);

// Zero Int8Array buffers on drawer close (set wipeStorage: true to delete IndexedDB)
await rag.destroy({ wipeStorage: false });
rag.terminate();
```

### Recipe 3: Framework Hooks (`React`, `Vue 3`, `Angular`)

**React (`offline-rag-lite/react`):**

```tsx
import { IndexedDBStorage } from 'offline-rag-lite';
import { useOfflineRag } from 'offline-rag-lite/react';

export function SupportChat() {
  const { context, loading, error, buildChatContext } = useOfflineRag({
    storage: new IndexedDBStorage({ dbName: 'support-rag' }),
    destroyOnUnmount: true,
    wipeStorageOnUnmount: false,
  });

  return (
    <div>
      <button disabled={loading} onClick={() => buildChatContext('ERR-404', { namespace: 'support' })}>
        Search Offline KB
      </button>
      {error && <p>{error.message}</p>}
      <pre>{context?.context}</pre>
    </div>
  );
}
```

**Vue 3 (`offline-rag-lite/vue`):**

```ts
import { IndexedDBStorage } from 'offline-rag-lite';
import { useOfflineRag } from 'offline-rag-lite/vue';

const { results, context, loading, buildChatContext } = useOfflineRag({
  storage: new IndexedDBStorage({ dbName: 'support-rag' }),
  destroyOnUnmount: true,
});
```

**Angular (`offline-rag-lite/angular`):**

```ts
import { inject } from '@angular/core';
import { IndexedDBStorage } from 'offline-rag-lite';
import { OfflineRagService } from 'offline-rag-lite/angular';

export class SupportChatComponent {
  private readonly rag = inject(OfflineRagService);

  async ngOnInit() {
    await this.rag.configure({ storage: new IndexedDBStorage({ dbName: 'support-rag' }) });
  }

  ask(query: string) {
    return this.rag.buildChatContext(query, { namespace: 'support' }, { maxTokens: 1500 });
  }
}
```

---

## Complete API Reference

### `createOfflineRag(options?: OfflineRagOptions): OfflineRagInstance`

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `storage` | `StorageAdapter` | `new MemoryStorage()` | Persistence backend (`MemoryStorage` or `IndexedDBStorage`) |
| `embed` | `EmbedFunction` | `undefined` | Optional `(texts: string[]) => Promise<VectorLike[]> \| VectorLike[]` |
| `chunkOptions` | `ChunkOptions` | `{ chunkSize: 512, overlap: 64 }` | Default options for `chunkText()` during `addDocuments()` |
| `quantization` | `'int8' \| 'float32'` | `'int8'` | Vector storage and snapshot quantization mode |
| `maxCacheEntries` | `number` | `100` | Bounded LRU query cache capacity (`0` disables caching) |
| `defaultNamespace` | `string` | `'default'` | Default namespace when omitted |
| `fallbackToLexical` | `boolean` | `true` | Fall back to BM25-only search if `embed()` throws |

### `OfflineRagInstance` Methods

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `addDocuments(docs)` | `(docs: DocumentInput[]) => Promise<string[]>` | — | Chunks, tokenizes, optionally embeds, and upserts documents |
| `addChunks(chunks)` | `(chunks: Omit<StoredChunk, 'bm25Tokens'>[]) => Promise<void>` | — | Directly upserts pre-chunked records |
| `search(query, options?)` | `(query: string, options?: SearchOptions) => Promise<SearchResult[]>` | `topK: 5`, `rrfK: 60`, `mode: 'hybrid'` | Hybrid BM25 + Int8 vector RRF search scoped to `namespace` |
| `buildChatContext(query, searchOptions?, contextOptions?)` | `(...) => Promise<ChatContextResult>` | `maxTokens: 1500` | Searches, deduplicates, and wraps top chunks in `<retrieved_context>` |
| `exportSnapshot(options?)` | `(options?: SnapshotExportOptions) => Promise<Uint8Array>` | all namespaces, engine quantization | Encodes portable `.rag` v1 binary snapshot with SHA-256 checksum |
| `importSnapshot(data, options?)` | `(data: Uint8Array, options?: SnapshotImportOptions) => Promise<number>` | `{ replace: false }` | Verifies SHA-256 checksum and imports chunks |
| `clearCache()` | `() => void` | — | Evicts all entries from the bounded LRU query cache |
| `deleteNamespace(namespace)` | `(namespace: string) => Promise<number>` | — | Deletes all chunks in `namespace` and invalidates cache |
| `count(namespace?)` | `(namespace?: string) => Promise<number>` | all namespaces | Returns stored chunk count |
| `destroy(options?)` | `(options?: DestroyOptions) => Promise<void>` | `{ wipeStorage: false }` | Zeroes `Int8Array` buffers, clears cache, optionally wipes storage |

### `IndexedDBStorage(options?: IndexedDBStorageOptions)`

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `dbName` | `string` | `'offline-rag-lite'` | IndexedDB database name |
| `storeName` | `string` | `'chunks'` | Object store name |
| `quotaCheckThresholdBytes` | `number` | `65536` (64 KiB) | Minimum batch byte estimate before checking `navigator.storage.estimate()` |
| `requestPersistentStorage` | `boolean` | `true` | Auto-calls `navigator.storage.persist()` on first open/write |

### Standalone Functions & Subpath Exports

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `chunkText(text, options?)` | `(text: string, options?: ChunkOptions) => string[]` | `chunkSize: 512`, `overlap: 64` | Sentence/paragraph-aware Markdown/text chunker |
| `buildChatContext(results, options?)` | `(results: SearchResult[], options?: ChatContextOptions) => ChatContextResult` | `maxTokens: 1500`, `tagName: 'retrieved_context'` | Token-budgeted, deduplicated context formatter |
| `encodeSnapshot(chunks, quantization?)` | `(chunks: StoredChunk[], quantization?: QuantizationMode) => Uint8Array` | `'int8'` | Low-level `.rag` v1 binary encoder |
| `decodeSnapshot(data)` | `(data: Uint8Array) => DecodedSnapshot` | — | Low-level `.rag` v1 decoder with SHA-256 verification (`SnapshotError`) |
| `quantizeInt8` / `dequantizeInt8` | `(vec: VectorLike) => QuantizedInt8` | — | Symmetric Int8 quantization + reconstruction |
| `cosineSimilarityInt8` / `dotProductInt8` | `(a: Int8Array, b: Int8Array) => number` | — | Fast Int8 similarity & scaled dot product |
| `tokenize` / `scoreBM25` | `(query: string, docs: BM25Document[], options?: BM25Options) => Map<string, number>` | `k1: 1.5`, `b: 0.75` | Built-in lexical tokenizer and Okapi BM25 scorer |
| `createRagWorker` / `attachRagWorkerHost` | `offline-rag-lite/worker` | — | Main-thread RPC client and Worker host bridge |
| `useOfflineRag` | `offline-rag-lite/react` & `offline-rag-lite/vue` | `destroyOnUnmount: true` | Reactive hook/composable with automatic cleanup |
| `OfflineRagService` | `offline-rag-lite/angular` | `providedIn: 'root'` | Angular Ivy injectable service with `ngOnDestroy()` |

---

## When NOT to Use (Non-Goals)

- **Millions of vectors:** Exact linear Int8 scan is built for local/mobile corpora (hundreds to tens of thousands of chunks), not multi-million-vector server clusters.
- **Bundled ML models:** Embedding weights are intentionally excluded to keep the package zero-dependency and tiny.
- **Multi-user server-side replication:** Designed for local-first client storage and `.rag` snapshot hydration.

## License

MIT © [Kotcherla Murali Krishna](https://github.com/mkkotcherla)
