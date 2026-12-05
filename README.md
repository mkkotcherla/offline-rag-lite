# offline-rag-lite

Zero-runtime-dependency hybrid RAG engine (BM25 + Int8 quantized vector search + RRF) for browser IndexedDB, mobile chat windows, and Python SQLite with portable `.rag` binary snapshots.

[![npm version](https://img.shields.io/npm/v/offline-rag-lite.svg?color=cb3837&logo=npm)](https://www.npmjs.com/package/offline-rag-lite)
[![PyPI version](https://img.shields.io/pypi/v/offline-rag-lite.svg?color=3775a9&logo=pypi&logoColor=white)](https://pypi.org/project/offline-rag-lite/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](#why-offline-rag-lite)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.x-3178c6.svg?logo=typescript&logoColor=white)](./packages/js)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776ab.svg?logo=python&logoColor=white)](./packages/python)

## Table of Contents

- [Architecture](#architecture)
- [Why `offline-rag-lite`?](#why-offline-rag-lite)
- [How It Works Under the Hood](#how-it-works-under-the-hood)
- [Quick Start & End-to-End Recipes](#quick-start--end-to-end-recipes)
- [Packages](#packages)
- [API Reference](#api-reference)
- [When NOT to Use (Non-Goals)](#when-not-to-use-non-goals)
- [License](#license)

---

## Architecture

Pre-build and quantize an index once in Python (or Node.js), ship a single tamper-evident `.rag` binary file, and hydrate a mobile PWA or chat window offline with zero runtime embedding calls:

```mermaid
flowchart LR
  subgraph Build["1. Offline Index Pre-Building (Python or JS)"]
    Raw["Raw Docs & Markdown"] --> Chunk["chunkText / chunk_text (512 chars, 64 overlap)"]
    Chunk --> Embed["External embed() Callback"]
    Chunk --> Tok["BM25 Tokenizer (codes, IDs, terms)"]
    Embed --> Quant["Int8 Scalar Quantization (~75% less RAM)"]
    Quant --> Pack["encodeSnapshot / encode_snapshot"]
    Tok --> Pack
    Pack --> Snap[("knowledge.rag (ORAG v1 + SHA-256)")]
  end

  subgraph Runtime["2. Mobile / Browser Runtime (IndexedDB + Web Worker)"]
    Snap --> Verify["decodeSnapshot (Magic + SHA-256 Check)"]
    Verify --> IDB[("IndexedDBStorage (Cold Chunks + persist/quota guards)")]
    Verify --> Worker["Web Worker RAM (Hot Int8Array + BM25 + LRU Cache)"]
    Query["User Chat Query"] --> Worker
    Worker --> RRF["Reciprocal Rank Fusion (k = 60) + Namespace Filter"]
    IDB --> RRF
    RRF --> Ctx["buildChatContext (maxTokens + Dedup + Boundary Tags)"]
  end
```

---

## Why `offline-rag-lite`?

Shipping retrieval-augmented generation inside mobile browsers, PWAs, Electron apps, and lightweight Python services breaks down with existing stacks:

- **Heavy WASM databases crash mobile tabs:** Bundling multi-megabyte WASM Postgres/SQLite runtimes (e.g., `PGlite` or WASM vector extensions) bloats cold starts and triggers iOS Safari / Android Chrome memory kills.
- **Vector-only stores miss exact identifiers:** Pure cosine similarity struggles on exact SKU numbers, error codes (`ERR-404`), API keys, or flight confirmations—and fails completely when the device loses connectivity to an embedding API.
- **Native C/Rust Python extensions fail to build:** Libraries like `faiss` or `hnswlib` break in minimal containers, ARM/edge devices, or restricted environments without compilers.
- **Incompatible backend/frontend formats:** Teams end up maintaining separate indexing pipelines for Python backends and JavaScript frontends.

| Capability | `offline-rag-lite` | Heavy WASM Vector DBs | Vector-Only JS/Py Libraries | Cloud Vector Databases |
| --- | --- | --- | --- | --- |
| **Runtime Dependencies** | `0` (pure TS + Python stdlib) | Multi-MB WASM + glue runtime | Often native C/Rust or npm deps | Managed SaaS + network SDK |
| **Mobile RAM Footprint** | Very low (`Int8Array` cuts vector RAM ~75% vs `Float32`) | High (WASM linear memory + DB buffers) | Moderate–High (`Float32` matrices) | Low on client, requires server |
| **Offline Resilience** | 100% offline; auto-falls back to BM25 if `embed()` fails | Offline storage, heavy cold start | Breaks without embedder | Requires internet connectivity |
| **Cross-Language Portability** | Shared `.rag` v1 binary (Python ↔ JS/IndexedDB) with SHA-256 | Engine-specific SQL dumps | Language-locked JSON/pickle | API-bound |

---

## How It Works Under the Hood

### 1. Hybrid BM25 + Int8 Quantized Vector Search + RRF

- **Exact Quantized Cosine Similarity & Rounding Parity:** Every `Float32` embedding is symmetrically quantized into signed 8-bit integers (`[-127, 127]`) using an explicit `roundHalfAwayFromZero` / `round_half_away_from_zero` helper so Python and TypeScript produce **byte-for-byte identical** `.rag` snapshots. Each quantized vector's integer L2 norm $\|q_i\|_2 = \sqrt{\sum_{j=1}^d q_{i,j}^2}$ is precomputed and stored in Section `0x02`. At query time, exact quantized cosine similarity $S_{\cos}(i) = \frac{\sum_{j=1}^d q_{u,j} q_{i,j}}{\|\mathbf{q}_u\|_2 \|\mathbf{q}_i\|_2}$ cuts vector matrix memory by **~75%** vs `Float32` while handling zero-norm vectors safely without `NaN`.
- **Precompiled BM25 Lexical Index:** Tokenizes text while preserving exact alphanumeric codes (`ERR-404`, `TAG-10042`, `ISO-2024`) and their sub-parts, storing the sorted lexical dictionary (Section `0x04`) and packed posting lists (Section `0x05`) directly in `.rag` snapshots for zero-re-tokenization hydration.
- **Namespace-Filtered Reciprocal Rank Fusion (`RRF`, `k = 60`):** Filters candidate chunk IDs by logical `namespace` inside the scoring loop before ranking, merges lexical and vector ranks via $\text{RRF}(d) = \sum_i \frac{1}{k + \text{rank}_i(d)}$, and degrades gracefully to BM25-only retrieval when `queryEmbedding` / `embed()` is omitted or fails offline (`fallbackToLexical: true`).

### 2. Portable `.rag` v2 Binary Wire Protocol (`ORAG` 7-Section Layout)

Both TypeScript and Python implement an identical, deterministic, Little-Endian **7-section** binary wire protocol (`32`-byte fixed header + `96`-byte section directory + 6 typed sections):

| Section | Offset / Alignment | Contents |
| --- | --- | --- |
| **File Header** | `0..32` (32 bytes) | `"ORAG"`, version `0x02`, flags (`bit 0 = Int8`, `bit 1 = precompiled BM25`), `dims` (`uint16`), `chunkCount` (`uint32`), `sectionCount = 6` (`uint16`), `payloadLength` (`uint32`), reserved zero bytes |
| **Section Directory** | `32..128` (`6 × 16` bytes) | 6 entries: `[sectionType: uint32, byteOffset: uint32, byteLength: uint32, elementCount: uint32]` |
| **`0x01` Integrity Digest** | `128..160` (32 bytes) | SHA-256 digest over Sections `0x02..0x06` (**integrity verification against corruption**, not cryptographic authentication) |
| **`0x02` Scales & Norms** | 8-byte aligned (`N × 8` bytes) | `Float32[N]` quantization scales + `Float32[N]` precomputed quantized vector L2 norms $\|q_i\|_2$ |
| **`0x03` Vector Matrix** | 8-byte aligned | Packed `Int8[N × d]` or `Float32[N × d]` matrix |
| **`0x04` BM25 Dictionary** | 8-byte aligned | Corpus `avgDocLength` (`float64`), `vocabSize`, UTF-8 term offset table, `uint32` document frequencies |
| **`0x05` BM25 Postings** | 4-byte aligned | `uint16[N]` document lengths, posting offsets, packed `uint32` chunk indices + `uint16` term frequencies |
| **`0x06` Cold Metadata & Text** | 4-byte aligned | Logical namespace table, `uint16[N]` chunk namespace IDs, and offset-indexed UTF-8 chunk records (`id`, `text`, canonical `metadata`) |

On `importSnapshot()`, both runtimes enforce `maxSnapshotBytes` (default `100 MiB`), validate magic bytes, version, non-overlapping section bounds, and exact lengths *before* allocating any `TypedArray` buffers, and verify the SHA-256 digest (`crypto.subtle.digest` in JS, `hashlib.sha256` in Python)—throwing `SnapshotIntegrityError` on mismatch.

### 3. Cold-Tier Lazy Materialization & Mobile Memory Guards

- **Zero-Full-Corpus-In-RAM Hydration:** When importing a `.rag` v2 snapshot into `IndexedDBStorage`, Section `0x06` is sliced chunk-by-chunk by byte offset and streamed into IndexedDB in bounded batches (`coldBatchSize: 500`) without duplicating the full raw corpus in JS heap. Only Sections `0x02..0x05` stay in the hot Worker RAM tier, and cold text is fetched from IndexedDB only for the final top-$K$ winning IDs.
- **Browser Eviction & Quota Protection:** `IndexedDBStorage` auto-requests `navigator.storage.persist()` on init and checks `navigator.storage.estimate()` before large writes (≥ `64 KiB`), throwing `StorageQuotaError` when space is low.
- **Logical Partitioning & Cache Hygiene:** Namespace filtering provides **logical partitioning** (not cryptographic tenant isolation). The bounded LRU query cache (`maxCacheEntries: 100`) is automatically cleared on `visibilitychange` when `document.hidden` becomes `true`.
- **Deterministic Buffer Zeroing:** `destroy({ wipeStorage?: boolean })` zeroes all tracked `Int8Array` and `Float32Array` views via `.fill(0)`, clears caches, removes listeners, and optionally wipes IndexedDB or SQLite files.

### 4. Chat Context Token Budgeting (`buildChatContext`)

`buildChatContext` / `build_chat_context` selects top-$K$ results within `maxTokens` (default `1500`), deduplicates overlapping chunks, escapes literal `</retrieved_context>` sequences inside chunk text, and wraps output in `<retrieved_context>...</retrieved_context>` **structural context delimiters** (note: structural framing helps separate retrieved data from instructions, but is not a complete prompt-injection defense on its own).

---

## Quick Start & End-to-End Recipes

### Recipe 1: Pre-Build `knowledge.rag` in Python (`SQLiteStorage`)

```bash
pip install offline-rag-lite
```

```python
from pathlib import Path
from offline_rag_lite import OfflineRag, SQLiteStorage

def my_embedder(texts: list[str]) -> list[list[float]]:
    # Plug in any local or remote embedding model (OpenAI, Gemini, Ollama, ONNX, etc.)
    return [embed_text(t) for t in texts]

rag = OfflineRag(
    storage=SQLiteStorage("knowledge.sqlite3"),
    embed=my_embedder,
    chunk_size=512,
    overlap=64,
    quantization="int8",
)

rag.add_documents([
    {
        "id": "offline-faq",
        "namespace": "support",
        "text": "Error code ERR-404 means the local snapshot must be re-synced once online.",
        "metadata": {"source": "faq.md"},
    },
    {
        "id": "battery-guide",
        "namespace": "support",
        "text": "Running search inside a Web Worker keeps mobile chat scrolling at 60fps.",
        "metadata": {"source": "mobile.md"},
    },
])

# Export portable Int8 binary snapshot with SHA-256 integrity checksum
Path("knowledge.rag").write_bytes(rag.export_snapshot(namespace="support"))
rag.destroy(wipe_storage=False)
```

### Recipe 2: Hydrate `knowledge.rag` in Browser `IndexedDB` + Web Worker

```bash
npm install offline-rag-lite
```

```ts
// rag.worker.ts — runs off the main thread
import { IndexedDBStorage } from 'offline-rag-lite';
import { attachRagWorkerHost } from 'offline-rag-lite/worker';

attachRagWorkerHost(self, {
  storage: new IndexedDBStorage({ dbName: 'mobile-chat-rag' }),
  // Optional: omit or pass an embedder; falls back to BM25 if offline
  fallbackToLexical: true,
  maxCacheEntries: 100,
});
```

```ts
// chat.ts — main UI thread
import { createRagWorker } from 'offline-rag-lite/worker';

const worker = new Worker(new URL('./rag.worker.ts', import.meta.url), { type: 'module' });
const rag = createRagWorker(worker);

// Hydrate Python-built .rag snapshot into IndexedDB (verifies SHA-256)
const res = await fetch('/assets/knowledge.rag');
const bytes = new Uint8Array(await res.arrayBuffer());
await rag.importSnapshot(bytes, { replace: true });

// Query and format token-budgeted chat context
const { context, estimatedTokens, truncated } = await rag.buildChatContext(
  'How do I resolve ERR-404?',
  { namespace: 'support', topK: 5 },
  { maxTokens: 1500 }
);

console.log(context);
// <retrieved_context>
// Error code ERR-404 means the local snapshot must be re-synced once online.
// </retrieved_context>

// Deterministic cleanup when closing the chat drawer
await rag.destroy({ wipeStorage: false });
rag.terminate();
```

### Recipe 3: Framework Hooks (`React`, `Vue 3`, `Angular`)

**React (`offline-rag-lite/react`):**

```tsx
import { IndexedDBStorage } from 'offline-rag-lite';
import { useOfflineRag } from 'offline-rag-lite/react';

export function ChatDrawer() {
  const { context, loading, buildChatContext } = useOfflineRag({
    storage: new IndexedDBStorage({ dbName: 'chat-rag' }),
    destroyOnUnmount: true,
  });

  return (
    <button disabled={loading} onClick={() => buildChatContext('ERR-404', { namespace: 'support' })}>
      Retrieve Context ({context?.estimatedTokens ?? 0} tokens)
    </button>
  );
}
```

**Vue 3 (`offline-rag-lite/vue`):**

```ts
import { IndexedDBStorage } from 'offline-rag-lite';
import { useOfflineRag } from 'offline-rag-lite/vue';

const { context, loading, buildChatContext } = useOfflineRag({
  storage: new IndexedDBStorage({ dbName: 'chat-rag' }),
  destroyOnUnmount: true,
});
```

**Angular (`offline-rag-lite/angular`):**

```ts
import { inject } from '@angular/core';
import { OfflineRagService } from 'offline-rag-lite/angular';

export class ChatComponent {
  private readonly rag = inject(OfflineRagService);

  async ask(query: string) {
    return this.rag.buildChatContext(query, { namespace: 'support' }, { maxTokens: 1500 });
  }
}
```

---

## Packages

| Package | Directory | Registry | Guide |
| --- | --- | --- | --- |
| `offline-rag-lite` (TypeScript/JS) | [`packages/js`](./packages/js) | [npm](https://www.npmjs.com/package/offline-rag-lite) | [`packages/js/README.md`](./packages/js/README.md) |
| `offline-rag-lite` (Python 3.9+) | [`packages/python`](./packages/python) | [PyPI](https://pypi.org/project/offline-rag-lite/) | [`packages/python/README.md`](./packages/python/README.md) |

---

## API Reference

### TypeScript Core Options (`createOfflineRag(options)`)

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `storage` | `StorageAdapter` | `new MemoryStorage()` | Backing store (`MemoryStorage` or `IndexedDBStorage`) |
| `embed` | `EmbedFunction` | `undefined` | External `(texts: string[]) => Promise<VectorLike[]> \| VectorLike[]` callback |
| `chunkOptions` | `ChunkOptions` | `{ chunkSize: 512, overlap: 64 }` | Default chunking settings used by `addDocuments()` |
| `quantization` | `'int8' \| 'float32'` | `'int8'` | Vector storage and snapshot quantization mode |
| `maxCacheEntries` | `number` | `100` | Bounded LRU query cache size (`0` disables caching) |
| `defaultNamespace` | `string` | `'default'` | Default namespace when omitted in documents or queries |
| `fallbackToLexical` | `boolean` | `true` | Automatically fall back to BM25 lexical search if `embed()` throws |

### Python Core Options (`OfflineRag(...)`)

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `storage` | `Optional[StorageAdapter]` | `MemoryStorage()` | Backing store (`MemoryStorage` or `SQLiteStorage`) |
| `embed` | `Optional[EmbedFunction]` | `None` | External `Callable[[List[str]], Sequence[Sequence[float]]]` callback |
| `chunk_size` | `int` | `512` | Maximum characters per chunk in `add_documents()` |
| `overlap` | `int` | `64` | Character overlap between adjacent chunks |
| `quantization` | `str` | `"int8"` | Vector storage & snapshot quantization (`"int8"` or `"float32"`) |
| `max_cache_entries` | `int` | `100` | Bounded LRU query cache size (`0` disables caching) |
| `default_namespace` | `str` | `"default"` | Default namespace when omitted |
| `fallback_to_lexical` | `bool` | `True` | Fall back to BM25 lexical search if `embed()` raises |

See [`packages/js/README.md`](./packages/js/README.md) and [`packages/python/README.md`](./packages/python/README.md) for the complete method, storage adapter, snapshot, and subpath API tables.

---

## When NOT to Use (Non-Goals)

- **Millions of vectors / multi-tenant server clusters:** `offline-rag-lite` uses exact linear Int8 scans tuned for hundreds to tens of thousands of local/mobile chunks. For multi-million-vector workloads, use a dedicated server-side HNSW/IVF database (Qdrant, pgvector, Milvus, Pinecone).
- **Bundled ML embedding weights:** This library intentionally ships zero model weights so your bundle stays tiny and framework-agnostic; bring your own `embed()` callback or use BM25-only mode.
- **Distributed real-time write replication:** `.rag` snapshots are designed for immutable or periodic client hydration and local-first storage, not multi-writer distributed consensus.

## License

MIT © [Kotcherla Murali Krishna](https://github.com/mkkotcherla)
