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

- **Int8 Scalar Quantization:** Every `Float32` embedding is symmetrically quantized into signed 8-bit integers (`[-127, 127]`) with a single `float32` scale factor (`scale = max(|v|) / 127`). Cosine similarity runs directly over `Int8` arrays (positive scales cancel out), cutting vector heap memory by **~75%** while preserving cosine correlation within `< 0.01`.
- **Built-in BM25 Lexical Scorer:** Tokenizes text while preserving exact alphanumeric codes (`ERR-404`, `SKU_123`) and their sub-parts, scoring with Okapi BM25 (`k1 = 1.5`, `b = 0.75`). In Python `SQLiteStorage`, `FTS5` is used automatically when available with a transparent pure-Python BM25 fallback.
- **Reciprocal Rank Fusion (`RRF`, `k = 60`):** Merges lexical and vector rankings via $\text{RRF}(d) = \sum_i \frac{1}{k + \text{rank}_i(d)}$ without fragile score normalization. If no embedder is provided—or if `embed()` throws when a mobile device goes offline mid-chat—the engine automatically degrades to BM25-only retrieval (`fallbackToLexical: true`).

### 2. Portable `.rag` Binary Snapshot Format (`ORAG` v1)

Both TypeScript and Python implement the exact same Little-Endian binary layout so an index built in Python loads directly into mobile browser `IndexedDB` (and vice versa):

| Offset | Size | Field | Description |
| --- | --- | --- | --- |
| `0..4` | 4 bytes | Magic (`"ORAG"`) | Identifies `offline-rag-lite` snapshot |
| `4` | 1 byte | Version (`0x01`) | Format version |
| `5` | 1 byte | Quantization (`uint8`) | `0 = float32`, `1 = int8` |
| `6..8` | 2 bytes | Dimensions (`uint16`) | Embedding dimensions (`0` for lexical-only) |
| `8..12` | 4 bytes | Chunk Count (`uint32`) | Number of chunks in payload |
| `12..44` | 32 bytes | SHA-256 Digest | Integrity checksum over payload `[44..EOF]` |
| `44..EOF` | variable | Payload | Presence mask (`chunkCount` bytes) + packed `Int8`/`Float32` matrix + `float32` scales (if `int8`) + `uint32` length + UTF-8 JSON chunk metadata |

Any single-bit corruption, truncation, or tampering causes `decodeSnapshot()` / `decode_snapshot()` to reject the file with `SnapshotError`.

### 3. Mobile Storage & Memory Guards

- **Hot/Cold Persistence:** `IndexedDBStorage` persists chunks on disk while active `Int8Array` vectors and BM25 tokens stay compact in memory (or inside a Web Worker via `offline-rag-lite/worker`).
- **Browser Eviction & Quota Protection:** `IndexedDBStorage` automatically calls `navigator.storage.persist()` on init and checks `navigator.storage.estimate()` before writes exceeding `quotaCheckThresholdBytes` (default `64 KiB`), throwing `StorageQuotaError` instead of silently crashing.
- **Bounded LRU Cache & Namespace Isolation:** Repeated queries hit an in-memory LRU cache (`maxCacheEntries: 100`), automatically invalidated on writes or `deleteNamespace(ns)`. Every query is strictly scoped to a single `namespace`.
- **Deterministic Buffer Zeroing:** Calling `destroy({ wipeStorage?: boolean })` zeroes all tracked `Int8Array` buffers in place (`.fill(0)`), clears caches, and optionally wipes persistent IndexedDB or SQLite files.

### 4. Chat Context Token Budgeting (`buildChatContext`)

`buildChatContext` / `build_chat_context` selects top-$K$ results within a configurable `maxTokens` budget (default `1500`), deduplicates exact/near-duplicate chunks (≥ 85% token Jaccard overlap) and trims overlapping chunk boundaries, escapes any literal `</retrieved_context>` sequences inside untrusted text to mitigate indirect prompt injection, and wraps the output in `<retrieved_context>...</retrieved_context>` tags.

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
