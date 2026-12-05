#!/usr/bin/env node
/**
 * Reproducible JavaScript / Node.js benchmark harness for offline-rag-lite v2 (.rag wire protocol).
 *
 * Reads the deterministic .rag snapshots and parity fixtures produced by `bench_python.py`,
 * measures JS hydration, isolated vector matrix memory vs V8 heapUsed, query latency
 * (10 warm-up + 100 timed repetitions: mean, p50, p95, 95% CI), retrieval quality,
 * and cross-runtime byte-for-byte parity, then writes combined results to
 * `benchmarks/results/latest.json` and prints Markdown tables.
 */

import { createHash } from 'node:crypto';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, '..');
const RESULTS_DIR = join(REPO_ROOT, 'benchmarks', 'results');

const distEntry = join(REPO_ROOT, 'packages', 'js', 'dist', 'index.mjs');
if (!existsSync(distEntry)) {
  console.error('Missing built JS dist/index.mjs. Run `cd packages/js && npm run build` first.');
  process.exit(1);
}

const {
  MemoryStorage,
  createOfflineRag,
  encodeSnapshot,
  quantizeInt8,
  tokenize,
} = await import(distEntry);

function percentile(sorted, p) {
  if (sorted.length === 0) return 0;
  const k = (sorted.length - 1) * (p / 100);
  const f = Math.floor(k);
  const c = Math.ceil(k);
  if (f === c) return sorted[k];
  return sorted[f] + (sorted[c] - sorted[f]) * (k - f);
}

function latencyStats(samples) {
  const s = [...samples].sort((a, b) => a - b);
  const mean = s.reduce((a, b) => a + b, 0) / s.length;
  const variance =
    s.length > 1 ? s.reduce((acc, v) => acc + (v - mean) ** 2, 0) / (s.length - 1) : 0;
  const ci95 = s.length > 1 ? 1.96 * Math.sqrt(variance / s.length) : 0;
  return {
    mean_ms: Number(mean.toFixed(3)),
    p50_ms: Number(percentile(s, 50).toFixed(3)),
    p95_ms: Number(percentile(s, 95).toFixed(3)),
    ci95_ms: Number(ci95.toFixed(3)),
    n: s.length,
  };
}

async function evalIrMetrics(rag, queries, qrels, mode) {
  let recall5 = 0;
  let mrr10 = 0;
  let ndcg10 = 0;

  for (const q of queries) {
    const relSet = new Set(qrels[q.id]);
    const hits = await rag.search(q.text, {
      topK: 10,
      namespace: q.namespace,
      mode,
      queryEmbedding: mode === 'lexical' ? undefined : q.embedding,
    });
    const ids = hits.map((h) => h.id);

    const top5Hits = ids.slice(0, 5).filter((id) => relSet.has(id)).length;
    recall5 += top5Hits / Math.max(1, relSet.size);

    let rr = 0;
    for (let i = 0; i < Math.min(10, ids.length); i++) {
      if (relSet.has(ids[i])) {
        rr = 1 / (i + 1);
        break;
      }
    }
    mrr10 += rr;

    let dcg = 0;
    for (let i = 0; i < Math.min(10, ids.length); i++) {
      if (relSet.has(ids[i])) {
        dcg += 1 / Math.log2(i + 2);
      }
    }
    let idcg = 0;
    for (let i = 0; i < Math.min(10, relSet.size); i++) {
      idcg += 1 / Math.log2(i + 2);
    }
    ndcg10 += idcg > 0 ? dcg / idcg : 0;
  }

  const n = Math.max(1, queries.length);
  return {
    recall_at_5: Number((recall5 / n).toFixed(4)),
    mrr_at_10: Number((mrr10 / n).toFixed(4)),
    ndcg_at_10: Number((ndcg10 / n).toFixed(4)),
  };
}

async function verifyCrossRuntimeParity() {
  const fixturePath = join(RESULTS_DIR, 'parity_fixture.json');
  const pySnapPath = join(RESULTS_DIR, 'parity_python.rag');
  const fixture = JSON.parse(readFileSync(fixturePath, 'utf-8'));
  const pyBytes = new Uint8Array(readFileSync(pySnapPath));

  // Encode identical docs & embeddings in JS
  const stored = fixture.docs.map((doc, idx) => {
    const q = quantizeInt8(fixture.embeddings[idx]);
    return {
      id: doc.id,
      namespace: doc.namespace,
      text: doc.text,
      metadata: doc.metadata,
      bm25Tokens: tokenize(doc.text),
      vectorInt8: q.vector,
      vectorScale: q.scale,
      vectorNorm: q.norm,
    };
  });
  const jsBytes = encodeSnapshot(stored, 'int8');
  const jsSha256 = createHash('sha256').update(jsBytes).digest('hex');

  let differingBytes = 0;
  const maxLen = Math.max(jsBytes.byteLength, pyBytes.byteLength);
  for (let i = 0; i < maxLen; i++) {
    if (jsBytes[i] !== pyBytes[i]) differingBytes++;
  }

  // Hydrate Python-exported .rag into JS and verify identical top-5 rankings
  const rag = createOfflineRag({ storage: new MemoryStorage(), maxCacheEntries: 0 });
  await rag.importSnapshot(pyBytes, { replace: true });
  let rankingMatches = 0;
  for (const q of fixture.queries) {
    const hits = await rag.search(q.text, {
      topK: 5,
      namespace: q.namespace,
      mode: 'hybrid',
      queryEmbedding: q.embedding,
    });
    const jsIds = hits.map((h) => h.id);
    const pyIds = fixture.python_top5[q.id];
    if (JSON.stringify(jsIds) === JSON.stringify(pyIds)) {
      rankingMatches++;
    }
  }
  await rag.destroy();

  return {
    byte_identical: differingBytes === 0 && jsSha256 === fixture.python_sha256,
    differing_bytes: differingBytes,
    python_bytes_len: pyBytes.byteLength,
    js_bytes_len: jsBytes.byteLength,
    python_sha256: fixture.python_sha256,
    js_sha256: jsSha256,
    top5_ranking_exact_matches: `${rankingMatches}/${fixture.queries.length}`,
  };
}

async function main() {
  const pyResults = JSON.parse(readFileSync(join(RESULTS_DIR, 'python_results.json'), 'utf-8'));
  const { queries, qrels } = JSON.parse(
    readFileSync(join(RESULTS_DIR, 'queries_5000.json'), 'utf-8')
  );

  const warmup = pyResults.warmup ?? 10;
  const reps = pyResults.reps ?? 100;
  const dims = pyResults.dims ?? 384;

  const parity = await verifyCrossRuntimeParity();
  const jsScales = [];

  for (const pyScale of pyResults.scales) {
    const n = pyScale.n_chunks;
    console.log(`\n[Node.js ${process.version}] Benchmarking N=${n.toLocaleString()}, d=${dims} ...`);

    const snapI8 = new Uint8Array(readFileSync(join(RESULTS_DIR, `bench_${n}_int8.rag`)));
    const snapF32 = new Uint8Array(readFileSync(join(RESULTS_DIR, `bench_${n}_float32.rag`)));

    const heapBefore = process.memoryUsage().heapUsed;
    const t0 = performance.now();
    const ragI8 = createOfflineRag({ storage: new MemoryStorage(), maxCacheEntries: 0 });
    await ragI8.importSnapshot(snapI8, { replace: true });
    const hydrateMs = performance.now() - t0;
    const heapAfter = process.memoryUsage().heapUsed;
    const rssAfter = process.memoryUsage().rss;

    // Warm-up
    for (let i = 0; i < warmup; i++) {
      const q = queries[i % queries.length];
      await ragI8.search(q.text, {
        topK: 5,
        namespace: q.namespace,
        mode: 'hybrid',
        queryEmbedding: q.embedding,
      });
    }

    // 100 timed query repetitions
    const samples = [];
    for (let i = 0; i < reps; i++) {
      const q = queries[i % queries.length];
      const qt0 = performance.now();
      await ragI8.search(q.text, {
        topK: 5,
        namespace: q.namespace,
        mode: 'hybrid',
        queryEmbedding: q.embedding,
      });
      samples.push(performance.now() - qt0);
    }

    const quality = {};
    if (n === pyResults.scales[0].n_chunks) {
      quality.bm25_only = await evalIrMetrics(ragI8, queries, qrels, 'lexical');
      quality.int8_only = await evalIrMetrics(ragI8, queries, qrels, 'vector');
      quality.orag_hybrid = await evalIrMetrics(ragI8, queries, qrels, 'hybrid');

      const ragF32 = createOfflineRag({ storage: new MemoryStorage(), maxCacheEntries: 0 });
      await ragF32.importSnapshot(snapF32, { replace: true });
      quality.float32_only = await evalIrMetrics(ragF32, queries, qrels, 'vector');
      await ragF32.destroy();
    }

    await ragI8.destroy();

    jsScales.push({
      n_chunks: n,
      dims,
      snapshot_bytes: pyScale.snapshot_bytes,
      memory_mb: {
        isolated_vector_matrix_float32_mb: Number(((n * dims * 4) / 1048576).toFixed(3)),
        isolated_vector_matrix_int8_mb: Number(((n * dims) / 1048576).toFixed(3)),
        js_heap_delta_mb: Number((Math.max(0, heapAfter - heapBefore) / 1048576).toFixed(3)),
        js_heap_used_mb: Number((heapAfter / 1048576).toFixed(3)),
        js_rss_mb: Number((rssAfter / 1048576).toFixed(3)),
      },
      hydration_ms: Number(hydrateMs.toFixed(2)),
      query_latency_hybrid: latencyStats(samples),
      retrieval_quality: quality,
    });
  }

  const combined = {
    generated_at: new Date().toISOString(),
    node_version: process.version,
    python_version: pyResults.runtime,
    cross_runtime_parity: parity,
    python: pyResults,
    javascript: {
      runtime: `Node.js ${process.version}`,
      dims,
      warmup,
      reps,
      scales: jsScales,
    },
  };

  const latestPath = join(RESULTS_DIR, 'latest.json');
  writeFileSync(latestPath, JSON.stringify(combined, null, 2));

  console.log('\n### Cross-Runtime Byte-Parity Verification (Python <-> TypeScript)');
  console.log(
    `- Byte-identical \`.rag\` v2 snapshot: **${parity.byte_identical ? 'PASS (0 differing bytes)' : 'FAIL'}** (${parity.js_bytes_len} bytes, SHA-256: \`${parity.js_sha256}\`)`
  );
  console.log(`- Identical Top-5 hybrid rankings: **${parity.top5_ranking_exact_matches}**`);

  console.log('\n### JavaScript / Node.js Benchmark Summary (d=384)');
  console.log(
    '| N Chunks | Float32 `.rag` (MB) | Int8 `.rag` (MB) | Size Reduction | Vec Matrix Int8 (MB) | V8 Heap Used (MB) | Hydration (ms) | Query Mean (ms) | p50 (ms) | p95 (ms) | 95% CI |'
  );
  console.log(
    '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'
  );
  for (const r of jsScales) {
    const sb = r.snapshot_bytes;
    const lat = r.query_latency_hybrid;
    console.log(
      `| ${r.n_chunks.toLocaleString()} | ${(sb.float32 / 1048576).toFixed(2)} | ${(sb.int8 / 1048576).toFixed(2)} | ${sb.reduction_pct.toFixed(1)}% | ${r.memory_mb.isolated_vector_matrix_int8_mb.toFixed(2)} | ${r.memory_mb.js_heap_used_mb.toFixed(2)} | ${r.hydration_ms.toFixed(1)} | ${lat.mean_ms.toFixed(2)} | ${lat.p50_ms.toFixed(2)} | ${lat.p95_ms.toFixed(2)} | ±${lat.ci95_ms.toFixed(2)} |`
    );
  }

  if (jsScales.length > 0 && jsScales[0].retrieval_quality.orag_hybrid) {
    console.log('\n### JavaScript Retrieval Quality (N=5,000, d=384)');
    console.log('| Mode | Recall@5 | MRR@10 | nDCG@10 |');
    console.log('| --- | ---: | ---: | ---: |');
    for (const [modeName, m] of Object.entries(jsScales[0].retrieval_quality)) {
      console.log(
        `| ${modeName} | ${m.recall_at_5.toFixed(4)} | ${m.mrr_at_10.toFixed(4)} | ${m.ndcg_at_10.toFixed(4)} |`
      );
    }
  }

  console.log(`\nSaved combined benchmark results to ${latestPath}`);
}

await main();
