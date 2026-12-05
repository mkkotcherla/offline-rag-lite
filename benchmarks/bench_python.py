#!/usr/bin/env python3
"""Reproducible Python benchmark harness for offline-rag-lite v2 (.rag wire protocol).

Measures across N = 5,000, 25,000, and 50,000 chunks (d = 384):
  1. Exact .rag file sizes on disk (Float32 vs Int8 + precompiled BM25 sections)
  2. Isolated vector matrix memory vs total tracemalloc peak/current heap during hydration & querying
  3. Query latency (10 warm-up + 100 timed repetitions: mean, p50, p95, 95% CI)
  4. Retrieval quality (Recall@5, MRR@10, nDCG@10) across BM25-only, Float32-only, Int8-only, ORAG Hybrid
  5. Writes deterministic parity fixture for cross-runtime byte-parity verification with bench_js.mjs
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import statistics
import sys
import time
import tracemalloc
from array import array
from pathlib import Path
from typing import Any, Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "packages" / "python" / "src"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from generate_corpus import generate_dataset  # noqa: E402
from offline_rag_lite import (  # noqa: E402
    MemoryStorage,
    OfflineRag,
    StoredChunk,
    compute_float32_norm,
    compute_int8_norm,
    encode_snapshot,
    quantize_int8,
    tokenize,
)


def _percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def _latency_stats(samples_ms: List[float]) -> Dict[str, float]:
    s = sorted(samples_ms)
    mean = statistics.mean(s)
    stdev = statistics.stdev(s) if len(s) > 1 else 0.0
    ci95 = 1.96 * (stdev / math.sqrt(len(s))) if len(s) > 1 else 0.0
    return {
        "mean_ms": round(mean, 3),
        "p50_ms": round(_percentile(s, 50), 3),
        "p95_ms": round(_percentile(s, 95), 3),
        "ci95_ms": round(ci95, 3),
        "n": len(s),
    }


def _eval_ir_metrics(
    rag: OfflineRag,
    queries: Sequence[Dict[str, Any]],
    qrels: Dict[str, List[str]],
    mode: str,
) -> Dict[str, float]:
    recall5_sum = 0.0
    mrr10_sum = 0.0
    ndcg10_sum = 0.0

    for q in queries:
        rel_set = set(qrels[q["id"]])
        q_emb = None if mode == "lexical" else q["embedding"]
        hits = rag.search(
            q["text"],
            top_k=10,
            namespace=q["namespace"],
            mode=mode,
            query_embedding=q_emb,
        )
        hit_ids = [h.id for h in hits]

        # Recall@5
        top5_hits = sum(1 for cid in hit_ids[:5] if cid in rel_set)
        recall5_sum += top5_hits / max(1, len(rel_set))

        # MRR@10
        rr = 0.0
        for rank, cid in enumerate(hit_ids[:10], start=1):
            if cid in rel_set:
                rr = 1.0 / rank
                break
        mrr10_sum += rr

        # nDCG@10 (binary relevance)
        dcg = 0.0
        for rank, cid in enumerate(hit_ids[:10], start=1):
            if cid in rel_set:
                dcg += 1.0 / math.log2(rank + 1)
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(rel_set), 10) + 1))
        ndcg10_sum += (dcg / idcg) if idcg > 0 else 0.0

    n_q = max(1, len(queries))
    return {
        "recall_at_5": round(recall5_sum / n_q, 4),
        "mrr_at_10": round(mrr10_sum / n_q, 4),
        "ndcg_at_10": round(ndcg10_sum / n_q, 4),
    }


def _build_stored_chunks(
    docs: Sequence[Dict[str, Any]],
    embeddings: Sequence[Sequence[float]],
    quantization: str,
) -> List[StoredChunk]:
    chunks: List[StoredChunk] = []
    for doc, vec in zip(docs, embeddings):
        c = StoredChunk(
            id=doc["id"],
            namespace=doc["namespace"],
            text=doc["text"],
            metadata=doc["metadata"],
            bm25_tokens=tokenize(doc["text"]),
        )
        if quantization == "int8":
            q_vec, scale = quantize_int8(vec)
            c.vector_int8 = q_vec
            c.vector_scale = scale
            c.vector_norm = compute_int8_norm(q_vec)
        else:
            f32_vec = array("f", vec)
            c.vector_float32 = f32_vec
            c.vector_scale = 1.0
            c.vector_norm = compute_float32_norm(f32_vec)
        chunks.append(c)
    return chunks


def run_scale(
    n_chunks: int,
    dims: int,
    warmup: int,
    reps: int,
    out_dir: Path,
    eval_quality: bool,
) -> Dict[str, Any]:
    print(f"\n[Python] Benchmarking N={n_chunks:,}, d={dims} ...")
    dataset = generate_dataset(n_chunks=n_chunks, dims=dims, n_queries=60, seed=42)
    docs = dataset["docs"]
    embeddings = dataset["embeddings"]
    queries = dataset["queries"]
    qrels = dataset["qrels"]

    # Build Float32 and Int8 v2 .rag snapshots
    chunks_f32 = _build_stored_chunks(docs, embeddings, "float32")
    snap_f32 = encode_snapshot(chunks_f32, quantization="float32")
    del chunks_f32

    chunks_i8 = _build_stored_chunks(docs, embeddings, "int8")
    snap_i8 = encode_snapshot(chunks_i8, quantization="int8")
    del chunks_i8

    # Save Int8 + Float32 snapshots for bench_js.mjs to hydrate & benchmark identically
    snap_i8_path = out_dir / f"bench_{n_chunks}_int8.rag"
    snap_f32_path = out_dir / f"bench_{n_chunks}_float32.rag"
    snap_i8_path.write_bytes(snap_i8)
    snap_f32_path.write_bytes(snap_f32)

    if n_chunks == 5000:
        # Save queries/qrels for JS quality & parity benchmarks
        (out_dir / "queries_5000.json").write_text(
            json.dumps({"queries": queries, "qrels": qrels}), encoding="utf-8"
        )

    # Measure hydration time & tracemalloc memory for Int8
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    rag_i8 = OfflineRag(storage=MemoryStorage(), quantization="int8", max_cache_entries=0)
    rag_i8.import_snapshot(snap_i8, replace=True)
    hydrate_ms = (time.perf_counter() - t0) * 1000.0
    cur_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Warm-up + timed hybrid query latency (cache disabled to measure real scan latency)
    for i in range(warmup):
        q = queries[i % len(queries)]
        rag_i8.search(
            q["text"],
            top_k=5,
            namespace=q["namespace"],
            mode="hybrid",
            query_embedding=q["embedding"],
        )

    latencies_ms: List[float] = []
    for i in range(reps):
        q = queries[i % len(queries)]
        qt0 = time.perf_counter()
        rag_i8.search(
            q["text"],
            top_k=5,
            namespace=q["namespace"],
            mode="hybrid",
            query_embedding=q["embedding"],
        )
        latencies_ms.append((time.perf_counter() - qt0) * 1000.0)

    quality: Dict[str, Dict[str, float]] = {}
    if eval_quality:
        quality["bm25_only"] = _eval_ir_metrics(rag_i8, queries, qrels, mode="lexical")
        quality["int8_only"] = _eval_ir_metrics(rag_i8, queries, qrels, mode="vector")
        quality["orag_hybrid"] = _eval_ir_metrics(rag_i8, queries, qrels, mode="hybrid")

        rag_f32 = OfflineRag(storage=MemoryStorage(), quantization="float32", max_cache_entries=0)
        rag_f32.import_snapshot(snap_f32, replace=True)
        quality["float32_only"] = _eval_ir_metrics(rag_f32, queries, qrels, mode="vector")
        rag_f32.destroy()

    rag_i8.destroy()

    isolated_i8_mb = (n_chunks * dims) / (1024 * 1024)
    isolated_f32_mb = (n_chunks * dims * 4) / (1024 * 1024)

    return {
        "n_chunks": n_chunks,
        "dims": dims,
        "snapshot_bytes": {
            "float32": len(snap_f32),
            "int8": len(snap_i8),
            "reduction_pct": round((1.0 - len(snap_i8) / len(snap_f32)) * 100.0, 2),
        },
        "memory_mb": {
            "isolated_vector_matrix_float32_mb": round(isolated_f32_mb, 3),
            "isolated_vector_matrix_int8_mb": round(isolated_i8_mb, 3),
            "python_tracemalloc_current_mb": round(cur_mem / (1024 * 1024), 3),
            "python_tracemalloc_peak_mb": round(peak_mem / (1024 * 1024), 3),
        },
        "hydration_ms": round(hydrate_ms, 2),
        "query_latency_hybrid": _latency_stats(latencies_ms),
        "retrieval_quality": quality,
    }


def write_parity_fixture(out_dir: Path) -> Dict[str, Any]:
    """Generate a 100-chunk parity fixture and Python-encoded .rag bytes for byte-level JS comparison."""
    ds = generate_dataset(n_chunks=100, dims=384, n_queries=10, seed=777)
    chunks = _build_stored_chunks(ds["docs"], ds["embeddings"], "int8")
    py_bytes = encode_snapshot(chunks, quantization="int8")

    rag = OfflineRag(storage=MemoryStorage(), quantization="int8", max_cache_entries=0)
    rag.import_snapshot(py_bytes, replace=True)
    top_rankings: Dict[str, List[str]] = {}
    for q in ds["queries"]:
        hits = rag.search(
            q["text"],
            top_k=5,
            namespace=q["namespace"],
            mode="hybrid",
            query_embedding=q["embedding"],
        )
        top_rankings[q["id"]] = [h.id for h in hits]
    rag.destroy()

    (out_dir / "parity_python.rag").write_bytes(py_bytes)
    (out_dir / "parity_fixture.json").write_text(
        json.dumps(
            {
                "docs": ds["docs"],
                "embeddings": ds["embeddings"],
                "queries": ds["queries"],
                "python_sha256": hashlib.sha256(py_bytes).hexdigest(),
                "python_bytes_len": len(py_bytes),
                "python_top5": top_rankings,
            }
        ),
        encoding="utf-8",
    )
    return {
        "python_sha256": hashlib.sha256(py_bytes).hexdigest(),
        "python_bytes_len": len(py_bytes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Python benchmarks for offline-rag-lite.")
    parser.add_argument("--scales", type=int, nargs="+", default=[5000, 25000, 50000])
    parser.add_argument("--dims", type=int, default=384)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "benchmarks" / "results")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    parity_meta = write_parity_fixture(args.out_dir)

    scale_results: List[Dict[str, Any]] = []
    for n in args.scales:
        # Evaluate full IR quality on N=5,000 (and any single-scale run)
        res = run_scale(
            n_chunks=n,
            dims=args.dims,
            warmup=args.warmup,
            reps=args.reps,
            out_dir=args.out_dir,
            eval_quality=(n == args.scales[0]),
        )
        scale_results.append(res)

    py_out = {
        "runtime": f"Python {sys.version.split()[0]}",
        "dims": args.dims,
        "warmup": args.warmup,
        "reps": args.reps,
        "parity_python": parity_meta,
        "scales": scale_results,
    }
    (args.out_dir / "python_results.json").write_text(json.dumps(py_out, indent=2), encoding="utf-8")

    print("\n### Python Benchmark Summary (d=384)")
    print("| N Chunks | Float32 `.rag` (MB) | Int8 `.rag` (MB) | Size Reduction | Vec Matrix Int8 (MB) | Hydration (ms) | Query Mean (ms) | p50 (ms) | p95 (ms) | 95% CI |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in scale_results:
        sb = r["snapshot_bytes"]
        lat = r["query_latency_hybrid"]
        print(
            f"| {r['n_chunks']:,} | {sb['float32'] / 1048576:.2f} | {sb['int8'] / 1048576:.2f} | "
            f"{sb['reduction_pct']:.1f}% | {r['memory_mb']['isolated_vector_matrix_int8_mb']:.2f} | "
            f"{r['hydration_ms']:.1f} | {lat['mean_ms']:.2f} | {lat['p50_ms']:.2f} | {lat['p95_ms']:.2f} | ±{lat['ci95_ms']:.2f} |"
        )

    if scale_results and scale_results[0]["retrieval_quality"]:
        print("\n### Retrieval Quality (N=5,000, d=384, 60 Mixed Conceptual + Exact-ID + Hybrid Queries)")
        print("| Mode | Recall@5 | MRR@10 | nDCG@10 |")
        print("| --- | ---: | ---: | ---: |")
        for mode_name, m in scale_results[0]["retrieval_quality"].items():
            print(f"| {mode_name} | {m['recall_at_5']:.4f} | {m['mrr_at_10']:.4f} | {m['ndcg_at_10']:.4f} |")


if __name__ == "__main__":
    main()
