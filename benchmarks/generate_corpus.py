#!/usr/bin/env python3
"""Deterministic, zero-dependency benchmark corpus & qrels generator for offline-rag-lite.

Generates a reproducible synthetic evaluation dataset (or loads a local BEIR-style JSONL corpus
when --beir-dir is supplied) with ground-truth qrels mixing:
  1. Conceptual / semantic queries (synonym phrasing without lexical overlap)
  2. Exact alphanumeric identifier queries (TAG-XXXX, ISO-XXXX)
  3. Hybrid queries combining conceptual context + exact identifiers
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TOPICS: List[Tuple[str, List[str], List[str]]] = [
    (
        "mobile_storage",
        ["indexeddb", "persistence", "eviction", "quota", "pwa", "cache", "storage"],
        ["browser database", "offline persistence", "disk space limit", "eviction policy"],
    ),
    (
        "quantization",
        ["int8", "scalar", "compression", "heap", "memory", "float32", "footprint"],
        ["byte compression", "low ram footprint", "compact vector representation"],
    ),
    (
        "network_offline",
        ["airplane", "connectivity", "sync", "fallback", "lexical", "disconnect"],
        ["no internet signal", "disconnected chat", "network drop resilience"],
    ),
    (
        "medical_triage",
        ["dosage", "contraindication", "triage", "protocol", "symptom", "pediatric"],
        ["clinical guidance", "patient assessment", "treatment contraindications"],
    ),
    (
        "industrial_field",
        ["turbine", "valve", "pressure", "calibration", "torque", "maintenance"],
        ["hydraulic regulator", "sensor recalibration", "field inspection checklist"],
    ),
    (
        "aviation_ops",
        ["altimeter", "runway", "checklist", "avionics", "transponder", "approach"],
        ["flight deck procedure", "instrument landing", "cockpit diagnostics"],
    ),
    (
        "security_ops",
        ["checksum", "sha256", "corruption", "integrity", "verification", "partition"],
        ["bitrot detection", "payload digest", "logical workspace separation"],
    ),
    (
        "worker_runtime",
        ["webworker", "mainthread", "framerate", "scrolling", "latency", "async"],
        ["background thread", "smooth ui rendering", "nonblocking search"],
    ),
]


def _normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _make_topic_centroids(dims: int, seed: int) -> List[List[float]]:
    rng = random.Random(seed)
    centroids: List[List[float]] = []
    for _ in TOPICS:
        raw = [rng.gauss(0.0, 1.0) for _ in range(dims)]
        centroids.append(_normalize(raw))
    return centroids


def generate_dataset(
    n_chunks: int = 5000,
    dims: int = 384,
    n_queries: int = 60,
    seed: int = 42,
    beir_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate (or load BEIR JSONL) corpus, 384-d embeddings, queries, and qrels."""
    rng = random.Random(seed)
    centroids = _make_topic_centroids(dims, seed + 101)

    docs: List[Dict[str, Any]] = []
    embeddings: List[List[float]] = []

    if beir_dir is not None and (beir_dir / "corpus.jsonl").exists():
        with (beir_dir / "corpus.jsonl").open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx >= n_chunks:
                    break
                row = json.loads(line)
                cid = str(row.get("_id", f"doc-{idx}"))
                text = f"{row.get('title', '')} {row.get('text', '')}".strip()
                t_idx = idx % len(TOPICS)
                docs.append(
                    {
                        "id": cid,
                        "namespace": "bench",
                        "text": text,
                        "metadata": {"topic": TOPICS[t_idx][0], "idx": idx},
                    }
                )
                centroid = centroids[t_idx]
                vec = _normalize([centroid[d] + rng.gauss(0.0, 0.35) for d in range(dims)])
                embeddings.append(vec)
    else:
        for idx in range(n_chunks):
            t_idx = idx % len(TOPICS)
            topic_name, doc_terms, _ = TOPICS[t_idx]
            tag_code = f"TAG-{10000 + idx}"
            iso_code = f"ISO-{2000 + (idx % 9000)}"
            chosen = rng.sample(doc_terms, k=min(4, len(doc_terms)))
            text = (
                f"Section {idx} ({topic_name}): Reference {tag_code} under {iso_code} covers "
                f"{', '.join(chosen)} procedures for offline edge deployment and deterministic recovery."
            )
            docs.append(
                {
                    "id": f"doc-{idx}",
                    "namespace": "bench",
                    "text": text,
                    "metadata": {"topic": topic_name, "tag": tag_code, "iso": iso_code},
                }
            )
            # Dense vector captures topic semantics + per-document fine signature
            centroid = centroids[t_idx]
            # Per-doc sub-cluster vector so semantic queries can pinpoint specific docs
            vec = _normalize([centroid[d] + rng.gauss(0.0, 0.45) for d in range(dims)])
            embeddings.append(vec)

    # Build balanced query set: 1/3 conceptual, 1/3 exact ID, 1/3 hybrid
    queries: List[Dict[str, Any]] = []
    qrels: Dict[str, List[str]] = {}
    per_type = max(1, n_queries // 3)
    target_indices = rng.sample(range(len(docs)), k=min(len(docs), per_type * 3))

    for q_idx, doc_idx in enumerate(target_indices):
        doc = docs[doc_idx]
        doc_vec = embeddings[doc_idx]
        t_idx = doc_idx % len(TOPICS)
        _, _, syn_phrases = TOPICS[t_idx]
        q_id = f"q-{q_idx}"

        if q_idx < per_type:
            # Conceptual query: synonym phrasing (low lexical overlap), close dense vector
            q_type = "conceptual"
            q_text = f"How to handle {rng.choice(syn_phrases)} reliably on constrained hardware?"
            q_vec = _normalize([doc_vec[d] + rng.gauss(0.0, 0.12) for d in range(dims)])
        elif q_idx < per_type * 2:
            # Exact identifier query: rare TAG-XXXX / ISO-XXXX code, weak/noisy dense vector
            q_type = "exact_id"
            tag = doc["metadata"].get("tag", f"TAG-{10000 + doc_idx}")
            iso = doc["metadata"].get("iso", f"ISO-{2000 + (doc_idx % 9000)}")
            q_text = f"Lookup specification {tag} {iso}"
            # Dense embedders often struggle on rare alphanumeric IDs -> noisy topic centroid
            centroid = centroids[t_idx]
            q_vec = _normalize([centroid[d] + rng.gauss(0.0, 0.85) for d in range(dims)])
        else:
            # Hybrid query: synonym phrase + exact identifier
            q_type = "hybrid"
            tag = doc["metadata"].get("tag", f"TAG-{10000 + doc_idx}")
            q_text = f"Explain {rng.choice(syn_phrases)} for reference {tag}"
            q_vec = _normalize([doc_vec[d] + rng.gauss(0.0, 0.28) for d in range(dims)])

        queries.append(
            {
                "id": q_id,
                "type": q_type,
                "text": q_text,
                "embedding": q_vec,
                "namespace": "bench",
            }
        )
        qrels[q_id] = [doc["id"]]

    return {
        "meta": {
            "n_chunks": len(docs),
            "dims": dims,
            "n_queries": len(queries),
            "seed": seed,
        },
        "docs": docs,
        "embeddings": embeddings,
        "queries": queries,
        "qrels": qrels,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic offline-rag-lite benchmark corpus.")
    parser.add_argument("--n-chunks", type=int, default=5000)
    parser.add_argument("--dims", type=int, default=384)
    parser.add_argument("--n-queries", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beir-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/corpus_5000.json"))
    args = parser.parse_args()

    dataset = generate_dataset(
        n_chunks=args.n_chunks,
        dims=args.dims,
        n_queries=args.n_queries,
        seed=args.seed,
        beir_dir=args.beir_dir,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dataset), encoding="utf-8")
    print(f"Wrote {args.out} (N={dataset['meta']['n_chunks']}, d={dataset['meta']['dims']}, Q={dataset['meta']['n_queries']})")


if __name__ == "__main__":
    main()
