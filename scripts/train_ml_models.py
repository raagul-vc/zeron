"""Train ZERON's non-LLM models on real data.

1. **Pretrained anomaly model** -> ``models/anomaly_iforest.joblib``
   StandardScaler + IsolationForest over scale-free window features
   (``backend.app.anomaly.univariate_window_features``), trained on the *normal* points of the
   NAB ``realAWSCloudwatch`` series that are **not** used for evaluation. The contamination
   rate is tuned on those training series' own label windows; the three held-out evaluation
   series are only touched by the final benchmark (``backend/app/evals/real_benchmarks.py``).

2. **Dense GraphRAG embeddings** -> ``models/graph_embeddings.npz``
   ``BAAI/bge-small-en-v1.5`` vectors for every knowledge-graph node, plus a Recall@5
   comparison of dense vs TF-IDF retrieval on incident queries built from ZERON's scenarios.

Requires ``scripts/ingest_real_datasets.py`` to have cached NAB (falls back to fixtures).
The embeddings step needs ``sentence-transformers`` (``pip install -r backend/requirements-ml.txt``).

Usage:
    python scripts/train_ml_models.py [--skip-embeddings] [--skip-anomaly]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np  # noqa: E402

from backend.app.anomaly import (  # noqa: E402
    ANOMALY_FEATURE_NAMES,
    ANOMALY_FEATURE_VERSION,
    SCENARIO_SPECS,
    univariate_window_features,
)
from backend.app.evals.real_benchmarks import (  # noqa: E402
    DATASETS_DIR,
    NAB_EVAL_FILES,
    _prf,
    load_nab_series,
    make_nab_fixture,
    nab_label_windows,
    publish_report,
    run_real_benchmarks,
    score_events,
    NabSeries,
    _windows_to_indices,
)

MODELS_DIR = ROOT_DIR / "models"
WINDOW = 60
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


# ---------------------------------------------------------------------------
# 1. NAB IsolationForest
# ---------------------------------------------------------------------------
def training_series() -> list[NabSeries]:
    labels = nab_label_windows(DATASETS_DIR) or {}
    rels = sorted(k for k in labels if k.startswith("realAWSCloudwatch/") and k not in NAB_EVAL_FILES
                  and (DATASETS_DIR / "nab" / k).exists())
    if rels:
        return [load_nab_series(rel, DATASETS_DIR, labels) for rel in rels]
    # Offline: deterministic fixtures with names disjoint from the evaluation fixtures.
    out = []
    for i in range(8):
        name = f"fixture_train_cpu_{i}" if i % 2 else f"fixture_train_requests_{i}"
        ts, vals, wins = make_nab_fixture(name)
        out.append(NabSeries(name, ts, vals, _windows_to_indices(ts, wins), "fixture"))
    return out


def series_features(s: NabSeries) -> tuple[np.ndarray, np.ndarray]:
    """Features for every point with a full trailing window, and an in-window (anomalous) mask."""
    idx = np.arange(WINDOW, len(s.values))
    feats = np.vstack([univariate_window_features(s.values[i - WINDOW:i], float(s.values[i])) for i in idx])
    in_win = np.zeros(len(s.values), dtype=bool)
    for a, b in s.windows:
        in_win[a:b + 1] = True
    return feats, in_win[idx]


def train_anomaly_model(out_path: Path) -> dict[str, Any]:
    from sklearn import __version__ as sk_version
    from sklearn.ensemble import IsolationForest
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import joblib

    series = training_series()
    per = [(s, *series_features(s)) for s in series]
    normal = np.vstack([f[~m] for _, f, m in per])
    print(f"anomaly model: {len(series)} training series ({series[0].source}), {len(normal)} normal windows")

    best: dict[str, Any] | None = None
    for contamination in (0.002, 0.005, 0.01, 0.02, 0.04):
        pipe = make_pipeline(StandardScaler(), IsolationForest(
            n_estimators=200, contamination=contamination, random_state=42, n_jobs=-1))
        pipe.fit(normal)
        tot = {"tp": 0, "events": 0, "hit": 0, "windows": 0}
        for s, f, _ in per:
            flagged = (np.where(pipe.decision_function(f) < 0)[0] + WINDOW).tolist()
            c = score_events(flagged, s.windows, len(s.values))
            tot["tp"] += c["true_positive_events"]
            tot["events"] += c["events"]
            tot["hit"] += c["windows_detected"]
            tot["windows"] += c["windows"]
        m = _prf(tot["tp"], tot["events"], tot["hit"], tot["windows"])
        print(f"  contamination={contamination:<6} train P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")
        if best is None or m["f1"] > best["metrics"]["f1"]:
            best = {"contamination": contamination, "pipeline": pipe, "metrics": m}

    assert best is not None
    artifact = {
        "feature_version": ANOMALY_FEATURE_VERSION,
        "feature_names": ANOMALY_FEATURE_NAMES,
        "window": WINDOW,
        "pipeline": best["pipeline"],
        "contamination": best["contamination"],
        "train_metrics": best["metrics"],
        "trained_on": [s.name for s in series],
        "held_out": [Path(r).stem for r in NAB_EVAL_FILES],
        "source": series[0].source,
        "normal_windows": int(len(normal)),
        "sklearn_version": sk_version,
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out_path)
    print(f"  saved {out_path.relative_to(ROOT_DIR)} (contamination={best['contamination']})")
    return {k: v for k, v in artifact.items() if k != "pipeline"}


# ---------------------------------------------------------------------------
# 2. Dense GraphRAG embeddings + Recall@5
# ---------------------------------------------------------------------------
def retrieval_queries() -> list[tuple[str, str, set[str]]]:
    """(service, query, relevant node ids) from each scenario's log lines and title."""
    out: list[tuple[str, str, set[str]]] = []
    for spec in SCENARIO_SPECS.values():
        relevant = {spec.commit_id, spec.postmortem_id, spec.runbook_id}
        out.append((spec.root_service, spec.title, relevant))
        for svc, level, tmpl in spec.log_templates:
            line = tmpl.format(uuid="a1b2c3", sku="SKU-4242", ms=4200, num=64, oct1=10, oct2=12,
                               hex="deadbeef", mem=3600)
            out.append(("", f"[{level}] {svc}: {line}", relevant))  # no service hint: pure retrieval
    return out


def build_embeddings(out_path: Path) -> dict[str, Any]:
    from sentence_transformers import SentenceTransformer

    from backend.app.db import Database
    from backend.app.graphrag import DenseNodeEncoder, HybridGraphRAG, node_embedding_text, text_hash

    with tempfile.TemporaryDirectory(prefix="zeron_emb_") as tmp:
        tmp_path = Path(tmp)
        db = Database(tmp_path / "emb.db")
        rag = HybridGraphRAG(graph_path=tmp_path / "graph.json", db=db)
        ids = list(rag.graph.nodes)
        texts = [node_embedding_text(rag.graph.nodes[n], n) for n in ids]

        t0 = time.time()
        model = SentenceTransformer(EMBED_MODEL, device="cpu")
        vecs = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        print(f"embeddings: {len(ids)} nodes x {vecs.shape[1]} dims in {time.time() - t0:.1f}s ({EMBED_MODEL})")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, node_ids=np.array(ids), text_hashes=np.array([text_hash(t) for t in texts]),
                            vectors=vecs.astype(np.float32), model_name=np.array(EMBED_MODEL))

        # Recall@5: semantic channel alone (dense vs TF-IDF), and the full RRF pipeline with each.
        queries = retrieval_queries()
        dense = DenseNodeEncoder(out_path)
        dense._model = model  # reuse the loaded encoder
        dense_matrix = dense.node_matrix(ids, texts)
        from sklearn.metrics.pairwise import cosine_similarity

        def recall(ranked: list[str], rel: set[str]) -> float:
            return len(set(ranked[:5]) & rel) / len(rel)

        sem_tfidf, sem_dense, rrf_tfidf, rrf_dense = [], [], [], []
        rag_dense = HybridGraphRAG(graph_path=tmp_path / "graph.json", db=db, embeddings_path=out_path)
        if rag_dense._dense is not None:
            rag_dense._dense._model = model
            rag_dense.rebuild_index()
        for svc, q, rel in queries:
            full_q = f"{svc} {q}".strip()
            tf = cosine_similarity(rag._vectorizer.transform([full_q]), rag._matrix).ravel()
            sem_tfidf.append(recall([rag._node_ids[i] for i in np.argsort(-tf)], rel))
            ds = np.asarray(dense.query_scores(full_q, dense_matrix))
            sem_dense.append(recall([ids[i] for i in np.argsort(-ds)], rel))
            rrf_tfidf.append(recall([c.citation_id for c in rag.query_graphrag(svc or None, q, top_k=5)], rel))
            rrf_dense.append(recall([c.citation_id for c in rag_dense.query_graphrag(svc or None, q, top_k=5)], rel))

    report = {
        "model": EMBED_MODEL,
        "nodes": len(ids),
        "dims": int(vecs.shape[1]),
        "queries": len(queries),
        "recall_at_5": {
            "semantic_tfidf": round(float(np.mean(sem_tfidf)), 4),
            "semantic_dense": round(float(np.mean(sem_dense)), 4),
            "rrf_with_tfidf": round(float(np.mean(rrf_tfidf)), 4),
            "rrf_with_dense": round(float(np.mean(rrf_dense)), 4),
        },
        "dense_backend_active": rag_dense.semantic_backend,
    }
    print(f"  Recall@5 {report['recall_at_5']}")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-anomaly", action="store_true")
    ap.add_argument("--skip-embeddings", action="store_true")
    ap.add_argument("--anomaly-out", type=Path, default=MODELS_DIR / "anomaly_iforest.joblib")
    ap.add_argument("--embeddings-out", type=Path, default=MODELS_DIR / "graph_embeddings.npz")
    args = ap.parse_args(argv)

    report: dict[str, Any] = {"created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat()}
    if not args.skip_anomaly:
        report["anomaly_model"] = train_anomaly_model(args.anomaly_out)
        print("benchmarking held-out NAB series with the full detector ...")
        bench = run_real_benchmarks(DATASETS_DIR, args.anomaly_out, use_cache=False)
        publish_report(bench)
        report["nab_heldout"] = bench["nab"]["aggregate"]
        for v, m in bench["nab"]["aggregate"].items():
            print(f"  {v:<32} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")
    if not args.skip_embeddings:
        report["graph_embeddings"] = build_embeddings(args.embeddings_out)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "ml_models_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report -> {(MODELS_DIR / 'ml_models_report.json').relative_to(ROOT_DIR)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
