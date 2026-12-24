"""Real-dataset pipeline: benchmarks, ingest/corpus (offline), pretrained models, postmortem, notebook."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.anomaly import (
    ANOMALY_FEATURE_VERSION,
    LogPatternClusterer,
    MultivariateAnomalyDetector,
    normalize_log_template,
    univariate_window_features,
)
from backend.app.config import Settings
from backend.app.db import Database
from backend.app.evals import real_benchmarks as rb
from backend.app.evals import runner
from backend.app.graphrag import HybridGraphRAG
from backend.app.main import create_app
from backend.app.schemas import MetricPoint
from sandbox.services import revert_all_sandbox_patches

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _clean_sandbox():
    revert_all_sandbox_patches()
    yield
    revert_all_sandbox_patches()


def _settings(tmp_path: Path) -> Settings:
    d = tmp_path / "zeron_data"
    s = Settings(
        env="test", openai_api_key="", anthropic_api_key="", fast_tier_model="gpt-4o-mini",
        reasoning_tier_model="claude-3-5-sonnet-20241022", openai_reasoning_model="gpt-4o",
        data_dir=d, db_path=d / "z.db", graph_path=d / "g.json", frontend_dist_dir=d / "no-dist",
        telemetry_interval_seconds=60.0, anomaly_z_threshold=2.7, datasets_dir=tmp_path / "datasets",
    )
    s.ensure_dirs()
    return s


def _fast_real_benchmarks(datasets_dir, pretrained_path=None, **_):
    """Z-score-only NAB + full Loghub on fixtures: same report shape, ~1s instead of ~1min."""
    return {
        "generated_at": "test",
        "nab": rb.benchmark_nab(datasets_dir, None, variants=("zscore_only",)),
        "loghub": rb.benchmark_loghub(datasets_dir),
    }


# ---------------------------------------------------------------------------
# metrics & benchmarks
# ---------------------------------------------------------------------------
def test_event_scoring_merges_runs_and_ignores_probation():
    # 100 points, probation = first 15; one window hit by a 3-point run, one false alarm, one probation alarm.
    res = rb.score_events([2, 40, 41, 43, 80], windows=[(38, 45), (60, 65)], n_points=100)
    assert res["events"] == 2  # [40..43] merged (gap <= 3), [80]; index 2 is in probation
    assert res["true_positive_events"] == 1 and res["false_positive_events"] == 1
    assert res["windows"] == 2 and res["windows_detected"] == 1
    assert rb._prf(1, 2, 1, 2) == {"precision": 0.5, "recall": 0.5, "f1": 0.5}


def test_log_masking_handles_real_loghub_identifiers():
    assert normalize_log_template("Receiving block blk_-4465256790745321156 src: /10.250.1.2:5001") == \
        normalize_log_template("Receiving block blk_38865049064139660 src: /10.251.7.9:40213")
    assert "<ID>" in normalize_log_template("[instance: 46047d924ac11eace62954753437bf08] VM Started")
    assert normalize_log_template("upgrade to v2 over http2") == "upgrade to v2 over http2"


def test_loghub_and_nab_fixture_benchmarks_are_deterministic(tmp_path: Path):
    lh = rb.benchmark_loghub(tmp_path)
    assert lh["source"] == "fixture"
    for d in lh["datasets"]:
        assert d["lines"] == 2000
        assert d["compression_ratio"] > 0.99
        assert d["purity"] > 0.8 and d["top_anomaly_cluster"]["purity"] > 0.9
    a = rb.benchmark_nab(tmp_path, None, variants=("zscore_only",))
    b = rb.benchmark_nab(tmp_path, None, variants=("zscore_only",))
    assert a == b and a["source"] == "fixture"
    assert len(a["series"]) == 3 and 0.0 <= a["aggregate"]["zscore_only"]["f1"] <= 1.0


def test_real_files_are_preferred_over_fixtures(tmp_path: Path):
    nab = tmp_path / "nab"
    rel = rb.NAB_EVAL_FILES[0]
    (nab / rel).parent.mkdir(parents=True)
    (nab / "labels").mkdir(parents=True)
    rows = ["timestamp,value"] + [f"2014-02-14 {h:02d}:{m:02d}:00,{10.0 + (50.0 if h == 20 else 0.0)}"
                                  for h in range(24) for m in range(0, 60, 5)]
    (nab / rel).write_text("\n".join(rows) + "\n", encoding="utf-8")
    (nab / rb.NAB_LABELS).write_text(json.dumps({rel: [["2014-02-14 19:30:00.000000", "2014-02-14 21:00:00.000000"]]}),
                                     encoding="utf-8")
    s = rb.load_nab_series(rel, tmp_path)
    assert s.source == "real" and len(s.values) == 288 and len(s.windows) == 1

    lh = tmp_path / "loghub"
    lh.mkdir()
    (lh / "HDFS_2k.log_structured.csv").write_text(
        "LineId,Date,Time,Pid,Level,Component,Content,EventId,EventTemplate\n"
        "1,081109,203615,148,INFO,dfs.DataNode,Receiving block blk_1 src: /10.0.0.1:1,E5,Receiving block <*>\n"
        "2,081109,203616,148,WARN,dfs.DataNode,Got exception while serving blk_2,E9,Got exception <*>\n",
        encoding="utf-8")
    rows_, source = rb.load_loghub("HDFS", tmp_path)
    assert source == "real" and rows_[1]["level"] == "WARN" and rows_[0]["event_id"] == "E5"


def test_run_real_benchmarks_is_cached_by_fingerprint(tmp_path: Path, monkeypatch):
    calls = {"n": 0}

    def fake_nab(*a, **k):
        calls["n"] += 1
        return {"source": "fixture", "aggregate": {"zscore_only": {"precision": 1.0, "recall": 1.0, "f1": 1.0}},
                "best_variant": "zscore_only", "series": []}

    monkeypatch.setattr(rb, "benchmark_nab", fake_nab)
    monkeypatch.setattr(rb, "benchmark_loghub", lambda d: {"source": "fixture", "datasets": [],
                                                            "mean_compression_ratio": 0.9, "mean_purity": 1.0,
                                                            "mean_top_cluster_purity": 1.0})
    first = rb.run_real_benchmarks(tmp_path)
    second = rb.run_real_benchmarks(tmp_path)
    assert calls["n"] == 1 and first["fingerprint"] == second["fingerprint"]
    assert (tmp_path / rb.BENCHMARK_CACHE).exists()
    assert rb.headline_metrics(second)["nab_f1"] == 1.0


def test_detector_refits_periodically_not_every_tick():
    det = MultivariateAnomalyDetector(window_size=60, use_live_iforest=True, refit_every=15)
    fits = {"n": 0}
    orig = det._fit

    def counting_fit(service):
        fits["n"] += 1
        orig(service)

    det._fit = counting_fit  # type: ignore[method-assign]
    rng = np.random.default_rng(0)
    for i in range(240):
        det.evaluate(MetricPoint(timestamp=str(i), service="svc", latency_ms=50 + rng.normal(0, 2),
                                 error_rate=0.01, memory_mb=300.0, db_pool_pct=20.0))
    assert fits["n"] <= 240 // 15 + 1


# ---------------------------------------------------------------------------
# pretrained artifacts (self-produced only)
# ---------------------------------------------------------------------------
def test_pretrained_anomaly_model_is_loaded_and_validated(tmp_path: Path):
    joblib = pytest.importorskip("joblib")
    from sklearn.ensemble import IsolationForest
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(1)
    feats = np.vstack([univariate_window_features(rng.normal(50, 2, 60), float(rng.normal(50, 2))) for _ in range(300)])
    pipe = make_pipeline(StandardScaler(), IsolationForest(n_estimators=30, contamination=0.02, random_state=0)).fit(feats)
    good, bad = tmp_path / "good.joblib", tmp_path / "bad.joblib"
    joblib.dump({"feature_version": ANOMALY_FEATURE_VERSION, "pipeline": pipe}, good)
    joblib.dump({"feature_version": 999, "pipeline": pipe}, bad)

    det = MultivariateAnomalyDetector(pretrained_path=good)
    assert det.pretrained is not None
    assert MultivariateAnomalyDetector(pretrained_path=bad).pretrained is None
    assert MultivariateAnomalyDetector(pretrained_path=tmp_path / "missing.joblib").pretrained is None

    for i in range(70):
        det.evaluate(MetricPoint(timestamp=str(i), service="s", latency_ms=50 + rng.normal(0, 2), error_rate=0.01,
                                 memory_mb=300.0, db_pool_pct=20.0))
    spike = det.evaluate(MetricPoint(timestamp="x", service="s", latency_ms=900.0, error_rate=0.01, memory_mb=300.0,
                                     db_pool_pct=20.0))
    assert spike.is_anomaly and spike.anomaly_score > 0.5


def test_graphrag_falls_back_to_tfidf_without_dense_backend(tmp_path: Path):
    db = Database(tmp_path / "g.db")
    missing = HybridGraphRAG(graph_path=tmp_path / "g.json", db=db, embeddings_path=tmp_path / "none.npz")
    assert missing.semantic_backend == "tfidf"
    corrupt = tmp_path / "corrupt.npz"
    corrupt.write_bytes(b"not a zip")
    rag = HybridGraphRAG(graph_path=tmp_path / "g.json", db=db, embeddings_path=corrupt)
    assert rag.semantic_backend == "tfidf"
    hits = rag.query_graphrag("orders-db", "connection pool exhausted acquire timeout", top_k=5)
    assert hits and any(h.citation_id == "commit:4d8b" for h in hits)


# ---------------------------------------------------------------------------
# ingest script & corpus (offline, isolated directories)
# ---------------------------------------------------------------------------
def test_ingest_offline_builds_valid_master_corpus(tmp_path: Path):
    sys.path.insert(0, str(ROOT))
    from scripts import ingest_real_datasets as ingest

    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    rc = ingest.main(["--offline", "--skip-benchmark", "--datasets-dir", str(tmp_path / "ds"),
                      "--train-out", str(train), "--val-out", str(val)])
    assert rc == 0
    tr = [json.loads(x) for x in train.read_text(encoding="utf-8").splitlines()]
    va = [json.loads(x) for x in val.read_text(encoding="utf-8").splitlines()]
    total = len(tr) + len(va)
    assert total >= 800
    assert 0.12 <= len(va) / total <= 0.18
    tasks = {r["metadata"]["task"] for r in tr + va}
    assert {"real_log_triage", "real_log_burst_summary", "real_anomaly_window", "real_bug_localization_fix",
            "real_critic_review", "root_cause", "critic_review"} <= tasks
    assert {r["metadata"]["task"] for r in va} == tasks  # stratified: every task in validation
    for r in tr + va:
        assert [m["role"] for m in r["messages"]] == ["system", "user", "assistant"]
        json.loads(r["messages"][2]["content"])
        assert r["metadata"]["source"] in {"real", "fixture", "zeron_synthetic"}
    # offline -> nothing real is claimed
    assert "real" not in {r["metadata"]["source"] for r in tr + va}
    critic = [r for r in tr + va if r["metadata"]["task"] == "real_critic_review"]
    verdicts = {json.loads(r["messages"][2]["content"])["passed"] for r in critic}
    assert verdicts == {True, False}
    summary = json.loads((tmp_path / "ds" / "ingest_summary.json").read_text(encoding="utf-8"))
    assert summary["corpus"]["total"] == total


def test_swebench_patch_parsing_extracts_location():
    from scripts import ingest_real_datasets as ingest

    patch = ("diff --git a/pkg/mod.py b/pkg/mod.py\n--- a/pkg/mod.py\n+++ b/pkg/mod.py\n"
             "@@ -10,4 +10,5 @@ class Loader:\n     def load(self, path):\n-        return open(path).read()\n"
             "+        with open(path) as fh:\n+            return fh.read()\n")
    cands = ingest.swebench_candidates([{"instance_id": "x__y-1", "repo": "x/y", "patch": patch,
                                         "problem_statement": "File handle leak"}])
    assert len(cands) == 1
    c = cands[0]
    assert c["file_path"] == "pkg/mod.py" and c["function_name"] == "load" and c["start_line"] == 10
    assert "with open(path) as fh:" in ingest._added_code(c["hunks"])


# ---------------------------------------------------------------------------
# API: postmortem markdown + eval with real-dataset metrics
# ---------------------------------------------------------------------------
def test_postmortem_markdown_and_eval_real_dataset_metrics(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(runner, "run_real_benchmarks", _fast_real_benchmarks)
    app = create_app(settings=_settings(tmp_path), start_telemetry_loop=False, mutate_sandbox_files=False)
    with TestClient(app) as client:
        assert client.get("/api/incidents/INC-NOPE/postmortem.md").status_code == 404
        inc_id = client.post("/api/chaos/inject", json={"scenario": "db_pool_exhaustion"}).json()["incident_id"]
        assert client.post(f"/api/incidents/{inc_id}/approve", json={}).status_code == 200

        pm = client.get(f"/api/incidents/{inc_id}/postmortem.md")
        assert pm.status_code == 200
        assert pm.headers["content-type"].startswith("text/markdown")
        assert pm.headers["content-disposition"] == f'attachment; filename="{inc_id}-postmortem.md"'
        md = pm.text
        for section in ("## Timeline", "## Detection & Recovery", "MTTD", "MTTR", "## Blast Radius",
                        "## AST Culprit", "## Critic Verifier Report", "## Applied Fix", "## Citations"):
            assert section in md, section
        assert "def fetch_order_stream" in md and "```diff" in md and "commit:4d8b" in md

        ev = client.post("/api/llmops/run-eval").json()
        assert ev["llm_mode"] == "deterministic_offline"
        real = ev["real_datasets"]
        assert real["nab_source"] == "fixture" and real["loghub_source"] == "fixture"
        assert real["loghub_compression_ratio"] > 0.99 and real["nab_f1"] is not None
        assert {d["dataset"] for d in real["loghub_datasets"]} == {"Loghub HDFS_2k", "Loghub OpenStack_2k"}
        latest = client.get("/api/llmops/metrics").json()["latest_eval"]
        assert latest["real_datasets"]["nab_best_variant"] == "zscore_only"


# ---------------------------------------------------------------------------
# Colab master notebook
# ---------------------------------------------------------------------------
def test_master_training_notebook_is_valid():
    nb_path = ROOT / "notebooks" / "ZERON_Master_Training.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["cells"]
    sources = []
    for cell in nb["cells"]:
        assert cell["cell_type"] in {"markdown", "code"}
        src = "".join(cell["source"])
        if cell["cell_type"] == "code":
            assert cell.get("outputs") == [] and cell.get("execution_count") is None
            python = "\n".join(
                ln[: len(ln) - len(ln.lstrip())] + "pass" if ln.lstrip().startswith(("!", "%")) else ln
                for ln in src.splitlines()
            )
            ast.parse(python)  # every code cell is valid Python (shell/magic lines aside)
        sources.append(src)
    text = "\n".join(sources)
    for needle in ("unsloth", "Qwen2.5-Coder-3B-Instruct", "LORA_R = 16", "LORA_ALPHA = 32", "lora_alpha=LORA_ALPHA", "q4_k_m", "zeron-sre-v2",
                   "IsolationForest", "anomaly_iforest.joblib", "BAAI/bge-small-en-v1.5", "graph_embeddings.npz",
                   "Recall@5", "pyngrok", "ast.parse"):
        assert needle in text, needle


def test_published_real_benchmark_is_served_when_datasets_are_absent(tmp_path: Path):
    report = {
        "generated_at": "2026-12-24T04:24:45+00:00",
        "fingerprint": "abc",
        "nab": {"source": "real", "best_variant": "zscore_only", "pretrained_model": "C:/somewhere/private/x.joblib",
                "aggregate": {"zscore_only": {"precision": 0.5, "recall": 0.5, "f1": 0.5}}},
        "loghub": {"source": "real", "datasets": [], "mean_compression_ratio": 0.97, "mean_purity": 0.93,
                   "mean_top_cluster_purity": 1.0},
    }
    path = tmp_path / "published.json"
    assert rb.publish_report({**report, "nab": {**report["nab"], "source": "fixture"}}, path) is None
    assert rb.publish_report(report, path) == path
    text = path.read_text(encoding="utf-8")
    assert "private" not in text and "fingerprint" not in text  # no local paths leak into deploys

    served = runner.real_dataset_metrics(tmp_path / "no-datasets", None, path)
    assert served.published and served.nab_source == "real" and served.nab_f1 == 0.5
    assert served.loghub_compression_ratio == 0.97
