"""Real-dataset benchmarks for ZERON's detection layer.

* **NAB** (Numenta Anomaly Benchmark, ``realAWSCloudwatch``) — streams real AWS CloudWatch
  series through the production :class:`MultivariateAnomalyDetector` and scores it against
  NAB's labelled anomaly windows (event-level precision / recall / F1).
* **Loghub** (``HDFS_2k``, ``OpenStack_2k``) — runs the production :class:`LogPatternClusterer`
  on real system logs and scores compression ratio and cluster purity against Loghub's
  ground-truth ``EventId`` templates.

This module never touches the network. It reads files cached under ``data/datasets/`` by
``scripts/ingest_real_datasets.py``; when they are missing it uses small deterministic
synthetic fixtures with the same shapes, and every result is tagged ``source: "real"`` or
``source: "fixture"`` so numbers are never misreported.

Dataset licences: NAB data is AGPL-3.0 and Loghub is for research use — both are downloaded
at runtime into the git-ignored ``data/datasets/`` and are not redistributed with ZERON.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from backend.app.anomaly import LogPatternClusterer, MultivariateAnomalyDetector
from backend.app.schemas import MetricPoint

ROOT_DIR = Path(__file__).resolve().parents[3]
DATASETS_DIR = ROOT_DIR / "data" / "datasets"
BENCHMARK_CACHE = "real_benchmarks.json"
BENCHMARK_VERSION = 1

NAB_BASE_URL = "https://raw.githubusercontent.com/numenta/NAB/master"
NAB_EVAL_FILES = [
    "realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv",
    "realAWSCloudwatch/rds_cpu_utilization_e47b3b.csv",
    "realAWSCloudwatch/elb_request_count_8c0756.csv",
]
NAB_LABELS = "labels/combined_windows.json"
NAB_PROBATION = 0.15  # NAB ignores detections in the first 15% of each file
NAB_EVENT_GAP = 3  # flagged points closer than this merge into one alert event

LOGHUB_BASE_URL = "https://raw.githubusercontent.com/logpai/loghub/master"
LOGHUB_DATASETS = {
    "HDFS": "HDFS/HDFS_2k",
    "OpenStack": "OpenStack/OpenStack_2k",
}

DETECTOR_VARIANTS = ("zscore_only", "zscore_live_iforest", "zscore_live_iforest_pretrained")
_TS_FMT = "%Y-%m-%d %H:%M:%S"


# ---------------------------------------------------------------------------
# NAB loading (real cache or deterministic fixture)
# ---------------------------------------------------------------------------
@dataclass
class NabSeries:
    name: str
    timestamps: list[str]
    values: np.ndarray
    windows: list[tuple[int, int]]  # inclusive index ranges
    source: str  # "real" | "fixture"


def _parse_ts(ts: str) -> datetime:
    return datetime.strptime(ts.split(".")[0], _TS_FMT)


def _windows_to_indices(timestamps: list[str], windows: list[list[str]]) -> list[tuple[int, int]]:
    parsed = [_parse_ts(t) for t in timestamps]
    out: list[tuple[int, int]] = []
    for start, end in windows:
        s, e = _parse_ts(start), _parse_ts(end)
        idx = [i for i, t in enumerate(parsed) if s <= t <= e]
        if idx:
            out.append((idx[0], idx[-1]))
    return out


def nab_label_windows(datasets_dir: Path = DATASETS_DIR) -> Optional[dict[str, list[list[str]]]]:
    path = datasets_dir / "nab" / NAB_LABELS
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def read_nab_csv(path: Path) -> tuple[list[str], np.ndarray]:
    timestamps: list[str] = []
    values: list[float] = []
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            timestamps.append(row["timestamp"])
            values.append(float(row["value"]))
    return timestamps, np.asarray(values, dtype=np.float64)


def _seed_of(name: str) -> int:
    return int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16)


def make_nab_fixture(name: str, n_points: int = 1600) -> tuple[list[str], np.ndarray, list[list[str]]]:
    """Deterministic CloudWatch-like series (5-minute cadence) with 2-3 labelled anomaly windows."""
    rng = random.Random(_seed_of(name))
    nrng = np.random.default_rng(_seed_of(name))
    t0 = datetime(2014, 2, 14, 14, 30)
    ts = [(t0 + timedelta(minutes=5 * i)).strftime(_TS_FMT) for i in range(n_points)]
    base = rng.uniform(20.0, 60.0) if "cpu" in name else rng.uniform(150.0, 600.0)
    day = 288  # 5-minute points per day
    t = np.arange(n_points)
    values = base * (1.0 + 0.08 * np.sin(2 * np.pi * t / day)) + nrng.normal(0.0, base * 0.025, n_points)

    n_anoms = 2 + (_seed_of(name) % 2)
    win_len = max(10, int(0.1 * n_points / n_anoms))
    starts = sorted(rng.sample(range(int(n_points * 0.25), n_points - win_len - 5, win_len), n_anoms))
    windows: list[list[str]] = []
    for k, s in enumerate(starts):
        mid = s + win_len // 2
        if k % 3 == 0:  # spike
            values[mid:mid + 4] += base * rng.uniform(0.8, 1.6)
        elif k % 3 == 1:  # level shift that recovers
            values[mid:mid + win_len // 3] += base * rng.uniform(0.5, 0.9)
        else:  # dip / outage
            values[mid:mid + 6] *= 0.15
        windows.append([ts[s] + ".000000", ts[min(n_points - 1, s + win_len)] + ".000000"])
    return ts, np.maximum(values, 0.0), windows


def load_nab_series(rel: str, datasets_dir: Path = DATASETS_DIR,
                    labels: Optional[dict[str, list[list[str]]]] = None) -> NabSeries:
    name = Path(rel).stem
    path = datasets_dir / "nab" / rel
    labels = labels if labels is not None else nab_label_windows(datasets_dir)
    if path.exists() and labels is not None and rel in labels:
        ts, vals = read_nab_csv(path)
        return NabSeries(name, ts, vals, _windows_to_indices(ts, labels[rel]), "real")
    ts, vals, wins = make_nab_fixture(name)
    return NabSeries(name, ts, vals, _windows_to_indices(ts, wins), "fixture")


# ---------------------------------------------------------------------------
# NAB scoring
# ---------------------------------------------------------------------------
def make_detector(variant: str, pretrained_path: Optional[Path]) -> MultivariateAnomalyDetector:
    return MultivariateAnomalyDetector(
        window_size=60,
        z_threshold=2.7,
        use_live_iforest=variant != "zscore_only",
        pretrained_path=pretrained_path if variant.endswith("pretrained") else None,
    )


def stream_detector(series: NabSeries, detector: MultivariateAnomalyDetector) -> list[int]:
    """Feed a univariate NAB series through the production detector; return flagged indices.

    The value is carried on the latency KPI with the other three KPIs held constant, so the
    detector sees exactly one moving signal — the same code path as a live ZERON service.
    """
    def point(i: int) -> MetricPoint:
        return MetricPoint(timestamp=series.timestamps[i], service=series.name,
                           latency_ms=float(series.values[i]), error_rate=0.0, memory_mb=0.0, db_pool_pct=0.0)

    warm = min(detector.window_size, len(series.values))
    detector.seed([point(i) for i in range(warm)])
    flagged: list[int] = []
    for i in range(warm, len(series.values)):
        if detector.evaluate(point(i)).is_anomaly:
            flagged.append(i)
    return flagged


def score_events(flagged: list[int], windows: list[tuple[int, int]], n_points: int) -> dict[str, Any]:
    """Event-level scoring: flagged points are merged into alert events (gap <= NAB_EVENT_GAP).

    precision = events overlapping a labelled window / events
    recall    = labelled windows hit by >= 1 flagged point / windows
    Detections inside NAB's probationary period (first 15%) are ignored, as in NAB.
    """
    probation = int(n_points * NAB_PROBATION)
    pts = [i for i in flagged if i >= probation]
    wins = [w for w in windows if w[1] >= probation]

    events: list[tuple[int, int]] = []
    for i in pts:
        if events and i - events[-1][1] <= NAB_EVENT_GAP:
            events[-1] = (events[-1][0], i)
        else:
            events.append((i, i))

    def overlaps(ev: tuple[int, int], w: tuple[int, int]) -> bool:
        return ev[0] <= w[1] and ev[1] >= w[0]

    tp_events = sum(1 for ev in events if any(overlaps(ev, w) for w in wins))
    hit_windows = sum(1 for w in wins if any(w[0] <= i <= w[1] for i in pts))
    return {
        "events": len(events),
        "true_positive_events": tp_events,
        "false_positive_events": len(events) - tp_events,
        "windows": len(wins),
        "windows_detected": hit_windows,
        "flagged_points": len(pts),
    }


def _prf(tp_events: int, events: int, hit: int, windows: int) -> dict[str, float]:
    precision = tp_events / events if events else 0.0
    recall = hit / windows if windows else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def benchmark_nab(datasets_dir: Path = DATASETS_DIR, pretrained_path: Optional[Path] = None,
                  variants: tuple[str, ...] = DETECTOR_VARIANTS) -> dict[str, Any]:
    labels = nab_label_windows(datasets_dir)
    if pretrained_path is None or not Path(pretrained_path).exists():
        variants = tuple(v for v in variants if not v.endswith("pretrained"))
    series = [load_nab_series(rel, datasets_dir, labels) for rel in NAB_EVAL_FILES]

    per_series: list[dict[str, Any]] = []
    totals = {v: {"tp": 0, "events": 0, "hit": 0, "windows": 0} for v in variants}
    for s in series:
        row: dict[str, Any] = {"name": s.name, "source": s.source, "points": len(s.values),
                               "label_windows": len(s.windows), "variants": {}}
        for v in variants:
            counts = score_events(stream_detector(s, make_detector(v, pretrained_path)), s.windows, len(s.values))
            row["variants"][v] = {**counts, **_prf(counts["true_positive_events"], counts["events"],
                                                    counts["windows_detected"], counts["windows"])}
            t = totals[v]
            t["tp"] += counts["true_positive_events"]
            t["events"] += counts["events"]
            t["hit"] += counts["windows_detected"]
            t["windows"] += counts["windows"]
        per_series.append(row)

    aggregate = {v: _prf(t["tp"], t["events"], t["hit"], t["windows"]) for v, t in totals.items()}
    best = max(aggregate, key=lambda v: aggregate[v]["f1"]) if aggregate else None
    sources = {s.source for s in series}
    return {
        "dataset": "NAB realAWSCloudwatch",
        "source": "real" if sources == {"real"} else ("fixture" if sources == {"fixture"} else "mixed"),
        "metric": "event-level precision/recall/F1 vs NAB label windows (15% probation excluded)",
        "series": per_series,
        "aggregate": aggregate,
        "best_variant": best,
        "pretrained_model": str(pretrained_path) if any(v.endswith("pretrained") for v in variants) else None,
    }


# ---------------------------------------------------------------------------
# Loghub loading (real cache or deterministic fixture) and scoring
# ---------------------------------------------------------------------------
_FIXTURE_TEMPLATES = {
    "HDFS": [
        ("INFO", "dfs.DataNode$DataXceiver", "Receiving block blk_{n} src: /10.250.{a}.{b}:{p} dest: /10.250.{a}.{b}:50010"),
        ("INFO", "dfs.DataNode$PacketResponder", "PacketResponder {k} for block blk_{n} terminating"),
        ("INFO", "dfs.FSNamesystem", "BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.251.{a}.{b}:50010 is added to blk_{n} size {s}"),
        ("INFO", "dfs.DataNode$DataXceiver", "Received block blk_{n} of size {s} from /10.250.{a}.{b}"),
        ("INFO", "dfs.FSNamesystem", "BLOCK* NameSystem.allocateBlock: /user/root/rand/_temporary/part-{k}. blk_{n}"),
        ("WARN", "dfs.DataNode$DataXceiver", "10.251.{a}.{b}:50010:Got exception while serving blk_{n} to /10.251.{a}.{b}:"),
        ("INFO", "dfs.DataNode", "10.250.{a}.{b}:50010 Served block blk_{n} to /10.250.{a}.{b}"),
        ("WARN", "dfs.DataNode$PacketResponder", "PacketResponder {k} for block blk_{n} Interrupted."),
    ],
    "OpenStack": [
        ("INFO", "nova.osapi_compute.wsgi.server", "10.11.10.1 \"GET /v2/{h}/servers/detail HTTP/1.1\" status: 200 len: {s} time: 0.{p}"),
        ("INFO", "nova.compute.manager", "[instance: {u}] VM Started (Lifecycle Event)"),
        ("INFO", "nova.compute.manager", "[instance: {u}] Took {k}.{a} seconds to build instance."),
        ("INFO", "nova.metadata.wsgi.server", "10.11.21.{a} \"GET /openstack/2013-10-17/meta_data.json HTTP/1.1\" status: 200 len: {s} time: 0.{p}"),
        ("WARNING", "nova.compute.manager", "[instance: {u}] Instance shutdown by itself. Calling the stop API."),
        ("ERROR", "nova.compute.manager", "[instance: {u}] Error from libvirt during destroy. Code=38 Error=Failed to terminate process {p}"),
        ("INFO", "nova.virt.libvirt.imagecache", "image {h} at (/var/lib/nova/instances/_base/{h}): checking"),
        ("WARNING", "nova.virt.libvirt.imagecache", "Unknown base file: /var/lib/nova/instances/_base/{h}"),
    ],
}


def make_loghub_fixture(name: str, n_lines: int = 2000) -> list[dict[str, Any]]:
    rng = random.Random(_seed_of(f"loghub:{name}"))
    templates = _FIXTURE_TEMPLATES[name]
    weights = [30, 25, 20, 15, 10, 3, 8, 2][: len(templates)]
    rows: list[dict[str, Any]] = []
    for _ in range(n_lines):
        k = rng.choices(range(len(templates)), weights=weights)[0]
        level, comp, tmpl = templates[k]
        msg = tmpl.format(n=rng.randint(-9 * 10**18, 9 * 10**18), a=rng.randint(0, 255), b=rng.randint(0, 255),
                          p=rng.randint(30000, 60000), k=rng.randint(0, 2), s=rng.randint(1000, 67108864),
                          h=f"{rng.getrandbits(64):016x}", u=f"{rng.getrandbits(128):032x}")
        rows.append({"service": comp, "level": "WARN" if level == "WARNING" else level, "message": msg,
                     "event_id": f"E{k + 1}", "event_template": re.sub(r"\{\w\}", "<*>", tmpl)})
    return rows


def read_loghub_structured(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace", newline="") as fh:
        for r in csv.DictReader(fh):
            level = (r.get("Level") or "INFO").strip().upper()
            rows.append({
                "service": (r.get("Component") or "unknown").strip(),
                "level": "WARN" if level == "WARNING" else level,
                "message": (r.get("Content") or "").strip(),
                "event_id": (r.get("EventId") or "").strip(),
                "event_template": (r.get("EventTemplate") or "").strip(),
            })
    return rows


def load_loghub(name: str, datasets_dir: Path = DATASETS_DIR) -> tuple[list[dict[str, Any]], str]:
    path = datasets_dir / "loghub" / f"{Path(LOGHUB_DATASETS[name]).name}.log_structured.csv"
    if path.exists():
        try:
            rows = read_loghub_structured(path)
            if rows:
                return rows, "real"
        except (OSError, csv.Error, KeyError):
            pass
    return make_loghub_fixture(name), "fixture"


def _purity(pred: list[int], truth: list[str]) -> float:
    by_cluster: dict[int, dict[str, int]] = {}
    for p, t in zip(pred, truth):
        by_cluster.setdefault(p, {}).setdefault(t, 0)
        by_cluster[p][t] += 1
    return sum(max(c.values()) for c in by_cluster.values()) / max(1, len(pred))


def benchmark_loghub(datasets_dir: Path = DATASETS_DIR) -> dict[str, Any]:
    from sklearn.metrics import adjusted_rand_score, homogeneity_completeness_v_measure

    clusterer = LogPatternClusterer()
    results: list[dict[str, Any]] = []
    for name in LOGHUB_DATASETS:
        rows, source = load_loghub(name, datasets_dir)
        logs = [{"service": r["service"], "level": r["level"], "message": r["message"]} for r in rows]
        truth = [r["event_id"] for r in rows]
        t0 = time.perf_counter()
        labels, ranked = clusterer.ranked_labels(logs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n_clusters = len(set(labels))

        top = ranked[0] if ranked else None
        top_idx = [i for i, lbl in enumerate(labels) if lbl == top]
        top_truth: dict[str, int] = {}
        for i in top_idx:
            top_truth[truth[i]] = top_truth.get(truth[i], 0) + 1
        top_event = max(top_truth, key=top_truth.get) if top_truth else None
        top_sample = next((rows[i] for i in top_idx if truth[i] == top_event), None)
        homog, compl, vmeasure = homogeneity_completeness_v_measure(truth, labels)
        summary = clusterer.compress(logs, max_clusters=6)

        results.append({
            "dataset": f"Loghub {LOGHUB_DATASETS[name].split('/')[-1]}",
            "name": name,
            "source": source,
            "lines": len(rows),
            "ground_truth_templates": len(set(truth)),
            "clusters": n_clusters,
            "compression_ratio": round(1.0 - n_clusters / max(1, len(rows)), 4),
            "war_room_compression_ratio": summary.compression_ratio,
            "purity": round(_purity(labels, truth), 4),
            "homogeneity": round(float(homog), 4),
            "completeness": round(float(compl), 4),
            "v_measure": round(float(vmeasure), 4),
            "adjusted_rand_index": round(float(adjusted_rand_score(truth, labels)), 4),
            "top_anomaly_cluster": {
                "lines": len(top_idx),
                "purity": round(top_truth[top_event] / len(top_idx), 4) if top_idx else 0.0,
                "event_id": top_event,
                "level": top_sample["level"] if top_sample else None,
                "sample": (top_sample["message"][:200] if top_sample else None),
            },
            "cluster_time_ms": round(elapsed_ms, 1),
        })
    sources = {r["source"] for r in results}
    return {
        "dataset": "Loghub 2k",
        "source": "real" if sources == {"real"} else ("fixture" if sources == {"fixture"} else "mixed"),
        "metric": "compression = 1 - clusters/lines; purity/ARI/V-measure vs Loghub EventId ground truth",
        "datasets": results,
        "mean_compression_ratio": round(sum(r["compression_ratio"] for r in results) / len(results), 4),
        "mean_purity": round(sum(r["purity"] for r in results) / len(results), 4),
        "mean_top_cluster_purity": round(
            sum(r["top_anomaly_cluster"]["purity"] for r in results) / len(results), 4),
    }


# ---------------------------------------------------------------------------
# Combined run with on-disk cache
# ---------------------------------------------------------------------------
def _fingerprint(datasets_dir: Path, pretrained_path: Optional[Path]) -> str:
    h = hashlib.sha256(f"v{BENCHMARK_VERSION}".encode())
    paths = [datasets_dir / "nab" / NAB_LABELS] + [datasets_dir / "nab" / r for r in NAB_EVAL_FILES]
    paths += [datasets_dir / "loghub" / f"{Path(p).name}.log_structured.csv" for p in LOGHUB_DATASETS.values()]
    if pretrained_path:
        paths.append(Path(pretrained_path))
    for p in paths:
        if p.exists():
            st = p.stat()
            h.update(f"{p.name}:{st.st_size}:{int(st.st_mtime)}".encode())
        else:
            h.update(f"{p.name}:missing".encode())
    return h.hexdigest()[:20]


def run_real_benchmarks(datasets_dir: Path = DATASETS_DIR, pretrained_path: Optional[Path] = None,
                        use_cache: bool = True, cache_dir: Optional[Path] = None) -> dict[str, Any]:
    """NAB + Loghub benchmark, cached on disk keyed by the input files' fingerprint."""
    cache_path = (cache_dir or datasets_dir) / BENCHMARK_CACHE
    fp = _fingerprint(datasets_dir, pretrained_path)
    if use_cache and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("fingerprint") == fp:
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    t0 = time.perf_counter()
    nab = benchmark_nab(datasets_dir, pretrained_path)
    loghub = benchmark_loghub(datasets_dir)
    report = {
        "version": BENCHMARK_VERSION,
        "fingerprint": fp,
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "nab": nab,
        "loghub": loghub,
        "licenses": {"NAB": "AGPL-3.0 (data downloaded at runtime, not redistributed)",
                     "Loghub": "research use (data downloaded at runtime, not redistributed)"},
    }
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    except OSError:
        pass
    return report


PUBLISHED_REPORT = ROOT_DIR / "models" / "real_benchmarks_published.json"


def publish_report(report: dict[str, Any], path: Path = PUBLISHED_REPORT) -> Optional[Path]:
    """Write a shareable copy of a benchmark run on *real* data (metrics only, no raw data,
    no local paths). Deployments without the datasets serve it, tagged ``published: true``."""
    if report.get("nab", {}).get("source") != "real" or report.get("loghub", {}).get("source") != "real":
        return None
    clean = json.loads(json.dumps(report))
    if clean["nab"].get("pretrained_model"):
        clean["nab"]["pretrained_model"] = "models/" + Path(clean["nab"]["pretrained_model"]).name
    clean.pop("fingerprint", None)
    clean["published"] = True
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    return path


def load_published_report(path: Optional[Path]) -> Optional[dict[str, Any]]:
    if not path or not Path(path).exists():
        return None
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return report if report.get("published") else None


def has_real_nab_data(datasets_dir: Path = DATASETS_DIR) -> bool:
    return (datasets_dir / "nab" / NAB_LABELS).exists()


def headline_metrics(report: dict[str, Any]) -> dict[str, Any]:
    """Flat summary used by the eval API / LLMOps panel."""
    nab = report.get("nab", {})
    best = nab.get("best_variant")
    agg = (nab.get("aggregate") or {}).get(best or "", {})
    lh = report.get("loghub", {})
    return {
        "nab_source": nab.get("source"),
        "nab_best_variant": best,
        "nab_precision": agg.get("precision"),
        "nab_recall": agg.get("recall"),
        "nab_f1": agg.get("f1"),
        "loghub_source": lh.get("source"),
        "loghub_compression_ratio": lh.get("mean_compression_ratio"),
        "loghub_purity": lh.get("mean_purity"),
        "loghub_top_cluster_purity": lh.get("mean_top_cluster_purity"),
    }


__all__ = [
    "DATASETS_DIR", "DETECTOR_VARIANTS", "LOGHUB_BASE_URL", "LOGHUB_DATASETS", "NAB_BASE_URL",
    "NAB_EVAL_FILES", "NAB_LABELS", "NabSeries", "benchmark_loghub", "benchmark_nab", "headline_metrics",
    "load_loghub", "load_nab_series", "make_loghub_fixture", "make_nab_fixture", "read_loghub_structured",
    "read_nab_csv", "run_real_benchmarks", "score_events", "stream_detector",
]
