"""Telemetry Sandbox, Chaos Injector, Multivariate Anomaly ML, TF-IDF Log Clustering & Live Sandbox Hooks."""

from __future__ import annotations

import asyncio
import logging
import math
import random
import re
import threading
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.app.db import Database
from backend.app.schemas import (
    ChaosScenario,
    LogCluster,
    LogCompressionSummary,
    MetricPoint,
    Severity,
    utc_now_iso,
)
from sandbox.services import (
    activate_sandbox_fault,
    apply_live_remediation,
    get_sandbox_probe_snapshot,
)

_LOG = logging.getLogger("zeron.anomaly")

# 6 Core Microservices
SERVICES: list[dict[str, Any]] = [
    {
        "name": "api-gateway",
        "tier": "edge",
        "language": "Go 1.23",
        "endpoints": ["POST /v1/checkout", "GET /v1/recommendations", "POST /v1/auth/token"],
        "baseline": {"latency_ms": 24.0, "error_rate": 0.002, "memory_mb": 340.0, "db_pool_pct": 10.0},
    },
    {
        "name": "auth-service",
        "tier": "core",
        "language": "Python 3.12 / FastAPI",
        "endpoints": ["POST /v1/auth/token", "GET /v1/auth/jwks"],
        "baseline": {"latency_ms": 14.0, "error_rate": 0.001, "memory_mb": 260.0, "db_pool_pct": 18.0},
    },
    {
        "name": "checkout-service",
        "tier": "core",
        "language": "Python 3.12 / FastAPI",
        "endpoints": ["POST /v1/checkout", "POST /v1/checkout/validate"],
        "baseline": {"latency_ms": 46.0, "error_rate": 0.003, "memory_mb": 512.0, "db_pool_pct": 32.0},
    },
    {
        "name": "orders-db",
        "tier": "datastore",
        "language": "PostgreSQL 16",
        "endpoints": ["pg://orders-primary:5432/orders"],
        "baseline": {"latency_ms": 9.0, "error_rate": 0.0005, "memory_mb": 2048.0, "db_pool_pct": 36.0},
    },
    {
        "name": "payment-worker",
        "tier": "async-worker",
        "language": "Python 3.12 / Celery",
        "endpoints": ["POST /v1/payments/charge"],
        "baseline": {"latency_ms": 58.0, "error_rate": 0.004, "memory_mb": 390.0, "db_pool_pct": 20.0},
    },
    {
        "name": "recommendation-worker",
        "tier": "ml-worker",
        "language": "Python 3.12 / PyTorch",
        "endpoints": ["GET /v1/recommendations"],
        "baseline": {"latency_ms": 38.0, "error_rate": 0.002, "memory_mb": 960.0, "db_pool_pct": 12.0},
    },
]

SERVICE_EDGES: list[tuple[str, str, str]] = [
    ("service:api-gateway", "service:auth-service", "CALLS"),
    ("service:api-gateway", "service:checkout-service", "CALLS"),
    ("service:api-gateway", "service:recommendation-worker", "CALLS"),
    ("service:checkout-service", "service:orders-db", "DEPENDS_ON"),
    ("service:checkout-service", "service:payment-worker", "CALLS"),
    ("service:payment-worker", "service:orders-db", "DEPENDS_ON"),
    ("service:recommendation-worker", "service:orders-db", "DEPENDS_ON"),
    ("service:auth-service", "service:orders-db", "DEPENDS_ON"),
]


@dataclass(frozen=True)
class ScenarioSpec:
    scenario: ChaosScenario
    title: str
    root_service: str
    impacted_services: list[str]
    severity: Severity
    commit_id: str
    postmortem_id: str
    runbook_id: str
    rollback_command: str
    proposed_write_action: str
    log_templates: list[tuple[str, str, str]]
    metric_deltas: dict[str, dict[str, float]]


SCENARIO_SPECS: dict[ChaosScenario, ScenarioSpec] = {
    ChaosScenario.BAD_COMMIT: ScenarioSpec(
        scenario=ChaosScenario.BAD_COMMIT,
        title="Checkout 500 Spike & N+1 DB Timeouts (commit:9a4f)",
        root_service="checkout-service",
        impacted_services=["checkout-service", "orders-db", "api-gateway"],
        severity=Severity.CRITICAL,
        commit_id="commit:9a4f",
        postmortem_id="postmortem:PM-104",
        runbook_id="runbook:RB-07",
        rollback_command="kubectl rollout undo deploy/checkout-service -n prod && git revert 9a4f",
        proposed_write_action="rollback_deploy_and_apply_pr(checkout-service, commit:9a4f)",
        log_templates=[
            ("checkout-service", "ERROR", "HTTP 500 POST /v1/checkout: N+1 SQL timeout in hydrate_cart_items cart={uuid} sku={sku} elapsed={ms}ms"),
            ("checkout-service", "ERROR", "DBReadTimeoutError waiting on orders-db inventory query conn={num} host=10.24.{oct1}.{oct2}"),
            ("orders-db", "WARN", "Slow sequential scan on inventory query_hash=0x{hex} duration={ms}ms locks={num}"),
            ("api-gateway", "ERROR", "Upstream 502 Bad Gateway from checkout-service POST /v1/checkout req={uuid} latency={ms}ms"),
        ],
        metric_deltas={
            "checkout-service": {"latency_ms": 920.0, "error_rate": 0.36, "memory_mb": 90.0, "db_pool_pct": 44.0},
            "orders-db": {"latency_ms": 235.0, "error_rate": 0.04, "memory_mb": 140.0, "db_pool_pct": 38.0},
            "api-gateway": {"latency_ms": 540.0, "error_rate": 0.21, "memory_mb": 35.0, "db_pool_pct": 4.0},
        },
    ),
    ChaosScenario.MEMORY_LEAK: ScenarioSpec(
        scenario=ChaosScenario.MEMORY_LEAK,
        title="Unbounded Tensor Cache RSS Ramp & OOM Warning in recommendation-worker",
        root_service="recommendation-worker",
        impacted_services=["recommendation-worker", "api-gateway"],
        severity=Severity.HIGH,
        commit_id="commit:7c2e",
        postmortem_id="postmortem:PM-109",
        runbook_id="runbook:RB-11",
        rollback_command="kubectl rollout undo deploy/recommendation-worker -n prod && kubectl rollout restart deploy/recommendation-worker -n prod",
        proposed_write_action="apply_ttlcache_patch_and_restart(recommendation-worker, commit:7c2e)",
        log_templates=[
            ("recommendation-worker", "ERROR", "OOMWarning: RSS memory={mem}MB (95% cgroup limit) in get_or_compute_user_embedding entries={num}"),
            ("recommendation-worker", "WARN", "GC pause exceeded {ms}ms allocating float64 tensor for user={uuid} pid={num}"),
            ("api-gateway", "WARN", "Upstream timeout calling recommendation-worker GET /v1/recommendations req={uuid} elapsed={ms}ms"),
        ],
        metric_deltas={
            "recommendation-worker": {"latency_ms": 380.0, "error_rate": 0.09, "memory_mb": 2750.0, "db_pool_pct": 4.0},
            "api-gateway": {"latency_ms": 195.0, "error_rate": 0.04, "memory_mb": 25.0, "db_pool_pct": 2.0},
        },
    ),
    ChaosScenario.DB_POOL_EXHAUSTION: ScenarioSpec(
        scenario=ChaosScenario.DB_POOL_EXHAUSTION,
        title="PostgreSQL Connection Pool Saturation in orders-db Cascading to Gateway",
        root_service="orders-db",
        impacted_services=["orders-db", "checkout-service", "api-gateway"],
        severity=Severity.CRITICAL,
        commit_id="commit:4d8b",
        postmortem_id="postmortem:PM-112",
        runbook_id="runbook:RB-14",
        rollback_command="kubectl rollout undo deploy/orders-api -n prod && psql -c \"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state='idle in transaction';\"",
        proposed_write_action="patch_pool_context_manager_and_drain(orders-db, commit:4d8b)",
        log_templates=[
            ("orders-db", "ERROR", "FATAL: remaining connection slots reserved max_connections=100 active=100 client=10.24.{oct1}.{oct2} pid={num}"),
            ("checkout-service", "ERROR", "PoolExhaustedError: asyncpg acquire() timed out after {ms}ms in fetch_order_stream tenant={uuid}"),
            ("api-gateway", "ERROR", "HTTP 504 Gateway Timeout on POST /v1/checkout trace={uuid} upstream_wait={ms}ms"),
        ],
        metric_deltas={
            "orders-db": {"latency_ms": 480.0, "error_rate": 0.28, "memory_mb": 310.0, "db_pool_pct": 63.0},
            "checkout-service": {"latency_ms": 1120.0, "error_rate": 0.39, "memory_mb": 110.0, "db_pool_pct": 65.0},
            "api-gateway": {"latency_ms": 710.0, "error_rate": 0.26, "memory_mb": 45.0, "db_pool_pct": 14.0},
        },
    ),
    ChaosScenario.LATENCY_SPIKE: ScenarioSpec(
        scenario=ChaosScenario.LATENCY_SPIKE,
        title="Downstream Payment PSP Timeout & Circuit-Breaker Trips",
        root_service="payment-worker",
        impacted_services=["payment-worker", "checkout-service", "api-gateway"],
        severity=Severity.HIGH,
        commit_id="commit:2f1a",
        postmortem_id="postmortem:PM-118",
        runbook_id="runbook:RB-19",
        rollback_command="kubectl rollout undo deploy/payment-worker -n prod && zeron-cli circuit-breaker open --service payment-worker",
        proposed_write_action="open_circuit_breaker_and_patch_retries(payment-worker, commit:2f1a)",
        log_templates=[
            ("payment-worker", "ERROR", "PaymentGatewayTimeout calling external PSP /v2/charge attempt={num}/8 elapsed={ms}ms tx={uuid}"),
            ("checkout-service", "ERROR", "CircuitBreakerOpenError for payment-worker POST /v1/payments/charge trace={uuid} wait={ms}ms"),
            ("api-gateway", "ERROR", "HTTP 503 Service Unavailable on POST /v1/checkout circuit_breaker=OPEN req={uuid} latency={ms}ms"),
        ],
        metric_deltas={
            "payment-worker": {"latency_ms": 1820.0, "error_rate": 0.35, "memory_mb": 85.0, "db_pool_pct": 16.0},
            "checkout-service": {"latency_ms": 940.0, "error_rate": 0.24, "memory_mb": 45.0, "db_pool_pct": 12.0},
            "api-gateway": {"latency_ms": 620.0, "error_rate": 0.16, "memory_mb": 30.0, "db_pool_pct": 4.0},
        },
    ),
}

_MASK_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}\b"), "<ID>"),  # UUID
    (re.compile(r"\b(?=[0-9a-fA-F]*[a-fA-F])[0-9a-fA-F]{13,}\b"), "<ID>"),  # long hex ids (OpenStack)
    (re.compile(r"\b[0-9a-fA-F]{8,12}\b"), "<ID>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "<IP>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<HEX>"),
    (re.compile(r"\bSKU-\d+\b"), "<SKU>"),
    (re.compile(r"\b\d+(?:\.\d+)?ms\b"), "<MS>"),
    (re.compile(r"\b\d+(?:\.\d+)?MB\b"), "<MB>"),
    # digits glued to '_' / '-' (HDFS blk_-4465..., part-00012) but not to letters (v2, http2)
    (re.compile(r"(?<![A-Za-z<>\d])-?\d+(?:\.\d+)?"), "<NUM>"),
    (re.compile(r"\b\d+(?:\.\d+)?\b"), "<NUM>"),
]


def normalize_log_template(msg: str) -> str:
    out = msg
    for pat, repl in _MASK_RULES:
        out = pat.sub(repl, out)
    return out


class LogPatternClusterer:
    """Template-normalized + TF-IDF cosine agglomerative log compressor."""

    @staticmethod
    def _bucket_key(entry: dict[str, Any]) -> tuple[str, str, str]:
        return (
            entry.get("service", "unknown"),
            entry.get("level", "INFO").upper(),
            normalize_log_template(entry.get("message", "")),
        )

    def _group(self, logs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[int], list[int]]:
        """Return (template groups, merged-cluster label per group, group index per log line)."""
        buckets: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        order: dict[tuple[str, str, str], int] = {}
        log_group: list[int] = []
        for entry in logs:
            key = self._bucket_key(entry)
            if key not in order:
                order[key] = len(order)
            buckets[key].append(entry.get("message", ""))
            log_group.append(order[key])

        groups = [
            {"service": svc, "level": lvl, "template": tmpl, "count": len(msgs), "sample": msgs[0]}
            for (svc, lvl, tmpl), msgs in buckets.items()
        ]
        return groups, self._merge_labels(groups), log_group

    def assign(self, logs: list[dict[str, Any]]) -> list[int]:
        """Merged cluster label for every log line (used to score clustering against ground truth)."""
        if not logs:
            return []
        _, labels, log_group = self._group(logs)
        return [int(labels[g]) for g in log_group]

    def compress(self, logs: list[dict[str, Any]], max_clusters: int = 6) -> LogCompressionSummary:
        raw_count = len(logs)
        if raw_count == 0:
            return LogCompressionSummary(
                raw_log_count=0, compressed_cluster_count=0, compression_ratio=0.0, clusters=[]
            )

        groups, labels, _ = self._group(logs)
        merged_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for idx, lbl in enumerate(labels):
            merged_map[int(lbl)].append(groups[idx])
        return self._summarize(raw_count, merged_map, max_clusters)

    @staticmethod
    def relevance(level: str, count: int) -> float:
        """Severity-weighted log-volume score used to rank clusters (most anomalous first)."""
        w = {"CRITICAL": 3.0, "FATAL": 3.0, "ERROR": 2.5, "WARN": 1.6, "WARNING": 1.6, "INFO": 0.3}.get(level, 1.0)
        return round(w * math.log1p(count), 3)

    def ranked_labels(self, logs: list[dict[str, Any]]) -> tuple[list[int], list[int]]:
        """(merged label per log line, labels ordered by relevance — most anomalous first)."""
        if not logs:
            return [], []
        groups, labels, log_group = self._group(logs)
        members: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for idx, lbl in enumerate(labels):
            members[int(lbl)].append(groups[idx])
        order = sorted(
            members,
            # same ordering as compress(): first member's level, total volume
            key=lambda k: self.relevance(members[k][0]["level"], sum(x["count"] for x in members[k])),
            reverse=True,
        )
        return [int(labels[g]) for g in log_group], order

    @staticmethod
    def _merge_labels(groups: list[dict[str, Any]]) -> list[int]:
        if len(groups) > 1:
            texts = [f"{g['service']} {g['level']} {g['template']}" for g in groups]
            vec = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b|<[A-Z]+>", ngram_range=(1, 2))
            mat = vec.fit_transform(texts).toarray()
            if np.linalg.norm(mat) > 0:
                return [int(x) for x in AgglomerativeClustering(
                    n_clusters=None, metric="cosine", linkage="average", distance_threshold=0.45
                ).fit_predict(mat)]
            return list(range(len(groups)))
        return [0]

    @staticmethod
    def _summarize(
        raw_count: int, merged_map: dict[int, list[dict[str, Any]]], max_clusters: int
    ) -> LogCompressionSummary:
        _score = LogPatternClusterer.relevance

        ranked = sorted(
            merged_map.values(),
            key=lambda g: _score(g[0]["level"], sum(x["count"] for x in g)),
            reverse=True,
        )[:max_clusters]

        clusters = []
        for idx, grp in enumerate(ranked, start=1):
            rep = max(grp, key=lambda x: x["count"])
            total = sum(x["count"] for x in grp)
            clusters.append(
                LogCluster(
                    cluster_id=f"log_cluster:LC-{idx:02d}",
                    template=rep["template"],
                    count=total,
                    severity=rep["level"],
                    sample_message=rep["sample"],
                    service=rep["service"],
                    relevance=_score(rep["level"], total),
                )
            )

        ratio = round(1.0 - (len(clusters) / max(1, raw_count)), 4)
        return LogCompressionSummary(
            raw_log_count=raw_count,
            compressed_cluster_count=len(clusters),
            compression_ratio=ratio,
            clusters=clusters,
        )


ANOMALY_FEATURE_VERSION = 1
ANOMALY_FEATURE_NAMES = ["z", "robust_z", "pct_jump", "volatility_ratio", "level_shift"]


def univariate_window_features(hist: np.ndarray, value: float) -> np.ndarray:
    """Scale-free features of `value` against its trailing window `hist` (1-D).

    Used to pre-train an IsolationForest on real NAB CloudWatch series and apply it to any
    ZERON metric (latency ms, error rate, MB, pool %) without retraining per unit.
    """
    hist = np.asarray(hist, dtype=np.float64)
    mean = float(np.mean(hist))
    scale = 1e-3 * (abs(mean) + 1.0)
    std = max(float(np.std(hist)), scale)
    med = float(np.median(hist))
    mad = max(float(np.median(np.abs(hist - med))) * 1.4826, scale)
    last = float(hist[-1])
    recent_std = float(np.std(hist[-5:])) if hist.size >= 5 else 0.0
    feats = [
        (value - mean) / std,
        (value - med) / mad,
        (value - last) / (abs(last) + std),
        recent_std / std,
        (value - mean) / (abs(mean) + std),
    ]
    return np.clip(np.array(feats, dtype=np.float64), -25.0, 25.0)


class PretrainedWindowScorer:
    """Loads `models/anomaly_iforest.joblib` (StandardScaler + IsolationForest trained on real NAB data)."""

    def __init__(self, artifact: dict[str, Any], source: Path) -> None:
        if artifact.get("feature_version") != ANOMALY_FEATURE_VERSION:
            raise ValueError(f"feature_version {artifact.get('feature_version')} != {ANOMALY_FEATURE_VERSION}")
        self.pipeline = artifact["pipeline"]
        self.source = source
        self.info = {k: v for k, v in artifact.items() if k != "pipeline"}

    @classmethod
    def load(cls, path: Optional[Path]) -> Optional["PretrainedWindowScorer"]:
        if not path or not Path(path).exists():
            return None
        try:
            import joblib  # local, self-produced artifact (joblib = pickle: never load untrusted files)

            return cls(joblib.load(path), Path(path))
        except Exception as exc:  # incompatible/corrupt artifact -> live models only
            _LOG.warning("Ignoring pretrained anomaly model %s: %s", path, exc)
            return None

    def score(self, hist: np.ndarray, vec: np.ndarray) -> tuple[bool, float]:
        """Worst (most anomalous) metric across the 4 KPIs -> (flag, score in [0, 1])."""
        feats = np.vstack([univariate_window_features(hist[:, j], float(vec[j])) for j in range(hist.shape[1])])
        dec = self.pipeline.decision_function(feats)
        return bool((dec < 0).any()), float(max(0.0, min(1.0, 0.5 - float(dec.min()))))


class MultivariateAnomalyDetector:
    """Rolling Z-Score (numpy) + live per-service IsolationForest over 4 KPIs,
    optionally boosted by a pretrained NAB IsolationForest (`models/anomaly_iforest.joblib`)."""

    def __init__(
        self,
        window_size: int = 60,
        z_threshold: float = 2.7,
        pretrained_path: Optional[Path] = None,
        use_live_iforest: bool = True,
        refit_every: int = 15,
    ) -> None:
        self.window_size = window_size
        self.z_threshold = z_threshold
        self.use_live_iforest = use_live_iforest
        self._history: dict[str, deque[np.ndarray]] = {}
        self._models: dict[str, IsolationForest] = {}
        self._since_fit: dict[str, int] = {}
        self.refit_every = refit_every
        self.pretrained = PretrainedWindowScorer.load(pretrained_path)

    @staticmethod
    def _vec(p: MetricPoint) -> np.ndarray:
        return np.array([p.latency_ms, p.error_rate, p.memory_mb, p.db_pool_pct], dtype=np.float64)

    def seed(self, points: list[MetricPoint]) -> None:
        for pt in points:
            buf = self._history.setdefault(pt.service, deque(maxlen=self.window_size))
            buf.append(self._vec(pt))
        for svc in list(self._history.keys()):
            self._fit(svc)

    def _fit(self, service: str) -> None:
        buf = self._history.get(service)
        if not self.use_live_iforest or not buf or len(buf) < 12:
            return
        model = IsolationForest(n_estimators=75, contamination=0.05, random_state=42)
        model.fit(np.vstack(list(buf)))
        self._models[service] = model

    def evaluate(self, point: MetricPoint) -> MetricPoint:
        vec = self._vec(point)
        buf = self._history.setdefault(point.service, deque(maxlen=self.window_size))
        if len(buf) < 8:
            buf.append(vec)
            return point

        hist = np.vstack(list(buf))
        means = np.mean(hist, axis=0)
        stds = np.maximum(np.std(hist, axis=0), np.array([2.0, 0.002, 8.0, 1.5]))
        max_z = float(np.max(np.abs((vec - means) / stds)))

        model = self._models.get(point.service)
        iso_flag = False
        iso_score = 0.0
        if model is not None:
            # IsolationForest.predict(x) == -1  <=>  decision_function(x) < 0: one pass instead of two.
            raw_dec = float(model.decision_function(vec.reshape(1, -1))[0])
            iso_score = max(0.0, min(1.0, 0.5 - raw_dec))
            iso_flag = raw_dec < 0

        if self.pretrained is not None:
            pre_flag, pre_score = self.pretrained.score(hist, vec)
            iso_flag = iso_flag or pre_flag
            iso_score = max(iso_score, pre_score)

        score = round(min(1.0, 0.6 * min(1.0, max_z / 10.0) + 0.4 * iso_score), 4)
        is_anom = bool(max_z >= self.z_threshold or (iso_flag and max_z >= 2.0))

        if not is_anom:
            buf.append(vec)
            # Refit every `refit_every` normal points. (len(buf) % 15 stays 0 once the window
            # is full, which used to refit the forest on every tick.)
            n = self._since_fit.get(point.service, 0) + 1
            if n >= self.refit_every:
                self._fit(point.service)
                n = 0
            self._since_fit[point.service] = n

        return point.model_copy(
            update={"is_anomaly": is_anom, "anomaly_score": score, "z_score": round(max_z, 2)}
        )


class TelemetrySandbox:
    """Async telemetry stream + Chaos Fault Injector linked to live sandbox/services/*.py."""

    def __init__(
        self,
        db: Database,
        interval_seconds: float = 2.0,
        z_threshold: float = 2.7,
        mutate_sandbox_files: bool = True,
        anomaly_model_path: Optional[Path] = None,
    ) -> None:
        self.db = db
        self.interval_seconds = interval_seconds
        self.mutate_sandbox_files = mutate_sandbox_files
        self.detector = MultivariateAnomalyDetector(z_threshold=z_threshold, pretrained_path=anomaly_model_path)
        self.clusterer = LogPatternClusterer()
        self._rng = random.Random(42)
        self._lock = threading.RLock()
        self._active_faults: dict[ChaosScenario, float] = {}
        self._sliding_window: deque[MetricPoint] = deque(maxlen=180)
        self._tick = 0
        self._running = False
        self._task: Optional[asyncio.Task[None]] = None
        self._seed_baseline()

    def _generate_raw_tick(self, faults: dict[ChaosScenario, float]) -> tuple[list[MetricPoint], list[dict[str, Any]]]:
        self._tick += 1
        ts = utc_now_iso()
        probes = get_sandbox_probe_snapshot()
        deltas_by_svc: dict[str, dict[str, float]] = {}

        for sc, intensity in faults.items():
            spec = SCENARIO_SPECS[sc]
            ramp = min(1.3, 0.65 + 0.12 * (self._tick % 6)) if sc == ChaosScenario.MEMORY_LEAK else 1.0
            for svc, d in spec.metric_deltas.items():
                agg = deltas_by_svc.setdefault(
                    svc, {"latency_ms": 0.0, "error_rate": 0.0, "memory_mb": 0.0, "db_pool_pct": 0.0}
                )
                for k, v in d.items():
                    agg[k] += v * intensity * (ramp if k == "memory_mb" else 1.0)

        points: list[MetricPoint] = []
        logs: list[dict[str, Any]] = []
        for svc_def in SERVICES:
            name = svc_def["name"]
            base = svc_def["baseline"]
            d = deltas_by_svc.get(name, {})
            probe_boost = 0.0
            if name == "checkout-service" and probes["checkout-service"].get("fault_active"):
                probe_boost = float(probes["checkout-service"].get("db_queries_executed", 0)) * 2.5

            points.append(
                MetricPoint(
                    timestamp=ts,
                    service=name,
                    latency_ms=round(max(1.5, base["latency_ms"] * self._rng.uniform(0.92, 1.08) + d.get("latency_ms", 0.0) * self._rng.uniform(0.9, 1.12) + probe_boost), 2),
                    error_rate=round(min(1.0, max(0.0, base["error_rate"] * self._rng.uniform(0.8, 1.2) + d.get("error_rate", 0.0) * self._rng.uniform(0.88, 1.12))), 4),
                    memory_mb=round(max(64.0, base["memory_mb"] + self._rng.uniform(-10.0, 10.0) + d.get("memory_mb", 0.0)), 2),
                    db_pool_pct=round(min(100.0, max(1.0, base["db_pool_pct"] + self._rng.uniform(-2.0, 2.0) + d.get("db_pool_pct", 0.0))), 2),
                )
            )
            logs.append(
                {
                    "timestamp": ts,
                    "service": name,
                    "level": "INFO",
                    "message": f"Handled {svc_def['endpoints'][0]} status=200 latency={round(points[-1].latency_ms, 1)}ms pod={name}-{self._rng.randint(1,4)}",
                }
            )
        return points, logs

    def generate_fault_logs(self, faults: dict[ChaosScenario, float], count: int = 240) -> list[dict[str, Any]]:
        ts = utc_now_iso()
        templates: list[tuple[str, str, str]] = []
        for sc in faults:
            templates.extend(SCENARIO_SPECS[sc].log_templates)
        if not templates:
            return []

        out: list[dict[str, Any]] = []
        fault_n = int(count * 0.78)
        for i in range(fault_n):
            svc, lvl, pat = templates[i % len(templates)]
            out.append(
                {
                    "timestamp": ts,
                    "service": svc,
                    "level": lvl,
                    "message": pat.format(
                        uuid=uuid.uuid4().hex[:10],
                        sku=f"SKU-{self._rng.randint(1000, 9999)}",
                        ms=self._rng.randint(450, 4200),
                        num=self._rng.randint(12, 990),
                        mem=self._rng.randint(3600, 3980),
                        hex=f"{self._rng.randint(0x1000, 0xFFFF):x}",
                        oct1=self._rng.randint(10, 240),
                        oct2=self._rng.randint(2, 250),
                    ),
                }
            )
        for _ in range(count - fault_n):
            out.append(
                {
                    "timestamp": ts,
                    "service": "api-gateway",
                    "level": "INFO",
                    "message": f"HealthCheck GET /healthz status=200 latency={self._rng.randint(1,7)}ms pod=gw-{self._rng.randint(1,4)}",
                }
            )
        return out

    def _seed_baseline(self) -> None:
        existing = self.db.get_recent_metrics(limit=24)
        if len(existing) < 24:
            pts: list[MetricPoint] = []
            for _ in range(22):
                raw, _ = self._generate_raw_tick({})
                pts.extend(raw)
            self.detector.seed(pts)
            self.db.insert_metrics(pts[-18:])
            self._sliding_window.extend(pts[-60:])
        else:
            self.detector.seed([p for p in self.db.get_recent_metrics(limit=150) if not p.is_anomaly])
            self._sliding_window.extend(existing[-60:])

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self) -> None:
        while self._running:
            try:
                self.step_once()
            except Exception:
                pass
            await asyncio.sleep(self.interval_seconds)

    def step_once(self) -> list[MetricPoint]:
        with self._lock:
            faults = dict(self._active_faults)
        raw_pts, logs = self._generate_raw_tick(faults)
        scored = [self.detector.evaluate(p) for p in raw_pts]
        self._sliding_window.extend(scored)
        self.db.insert_metrics(scored)
        if faults:
            logs.extend(self.generate_fault_logs(faults, count=60))
        self.db.insert_logs(logs)
        return scored

    def inject_fault(self, scenario: ChaosScenario, intensity: float = 1.0) -> dict[str, Any]:
        probe_before = {}
        if self.mutate_sandbox_files:
            probe_before = activate_sandbox_fault(scenario.value)
        with self._lock:
            self._active_faults[scenario] = intensity
            faults = dict(self._active_faults)

        scored_all: list[MetricPoint] = []
        for _ in range(3):
            scored_all.extend(self.step_once())

        burst = self.generate_fault_logs(faults, count=240)
        self.db.insert_logs(burst)
        compression = self.clusterer.compress(burst)

        return {
            "spec": SCENARIO_SPECS[scenario],
            "anomalous_points": [p for p in scored_all if p.is_anomaly],
            "log_compression": compression,
            "sandbox_probe": probe_before,
        }

    def resolve_fault(
        self, scenario: Optional[ChaosScenario] = None, incident_id: str = "manual"
    ) -> tuple[list[str], dict[str, Any]]:
        remediation_info: dict[str, Any] = {}
        with self._lock:
            if scenario is None:
                cleared = [s.value for s in self._active_faults]
                self._active_faults.clear()
            else:
                cleared = [scenario.value] if scenario in self._active_faults else []
                self._active_faults.pop(scenario, None)

        if self.mutate_sandbox_files and scenario is not None:
            remediation_info = apply_live_remediation(scenario.value, incident_id)

        self.step_once()
        return cleared, remediation_info

    def get_active_faults(self) -> dict[str, float]:
        with self._lock:
            return {k.value: v for k, v in self._active_faults.items()}

    def get_faulted_services(self) -> tuple[Optional[str], set[str]]:
        with self._lock:
            if not self._active_faults:
                return None, set()
            root = None
            impacted: set[str] = set()
            for sc in self._active_faults:
                spec = SCENARIO_SPECS[sc]
                root = spec.root_service
                impacted.update(spec.impacted_services)
            return root, impacted
