"""Hybrid GraphRAG Engine: Persistent NetworkX + Explicit RRF (graph_score + bm25_score + semantic_score)."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_LOG = logging.getLogger("zeron.graphrag")

from backend.app.anomaly import SERVICE_EDGES, SERVICES
from backend.app.db import Database
from backend.app.schemas import (
    CitationItem,
    GraphEdge,
    GraphNode,
    GraphResponse,
    IncidentRecord,
)

GIT_COMMITS: list[dict[str, Any]] = [
    {
        "id": "commit:9a4f",
        "service": "checkout-service",
        "author": "alex.chen@zeron.ai",
        "title": "feat(checkout): enrich cart line items with live inventory",
        "file_path": "sandbox/services/checkout_service.py",
        "function_name": "hydrate_cart_items",
        "line_number": 31,
        "diff": (
            "--- a/sandbox/services/checkout_service.py\n"
            "+++ b/sandbox/services/checkout_service.py\n"
            "@@ -31,5 +31,9 @@ def hydrate_cart_items(db: MockOrdersDB, cart_id: str):\n"
            "     items = db.query('SELECT * FROM cart_items WHERE cart_id = %s', (cart_id,))\n"
            "+    for item in items:\n"
            "+        inv = db.query('SELECT stock, warehouse FROM inventory WHERE sku = %s', (item['sku'],))\n"
            "+        item['inventory'] = inv[0] if inv else None\n"
            "     return items"
        ),
        "fix_diff": (
            "--- a/sandbox/services/checkout_service.py\n"
            "+++ b/sandbox/services/checkout_service.py\n"
            "@@ -6,7 +6,7 @@\n"
            "-FAULT_N_PLUS_ONE_ENABLED: bool = True\n"
            "+FAULT_N_PLUS_ONE_ENABLED: bool = False\n"
            "@@ -31,9 +31,12 @@ def hydrate_cart_items(db: MockOrdersDB, cart_id: str):\n"
            "-    for item in items:\n"
            "-        inv = db.query('SELECT stock, warehouse FROM inventory WHERE sku = %s', (item['sku'],))\n"
            "-        item['inventory'] = inv[0] if inv else None\n"
            "+    skus = [item['sku'] for item in items]\n"
            "+    if skus:\n"
            "+        rows = db.query('SELECT sku, stock, warehouse FROM inventory WHERE sku = ANY(%s)', (skus,), timeout_ms=150)\n"
            "+        inv_map = {r['sku']: r for r in rows}\n"
            "+        for item in items:\n"
            "+            item['inventory'] = inv_map.get(item['sku'])\n"
            "     return items"
        ),
        "candidate_patch_code": (
            "def hydrate_cart_items(db, cart_id: str):\n"
            "    items = db.query('SELECT * FROM cart_items WHERE cart_id = %s', (cart_id,), timeout_ms=150)\n"
            "    skus = [item['sku'] for item in items]\n"
            "    if skus:\n"
            "        rows = db.query('SELECT sku, stock FROM inventory WHERE sku = ANY(%s)', (skus,), timeout_ms=150)\n"
            "        inv_map = {r['sku']: r for r in rows}\n"
            "        for item in items:\n"
            "            item['inventory'] = inv_map.get(item['sku'])\n"
            "    return items\n"
        ),
    },
    {
        "id": "commit:7c2e",
        "service": "recommendation-worker",
        "author": "priya.nair@zeron.ai",
        "title": "perf(recs): cache user embedding tensors across request batches",
        "file_path": "sandbox/services/recommendation_worker.py",
        "function_name": "get_or_compute_user_embedding",
        "line_number": 16,
        "diff": (
            "--- a/sandbox/services/recommendation_worker.py\n"
            "+++ b/sandbox/services/recommendation_worker.py\n"
            "@@ -16,4 +16,8 @@\n"
            "+_UNBOUNDED_EMBEDDING_CACHE: dict[str, list[float]] = {}\n"
            " def get_or_compute_user_embedding(user_id: str, features: list[float]):\n"
            "+    if user_id not in _UNBOUNDED_EMBEDDING_CACHE:\n"
            "+        _UNBOUNDED_EMBEDDING_CACHE[user_id] = [float(x) for x in features] * 16\n"
            "+    return _UNBOUNDED_EMBEDDING_CACHE[user_id]"
        ),
        "fix_diff": (
            "--- a/sandbox/services/recommendation_worker.py\n"
            "+++ b/sandbox/services/recommendation_worker.py\n"
            "@@ -8,7 +8,7 @@\n"
            "-FAULT_UNBOUNDED_CACHE_ENABLED: bool = True\n"
            "+FAULT_UNBOUNDED_CACHE_ENABLED: bool = False\n"
            "@@ -16,8 +16,10 @@ def get_or_compute_user_embedding(user_id: str, features: list[float]):\n"
            "-    _UNBOUNDED_EMBEDDING_CACHE[user_id] = [float(x) for x in features] * 16\n"
            "+    _BOUNDED_EMBEDDING_CACHE[user_id] = [round(float(x), 4) for x in features]\n"
            "+    if len(_BOUNDED_EMBEDDING_CACHE) > MAX_BOUNDED_CACHE_SIZE:\n"
            "+        _BOUNDED_EMBEDDING_CACHE.popitem(last=False)\n"
            "+    return _BOUNDED_EMBEDDING_CACHE[user_id]"
        ),
        "candidate_patch_code": (
            "from collections import OrderedDict\n"
            "_CACHE = OrderedDict()\n"
            "def get_or_compute_user_embedding(user_id: str, features: list[float], timeout: float = 2.0):\n"
            "    if user_id in _CACHE:\n"
            "        _CACHE.move_to_end(user_id)\n"
            "        return _CACHE[user_id]\n"
            "    _CACHE[user_id] = [round(float(x), 4) for x in features]\n"
            "    if len(_CACHE) > 256:\n"
            "        _CACHE.popitem(last=False)\n"
            "    return _CACHE[user_id]\n"
        ),
    },
    {
        "id": "commit:4d8b",
        "service": "orders-db",
        "author": "marcus.wu@zeron.ai",
        "title": "refactor(orders-db): manual asyncpg pool acquire for streaming exports",
        "file_path": "sandbox/services/orders_api.py",
        "function_name": "fetch_order_stream",
        "line_number": 39,
        "diff": (
            "--- a/sandbox/services/orders_api.py\n"
            "+++ b/sandbox/services/orders_api.py\n"
            "@@ -39,5 +39,8 @@ def fetch_order_stream(tenant_id: str):\n"
            "+    _POOL.acquire_raw()\n"
            "+    rows = [{'order_id': f'ord-{tenant_id}-1', 'total': 129.0}]\n"
            "+    return rows"
        ),
        "fix_diff": (
            "--- a/sandbox/services/orders_api.py\n"
            "+++ b/sandbox/services/orders_api.py\n"
            "@@ -7,7 +7,7 @@\n"
            "-FAULT_POOL_LEAK_ENABLED: bool = True\n"
            "+FAULT_POOL_LEAK_ENABLED: bool = False\n"
            "@@ -39,8 +39,8 @@ def fetch_order_stream(tenant_id: str):\n"
            "-    _POOL.acquire_raw()\n"
            "-    return rows\n"
            "+    with _POOL.acquire(timeout=POOL_ACQUIRE_TIMEOUT_SEC):\n"
            "+        return [{'order_id': f'ord-{tenant_id}-1', 'total': 129.0}]"
        ),
        "candidate_patch_code": (
            "def fetch_order_stream(pool, tenant_id: str):\n"
            "    with pool.acquire(timeout=2.0):\n"
            "        return [{'order_id': f'ord-{tenant_id}-1', 'total': 129.0}]\n"
        ),
    },
    {
        "id": "commit:2f1a",
        "service": "payment-worker",
        "author": "elena.rossi@zeron.ai",
        "title": "feat(payments): increase PSP retries to reduce soft declines",
        "file_path": "sandbox/services/payment_worker.py",
        "function_name": "charge_card_with_retry",
        "line_number": 13,
        "diff": (
            "--- a/sandbox/services/payment_worker.py\n"
            "+++ b/sandbox/services/payment_worker.py\n"
            "@@ -13,4 +13,8 @@ def charge_card_with_retry(payload: dict):\n"
            "-    return client.post('/v2/charge', json=payload, timeout=2.5)\n"
            "+    for _ in range(8):\n"
            "+        return {'status': 'timeout', 'timeout_sec': 15.0}"
        ),
        "fix_diff": (
            "--- a/sandbox/services/payment_worker.py\n"
            "+++ b/sandbox/services/payment_worker.py\n"
            "@@ -6,9 +6,9 @@\n"
            "-FAULT_RETRY_STORM_ENABLED: bool = True\n"
            "-CIRCUIT_BREAKER_OPEN: bool = False\n"
            "+FAULT_RETRY_STORM_ENABLED: bool = False\n"
            "+CIRCUIT_BREAKER_OPEN: bool = True\n"
            "@@ -13,8 +13,8 @@ def charge_card_with_retry(payload: dict):\n"
            "-    for _ in range(8):\n"
            "+    if CIRCUIT_BREAKER_OPEN and simulate_downstream_slow:\n"
            "+        return {'status': 'fast_fail_circuit_open', 'timeout_sec': REQUEST_TIMEOUT_SEC}"
        ),
        "candidate_patch_code": (
            "def charge_card_with_retry(client, payload: dict, timeout: float = 2.5):\n"
            "    for attempt in range(2):\n"
            "        try:\n"
            "            return client.post('/v2/charge', json=payload, timeout=timeout)\n"
            "        except TimeoutError:\n"
            "            continue\n"
            "    return {'status': 'fast_fail_circuit_open', 'timeout_sec': timeout}\n"
        ),
    },
]

POSTMORTEMS: list[dict[str, Any]] = [
    {
        "id": "postmortem:PM-104",
        "service": "checkout-service",
        "title": "PM-104: N+1 SQL Regression Caused Checkout 500s & Orders-DB Contention",
        "root_cause": "Per-SKU queries in checkout loop exhausted orders-db read capacity and spiked api-gateway 502s.",
        "resolution": "Rolled back checkout deployment and batched inventory lookup with ANY(%s).",
        "created_at": "2026-10-14T09:20:00Z",
    },
    {
        "id": "postmortem:PM-109",
        "service": "recommendation-worker",
        "title": "PM-109: Unbounded Embedding Tensor Cache Triggered OOMKill",
        "root_cause": "Global dict stored float64 embedding tensors without LRU/TTL eviction.",
        "resolution": "Switched to bounded OrderedDict LRU cache (max=256) and cleared leaked tensors.",
        "created_at": "2026-11-02T14:05:00Z",
    },
    {
        "id": "postmortem:PM-112",
        "service": "orders-db",
        "title": "PM-112: Leaked AsyncPG Pool Connections Saturated Orders-DB",
        "root_cause": "Manual pool.acquire() without context manager leaked idle connections to 100%.",
        "resolution": "Enforced `with pool.acquire(timeout=2.0)` and drained idle transactions.",
        "created_at": "2026-11-21T19:45:00Z",
    },
    {
        "id": "postmortem:PM-118",
        "service": "payment-worker",
        "title": "PM-118: External PSP Latency Spike Amplified by Retry Storm",
        "root_cause": "8x 15s blocking retries held worker threads open and tripped checkout circuit breakers.",
        "resolution": "Enabled fast-fail circuit breaker and capped retries to 2x with 2.5s timeout.",
        "created_at": "2026-12-04T06:15:00Z",
    },
]

RUNBOOKS: list[dict[str, Any]] = [
    {
        "id": "runbook:RB-07",
        "service": "checkout-service",
        "title": "RB-07: Checkout 5xx Spike & N+1 SQL Mitigation",
        "content": "Inspect checkout-service AST & commits touching SQL loops, verify orders-db latency, rollback or deploy batched ANY(%s) query.",
    },
    {
        "id": "runbook:RB-11",
        "service": "recommendation-worker",
        "title": "RB-11: Recommendation Worker RSS Memory Ramp & OOM Recovery",
        "content": "Confirm RSS > 85% cgroup limit, inspect recommendation_worker.py AST, apply bounded LRU cache patch and clear buffers.",
    },
    {
        "id": "runbook:RB-14",
        "service": "orders-db",
        "title": "RB-14: PostgreSQL Connection Pool Exhaustion Playbook",
        "content": "Verify orders-db active connections near 100%, patch unclosed acquire_raw() callers in orders_api.py, drain idle PIDs.",
    },
    {
        "id": "runbook:RB-19",
        "service": "payment-worker",
        "title": "RB-19: Payment Provider Timeout & Circuit Breaker Triage",
        "content": "Check payment-worker p95 latency and retry loops in payment_worker.py, open circuit breaker, reduce timeout to 2.5s.",
    },
]

def seed_fingerprint() -> str:
    """Hash of the built-in seed knowledge; a persisted graph with a different hash is re-seeded."""
    payload = json.dumps([SERVICES, SERVICE_EDGES, GIT_COMMITS, POSTMORTEMS, RUNBOOKS], sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_:-]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def node_embedding_text(attrs: dict[str, Any], node_id: str) -> str:
    """Canonical text embedded for a graph node (shared by the index and the offline trainer)."""
    return f"{attrs.get('label', '')} {attrs.get('text', node_id)}".strip()


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


class DenseNodeEncoder:
    """Optional dense semantic backend (sentence-transformers, e.g. BAAI/bge-small-en-v1.5).

    Loads pre-computed node vectors from ``graph_embeddings.npz`` (produced by
    ``scripts/train_ml_models.py`` or the Colab master notebook) and lazily loads the
    encoder only to embed queries and nodes added after the export. Any failure
    (package missing, model not downloadable, corrupt file) disables the backend and
    HybridGraphRAG falls back to TF-IDF transparently.
    """

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, path: Path) -> None:
        import numpy as np  # local: numpy is a sklearn dependency

        self._np = np
        data = np.load(path, allow_pickle=False)
        self.model_name = str(data["model_name"].item()) if "model_name" in data else "BAAI/bge-small-en-v1.5"
        ids = [str(x) for x in data["node_ids"]]
        hashes = [str(x) for x in data["text_hashes"]] if "text_hashes" in data else [""] * len(ids)
        vecs = np.asarray(data["vectors"], dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[0] != len(ids):
            raise ValueError("graph_embeddings.npz: vectors/node_ids shape mismatch")
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
        self._cache: dict[tuple[str, str], Any] = {(i, h): v for i, h, v in zip(ids, hashes, vecs)}
        self._by_id: dict[str, Any] = {i: v for i, v in zip(ids, vecs)}
        self.dim = int(vecs.shape[1])
        self._model = None
        self._model_failed = False

    @classmethod
    def try_load(cls, path: Optional[Path]) -> Optional["DenseNodeEncoder"]:
        if path is None or not Path(path).exists():
            return None
        try:
            import importlib.util

            if importlib.util.find_spec("sentence_transformers") is None:
                _LOG.info("graph embeddings found but sentence-transformers is not installed; using TF-IDF")
                return None
            return cls(Path(path))
        except Exception as exc:  # pragma: no cover - defensive
            _LOG.warning("could not load graph embeddings %s: %s; using TF-IDF", path, exc)
            return None

    def _encoder(self):
        if self._model is None and not self._model_failed:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name, device="cpu")
            except Exception as exc:
                self._model_failed = True
                _LOG.warning("dense encoder %s unavailable (%s); using TF-IDF", self.model_name, exc)
        return self._model

    @property
    def available(self) -> bool:
        return not self._model_failed

    def _encode(self, texts: list[str]):
        model = self._encoder()
        if model is None:
            return None
        vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return self._np.asarray(vecs, dtype=self._np.float32)

    def node_matrix(self, node_ids: list[str], texts: list[str]):
        """Matrix of node vectors aligned to node_ids; embeds nodes missing from the export."""
        np = self._np
        rows: list[Any] = [None] * len(node_ids)
        missing: list[int] = []
        for i, (nid, txt) in enumerate(zip(node_ids, texts)):
            vec = self._cache.get((nid, text_hash(txt)))
            if vec is None and (nid, "") in self._cache:
                vec = self._cache[(nid, "")]
            if vec is None:
                missing.append(i)
            rows[i] = vec
        if missing:
            enc = self._encode([texts[i] for i in missing])
            if enc is None:
                # Encoder unavailable: fall back to stale vectors by id, else zeros.
                for i in missing:
                    rows[i] = self._by_id.get(node_ids[i], np.zeros(self.dim, dtype=np.float32))
            else:
                for j, i in enumerate(missing):
                    rows[i] = enc[j]
                    self._cache[(node_ids[i], text_hash(texts[i]))] = enc[j]
        return np.vstack(rows) if rows else np.zeros((0, self.dim), dtype=np.float32)

    def query_scores(self, query: str, matrix) -> Optional[list[float]]:
        enc = self._encode([self.QUERY_PREFIX + query])
        if enc is None or matrix is None or len(matrix) == 0:
            return None
        return [float(x) for x in (matrix @ enc[0])]


class HybridGraphRAG:
    """Persistent NetworkX knowledge graph with explicit RRF (graph_score + bm25_score + semantic_score)."""

    def __init__(self, graph_path: Path, db: Database, embeddings_path: Optional[Path] = None) -> None:
        self.graph_path = graph_path
        self.db = db
        self._dense: Optional[DenseNodeEncoder] = DenseNodeEncoder.try_load(embeddings_path)
        self._dense_matrix = None
        self._lock = threading.RLock()
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._node_ids: list[str] = []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._matrix = None
        # BM25 structures
        self._doc_tokens: list[list[str]] = []
        self._doc_tfs: list[Counter[str]] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 1.0
        self._service_names = {s["name"] for s in SERVICES}
        self._load_or_seed()
        self.rebuild_index()

    def _load_or_seed(self) -> None:
        with self._lock:
            if self.graph_path.exists():
                try:
                    raw = json.loads(self.graph_path.read_text(encoding="utf-8"))
                    if (raw.get("graph") or {}).get("seed_fingerprint") != seed_fingerprint():
                        # Seed commits/postmortems/runbooks changed since this file was written:
                        # rebuild from code; learned postmortems are re-attached from SQLite below.
                        self._seed_graph()
                    else:
                        self.graph = nx.node_link_graph(raw, directed=True, multigraph=True)
                except Exception:
                    self._seed_graph()
            else:
                self._seed_graph()

            for pm in self.db.list_postmortems():
                if not self.graph.has_node(pm["id"]):
                    self._attach_postmortem(
                        pm_id=pm["id"],
                        service=pm["service"],
                        title=pm["title"],
                        root_cause=pm["root_cause"],
                        resolution=pm["resolution"],
                        created_at=pm["created_at"],
                        impacted_services=pm.get("metadata", {}).get("impacted_services", []),
                    )
            self.save()

    def _seed_graph(self) -> None:
        g = nx.MultiDiGraph()
        for svc in SERVICES:
            sid = f"service:{svc['name']}"
            g.add_node(
                sid,
                label=svc["name"],
                node_type="Service",
                service=svc["name"],
                text=f"Service {svc['name']} tier={svc['tier']} lang={svc['language']} endpoints={' '.join(svc['endpoints'])}",
                metadata=svc,
            )
            for ep in svc["endpoints"]:
                epid = f"endpoint:{svc['name']}:{ep}"
                g.add_node(
                    epid,
                    label=ep,
                    node_type="Endpoint",
                    service=svc["name"],
                    text=f"Endpoint {ep} on {svc['name']}",
                    metadata={"endpoint": ep, "service": svc["name"]},
                )
                g.add_edge(epid, sid, relation="CALLS")

        for src, dst, rel in SERVICE_EDGES:
            g.add_edge(src, dst, relation=rel)

        for c in GIT_COMMITS:
            g.add_node(
                c["id"],
                label=f"{c['id']} — {c['title']}",
                node_type="GitCommit",
                service=c["service"],
                text=f"{c['id']} {c['service']} {c['file_path']} {c['function_name']} {c['title']} {c['diff']}",
                metadata=c,
            )
            g.add_edge(c["id"], f"service:{c['service']}", relation="DEPLOYED_BY")

        for pm in POSTMORTEMS:
            g.add_node(
                pm["id"],
                label=pm["title"],
                node_type="Postmortem",
                service=pm["service"],
                text=f"{pm['id']} {pm['service']} {pm['title']} {pm['root_cause']} {pm['resolution']}",
                metadata=pm,
            )
            g.add_edge(f"service:{pm['service']}", pm["id"], relation="AFFECTED_IN")
            self.db.save_postmortem(
                pm_id=pm["id"],
                incident_id=None,
                service=pm["service"],
                title=pm["title"],
                root_cause=pm["root_cause"],
                resolution=pm["resolution"],
                created_at=pm["created_at"],
                metadata={"seeded": True},
            )

        for rb in RUNBOOKS:
            g.add_node(
                rb["id"],
                label=rb["title"],
                node_type="Runbook",
                service=rb["service"],
                text=f"{rb['id']} {rb['service']} {rb['title']} {rb['content']}",
                metadata=rb,
            )
            g.add_edge(f"service:{rb['service']}", rb["id"], relation="AFFECTED_IN")

        g.graph["seed_fingerprint"] = seed_fingerprint()
        self.graph = g

    def _attach_postmortem(
        self,
        pm_id: str,
        service: str,
        title: str,
        root_cause: str,
        resolution: str,
        created_at: str,
        impacted_services: Optional[list[str]] = None,
    ) -> None:
        meta = {
            "id": pm_id,
            "service": service,
            "title": title,
            "root_cause": root_cause,
            "resolution": resolution,
            "created_at": created_at,
            "impacted_services": impacted_services or [],
        }
        self.graph.add_node(
            pm_id,
            label=title,
            node_type="Postmortem",
            service=service,
            text=f"{pm_id} {service} {title} {root_cause} {resolution}",
            metadata=meta,
        )
        sid = f"service:{service}"
        if self.graph.has_node(sid):
            self.graph.add_edge(sid, pm_id, relation="AFFECTED_IN")
        for imp in impacted_services or []:
            iid = f"service:{imp}"
            if self.graph.has_node(iid) and iid != sid:
                self.graph.add_edge(iid, pm_id, relation="AFFECTED_IN")

    def add_postmortem(
        self,
        pm_id: str,
        incident_id: str,
        service: str,
        title: str,
        root_cause: str,
        resolution: str,
        created_at: str,
        impacted_services: Optional[list[str]] = None,
    ) -> None:
        with self._lock:
            self.db.save_postmortem(
                pm_id=pm_id,
                incident_id=incident_id,
                service=service,
                title=title,
                root_cause=root_cause,
                resolution=resolution,
                created_at=created_at,
                metadata={"impacted_services": impacted_services or []},
            )
            self._attach_postmortem(
                pm_id=pm_id,
                service=service,
                title=title,
                root_cause=root_cause,
                resolution=resolution,
                created_at=created_at,
                impacted_services=impacted_services,
            )
            self.save()
            self.rebuild_index()

    def save(self) -> None:
        with self._lock:
            self.graph_path.parent.mkdir(parents=True, exist_ok=True)
            self.graph_path.write_text(json.dumps(nx.node_link_data(self.graph), indent=2), encoding="utf-8")

    def rebuild_index(self) -> None:
        with self._lock:
            self._node_ids = []
            corpus: list[str] = []
            self._doc_tokens = []
            self._doc_tfs = []
            df: Counter[str] = Counter()

            for nid, attrs in self.graph.nodes(data=True):
                self._node_ids.append(nid)
                doc_text = node_embedding_text(attrs, nid)
                corpus.append(doc_text)
                toks = _tokenize(doc_text)
                self._doc_tokens.append(toks)
                tf = Counter(toks)
                self._doc_tfs.append(tf)
                for term in tf.keys():
                    df[term] += 1

            n_docs = len(corpus)
            self._avgdl = (sum(len(t) for t in self._doc_tokens) / max(1, n_docs)) if n_docs else 1.0
            self._idf = {
                term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
                for term, freq in df.items()
            }
            if corpus:
                self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
                self._matrix = self._vectorizer.fit_transform(corpus)
            self._dense_matrix = None
            if self._dense is not None and self._dense.available and corpus:
                try:
                    self._dense_matrix = self._dense.node_matrix(self._node_ids, corpus)
                except Exception as exc:  # pragma: no cover - defensive
                    _LOG.warning("dense node embedding failed (%s); using TF-IDF", exc)
                    self._dense_matrix = None

    @property
    def semantic_backend(self) -> str:
        if self._dense is not None and self._dense.available and self._dense_matrix is not None:
            return f"dense:{self._dense.model_name}"
        return "tfidf"

    def _compute_bm25_scores(self, query: str) -> dict[str, float]:
        q_toks = _tokenize(query)
        if not q_toks or not self._node_ids:
            return {}
        k1 = 1.5
        b = 0.75
        scores: dict[str, float] = {}
        for idx, nid in enumerate(self._node_ids):
            dl = max(1, len(self._doc_tokens[idx]))
            tf_map = self._doc_tfs[idx]
            s = 0.0
            for t in q_toks:
                if t not in tf_map:
                    continue
                freq = tf_map[t]
                idf = self._idf.get(t, 0.0)
                denom = freq + k1 * (1.0 - b + b * (dl / self._avgdl))
                s += idf * ((freq * (k1 + 1.0)) / max(1e-6, denom))
            scores[nid] = round(s, 4)
        return scores

    def get_two_hop_blast_radius(self, root_service: str) -> dict[str, int]:
        with self._lock:
            start = root_service if root_service.startswith("service:") else f"service:{root_service}"
            if not self.graph.has_node(start):
                return {}
            undirected = self.graph.to_undirected(as_view=True)
            return dict(nx.single_source_shortest_path_length(undirected, start, cutoff=2))

    def query_graphrag(self, service: Optional[str], query: str, top_k: int = 8) -> list[CitationItem]:
        """
        Explicit Reciprocal Rank Fusion (RRF) combining:
          1. graph_score: 2-hop NetworkX structural blast-radius distance weight
          2. bm25_score: lexical BM25 keyword match
          3. semantic_score: dense bge-small cosine (when models/graph_embeddings.npz +
             sentence-transformers are available), otherwise TF-IDF cosine similarity
        """
        with self._lock:
            if not self._node_ids:
                return []
            full_query = f"{service or ''} {query}".strip()

            anchors: list[str] = []
            if service and service in self._service_names:
                anchors.append(service)
            q_lower = full_query.lower()
            for svc in self._service_names:
                if svc in q_lower and svc not in anchors:
                    anchors.append(svc)

            # 1. Structural Graph Score (2-hop NetworkX traversal)
            hop_map: dict[str, int] = {}
            for anchor in anchors:
                for nid, dist in self.get_two_hop_blast_radius(anchor).items():
                    if nid not in hop_map or dist < hop_map[nid]:
                        hop_map[nid] = dist

            graph_scores: dict[str, float] = {}
            for nid, hops in hop_map.items():
                # 0 hops -> 1.0, 1 hop -> 0.75, 2 hops -> 0.50
                graph_scores[nid] = round(1.0 / (1.0 + 0.5 * hops), 4)

            graph_sorted = sorted(
                hop_map.items(),
                key=lambda x: (
                    x[1],
                    0 if self.graph.nodes[x[0]].get("node_type") in {"GitCommit", "Postmortem", "Runbook"} else 1,
                ),
            )
            graph_rank = {nid: i + 1 for i, (nid, _) in enumerate(graph_sorted)}

            # 2. BM25 Lexical Score
            bm25_scores = self._compute_bm25_scores(full_query)
            bm25_sorted = sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True)
            bm25_rank = {nid: i + 1 for i, (nid, sc) in enumerate(bm25_sorted) if sc > 0.0}

            # 3. Semantic / TF-IDF Cosine Score
            semantic_scores: dict[str, float] = {}
            dense_sims = None
            if self._dense is not None and self._dense_matrix is not None:
                try:
                    dense_sims = self._dense.query_scores(full_query, self._dense_matrix)
                except Exception as exc:  # pragma: no cover - defensive
                    _LOG.warning("dense query failed (%s); using TF-IDF", exc)
            if dense_sims is not None:
                # bge cosine scores sit in ~[0.3, 0.9]; rank only clearly related nodes.
                for idx, sim in enumerate(dense_sims):
                    semantic_scores[self._node_ids[idx]] = round(max(0.0, sim), 4)
            elif self._vectorizer is not None and self._matrix is not None:
                qv = self._vectorizer.transform([full_query])
                sims = cosine_similarity(qv, self._matrix).ravel()
                for idx, sim in enumerate(sims):
                    semantic_scores[self._node_ids[idx]] = round(float(sim), 4)
            sem_sorted = sorted(semantic_scores.items(), key=lambda x: x[1], reverse=True)
            sem_floor = 0.45 if dense_sims is not None else 0.01
            sem_rank = {nid: i + 1 for i, (nid, sc) in enumerate(sem_sorted) if sc > sem_floor}

            # 4. Explicit Reciprocal Rank Fusion (RRF)
            rrf_k = 25.0
            rrf_scores: dict[str, float] = {}
            for nid in set(graph_rank) | set(bm25_rank) | set(sem_rank):
                score = 0.0
                if nid in graph_rank:
                    score += 1.4 / (rrf_k + graph_rank[nid])
                if nid in bm25_rank:
                    score += 1.1 / (rrf_k + bm25_rank[nid])
                if nid in sem_rank:
                    score += 1.2 / (rrf_k + sem_rank[nid])
                if self.graph.nodes[nid].get("node_type") in {"GitCommit", "Postmortem", "Runbook"}:
                    score *= 1.2
                rrf_scores[nid] = round(score, 5)

            top_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
            results: list[CitationItem] = []
            for nid, rrf_val in top_ids:
                attrs = self.graph.nodes[nid]
                meta = dict(attrs.get("metadata", {}))
                ntype = attrs.get("node_type", "Unknown")
                if ntype == "GitCommit":
                    snippet = f"{meta.get('file_path')}:{meta.get('line_number')} ({meta.get('function_name')}) — {meta.get('title')}"
                elif ntype == "Postmortem":
                    snippet = f"{meta.get('root_cause', '')} Resolution: {meta.get('resolution', '')}"
                elif ntype == "Runbook":
                    snippet = str(meta.get("content", ""))
                else:
                    snippet = attrs.get("text", "")

                hops = hop_map.get(nid, 99)
                sem_val = semantic_scores.get(nid, 0.0)
                results.append(
                    CitationItem(
                        citation_id=nid,
                        node_type=ntype,
                        title=attrs.get("label", nid),
                        snippet=snippet[:360],
                        service=attrs.get("service"),
                        score=rrf_val,
                        rrf_score=rrf_val,
                        vector_score=sem_val,
                        semantic_score=sem_val,
                        bm25_score=bm25_scores.get(nid, 0.0),
                        graph_score=graph_scores.get(nid, 0.0),
                        graph_hops=hops,
                        hop_distance=hops,
                        metadata=meta,
                    )
                )
            return results

    def build_graph_response(
        self,
        active_incident: Optional[IncidentRecord] = None,
        root_service: Optional[str] = None,
        impacted_services: Optional[set[str]] = None,
    ) -> GraphResponse:
        with self._lock:
            imp_set = set(impacted_services or set())
            if active_incident:
                root_service = active_incident.primary_service
                imp_set.update(active_incident.impacted_services)

            blast_node_ids: set[str] = set()
            if root_service:
                blast_node_ids.update(self.get_two_hop_blast_radius(root_service).keys())

            nodes: list[GraphNode] = []
            for nid, attrs in self.graph.nodes(data=True):
                svc = attrs.get("service")
                if root_service and (nid == f"service:{root_service}" or (svc == root_service and attrs.get("node_type") == "Service")):
                    b_status = "root"
                elif (svc and svc in imp_set) or nid in blast_node_ids:
                    b_status = "impacted"
                else:
                    b_status = "healthy"
                nodes.append(
                    GraphNode(
                        id=nid,
                        label=attrs.get("label", nid),
                        node_type=attrs.get("node_type", "Unknown"),
                        service=svc,
                        blast_status=b_status,  # type: ignore[arg-type]
                        metadata=dict(attrs.get("metadata", {})),
                    )
                )

            edges = [
                GraphEdge(
                    source=u,
                    target=v,
                    relation=attrs.get("relation", "RELATED"),
                    in_blast_radius=(
                        (u in blast_node_ids or (self.graph.nodes[u].get("service") in imp_set))
                        and (v in blast_node_ids or (self.graph.nodes[v].get("service") in imp_set))
                    ),
                )
                for u, v, attrs in self.graph.edges(data=True)
            ]

            stats: dict[str, int] = {}
            for n in nodes:
                stats[n.node_type] = stats.get(n.node_type, 0) + 1

            search_hits = (
                self.query_graphrag(root_service, active_incident.title, top_k=6)
                if active_incident and root_service
                else self.query_graphrag(root_service, root_service or "checkout-service", top_k=4)
            )

            return GraphResponse(
                nodes=nodes,
                edges=edges,
                active_incident_id=active_incident.id if active_incident else None,
                root_service=root_service,
                impacted_services=sorted(imp_set),
                search_hits=search_hits,
                stats=stats,
            )


def query_graphrag(engine: HybridGraphRAG, service: Optional[str], query: str, top_k: int = 8) -> list[CitationItem]:
    """Convenience wrapper matching `query_graphrag(service, query)`."""
    return engine.query_graphrag(service=service, query=query, top_k=top_k)
