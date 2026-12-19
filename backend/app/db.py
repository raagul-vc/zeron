"""Thread-safe SQLite persistence for ZERON telemetry, incidents, guardrails, LLMOps, evals, and postmortems."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterator, Optional

from backend.app.schemas import (
    EvalRunResult,
    GuardrailEvent,
    IncidentRecord,
    LLMOpsSpan,
    MetricPoint,
)


class Database:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS telemetry_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    service TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    error_rate REAL NOT NULL,
                    memory_mb REAL NOT NULL,
                    db_pool_pct REAL NOT NULL,
                    is_anomaly INTEGER NOT NULL DEFAULT 0,
                    anomaly_score REAL NOT NULL DEFAULT 0.0,
                    z_score REAL NOT NULL DEFAULT 0.0
                );
                CREATE INDEX IF NOT EXISTS idx_metrics_svc ON telemetry_metrics(service, id DESC);

                CREATE TABLE IF NOT EXISTS log_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    service TEXT NOT NULL,
                    level TEXT NOT NULL,
                    message TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS incidents (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    event_id TEXT PRIMARY KEY,
                    incident_id TEXT NOT NULL,
                    action_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    actor TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS llmops_spans (
                    span_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    incident_id TEXT,
                    agent_node TEXT NOT NULL,
                    model_tier TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    duration_ms REAL NOT NULL DEFAULT 0.0,
                    tokens_in INTEGER NOT NULL,
                    tokens_out INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    reasoning_baseline_cost_usd REAL NOT NULL,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS postmortems (
                    id TEXT PRIMARY KEY,
                    incident_id TEXT,
                    service TEXT NOT NULL,
                    title TEXT NOT NULL,
                    root_cause TEXT NOT NULL,
                    resolution TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS eval_runs (
                    eval_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )
            # Safe migration for duration_ms if upgrading existing DB
            cols = [r["name"] for r in conn.execute("PRAGMA table_info(llmops_spans)").fetchall()]
            if "duration_ms" not in cols:
                conn.execute("ALTER TABLE llmops_spans ADD COLUMN duration_ms REAL NOT NULL DEFAULT 0.0")

    def execute_readonly_sql(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Execute a strictly read-only SELECT query for the Copilot SQL Inspector Tool."""
        normalized = sql.strip().lstrip("(").upper()
        if not normalized.startswith("SELECT"):
            raise ValueError("Only SELECT queries are permitted in read-only SQL inspector")
        forbidden = ("INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "ATTACH ", "PRAGMA ", "REPLACE ")
        if any(tok in normalized for tok in forbidden):
            raise ValueError("Mutating SQL keywords are blocked")
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def insert_metrics(self, points: list[MetricPoint]) -> None:
        if not points:
            return
        with self._lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO telemetry_metrics (
                    timestamp, service, latency_ms, error_rate, memory_mb,
                    db_pool_pct, is_anomaly, anomaly_score, z_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        p.timestamp,
                        p.service,
                        p.latency_ms,
                        p.error_rate,
                        p.memory_mb,
                        p.db_pool_pct,
                        1 if p.is_anomaly else 0,
                        p.anomaly_score,
                        p.z_score,
                    )
                    for p in points
                ],
            )
            conn.execute(
                "DELETE FROM telemetry_metrics WHERE id NOT IN (SELECT id FROM telemetry_metrics ORDER BY id DESC LIMIT 3600)"
            )

    def get_recent_metrics(
        self, service: Optional[str] = None, limit: int = 90
    ) -> list[MetricPoint]:
        with self._lock, self._connect() as conn:
            if service:
                rows = conn.execute(
                    "SELECT * FROM telemetry_metrics WHERE service = ? ORDER BY id DESC LIMIT ?",
                    (service, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM telemetry_metrics ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        items = [
            MetricPoint(
                timestamp=r["timestamp"],
                service=r["service"],
                latency_ms=r["latency_ms"],
                error_rate=r["error_rate"],
                memory_mb=r["memory_mb"],
                db_pool_pct=r["db_pool_pct"],
                is_anomaly=bool(r["is_anomaly"]),
                anomaly_score=r["anomaly_score"],
                z_score=r["z_score"],
            )
            for r in rows
        ]
        items.reverse()
        return items

    def get_latest_service_snapshots(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT m.*
                FROM telemetry_metrics m
                INNER JOIN (
                    SELECT service, MAX(id) AS max_id FROM telemetry_metrics GROUP BY service
                ) latest ON m.id = latest.max_id
                ORDER BY m.service ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def insert_logs(self, logs: list[dict[str, Any]]) -> None:
        if not logs:
            return
        with self._lock, self._connect() as conn:
            conn.executemany(
                "INSERT INTO log_events (timestamp, service, level, message) VALUES (?, ?, ?, ?)",
                [(l["timestamp"], l["service"], l["level"], l["message"]) for l in logs],
            )
            conn.execute(
                "DELETE FROM log_events WHERE id NOT IN (SELECT id FROM log_events ORDER BY id DESC LIMIT 4000)"
            )

    def get_recent_logs(self, limit: int = 300) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT timestamp, service, level, message FROM log_events ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def save_incident(self, incident: IncidentRecord) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO incidents (id, status, created_at, payload_json) VALUES (?, ?, ?, ?)",
                (incident.id, incident.status.value, incident.created_at, incident.model_dump_json()),
            )

    def get_incident(self, incident_id: str) -> Optional[IncidentRecord]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM incidents WHERE id = ?", (incident_id,)
            ).fetchone()
        return IncidentRecord.model_validate_json(row["payload_json"]) if row else None

    def list_incidents(self, limit: int = 50) -> list[IncidentRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM incidents ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [IncidentRecord.model_validate_json(r["payload_json"]) for r in rows]

    def insert_audit_event(self, event: GuardrailEvent) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO audit_logs
                (event_id, incident_id, action_name, status, reason, timestamp, actor)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.incident_id,
                    event.action_name,
                    event.status,
                    event.reason,
                    event.timestamp,
                    event.actor,
                ),
            )

    def get_audit_events(self, incident_id: Optional[str] = None) -> list[GuardrailEvent]:
        with self._lock, self._connect() as conn:
            if incident_id:
                rows = conn.execute(
                    "SELECT * FROM audit_logs WHERE incident_id = ? ORDER BY timestamp DESC",
                    (incident_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM audit_logs ORDER BY timestamp DESC LIMIT 100"
                ).fetchall()
        return [GuardrailEvent(**dict(r)) for r in rows]

    def insert_llmops_span(self, span: LLMOpsSpan) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llmops_spans (
                    span_id, trace_id, incident_id, agent_node, model_tier,
                    model_name, latency_ms, duration_ms, tokens_in, tokens_out, cost_usd,
                    reasoning_baseline_cost_usd, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    span.span_id,
                    span.trace_id,
                    span.incident_id,
                    span.agent_node,
                    span.model_tier,
                    span.model_name,
                    span.latency_ms,
                    span.duration_ms or span.latency_ms,
                    span.tokens_in,
                    span.tokens_out,
                    span.cost_usd,
                    span.reasoning_baseline_cost_usd,
                    span.timestamp,
                ),
            )

    def get_llmops_spans(self, limit: int = 200) -> list[LLMOpsSpan]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM llmops_spans ORDER BY timestamp DESC LIMIT ?", (limit,)
            ).fetchall()
        out: list[LLMOpsSpan] = []
        for r in rows:
            d = dict(r)
            if not d.get("duration_ms"):
                d["duration_ms"] = d["latency_ms"]
            out.append(LLMOpsSpan(**d))
        return out

    def save_postmortem(
        self,
        pm_id: str,
        incident_id: Optional[str],
        service: str,
        title: str,
        root_cause: str,
        resolution: str,
        created_at: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO postmortems
                (id, incident_id, service, title, root_cause, resolution, created_at, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (pm_id, incident_id, service, title, root_cause, resolution, created_at, json.dumps(metadata or {})),
            )

    def list_postmortems(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM postmortems ORDER BY created_at DESC").fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["metadata"] = json.loads(item.pop("metadata_json"))
            out.append(item)
        return out

    def save_eval_run(self, result: EvalRunResult) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO eval_runs (eval_id, created_at, payload_json) VALUES (?, ?, ?)",
                (result.eval_id, result.created_at, result.model_dump_json()),
            )

    def get_latest_eval_run(self) -> Optional[EvalRunResult]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM eval_runs ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
        return EvalRunResult.model_validate_json(row["payload_json"]) if row else None
