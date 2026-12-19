"""Multimodal Voice/Text Copilot with Live SQL Telemetry Inspector Tool & GraphRAG Lookup Tool."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Optional

import httpx

from backend.app.agents import ModelRouter
from backend.app.db import Database
from backend.app.graphrag import HybridGraphRAG, query_graphrag
from backend.app.schemas import CitationItem, CopilotAskResponse


async def transcribe_audio_bytes(
    audio_bytes: bytes,
    filename: str,
    openai_api_key: str,
) -> Optional[str]:
    """Transcribe uploaded audio using faster-whisper if installed, else OpenAI Whisper API."""
    suffix = Path(filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_bytes)
        tmp_path = Path(tmp.name)

    try:
        try:
            from faster_whisper import WhisperModel  # type: ignore

            model = WhisperModel("tiny", device="cpu", compute_type="int8")
            segments, _ = model.transcribe(str(tmp_path))
            transcript = " ".join(seg.text.strip() for seg in segments).strip()
            if transcript:
                return transcript
        except Exception:
            pass

        if openai_api_key:
            try:
                async with httpx.AsyncClient(timeout=20.0) as client:
                    resp = await client.post(
                        "https://api.openai.com/v1/audio/transcriptions",
                        headers={"Authorization": f"Bearer {openai_api_key}"},
                        files={"file": (filename or "voice.wav", audio_bytes, "audio/wav")},
                        data={"model": "whisper-1"},
                    )
                    if resp.status_code == 200:
                        txt = resp.json().get("text", "").strip()
                        if txt:
                            return txt
            except Exception:
                pass
    finally:
        tmp_path.unlink(missing_ok=True)
    return None


def run_telemetry_sql_tool(
    db: Database,
    query: str,
    service: Optional[str] = None,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Live Telemetry / SQL Inspector Tool: translates natural-language questions
    into safe read-only SQLite analytical queries over `telemetry_metrics`.
    """
    q_lower = query.lower()

    if "memory" in q_lower or "oom" in q_lower or "rss" in q_lower:
        sql = (
            "SELECT service, ROUND(AVG(memory_mb), 2) AS avg_memory_mb, "
            "ROUND(MAX(memory_mb), 2) AS peak_memory_mb, "
            "ROUND(MAX(z_score), 2) AS max_z_score "
            "FROM telemetry_metrics GROUP BY service ORDER BY peak_memory_mb DESC"
        )
        return sql, db.execute_readonly_sql(sql)

    if "pool" in q_lower or "db" in q_lower or "connection" in q_lower:
        sql = (
            "SELECT service, ROUND(AVG(db_pool_pct), 2) AS avg_db_pool_pct, "
            "ROUND(MAX(db_pool_pct), 2) AS peak_db_pool_pct, "
            "ROUND(MAX(error_rate) * 100, 2) AS peak_error_pct "
            "FROM telemetry_metrics GROUP BY service ORDER BY peak_db_pool_pct DESC"
        )
        return sql, db.execute_readonly_sql(sql)

    if "compare" in q_lower or "before" in q_lower or "after" in q_lower or "heal" in q_lower:
        sql = (
            "SELECT CASE WHEN is_anomaly = 1 THEN 'during_fault_anomaly' ELSE 'healthy_baseline_or_healed' END AS phase, "
            "COUNT(*) AS samples, ROUND(AVG(latency_ms), 2) AS avg_latency_ms, "
            "ROUND(AVG(error_rate) * 100, 2) AS avg_error_pct, ROUND(MAX(z_score), 2) AS peak_z_score "
            "FROM telemetry_metrics GROUP BY is_anomaly ORDER BY is_anomaly DESC"
        )
        return sql, db.execute_readonly_sql(sql)

    if "p95" in q_lower or "highest" in q_lower or "latency" in q_lower or "slow" in q_lower:
        sql = (
            "SELECT service, ROUND(MAX(latency_ms), 2) AS peak_latency_ms, "
            "ROUND(AVG(latency_ms), 2) AS avg_latency_ms, "
            "ROUND(MAX(error_rate) * 100, 2) AS peak_error_pct, "
            "ROUND(MAX(z_score), 2) AS max_z_score, "
            "MAX(is_anomaly) AS is_anomaly "
            "FROM telemetry_metrics GROUP BY service ORDER BY peak_latency_ms DESC"
        )
        rows = db.execute_readonly_sql(sql)
        # Keep backward compatibility for UI columns (`latency_ms`, `error_rate`, `z_score`)
        for r in rows:
            r["latency_ms"] = r["peak_latency_ms"]
            r["error_rate"] = round(r["peak_error_pct"] / 100.0, 4)
            r["z_score"] = r["max_z_score"]
        return sql, rows

    if service:
        sql = (
            "SELECT service, timestamp, latency_ms, error_rate, memory_mb, db_pool_pct, z_score, is_anomaly "
            "FROM telemetry_metrics WHERE service = ? ORDER BY id DESC LIMIT 10"
        )
        return sql, db.execute_readonly_sql(sql, (service,))

    sql = (
        "SELECT m.service, m.latency_ms, m.error_rate, m.memory_mb, m.db_pool_pct, m.z_score, m.is_anomaly "
        "FROM telemetry_metrics m "
        "INNER JOIN (SELECT service, MAX(id) AS max_id FROM telemetry_metrics GROUP BY service) latest "
        "ON m.id = latest.max_id ORDER BY m.latency_ms DESC"
    )
    return sql, db.execute_readonly_sql(sql)


async def execute_copilot(
    db: Database,
    graphrag: HybridGraphRAG,
    router: ModelRouter,
    query: str,
    incident_id: Optional[str] = None,
    service: Optional[str] = None,
    transcribed_from_audio: bool = False,
) -> CopilotAskResponse:
    # 1. Tool 1: Live Telemetry SQL Inspector
    sql_used, telemetry_rows = run_telemetry_sql_tool(db, query, service=service)

    # 2. Target/active incident context
    inc = db.get_incident(incident_id) if incident_id else None
    if inc is None:
        recent = db.list_incidents(limit=1)
        inc = recent[0] if recent else None

    # 3. Tool 2: GraphRAG Lookup Tool (with full RRF breakdown)
    svc_hint = service or (inc.primary_service if inc else None)
    graph_hits: list[CitationItem] = query_graphrag(graphrag, svc_hint, query, top_k=6)

    prompt = (
        f"Operator question: {query}\n"
        f"SQL Tool ({sql_used}): {json.dumps(telemetry_rows[:6], default=str)}\n"
        f"Incident: {inc.id if inc else 'none'} ({inc.status.value if inc else 'healthy'})\n"
        f"GraphRAG RRF hits: {json.dumps([c.model_dump() for c in graph_hits[:5]], default=str)}"
    )

    def _grounded_answer() -> str:
        parts: list[str] = []
        if telemetry_rows:
            top = telemetry_rows[0]
            if "phase" in top:
                summary = "; ".join(
                    f"{r['phase']}: avg_latency={r['avg_latency_ms']}ms, avg_err={r['avg_error_pct']}% ({r['samples']} samples)"
                    for r in telemetry_rows
                )
                parts.append(f"**SQL Telemetry Comparison:** {summary}.")
            elif "peak_memory_mb" in top:
                parts.append(
                    f"**SQL Memory Inspector:** Highest RSS on `{top['service']}` "
                    f"(peak={top['peak_memory_mb']}MB, avg={top['avg_memory_mb']}MB, max Z={top['max_z_score']})."
                )
            elif "peak_db_pool_pct" in top:
                parts.append(
                    f"**SQL Pool Inspector:** Highest DB pool saturation on `{top['service']}` "
                    f"(peak={top['peak_db_pool_pct']}%, avg={top['avg_db_pool_pct']}%)."
                )
            else:
                lat_val = top.get("peak_latency_ms", top.get("latency_ms", 0))
                parts.append(
                    f"**Live Telemetry SQL Inspector:** Top service `{top['service']}` at "
                    f"{lat_val}ms latency (Z={top.get('z_score', top.get('max_z_score', 0))})."
                )

        if inc:
            summary = inc.mitigation.root_cause_summary if inc.mitigation else inc.title
            parts.append(f"**Incident {inc.id} [{inc.status.value}]:** {summary}")
            if inc.mitigation:
                parts.append(f"**Remediation Command:** `{inc.mitigation.rollback_command}`")

        if graph_hits:
            refs = ", ".join(f"[{c.citation_id}]" for c in graph_hits[:4])
            top_h = graph_hits[0]
            parts.append(
                f"**GraphRAG RRF Evidence ({refs}):** `{top_h.citation_id}` "
                f"(rrf={top_h.rrf_score}, hops={top_h.graph_hops}) — {top_h.snippet}"
            )
        return "\n\n".join(parts)

    res = await router.execute(
        "copilot", "reasoning", prompt, _grounded_answer, inc.id if inc else None
    )
    answer = res["content"] if isinstance(res["content"], str) else _grounded_answer()

    return CopilotAskResponse(
        query=query,
        transcribed_from_audio=transcribed_from_audio,
        answer=answer,
        citations=graph_hits,
        telemetry_table=telemetry_rows,
        graph_hits=graph_hits,
        sql_query_used=sql_used,
        model_tier=res["model_tier"],
        model_name=res["model_name"],
        latency_ms=res["latency_ms"],
    )
