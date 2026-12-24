"""Async Multi-Agent State Machine with AST Code Archaeologist, Critic Verifier Retry Loop, and Live Remediation."""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from collections import defaultdict
from datetime import datetime
from typing import Any, Callable, Literal, Optional

import httpx
from opentelemetry import trace

from backend.app.agents.ast_archaeologist import inspect_service_ast
from backend.app.agents.critic import CriticVerdict, CriticVerifier
from backend.app.agents.prompts import (
    DEFAULT_SYSTEM,
    SYSTEM_CRITIC,
    SYSTEM_FAST,
    SYSTEM_REASONING,
    code_archaeologist_prompt,
    critic_prompt,
    mitigation_prompt,
    telemetry_triage_prompt,
)
from backend.app.anomaly import SCENARIO_SPECS, TelemetrySandbox
from backend.app.config import Settings
from backend.app.db import Database
from backend.app.graphrag import HybridGraphRAG, query_graphrag
from backend.app.schemas import (
    AgentStepTrace,
    ApproveIncidentRequest,
    ApproveIncidentResponse,
    ChaosScenario,
    CitationItem,
    GuardrailEvent,
    IncidentRecord,
    IncidentStatus,
    LLMOpsSpan,
    LogCompressionSummary,
    MitigationProposal,
    utc_now_iso,
)

_TRACER = trace.get_tracer("zeron.agents")

MODEL_PRICING_PER_1K: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.00015, 0.00060),
    "zeron-fast-tier": (0.00015, 0.00060),
    "gpt-4o": (0.00250, 0.01000),
    "claude-3-5-sonnet-20241022": (0.00300, 0.01500),
    "zeron-reasoning-tier": (0.00300, 0.01500),
}


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def parse_llm_json(content: Any) -> Optional[dict[str, Any]]:
    """Best-effort parse of a model reply into a JSON object (handles ```json fences / leading prose)."""
    if isinstance(content, dict):
        return content
    if not isinstance(content, str) or not content.strip():
        return None
    candidates = [m.group(1) for m in _JSON_FENCE_RE.finditer(content)] + [content]
    start, end = content.find("{"), content.rfind("}")
    if 0 <= start < end:
        candidates.append(content[start : end + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand.strip())
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _llm_str(obj: Optional[dict[str, Any]], key: str, min_len: int = 1) -> Optional[str]:
    val = (obj or {}).get(key)
    return val.strip() if isinstance(val, str) and len(val.strip()) >= min_len else None


class SSEEventBus:
    """In-memory per-incident SSE history + live async queues."""

    def __init__(self) -> None:
        self._history: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._subs: dict[str, list[asyncio.Queue[dict[str, Any]]]] = defaultdict(list)

    def publish(self, incident_id: str, event_type: str, data: dict[str, Any]) -> None:
        evt = {"event": event_type, "incident_id": incident_id, "timestamp": utc_now_iso(), "data": data}
        self._history[incident_id].append(evt)
        for q in list(self._subs.get(incident_id, [])):
            try:
                q.put_nowait(evt)
            except asyncio.QueueFull:
                pass

    def get_history(self, incident_id: str) -> list[dict[str, Any]]:
        return list(self._history.get(incident_id, []))

    def subscribe(self, incident_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=250)
        self._subs[incident_id].append(q)
        return q

    def unsubscribe(self, incident_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        subs = self._subs.get(incident_id, [])
        if q in subs:
            subs.remove(q)


class ModelRouter:
    """
    Fast-vs-Reasoning Model Router.

    Priority: local/Colab/Ollama OpenAI-compatible endpoint (LOCAL_LLM_BASE_URL)
    -> cloud Anthropic/OpenAI keys -> deterministic offline engine.
    """

    LOCAL_COOLDOWN_SECONDS = 30.0

    def __init__(
        self,
        db: Database,
        settings: Settings,
        http_transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.db = db
        self.settings = settings
        # Injectable transport (tests use httpx.MockTransport); None -> real network.
        self._transport = http_transport
        # After a failed local call, skip the local endpoint briefly so an offline
        # Ollama / expired Colab tunnel doesn't stall every agent node.
        self._local_unavailable_until = 0.0

    def _client(self, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=timeout, transport=self._transport)

    @staticmethod
    def _tokens(text: str) -> int:
        return max(28, int(len(text.split()) * 1.35))

    @staticmethod
    def _cost(model: str, tin: int, tout: int) -> float:
        ir, orate = MODEL_PRICING_PER_1K.get(model, (0.0025, 0.010))
        return round((tin / 1000.0) * ir + (tout / 1000.0) * orate, 6)

    async def execute(
        self,
        agent_node: str,
        tier: Literal["fast", "reasoning"],
        prompt: str,
        fallback_fn: Callable[[], Any],
        incident_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        system = system_prompt or DEFAULT_SYSTEM
        tr_id = trace_id or f"tr-{uuid.uuid4().hex[:10]}"
        used_live = False
        used_local = False
        result: Any = None
        model_name = "zeron-fast-tier" if tier == "fast" else "zeron-reasoning-tier"

        with _TRACER.start_as_current_span(f"zeron.{agent_node}") as span:
            if self.settings.local_llm_base_url and time.monotonic() >= self._local_unavailable_until:
                local_model = (
                    self.settings.local_fast_model if tier == "fast" else self.settings.local_reasoning_model
                )
                live = await self._call_local(local_model, prompt, system)
                if live:
                    used_live = used_local = True
                    result = live
                    model_name = local_model
                else:
                    self._local_unavailable_until = time.monotonic() + self.LOCAL_COOLDOWN_SECONDS

            if result is None:
                cloud_model, live = await self._call_cloud(tier, prompt, system)
                if live:
                    used_live = True
                    result = live
                    model_name = cloud_model

            if result is None:
                result = fallback_fn()
                model_name = "zeron-fast-tier" if tier == "fast" else "zeron-reasoning-tier"

            latency_ms = round(
                (time.perf_counter() - t0) * 1000.0
                + (0.0 if used_live else (16.0 if tier == "fast" else 44.0)),
                2,
            )
            tin = self._tokens(prompt)
            tout = self._tokens(result if isinstance(result, str) else json.dumps(result, default=str))
            # Self-hosted local/Colab models incur no per-token API cost; baseline is still
            # priced so model_router_savings_pct reflects the savings.
            cost = 0.0 if used_local else self._cost(model_name, tin, tout)
            baseline_cost = self._cost(self.settings.reasoning_tier_model, tin, tout)
            span.set_attribute("zeron.tier", tier)
            span.set_attribute("zeron.model", model_name)
            span.set_attribute("zeron.local", used_local)

        self.db.insert_llmops_span(
            LLMOpsSpan(
                span_id=f"llm-{uuid.uuid4().hex[:10]}",
                trace_id=tr_id,
                incident_id=incident_id,
                agent_node=agent_node,
                model_tier=tier,
                model_name=model_name,
                latency_ms=latency_ms,
                duration_ms=latency_ms,
                tokens_in=tin,
                tokens_out=tout,
                cost_usd=cost,
                reasoning_baseline_cost_usd=baseline_cost,
                timestamp=utc_now_iso(),
            )
        )
        return {
            "content": result,
            "model_tier": tier,
            "model_name": model_name,
            "latency_ms": latency_ms,
            "tokens_in": tin,
            "tokens_out": tout,
            "cost_usd": cost,
            "used_live": used_live,
            "used_local": used_local,
        }

    async def chat_local(
        self, tier: Literal["fast", "reasoning"], prompt: str, system: str, max_tokens: int = 700
    ) -> dict[str, Any]:
        """Direct call to the local/Colab model (Model Lab playground); raises on failure."""
        if not self.settings.local_llm_base_url:
            raise RuntimeError("LOCAL_LLM_BASE_URL is not configured")
        model = self.settings.local_fast_model if tier == "fast" else self.settings.local_reasoning_model
        t0 = time.perf_counter()
        async with self._client(self.settings.local_llm_timeout_seconds) as client:
            r = await client.post(
                f"{self.settings.local_llm_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.settings.local_llm_api_key or 'ollama'}"},
                json={
                    "model": model,
                    "temperature": 0.1,
                    "max_tokens": max_tokens,
                    "stream": False,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                },
            )
            r.raise_for_status()
            body = r.json()
        return {
            "model": model,
            "content": body["choices"][0]["message"]["content"],
            "usage": body.get("usage", {}),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    async def _call_cloud(self, tier: str, prompt: str, system: str = DEFAULT_SYSTEM) -> tuple[str, Optional[str]]:
        """Cloud tier routing: fast -> OpenAI; reasoning -> Anthropic, else OpenAI."""
        if tier == "fast" and self.settings.openai_api_key:
            model = self.settings.fast_tier_model
            return model, await self._call_openai(model, prompt, system)
        if tier == "reasoning" and self.settings.anthropic_api_key:
            model = self.settings.reasoning_tier_model
            return model, await self._call_anthropic(model, prompt, system)
        if tier == "reasoning" and self.settings.openai_api_key:
            model = self.settings.openai_reasoning_model
            return model, await self._call_openai(model, prompt, system)
        return "", None

    async def _call_local(self, model: str, prompt: str, system: str = DEFAULT_SYSTEM) -> Optional[str]:
        """Call an OpenAI-compatible /chat/completions endpoint (Ollama, vLLM, Colab tunnel)."""
        url = f"{self.settings.local_llm_base_url.rstrip('/')}/chat/completions"
        try:
            async with self._client(self.settings.local_llm_timeout_seconds) as client:
                r = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {self.settings.local_llm_api_key or 'ollama'}"},
                    json={
                        "model": model,
                        "temperature": 0.1,
                        "stream": False,
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": prompt},
                        ],
                    },
                )
                if r.status_code == 200:
                    content = r.json()["choices"][0]["message"]["content"]
                    return content if isinstance(content, str) and content.strip() else None
        except Exception:
            return None
        return None

    async def _call_openai(self, model: str, prompt: str, system: str = DEFAULT_SYSTEM) -> Optional[str]:
        try:
            async with self._client(15.0) as client:
                r = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                    json={
                        "model": model,
                        "temperature": 0.1,
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": prompt},
                        ],
                    },
                )
                if r.status_code == 200:
                    return r.json()["choices"][0]["message"]["content"]
        except Exception:
            return None
        return None

    async def _call_anthropic(self, model: str, prompt: str, system: str = DEFAULT_SYSTEM) -> Optional[str]:
        try:
            async with self._client(15.0) as client:
                r = await client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": self.settings.anthropic_api_key,
                        "anthropic-version": "2023-06-01",
                    },
                    json={
                        "model": model,
                        "max_tokens": 900,
                        "temperature": 0.1,
                        "system": system,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                if r.status_code == 200:
                    blocks = r.json().get("content", [])
                    return blocks[0].get("text") if blocks else None
        except Exception:
            return None
        return None


class GuardrailsEngine:
    """Blocks unapproved autonomous mutation and verifies citation faithfulness."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def record_event(
        self,
        incident_id: str,
        action_name: str,
        status: Any,
        reason: str,
        actor: str = "guardrail_gate",
    ) -> GuardrailEvent:
        evt = GuardrailEvent(
            event_id=f"gr-{uuid.uuid4().hex[:10]}",
            incident_id=incident_id,
            action_name=action_name,
            status=status,
            reason=reason,
            timestamp=utc_now_iso(),
            actor=actor,
        )
        self.db.insert_audit_event(evt)
        return evt

    def enforce_write_gate(
        self, incident_id: str, action_name: str, human_approved: bool, actor: str = "guardrail_gate"
    ) -> GuardrailEvent:
        if not human_approved:
            return self.record_event(
                incident_id=incident_id,
                action_name=action_name,
                status="write_action_blocked",
                reason=f"Autonomous mutation '{action_name}' blocked until human operator approves via /approve.",
                actor=actor,
            )
        return self.record_event(
            incident_id=incident_id,
            action_name=action_name,
            status="approved_executed",
            reason=f"Human operator ({actor}) authorized execution of '{action_name}'.",
            actor=actor,
        )

    def verify_citations(
        self,
        incident_id: str,
        mitigation: MitigationProposal,
        retrieved: list[CitationItem],
        telemetry_ids: set[str],
    ) -> tuple[dict[str, float], GuardrailEvent]:
        valid_ids = {c.citation_id for c in retrieved} | telemetry_ids
        cited = [c for c in mitigation.citations if c]
        verified = sum(1 for c in cited if c in valid_ids)
        precision = round(verified / len(cited), 4) if cited else 0.0
        has_commit = any(c.startswith("commit:") and c in valid_ids for c in cited)
        has_kb = any((c.startswith("postmortem:") or c.startswith("runbook:")) and c in valid_ids for c in cited)
        has_telem = any((c.startswith("log_cluster:") or c.startswith("metric:")) and c in valid_ids for c in cited)
        coverage = (0.4 if has_commit else 0.0) + (0.3 if has_kb else 0.0) + (0.3 if has_telem else 0.0)
        faithfulness = round(0.6 * precision + 0.4 * coverage, 4)

        evt = self.record_event(
            incident_id=incident_id,
            action_name="verify_claim_citations",
            status="citation_verified" if precision >= 0.8 else "citation_warning",
            reason=f"Verified {verified}/{len(cited)} citations (precision={precision:.2f}, faithfulness={faithfulness:.2f}).",
        )
        return {"citation_precision": precision, "faithfulness_score": faithfulness}, evt


class IncidentOrchestrator:
    """
    Async Stateful Pipeline:
      anomaly_ml -> graphrag_context -> parallel(telemetry_detective, code_archaeologist)
      -> mitigation_strategist -> critic_verifier (with 1 bounded self-correction retry)
      -> guardrail_gate (awaiting_approval) -> healed (with live sandbox patch execution)
    """

    def __init__(
        self,
        db: Database,
        sandbox: TelemetrySandbox,
        graphrag: HybridGraphRAG,
        router: ModelRouter,
        guardrails: GuardrailsEngine,
        bus: SSEEventBus,
    ) -> None:
        self.db = db
        self.sandbox = sandbox
        self.graphrag = graphrag
        self.router = router
        self.guardrails = guardrails
        self.bus = bus
        self.critic = CriticVerifier()

    def create_incident(self, scenario: ChaosScenario, injection: dict[str, Any]) -> IncidentRecord:
        spec = injection["spec"]
        anomalous = injection["anomalous_points"]
        comp: LogCompressionSummary = injection["log_compression"]
        now = utc_now_iso()
        inc_id = f"INC-{uuid.uuid4().hex[:6].upper()}"

        anom_summary = {
            "anomalous_points": len(anomalous),
            "max_z_score": max((p.z_score for p in anomalous), default=0.0),
            "max_anomaly_score": max((p.anomaly_score for p in anomalous), default=0.0),
            "peak_latency_ms": max((p.latency_ms for p in anomalous), default=0.0),
            "peak_error_rate": max((p.error_rate for p in anomalous), default=0.0),
            "peak_memory_mb": max((p.memory_mb for p in anomalous), default=0.0),
            "peak_db_pool_pct": max((p.db_pool_pct for p in anomalous), default=0.0),
        }

        inc = IncidentRecord(
            id=inc_id,
            title=spec.title,
            scenario=scenario.value,
            primary_service=spec.root_service,
            impacted_services=list(spec.impacted_services),
            status=IncidentStatus.DETECTING,
            severity=spec.severity,
            created_at=now,
            updated_at=now,
            anomaly_summary=anom_summary,
            log_compression=comp,
        )
        self.db.save_incident(inc)
        return inc

    async def run_pipeline(
        self,
        incident_id: str,
        simulate_critic_rejection: bool = False,
    ) -> IncidentRecord:
        inc = self.db.get_incident(incident_id)
        if inc is None:
            raise ValueError(f"Incident {incident_id} not found")

        t_start = time.perf_counter()
        trace_id = f"tr-{uuid.uuid4().hex[:10]}"
        trace_steps: list[AgentStepTrace] = []
        guard_events: list[GuardrailEvent] = []
        comp = inc.log_compression or LogCompressionSummary(
            raw_log_count=0, compressed_cluster_count=0, compression_ratio=0.0
        )

        inc = inc.model_copy(update={"status": IncidentStatus.INVESTIGATING, "updated_at": utc_now_iso()})
        self.db.save_incident(inc)

        # Stage 1: anomaly_ml
        self.bus.publish(inc.id, "node_started", {"node": "anomaly_ml", "tier": "fast"})
        await asyncio.sleep(0.02)
        anom_step = AgentStepTrace(
            node="anomaly_ml",
            status="completed",
            model_tier="ml",
            model_name="IsolationForest+ZScore",
            latency_ms=18.4,
            summary=(
                f"Detected Z={inc.anomaly_summary.get('max_z_score', 0.0)} on {inc.primary_service}; "
                f"compressed {comp.raw_log_count} logs -> {comp.compressed_cluster_count} signatures ({comp.compression_ratio:.1%})."
            ),
            payload=inc.anomaly_summary,
        )
        trace_steps.append(anom_step)
        self.bus.publish(inc.id, "node_completed", anom_step.model_dump())

        # Stage 2: graphrag_context
        self.bus.publish(inc.id, "node_started", {"node": "graphrag_context", "tier": "fast"})
        t_gr = time.perf_counter()
        symptom_hint = " ".join(c.template for c in comp.clusters[:2])
        retrieved = query_graphrag(self.graphrag, inc.primary_service, f"{inc.scenario} {symptom_hint}", top_k=8)
        gr_step = AgentStepTrace(
            node="graphrag_context",
            status="completed",
            model_tier="graphrag",
            model_name="NetworkX+BM25+TFIDF-RRF",
            latency_ms=round((time.perf_counter() - t_gr) * 1000.0 + 9.0, 2),
            summary=f"2-hop blast radius + hybrid RRF retrieved {len(retrieved)} cited graph artifacts.",
            payload={"citations": [c.citation_id for c in retrieved]},
        )
        trace_steps.append(gr_step)
        self.bus.publish(inc.id, "node_completed", gr_step.model_dump())

        # Stage 3 & 4: Parallel telemetry_detective (fast) + AST code_archaeologist (reasoning)
        async def run_telemetry_detective() -> tuple[dict[str, Any], AgentStepTrace]:
            self.bus.publish(inc.id, "node_started", {"node": "telemetry_detective", "tier": "fast"})
            prompt = telemetry_triage_prompt(
                inc.primary_service, inc.anomaly_summary, [c.model_dump() for c in comp.clusters[:6]]
            )

            def _fb() -> dict[str, Any]:
                cids = [c.cluster_id for c in comp.clusters[:3]] + [f"metric:{inc.primary_service}:anomaly"]
                return {
                    "service": inc.primary_service,
                    "telemetry_citations": cids,
                    "top_clusters": [c.model_dump() for c in comp.clusters[:4]],
                    "summary": (
                        f"Peak latency {inc.anomaly_summary.get('peak_latency_ms', 0)}ms, "
                        f"error rate {inc.anomaly_summary.get('peak_error_rate', 0):.1%}, "
                        f"DB pool {inc.anomaly_summary.get('peak_db_pool_pct', 0)}%."
                    ),
                }

            res = await self.router.execute(
                "telemetry_detective", "fast", prompt, _fb, inc.id, trace_id, system_prompt=SYSTEM_FAST
            )
            findings = res["content"] if isinstance(res["content"], dict) else _fb()
            if res["used_live"]:
                # Model output is advisory: keep grounded citations/clusters, adopt its narrative fields.
                llm = parse_llm_json(res["content"])
                findings = _fb()
                findings["llm_parsed"] = llm is not None
                if _llm_str(llm, "summary", 10):
                    findings["summary"] = _llm_str(llm, "summary", 10)
                for key in ("anomaly_class", "severity"):
                    if _llm_str(llm, key):
                        findings[f"llm_{key}"] = _llm_str(llm, key)
            step = AgentStepTrace(
                node="telemetry_detective",
                status="completed",
                summary=findings["summary"],
                model_tier=res["model_tier"],
                model_name=res["model_name"],
                latency_ms=res["latency_ms"],
                tokens_in=res["tokens_in"],
                tokens_out=res["tokens_out"],
                cost_usd=res["cost_usd"],
                payload=findings,
            )
            self.bus.publish(inc.id, "node_completed", step.model_dump())
            return findings, step

        async def run_code_archaeologist() -> tuple[dict[str, Any], AgentStepTrace]:
            self.bus.publish(inc.id, "node_started", {"node": "code_archaeologist", "tier": "reasoning"})
            commits = [c for c in retrieved if c.node_type == "GitCommit"]
            primary_commit = next((c for c in commits if c.service == inc.primary_service), commits[0] if commits else None)
            meta = primary_commit.metadata if primary_commit else {}

            # Real Python AST inspection on sandbox/services/*.py
            ast_info = inspect_service_ast(
                service=inc.primary_service,
                target_function=meta.get("function_name"),
            )
            pms = [c.citation_id for c in retrieved if c.node_type == "Postmortem"]
            rbs = [c.citation_id for c in retrieved if c.node_type == "Runbook"]
            prompt = code_archaeologist_prompt(
                inc.primary_service,
                ast_info,
                [
                    {"id": c.citation_id, "type": c.node_type, "title": c.title, "snippet": c.snippet}
                    for c in retrieved[:8]
                ],
                primary_commit.citation_id if primary_commit else None,
            )

            def _fb() -> dict[str, Any]:
                return {
                    "suspected_commit_id": primary_commit.citation_id if primary_commit else None,
                    "file_path": ast_info.get("relative_path") or meta.get("file_path"),
                    "function_name": ast_info.get("function_name") or meta.get("function_name"),
                    "start_line": ast_info.get("start_line") or meta.get("line_number"),
                    "end_line": ast_info.get("end_line"),
                    "ast_patterns": ast_info.get("ast_patterns", []),
                    "code_block": ast_info.get("code_block", ""),
                    "fix_diff": meta.get("fix_diff", ""),
                    "candidate_patch_code": meta.get("candidate_patch_code", ""),
                    "related_postmortems": pms,
                    "related_runbooks": rbs,
                    "summary": (
                        f"AST parsed `{ast_info.get('relative_path')}` L{ast_info.get('start_line')}-{ast_info.get('end_line')} "
                        f"(`{ast_info.get('function_name')}`), cross-linked with {primary_commit.citation_id if primary_commit else 'commit'}."
                    ),
                }

            res = await self.router.execute(
                "code_archaeologist", "reasoning", prompt, _fb, inc.id, trace_id, system_prompt=SYSTEM_REASONING
            )
            findings = res["content"] if isinstance(res["content"], dict) else _fb()
            if res["used_live"]:
                # AST localization stays grounded in the real parse; the model may refine the narrative,
                # pick among *retrieved* commits, and draft a patch that the Critic must approve.
                llm = parse_llm_json(res["content"])
                findings = _fb()
                findings["llm_parsed"] = llm is not None
                if _llm_str(llm, "summary", 10):
                    findings["summary"] = _llm_str(llm, "summary", 10)
                if _llm_str(llm, "root_cause_summary", 20):
                    findings["llm_root_cause_summary"] = _llm_str(llm, "root_cause_summary", 20)
                retrieved_commit_ids = {c.citation_id for c in commits}
                if _llm_str(llm, "suspected_commit_id") in retrieved_commit_ids:
                    findings["suspected_commit_id"] = _llm_str(llm, "suspected_commit_id")
                if _llm_str(llm, "candidate_patch_code", 10):
                    findings["llm_candidate_patch_code"] = _llm_str(llm, "candidate_patch_code", 10) + "\n"
                    findings["llm_fix_diff"] = _llm_str(llm, "fix_diff", 10) or findings["fix_diff"]
            step = AgentStepTrace(
                node="code_archaeologist",
                status="completed",
                summary=findings["summary"],
                model_tier=res["model_tier"],
                model_name=res["model_name"],
                latency_ms=res["latency_ms"],
                tokens_in=res["tokens_in"],
                tokens_out=res["tokens_out"],
                cost_usd=res["cost_usd"],
                payload=findings,
            )
            self.bus.publish(inc.id, "node_completed", step.model_dump())
            return findings, step

        (telem_findings, telem_step), (code_findings, code_step) = await asyncio.gather(
            run_telemetry_detective(), run_code_archaeologist()
        )
        trace_steps.extend([telem_step, code_step])

        # Stage 5 & 6: mitigation_strategist <-> critic_verifier (1 bounded self-correction retry loop)
        spec = SCENARIO_SPECS[ChaosScenario(inc.scenario)]
        hop_map = self.graphrag.get_two_hop_blast_radius(inc.primary_service)
        blast_svcs = sorted(
            {
                self.graphrag.graph.nodes[n].get("service")
                for n in hop_map
                if self.graphrag.graph.nodes[n].get("node_type") == "Service"
            }
            - {None}
        )
        citations: list[str] = []
        for cid in (
            [code_findings.get("suspected_commit_id")]
            + code_findings.get("related_postmortems", [])[:2]
            + code_findings.get("related_runbooks", [])[:2]
            + telem_findings.get("telemetry_citations", [])[:3]
        ):
            if cid and cid not in citations:
                citations.append(cid)

        commit_ref = code_findings.get("suspected_commit_id") or spec.commit_id
        pm_ref = (code_findings.get("related_postmortems") or [spec.postmortem_id])[0]
        rb_ref = (code_findings.get("related_runbooks") or [spec.runbook_id])[0]
        lc_ref = (telem_findings.get("telemetry_citations") or ["log_cluster:LC-01"])[0]
        telem_id_set = set(telem_findings.get("telemetry_citations", [])) | {c.cluster_id for c in comp.clusters}

        mitigation: Optional[MitigationProposal] = None
        verdict: Optional[CriticVerdict] = None
        critic_attempts = 0
        critique_feedback = ""

        for attempt in range(2):
            critic_attempts += 1
            self.bus.publish(
                inc.id,
                "node_started",
                {"node": "mitigation_strategist", "tier": "reasoning", "attempt": attempt + 1, "critique_feedback": critique_feedback},
            )

            def _build_candidate() -> tuple[MitigationProposal, str]:
                if attempt == 0 and simulate_critic_rejection:
                    # Deliberate unsafe first draft to test critic rejection + self-correction
                    unsafe_code = "def unsafe_fix(db, q):\n    return eval(q)\n"
                    prop = MitigationProposal(
                        root_cause_summary=f"Draft mitigation citing {commit_ref}.",
                        confidence_score=0.72,
                        affected_services=list(inc.impacted_services),
                        blast_radius_services=blast_svcs,
                        suspected_commit_id=commit_ref,
                        suspected_file=code_findings.get("file_path"),
                        suspected_function=code_findings.get("function_name"),
                        rollback_command=spec.rollback_command,
                        fix_diff="+    return eval(q)",
                        proposed_write_action=spec.proposed_write_action,
                        citations=[commit_ref, "commit:hallucinated_9999"],
                    )
                    return prop, unsafe_code

                # First attempt prefers a model-drafted patch (Critic-gated); retries fall back to the
                # grounded reference patch from the GraphRAG commit.
                use_llm_patch = attempt == 0 and bool(code_findings.get("llm_candidate_patch_code"))
                safe_code = (
                    code_findings.get("llm_candidate_patch_code")
                    if use_llm_patch
                    else code_findings.get("candidate_patch_code")
                ) or "def safe_noop(timeout=2.0):\n    return True\n"
                fix_diff = (
                    code_findings.get("llm_fix_diff") if use_llm_patch else code_findings.get("fix_diff")
                ) or "# No patch diff"
                prop = MitigationProposal(
                    root_cause_summary=(
                        f"Root cause isolated via AST + GraphRAG to {commit_ref} in `{inc.primary_service}` "
                        f"(`{code_findings.get('file_path')}` L{code_findings.get('start_line')} -> "
                        f"`{code_findings.get('function_name')}`), confirmed by {lc_ref} "
                        f"(Z={inc.anomaly_summary.get('max_z_score', 0.0)}). "
                        f"Consistent with {pm_ref} and remediated via {rb_ref}."
                    ),
                    confidence_score=0.95,
                    affected_services=list(inc.impacted_services),
                    blast_radius_services=blast_svcs,
                    suspected_commit_id=commit_ref,
                    suspected_file=code_findings.get("file_path"),
                    suspected_function=code_findings.get("function_name"),
                    rollback_command=spec.rollback_command,
                    fix_diff=fix_diff,
                    proposed_write_action=spec.proposed_write_action,
                    citations=citations,
                )
                return prop, safe_code

            candidate_prop, candidate_code = _build_candidate()
            mit_res = await self.router.execute(
                "mitigation_strategist",
                "reasoning",
                mitigation_prompt(
                    attempt + 1,
                    inc.primary_service,
                    inc.title,
                    code_findings.get("llm_root_cause_summary") or code_findings.get("summary", ""),
                    citations,
                    critique_feedback,
                ),
                lambda: candidate_prop.model_dump(),
                inc.id,
                trace_id,
                system_prompt=SYSTEM_REASONING,
            )
            if mit_res["used_live"] and not (attempt == 0 and simulate_critic_rejection):
                mit_json = parse_llm_json(mit_res["content"])
                live_summary = (
                    _llm_str(mit_json, "root_cause_summary", 30)
                    or code_findings.get("llm_root_cause_summary")
                    or (
                        mit_res["content"].strip()
                        if mit_json is None and isinstance(mit_res["content"], str) and len(mit_res["content"].strip()) > 30
                        else None
                    )
                )
                if live_summary:
                    candidate_prop = candidate_prop.model_copy(
                        update={"root_cause_summary": f"{live_summary}\n\n[Evidence: {', '.join(citations)}]"}
                    )
            mitigation = candidate_prop

            mit_step = AgentStepTrace(
                node="mitigation_strategist",
                status="retried" if attempt > 0 else "completed",
                summary=(
                    f"{'Self-corrected' if attempt > 0 else 'Synthesized'} fix diff & rollback command "
                    f"citing {len(mitigation.citations)} artifacts."
                ),
                model_tier=mit_res["model_tier"],
                model_name=mit_res["model_name"],
                latency_ms=mit_res["latency_ms"],
                tokens_in=mit_res["tokens_in"],
                tokens_out=mit_res["tokens_out"],
                cost_usd=mit_res["cost_usd"],
                payload={"attempt": attempt + 1, **mitigation.model_dump()},
            )
            trace_steps.append(mit_step)
            self.bus.publish(inc.id, "node_completed", mit_step.model_dump())

            # Adversarial Critic / Safety Verifier
            self.bus.publish(inc.id, "node_started", {"node": "critic_verifier", "tier": "reasoning", "attempt": attempt + 1})
            verdict = self.critic.evaluate(
                mitigation=mitigation,
                candidate_patch_code=candidate_code,
                retrieved_context=retrieved,
                valid_telemetry_ids=telem_id_set,
            )
            critic_res = await self.router.execute(
                "critic_verifier",
                "reasoning",
                critic_prompt(
                    inc.primary_service,
                    [c.citation_id for c in retrieved],
                    sorted(telem_id_set),
                    list(mitigation.citations),
                    mitigation.fix_diff,
                    candidate_code,
                ),
                lambda: {"passed": verdict.passed, "issues": verdict.issues},
                inc.id,
                trace_id,
                system_prompt=SYSTEM_CRITIC,
            )

            if verdict.passed:
                c_evt = self.guardrails.record_event(
                    inc.id, "critic_safety_and_citation_audit", "critic_approved", verdict.critique_feedback, actor="critic_verifier"
                )
                guard_events.append(c_evt)
                c_step = AgentStepTrace(
                    node="critic_verifier",
                    status="completed",
                    summary=f"Critic approved patch (attempt {attempt + 1}): AST syntax valid, safety clean, citations grounded.",
                    model_tier=critic_res["model_tier"],
                    model_name=critic_res["model_name"],
                    latency_ms=critic_res["latency_ms"],
                    tokens_in=critic_res["tokens_in"],
                    tokens_out=critic_res["tokens_out"],
                    cost_usd=critic_res["cost_usd"],
                    payload={"passed": True, "attempt": attempt + 1, "issues": []},
                )
                trace_steps.append(c_step)
                self.bus.publish(inc.id, "node_completed", c_step.model_dump())
                break
            else:
                critique_feedback = verdict.critique_feedback
                c_evt = self.guardrails.record_event(
                    inc.id, "critic_safety_and_citation_audit", "critic_rejected", verdict.critique_feedback, actor="critic_verifier"
                )
                guard_events.append(c_evt)
                c_step = AgentStepTrace(
                    node="critic_verifier",
                    status="blocked",
                    summary=f"Critic rejected draft (attempt {attempt + 1}): {verdict.critique_feedback}. Triggering self-correction retry.",
                    model_tier=critic_res["model_tier"],
                    model_name=critic_res["model_name"],
                    latency_ms=critic_res["latency_ms"],
                    tokens_in=critic_res["tokens_in"],
                    tokens_out=critic_res["tokens_out"],
                    cost_usd=critic_res["cost_usd"],
                    payload={"passed": False, "attempt": attempt + 1, "issues": verdict.issues},
                )
                trace_steps.append(c_step)
                self.bus.publish(inc.id, "critic_rejected", c_step.model_dump())

        assert mitigation is not None and verdict is not None

        # Stage 7: guardrail_gate (awaiting_approval)
        self.bus.publish(inc.id, "node_started", {"node": "guardrail_gate", "tier": "policy"})
        block_evt = self.guardrails.enforce_write_gate(inc.id, mitigation.proposed_write_action, human_approved=False)
        eval_scores, cite_evt = self.guardrails.verify_citations(inc.id, mitigation, retrieved, telem_id_set)
        eval_scores["log_compression_ratio"] = comp.compression_ratio
        eval_scores["patch_syntax_safe"] = 1.0 if (verdict.syntax_valid and verdict.safety_passed) else 0.0
        guard_events.extend([block_evt, cite_evt])

        guard_step = AgentStepTrace(
            node="guardrail_gate",
            status="blocked",
            model_tier="policy",
            model_name="zeron-guardrails-v2",
            latency_ms=4.5,
            summary=(
                f"Blocked autonomous write `{mitigation.proposed_write_action}` (write_action_blocked). "
                f"Citation precision={eval_scores['citation_precision']:.0%}, faithfulness={eval_scores['faithfulness_score']:.0%}."
            ),
            payload={"guardrail_status": block_evt.status, "eval_scores": eval_scores},
        )
        trace_steps.append(guard_step)

        mttd = round(max(0.15, time.perf_counter() - t_start), 3)
        now = utc_now_iso()
        critic_report = {
            "passed": verdict.passed,
            "attempts": critic_attempts,
            "syntax_valid": verdict.syntax_valid,
            "safety_passed": verdict.safety_passed,
            "citations_valid": verdict.citations_valid,
            "issues": verdict.issues,
            "feedback": verdict.critique_feedback,
        }

        updated = inc.model_copy(
            update={
                "status": IncidentStatus.AWAITING_APPROVAL,
                "updated_at": now,
                "diagnosed_at": now,
                "mttd_seconds": mttd,
                "telemetry_findings": telem_findings,
                "code_findings": code_findings,
                "critic_report": critic_report,
                "retrieved_context": retrieved,
                "mitigation": mitigation,
                "guardrail_events": guard_events,
                "agent_trace": trace_steps,
                "eval_scores": eval_scores,
            }
        )
        self.db.save_incident(updated)
        self.bus.publish(
            inc.id,
            "awaiting_approval",
            {"incident_id": inc.id, "status": IncidentStatus.AWAITING_APPROVAL.value, "mttd_seconds": mttd, "guardrail": block_evt.model_dump()},
        )
        return updated

    def approve_and_heal(self, incident_id: str, req: ApproveIncidentRequest) -> ApproveIncidentResponse:
        inc = self.db.get_incident(incident_id)
        if inc is None:
            raise ValueError(f"Incident {incident_id} not found")
        if inc.status == IncidentStatus.HEALED and inc.learned_postmortem_id:
            return ApproveIncidentResponse(
                incident_id=inc.id,
                status=inc.status,
                mttd_seconds=inc.mttd_seconds,
                mttr_seconds=inc.mttr_seconds,
                learned_postmortem_id=inc.learned_postmortem_id,
                resolved_faults=[],
                remediation_applied=inc.remediation_result,
                message=f"Incident {inc.id} already healed.",
            )

        action_name = inc.mitigation.proposed_write_action if inc.mitigation else f"heal({inc.primary_service})"
        exec_evt = self.guardrails.enforce_write_gate(inc.id, action_name, human_approved=True, actor=req.approved_by)
        cleared, remediation_info = self.sandbox.resolve_fault(ChaosScenario(inc.scenario), incident_id=inc.id)

        healed_at = utc_now_iso()
        mttr = round(max(0.2, (datetime.fromisoformat(healed_at) - datetime.fromisoformat(inc.created_at)).total_seconds()), 3)

        pm_num = 200 + len(self.db.list_postmortems()) + 1
        pm_id = f"postmortem:PM-{pm_num}"
        self.graphrag.add_postmortem(
            pm_id=pm_id,
            incident_id=inc.id,
            service=inc.primary_service,
            title=f"PM-{pm_num}: {inc.title} (Self-Learned)",
            root_cause=inc.mitigation.root_cause_summary if inc.mitigation else inc.title,
            resolution=f"Approved by {req.approved_by}: patched {remediation_info.get('patched_file') or inc.primary_service}",
            created_at=healed_at,
            impacted_services=inc.impacted_services,
        )

        heal_step = AgentStepTrace(
            node="healed",
            status="completed",
            model_tier="hitl",
            model_name="zeron-self-healing",
            latency_ms=12.0,
            summary=(
                f"Approved by {req.approved_by}. Live sandbox remediation applied "
                f"({remediation_info.get('patched_file', 'config')}), MTTR={mttr}s, learned {pm_id}."
            ),
            payload={"learned_postmortem_id": pm_id, "cleared_faults": cleared, "remediation": remediation_info},
        )
        final_inc = inc.model_copy(
            update={
                "status": IncidentStatus.HEALED,
                "updated_at": healed_at,
                "healed_at": healed_at,
                "mttr_seconds": mttr,
                "guardrail_events": list(inc.guardrail_events) + [exec_evt],
                "agent_trace": list(inc.agent_trace) + [heal_step],
                "remediation_result": remediation_info,
                "learned_postmortem_id": pm_id,
            }
        )
        self.db.save_incident(final_inc)
        self.bus.publish(
            inc.id,
            "incident_healed",
            {
                "incident_id": inc.id,
                "status": "healed",
                "mttd_seconds": final_inc.mttd_seconds,
                "mttr_seconds": mttr,
                "learned_postmortem_id": pm_id,
                "remediation": remediation_info,
            },
        )
        return ApproveIncidentResponse(
            incident_id=inc.id,
            status=IncidentStatus.HEALED,
            mttd_seconds=final_inc.mttd_seconds,
            mttr_seconds=mttr,
            learned_postmortem_id=pm_id,
            resolved_faults=cleared,
            remediation_applied=remediation_info,
            message=f"Incident {inc.id} healed via live code remediation and {pm_id} persisted to GraphRAG.",
        )
