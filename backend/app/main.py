"""ZERON FastAPI Application: Enterprise AI SRE Backend + API & Swagger Docs."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Optional

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.app.agents import GuardrailsEngine, IncidentOrchestrator, ModelRouter, SSEEventBus
from backend.app.agents.orchestrator import parse_llm_json
from backend.app.agents.prompts import SYSTEM_CRITIC, SYSTEM_FAST, SYSTEM_REASONING
from backend.app.anomaly import SCENARIO_SPECS, TelemetrySandbox
from backend.app.config import ROOT_DIR, Settings, get_settings
from backend.app.copilot import execute_copilot, transcribe_audio_bytes
from backend.app.db import Database
from backend.app.evals.runner import run_benchmark_eval
from backend.app.graphrag import HybridGraphRAG, query_graphrag
from backend.app.postmortem import render_postmortem_markdown
from backend.app.schemas import (
    ApproveIncidentRequest,
    ApproveIncidentResponse,
    ChaosInjectRequest,
    ChaosInjectResponse,
    CitationItem,
    CopilotAskResponse,
    EvalRunResult,
    GraphResponse,
    GraphSearchRequest,
    IncidentRecord,
    IncidentStatus,
    LLMOpsMetricsResponse,
    ModelPlaygroundRequest,
)
from sandbox.services import get_sandbox_probe_snapshot, revert_all_sandbox_patches

_LOG = logging.getLogger("zeron.api")
TRAINING_REPORT_DIRS = (ROOT_DIR / "training" / "reports", ROOT_DIR / "training" / "outputs" / "zeron-sre-lora")


def _read_training_json(name: str) -> Optional[dict[str, Any]]:
    for d in TRAINING_REPORT_DIRS:
        f = d / name
        if f.exists():
            try:
                return json.loads(f.read_text(encoding="utf-8"))
            except ValueError:
                return None
    return None


class ZeronRuntime:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        mutate_sandbox_files: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()
        self.db = Database(self.settings.db_path)
        self.sandbox = TelemetrySandbox(
            db=self.db,
            interval_seconds=self.settings.telemetry_interval_seconds,
            z_threshold=self.settings.anomaly_z_threshold,
            mutate_sandbox_files=mutate_sandbox_files,
            anomaly_model_path=self.settings.anomaly_model_path,
        )
        self.graphrag = HybridGraphRAG(
            graph_path=self.settings.graph_path, db=self.db, embeddings_path=self.settings.graph_embeddings_path
        )
        self.router = ModelRouter(db=self.db, settings=self.settings)
        self.guardrails = GuardrailsEngine(db=self.db)
        self.bus = SSEEventBus()
        self.background_tasks: set[asyncio.Task[Any]] = set()
        self.orchestrator = IncidentOrchestrator(
            db=self.db,
            sandbox=self.sandbox,
            graphrag=self.graphrag,
            router=self.router,
            guardrails=self.guardrails,
            bus=self.bus,
        )


def create_app(
    settings: Optional[Settings] = None,
    start_telemetry_loop: bool = True,
    mutate_sandbox_files: bool = True,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        rt = ZeronRuntime(settings=cfg, mutate_sandbox_files=mutate_sandbox_files)
        app.state.rt = rt
        if start_telemetry_loop:
            rt.sandbox.start()
        try:
            yield
        finally:
            await rt.sandbox.stop()

    app = FastAPI(
        title="ZERON — Enterprise Autonomous AI SRE Platform",
        version="2.0.0",
        description=(
            "Zero-Downtime Autonomous SRE Backend with Runnable Microservice Sandbox, "
            "AST Code Archaeologist, Adversarial Critic Verifier, Hybrid BM25+TF-IDF+Graph RRF, "
            "Multimodal SQL/GraphRAG Copilot, and Automated Benchmark Evals."
        ),
        lifespan=lifespan,
    )

    # Permissive CORS (*) for Lovable / Vite preview on http://localhost:5173
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _rt(request: Request) -> ZeronRuntime:
        return request.app.state.rt

    # ------------------------------------------------------------------
    # Health, Telemetry & Sandbox Controls
    # ------------------------------------------------------------------
    @app.get("/api/health")
    async def health(request: Request) -> dict[str, Any]:
        rt = _rt(request)
        faults = rt.sandbox.get_active_faults()
        incidents = rt.db.list_incidents(limit=5)
        active_inc = next((i for i in incidents if i.status != IncidentStatus.HEALED), None)
        return {
            "status": "ok",
            "version": "2.0.0",
            "system_state": "INCIDENT ACTIVE" if (faults or active_inc) else "HEALTHY",
            "active_faults": faults,
            "active_incident_id": active_inc.id if active_inc else None,
            "graph_nodes": rt.graphrag.graph.number_of_nodes(),
            "graph_edges": rt.graphrag.graph.number_of_edges(),
            "sandbox_probes": get_sandbox_probe_snapshot(),
            "llm_mode": rt.settings.llm_mode,
        }

    # ------------------------------------------------------------------
    # Model Lab: fine-tuned model card, eval report, live serving stats, playground
    # ------------------------------------------------------------------
    @app.get("/api/model/info")
    async def model_info(request: Request) -> dict[str, Any]:
        rt = _rt(request)
        s = rt.settings
        endpoint: dict[str, Any] = {"configured": bool(s.local_llm_base_url), "reachable": False}
        if s.local_llm_base_url:
            base = s.local_llm_base_url.rstrip("/")
            root = base[:-3] if base.endswith("/v1") else base
            endpoint["base_url"] = base
            try:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    r = await client.get(f"{base}/models", headers={"Authorization": f"Bearer {s.local_llm_api_key}"})
                    if r.status_code == 200:
                        endpoint["reachable"] = True
                        endpoint["models"] = [m.get("id") for m in r.json().get("data", [])]
                    try:
                        h = await client.get(f"{root}/health")
                        if h.status_code == 200 and "served_models" in h.text:
                            endpoint["server"] = h.json()
                    except httpx.HTTPError:
                        pass
            except httpx.HTTPError as exc:
                endpoint["error"] = type(exc).__name__
        train = _read_training_json("train_meta.json")
        return {
            "llm_mode": s.llm_mode,
            "fast_model": s.local_fast_model if s.local_llm_base_url else s.fast_tier_model,
            "reasoning_model": s.local_reasoning_model if s.local_llm_base_url else s.reasoning_tier_model,
            "endpoint": endpoint,
            "training": train,
            "eval": _read_training_json("eval_report.json"),
        }

    @app.post("/api/model/playground")
    async def model_playground(req: ModelPlaygroundRequest, request: Request) -> dict[str, Any]:
        rt = _rt(request)
        if not rt.settings.local_llm_base_url:
            raise HTTPException(status_code=400, detail="LOCAL_LLM_BASE_URL is not configured")
        system = {"fast": SYSTEM_FAST, "reasoning": SYSTEM_REASONING, "critic": SYSTEM_CRITIC}[req.tier]
        tier = "fast" if req.tier == "fast" else "reasoning"
        try:
            res = await rt.router.chat_local(tier, req.prompt, system, max_tokens=req.max_tokens)
        except (httpx.HTTPError, RuntimeError, KeyError, ValueError) as exc:
            raise HTTPException(status_code=502, detail=f"Local model call failed: {type(exc).__name__}: {exc}") from exc
        return {**res, "tier": req.tier, "parsed_json": parse_llm_json(res["content"])}

    @app.get("/api/telemetry/live")
    async def live_telemetry(
        request: Request,
        service: Optional[str] = Query(default=None),
        limit: int = Query(default=96, ge=6, le=400),
    ) -> dict[str, Any]:
        rt = _rt(request)
        series = rt.db.get_recent_metrics(service=service, limit=limit)
        snapshots = rt.db.get_latest_service_snapshots()
        return {
            "active_faults": rt.sandbox.get_active_faults(),
            "snapshots": snapshots,
            "series": [m.model_dump() for m in series],
            "sandbox_probes": get_sandbox_probe_snapshot(),
        }

    @app.post("/api/sandbox/revert")
    async def revert_sandbox(request: Request) -> dict[str, Any]:
        rt = _rt(request)
        reverted_files = revert_all_sandbox_patches()
        cleared, _ = rt.sandbox.resolve_fault(None)
        return {
            "status": "reverted",
            "reverted_files": reverted_files,
            "cleared_faults": cleared,
            "sandbox_probes": get_sandbox_probe_snapshot(),
        }

    # ------------------------------------------------------------------
    # Chaos Injector & Incidents + SSE Stream + HITL Approve
    # ------------------------------------------------------------------
    @app.post("/api/chaos/inject", response_model=ChaosInjectResponse)
    async def inject_chaos(req: ChaosInjectRequest, request: Request) -> ChaosInjectResponse:
        rt = _rt(request)
        injection = rt.sandbox.inject_fault(req.scenario, intensity=req.intensity)
        spec = SCENARIO_SPECS[req.scenario]
        inc_id: Optional[str] = None
        if req.auto_investigate:
            inc = rt.orchestrator.create_incident(req.scenario, injection)
            inc_id = inc.id
            if req.background:
                async def _run(incident_id: str) -> None:
                    try:
                        await rt.orchestrator.run_pipeline(incident_id)
                    except Exception as exc:  # surface failures to the live stream instead of dying silently
                        _LOG.exception("Background pipeline failed for %s", incident_id)
                        rt.bus.publish(incident_id, "pipeline_failed", {"error": f"{type(exc).__name__}: {exc}"})

                task = asyncio.create_task(_run(inc.id))
                rt.background_tasks.add(task)
                task.add_done_callback(rt.background_tasks.discard)
            else:
                await rt.orchestrator.run_pipeline(inc.id)
        return ChaosInjectResponse(
            status="injected",
            scenario=req.scenario,
            target_service=spec.root_service,
            impacted_services=list(spec.impacted_services),
            incident_id=inc_id,
            message=f"Injected '{req.scenario.value}' on {spec.root_service}.",
        )

    @app.get("/api/incidents", response_model=list[IncidentRecord])
    async def list_incidents(request: Request) -> list[IncidentRecord]:
        return _rt(request).db.list_incidents(limit=40)

    @app.get("/api/incidents/{incident_id}", response_model=IncidentRecord)
    async def get_incident(incident_id: str, request: Request) -> IncidentRecord:
        inc = _rt(request).db.get_incident(incident_id)
        if not inc:
            raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found")
        return inc

    @app.get("/api/incidents/{incident_id}/postmortem.md", response_class=PlainTextResponse)
    async def incident_postmortem_markdown(incident_id: str, request: Request) -> PlainTextResponse:
        inc = _rt(request).db.get_incident(incident_id)
        if not inc:
            raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found")
        return PlainTextResponse(
            render_postmortem_markdown(inc),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{inc.id}-postmortem.md"'},
        )

    @app.get("/api/incidents/{incident_id}/stream")
    async def stream_incident(incident_id: str, request: Request) -> StreamingResponse:
        rt = _rt(request)
        inc = rt.db.get_incident(incident_id)
        if not inc:
            raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found")

        async def _gen() -> AsyncGenerator[str, None]:
            q = rt.bus.subscribe(incident_id)
            try:
                hist = rt.bus.get_history(incident_id)
                for item in hist:
                    yield f"event: {item['event']}\ndata: {json.dumps(item)}\n\n"
                if not hist:
                    for step in inc.agent_trace:
                        pkt = {
                            "event": "node_completed",
                            "incident_id": incident_id,
                            "timestamp": step.timestamp,
                            "data": step.model_dump(),
                        }
                        yield f"event: node_completed\ndata: {json.dumps(pkt)}\n\n"

                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        msg = await asyncio.wait_for(q.get(), timeout=8.0)
                        yield f"event: {msg['event']}\ndata: {json.dumps(msg)}\n\n"
                        if msg["event"] == "incident_healed":
                            break
                    except asyncio.TimeoutError:
                        yield ": ping\n\n"
                        latest = rt.db.get_incident(incident_id)
                        if latest and latest.status == IncidentStatus.HEALED:
                            break
            finally:
                rt.bus.unsubscribe(incident_id, q)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/incidents/{incident_id}/approve", response_model=ApproveIncidentResponse)
    async def approve_incident(
        incident_id: str,
        request: Request,
        payload: ApproveIncidentRequest = ApproveIncidentRequest(),
    ) -> ApproveIncidentResponse:
        try:
            return _rt(request).orchestrator.approve_and_heal(incident_id, payload)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Hybrid GraphRAG Topology & RRF Search
    # ------------------------------------------------------------------
    @app.get("/api/graph", response_model=GraphResponse)
    async def get_graph(
        request: Request,
        incident_id: Optional[str] = Query(default=None),
    ) -> GraphResponse:
        rt = _rt(request)
        active_inc = rt.db.get_incident(incident_id) if incident_id else None
        if active_inc is None:
            incs = rt.db.list_incidents(limit=5)
            active_inc = next((i for i in incs if i.status != IncidentStatus.HEALED), None)
        root_svc, impacted = rt.sandbox.get_faulted_services()
        return rt.graphrag.build_graph_response(
            active_incident=active_inc,
            root_service=root_svc,
            impacted_services=impacted,
        )

    @app.get("/api/graph/query", response_model=list[CitationItem])
    async def search_graph_get(
        request: Request,
        q: str = Query(..., min_length=1),
        service: Optional[str] = Query(default=None),
        top_k: int = Query(default=8, ge=1, le=25),
    ) -> list[CitationItem]:
        return query_graphrag(_rt(request).graphrag, service, q, top_k=top_k)

    @app.post("/api/graph/search", response_model=list[CitationItem])
    async def search_graph_post(req: GraphSearchRequest, request: Request) -> list[CitationItem]:
        return query_graphrag(_rt(request).graphrag, req.service, req.query, top_k=req.top_k)

    # ------------------------------------------------------------------
    # Multimodal Voice/Text Copilot (JSON + multipart/form-data)
    # ------------------------------------------------------------------
    @app.post("/api/copilot/ask", response_model=CopilotAskResponse)
    async def copilot_ask(request: Request) -> CopilotAskResponse:
        rt = _rt(request)
        ctype = request.headers.get("content-type", "")
        query_text = ""
        incident_id: Optional[str] = None
        service: Optional[str] = None
        transcribed_from_audio = False

        if "multipart/form-data" in ctype:
            form = await request.form()
            query_text = str(form.get("query") or "").strip()
            inc_val = form.get("incident_id")
            svc_val = form.get("service")
            incident_id = str(inc_val).strip() if inc_val else None
            service = str(svc_val).strip() if svc_val else None

            audio_file = form.get("audio")
            if audio_file is not None and hasattr(audio_file, "read"):
                raw_bytes = await audio_file.read()
                if raw_bytes:
                    transcript = await transcribe_audio_bytes(
                        raw_bytes,
                        getattr(audio_file, "filename", "voice.wav"),
                        rt.settings.openai_api_key,
                    )
                    if transcript:
                        query_text = transcript
                        transcribed_from_audio = True
                    elif not query_text:
                        # No server-side speech-to-text and no browser (Web Speech) transcript sent along.
                        raise HTTPException(
                            status_code=422,
                            detail=(
                                "Audio received but no transcription backend is available. Install "
                                "faster-whisper (backend/requirements-ml.txt) or set OPENAI_API_KEY, "
                                "or send the browser transcript as 'query'."
                            ),
                        )
        else:
            try:
                body = await request.json()
            except Exception as exc:
                raise HTTPException(status_code=400, detail="Invalid JSON request body") from exc
            query_text = str(body.get("query") or "").strip()
            incident_id = body.get("incident_id")
            service = body.get("service")

        if not query_text:
            raise HTTPException(status_code=422, detail="Provide 'query' text or an 'audio' file.")

        return await execute_copilot(
            db=rt.db,
            graphrag=rt.graphrag,
            router=rt.router,
            query=query_text,
            incident_id=incident_id,
            service=service,
            transcribed_from_audio=transcribed_from_audio,
        )

    # ------------------------------------------------------------------
    # LLMOps Cost/Trace Ledger & Benchmark Eval Runner
    # ------------------------------------------------------------------
    @app.post("/api/llmops/run-eval", response_model=EvalRunResult)
    async def run_eval_benchmark(request: Request) -> EvalRunResult:
        rt = _rt(request)
        return await run_benchmark_eval(live_db=rt.db, base_settings=rt.settings)

    @app.get("/api/llmops/metrics", response_model=LLMOpsMetricsResponse)
    async def llmops_metrics(request: Request) -> LLMOpsMetricsResponse:
        rt = _rt(request)
        spans = rt.db.get_llmops_spans(limit=200)
        incidents = rt.db.list_incidents(limit=100)
        audits = rt.db.get_audit_events()
        latest_eval = rt.db.get_latest_eval_run()

        total_tokens = sum(s.tokens_in + s.tokens_out for s in spans)
        total_cost = round(sum(s.cost_usd for s in spans), 6)
        base_cost = round(sum(s.reasoning_baseline_cost_usd for s in spans), 6)
        savings_pct = round(((base_cost - total_cost) / base_cost) * 100.0, 2) if base_cost > 0 else 0.0

        mttds = [i.mttd_seconds for i in incidents if i.mttd_seconds is not None]
        mtrs = [i.mttr_seconds for i in incidents if i.mttr_seconds is not None]
        prec = [i.eval_scores["citation_precision"] for i in incidents if "citation_precision" in i.eval_scores]
        faith = [i.eval_scores["faithfulness_score"] for i in incidents if "faithfulness_score" in i.eval_scores]
        comp = [i.eval_scores["log_compression_ratio"] for i in incidents if "log_compression_ratio" in i.eval_scores]

        tier_split: dict[str, dict[str, Any]] = {}
        for s in spans:
            b = tier_split.setdefault(s.model_tier, {"calls": 0, "tokens": 0, "cost_usd": 0.0, "avg_latency_ms": 0.0})
            b["calls"] += 1
            b["tokens"] += s.tokens_in + s.tokens_out
            b["cost_usd"] = round(b["cost_usd"] + s.cost_usd, 6)
            b["avg_latency_ms"] += s.latency_ms
        for b in tier_split.values():
            if b["calls"]:
                b["avg_latency_ms"] = round(b["avg_latency_ms"] / b["calls"], 2)

        blocked = [a for a in audits if a.status in {"write_action_blocked", "critic_rejected"}]
        return LLMOpsMetricsResponse(
            total_spans=len(spans),
            total_tokens=total_tokens,
            total_cost_usd=total_cost,
            baseline_reasoning_cost_usd=base_cost,
            model_router_savings_pct=max(0.0, savings_pct),
            avg_mttd_seconds=round(sum(mttds) / len(mttds), 3) if mttds else 0.0,
            avg_mttr_seconds=round(sum(mtrs) / len(mtrs), 3) if mtrs else 0.0,
            guardrail_interceptions=len(blocked),
            citation_faithfulness_score=round(sum(faith) / len(faith), 4) if faith else 1.0,
            citation_precision_score=round(sum(prec) / len(prec), 4) if prec else 1.0,
            log_compression_ratio=round(sum(comp) / len(comp), 4) if comp else 0.0,
            tier_split=tier_split,
            guardrail_logs=audits[:40],
            recent_spans=spans[:30],
            latest_eval=latest_eval,
        )

    # ------------------------------------------------------------------
    # Serve Built React Frontend (frontend/dist) if present
    # ------------------------------------------------------------------
    dist_dir: Path = cfg.frontend_dist_dir
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                return JSONResponse({"detail": "Not found"}, status_code=404)
            candidate = dist_dir / full_path
            if full_path and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(dist_dir / "index.html"))
    else:
        @app.get("/")
        async def api_root():
            return {"name": "ZERON", "status": "ok", "docs": "/docs", "health": "/api/health"}

    return app


app = create_app()
