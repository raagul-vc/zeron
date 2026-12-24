"""Comprehensive pytest suite for ZERON enterprise AI SRE platform."""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import json
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.agents import ModelRouter
from backend.app.agents.orchestrator import parse_llm_json
from backend.app.agents.ast_archaeologist import inspect_service_ast
from backend.app.agents.critic import CriticVerifier
from backend.app.config import Settings
from backend.app.db import Database
from backend.app.main import ZeronRuntime, create_app
from backend.app.schemas import ChaosScenario, CitationItem, MitigationProposal
from sandbox.services import (
    checkout_service,
    orders_api,
    payment_worker,
    revert_all_sandbox_patches,
)


@pytest.fixture(autouse=True)
def _clean_sandbox():
    revert_all_sandbox_patches()
    yield
    revert_all_sandbox_patches()


@pytest.fixture()
def isolated_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "zeron_data"
    dist_dir = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    s = Settings(
        env="test",
        openai_api_key="",
        anthropic_api_key="",
        fast_tier_model="gpt-4o-mini",
        reasoning_tier_model="claude-3-5-sonnet-20241022",
        openai_reasoning_model="gpt-4o",
        data_dir=data_dir,
        db_path=data_dir / "zeron_test.db",
        graph_path=data_dir / "knowledge_graph_test.json",
        frontend_dist_dir=dist_dir,
        telemetry_interval_seconds=60.0,
        anomaly_z_threshold=2.7,
    )
    s.ensure_dirs()
    return s


@pytest.fixture()
def client(isolated_settings: Settings):
    app = create_app(settings=isolated_settings, start_telemetry_loop=False, mutate_sandbox_files=True)
    with TestClient(app) as c:
        yield c


def test_ast_fault_localization_in_sandbox_services():
    ast_info = inspect_service_ast("checkout-service")
    assert ast_info["parsed"] is True
    assert ast_info["found"] is True
    assert ast_info["function_name"] == "hydrate_cart_items"
    assert ast_info["start_line"] >= 20
    assert ast_info["end_line"] > ast_info["start_line"]
    assert "loop_db_query_n_plus_one" in ast_info["ast_patterns"]
    assert "def hydrate_cart_items" in ast_info["code_block"]

    rec_ast = inspect_service_ast("recommendation-worker")
    assert rec_ast["found"] is True
    assert rec_ast["function_name"] == "get_or_compute_user_embedding"
    assert "unbounded_global_cache_write" in rec_ast["ast_patterns"]

    db_ast = inspect_service_ast("orders-db")
    assert db_ast["found"] is True
    assert db_ast["function_name"] == "fetch_order_stream"
    assert "unmanaged_pool_acquire_raw" in db_ast["ast_patterns"]


def test_critic_verifier_rejects_unsafe_diff_and_triggers_retry(isolated_settings: Settings):
    critic = CriticVerifier()
    retrieved = [
        CitationItem(
            citation_id="commit:9a4f",
            node_type="GitCommit",
            title="fix",
            snippet="...",
        )
    ]
    unsafe_prop = MitigationProposal(
        root_cause_summary="Unsafe draft",
        confidence_score=0.7,
        rollback_command="echo ok",
        fix_diff="+    return eval(user_input)",
        proposed_write_action="apply_patch",
        citations=["commit:9a4f", "commit:fake_999"],
    )
    verdict = critic.evaluate(
        mitigation=unsafe_prop,
        candidate_patch_code="def bad(db, q):\n    return eval(q)\n",
        retrieved_context=retrieved,
        valid_telemetry_ids={"log_cluster:LC-01"},
    )
    assert verdict.passed is False
    assert verdict.citations_valid is False
    assert verdict.safety_passed is False
    assert any("eval" in i for i in verdict.issues)
    assert any("Hallucinated" in i for i in verdict.issues)

    # Also verify full orchestrator bounded retry loop when first draft is unsafe
    rt = ZeronRuntime(settings=isolated_settings, mutate_sandbox_files=False)
    inj = rt.sandbox.inject_fault(ChaosScenario.BAD_COMMIT)
    inc = rt.orchestrator.create_incident(ChaosScenario.BAD_COMMIT, inj)
    final_inc = asyncio.run(rt.orchestrator.run_pipeline(inc.id, simulate_critic_rejection=True))

    assert final_inc.critic_report["passed"] is True
    assert final_inc.critic_report["attempts"] == 2
    assert any(g.status == "critic_rejected" for g in final_inc.guardrail_events)
    assert any(g.status == "critic_approved" for g in final_inc.guardrail_events)

    sse_events = [e["event"] for e in rt.bus.get_history(inc.id)]
    assert "critic_rejected" in sse_events


def test_rrf_graphrag_scoring_and_sqlite_persistence(isolated_settings: Settings):
    # 1. Run via first TestClient, inject + approve -> persist incident, spans, postmortem
    app1 = create_app(settings=isolated_settings, start_telemetry_loop=False, mutate_sandbox_files=False)
    with TestClient(app1) as c1:
        inj = c1.post("/api/chaos/inject", json={"scenario": "bad_commit", "auto_investigate": True}).json()
        inc_id = inj["incident_id"]
        c1.post(f"/api/incidents/{inc_id}/approve", json={"approved_by": "sre@zeron.ai"})

        # Verify POST /api/graph/search RRF score breakdown
        search = c1.post(
            "/api/graph/search",
            json={"query": "N+1 SQL inventory query timeout", "service": "checkout-service", "top_k": 5},
        )
        assert search.status_code == 200
        hits = search.json()
        assert len(hits) >= 3
        top = hits[0]
        assert "rrf_score" in top and top["rrf_score"] > 0
        assert "bm25_score" in top and top["bm25_score"] >= 0
        assert "semantic_score" in top and top["semantic_score"] >= 0
        assert "graph_score" in top and top["graph_score"] > 0
        assert "graph_hops" in top and top["graph_hops"] <= 2

    # 2. Simulate process restart with new app instance pointing at same SQLite & JSON graph
    app2 = create_app(settings=isolated_settings, start_telemetry_loop=False, mutate_sandbox_files=False)
    with TestClient(app2) as c2:
        incidents_after_restart = c2.get("/api/incidents").json()
        assert any(i["id"] == inc_id and i["status"] == "healed" for i in incidents_after_restart)
        ops_after_restart = c2.get("/api/llmops/metrics").json()
        assert ops_after_restart["total_spans"] >= 4
        assert ops_after_restart["guardrail_interceptions"] >= 1


def test_full_end_to_end_live_remediation_copilot_sql_and_benchmark_eval(client: TestClient, monkeypatch):
    # 1. Inject bad_commit -> enables live FAULT_N_PLUS_ONE_ENABLED in sandbox/services/checkout_service.py
    inject = client.post("/api/chaos/inject", json={"scenario": "bad_commit", "auto_investigate": True})
    assert inject.status_code == 200
    inc_id = inject.json()["incident_id"]
    assert checkout_service.FAULT_N_PLUS_ONE_ENABLED is True

    inc = client.get(f"/api/incidents/{inc_id}").json()
    assert inc["status"] == "awaiting_approval"
    assert inc["code_findings"]["function_name"] == "hydrate_cart_items"
    assert inc["critic_report"]["passed"] is True
    assert any(e["status"] == "write_action_blocked" for e in inc["guardrail_events"])

    # 2. Copilot Text-to-Telemetry SQL Inspector + GraphRAG lookup + Audio upload
    q1 = client.post("/api/copilot/ask", json={"query": "Which service has the highest p95 latency?", "incident_id": inc_id})
    assert q1.status_code == 200
    d1 = q1.json()
    assert d1["sql_query_used"] is not None and "SELECT" in d1["sql_query_used"]
    assert len(d1["telemetry_table"]) >= 1
    assert len(d1["graph_hits"]) >= 1
    assert len(d1["citations"]) >= 1

    # Voice: server-side transcript wins and is flagged; browser text is the fallback; neither -> 422
    async def fake_transcribe(raw: bytes, filename: str, key: str):
        assert filename.endswith(".webm") and raw.startswith(b"\x1aE")
        return "Which service has the highest p95 latency?"

    monkeypatch.setattr("backend.app.main.transcribe_audio_bytes", fake_transcribe)
    webm = ("voice.webm", b"\x1aE\xdf\xa3fake-webm", "audio/webm")
    q_audio = client.post("/api/copilot/ask", data={"incident_id": inc_id}, files={"audio": webm})
    assert q_audio.status_code == 200
    assert q_audio.json()["transcribed_from_audio"] is True
    assert q_audio.json()["query"] == "Which service has the highest p95 latency?"

    async def no_backend(raw: bytes, filename: str, key: str):
        return None

    monkeypatch.setattr("backend.app.main.transcribe_audio_bytes", no_backend)
    q_text = client.post("/api/copilot/ask", data={"incident_id": inc_id, "query": "show p95 latency"},
                         files={"audio": webm})
    assert q_text.status_code == 200 and q_text.json()["transcribed_from_audio"] is False
    assert client.post("/api/copilot/ask", data={"incident_id": inc_id}, files={"audio": webm}).status_code == 422

    # 3. Approve & Self-Heal -> applies live remediation to sandbox/services/checkout_service.py!
    heal = client.post(f"/api/incidents/{inc_id}/approve", json={"approved_by": "lead-sre@zeron.ai"})
    assert heal.status_code == 200
    hdata = heal.json()
    assert hdata["status"] == "healed"
    assert hdata["remediation_applied"]["probe"]["fault_active"] is False
    assert hdata["remediation_applied"]["probe"]["db_queries_executed"] == 2
    # Patched path is repo-relative: no local absolute path leaks into postmortems / UI
    assert hdata["remediation_applied"]["patched_file"] == "sandbox/services/checkout_service.py"
    pm = client.get(f"/api/incidents/{inc_id}/postmortem.md")
    assert pm.status_code == 200
    assert str(Path(__file__).resolve().parents[2]) not in pm.text

    # Copilot compare before vs after healing via SQL
    q2 = client.post("/api/copilot/ask", json={"query": "Compare errors before vs after healing", "incident_id": inc_id})
    assert q2.status_code == 200
    assert "GROUP BY is_anomaly" in q2.json()["sql_query_used"]

    # 4. Run Automated 4-Scenario Benchmark Eval via POST /api/llmops/run-eval
    ev = client.post("/api/llmops/run-eval")
    assert ev.status_code == 200
    edata = ev.json()
    assert edata["scenarios_tested"] == 4
    assert edata["root_cause_accuracy_pct"] >= 95.0
    assert edata["patch_syntax_safety_pass_rate_pct"] >= 95.0
    assert edata["citation_precision_pct"] >= 95.0
    assert edata["model_router_cost_savings_pct"] > 0.0

    # Verify latest_eval persisted in /api/llmops/metrics
    ops = client.get("/api/llmops/metrics").json()
    assert ops["latest_eval"]["eval_id"] == edata["eval_id"]

    # Verify /docs Swagger endpoint is reachable
    docs = client.get("/docs")
    assert docs.status_code == 200


def test_sandbox_pool_leak_circuit_breaker_and_readonly_sql_guard(isolated_settings: Settings):
    # 1. Verify orders_api pool exhaustion under leak vs safe context manager
    orders_api.FAULT_POOL_LEAK_ENABLED = True
    orders_api._POOL.in_use = 0
    for _ in range(orders_api.POOL_MAX_CONNECTIONS):
        orders_api.fetch_order_stream("tenant-a", early_break=True)
    with pytest.raises(TimeoutError):
        orders_api.fetch_order_stream("tenant-a", early_break=True)

    orders_api.FAULT_POOL_LEAK_ENABLED = False
    orders_api._POOL.in_use = 0
    rows = orders_api.fetch_order_stream("tenant-a", early_break=True)
    assert len(rows) == 1
    assert orders_api._POOL.in_use == 0

    # 2. Verify payment_worker circuit breaker fast-fail
    payment_worker.FAULT_RETRY_STORM_ENABLED = False
    payment_worker.CIRCUIT_BREAKER_OPEN = True
    res = payment_worker.charge_card_with_retry({"amount": 100}, simulate_downstream_slow=True)
    assert res["status"] == "fast_fail_circuit_open"
    assert res["attempts"] == 0

    # 3. Verify CriticVerifier blocks DROP TABLE, os.system, subprocess shell=True, and syntax errors
    critic = CriticVerifier()
    retrieved = [CitationItem(citation_id="commit:9a4f", node_type="GitCommit", title="t", snippet="s")]
    for bad_code, bad_diff in [
        ("import os\ndef f():\n    os.system('rm -rf /')\n", "+ os.system('rm')"),
        ("import subprocess\ndef f():\n    subprocess.run('ls', shell=True)\n", "+ subprocess.run('ls', shell=True)"),
        ("def broken(:\n    pass\n", "+ DROP TABLE users;"),
    ]:
        prop = MitigationProposal(
            root_cause_summary="bad",
            confidence_score=0.5,
            rollback_command="echo ok",
            fix_diff=bad_diff,
            proposed_write_action="apply",
            citations=["commit:9a4f"],
        )
        v = critic.evaluate(prop, bad_code, retrieved, set())
        assert v.passed is False

    # 4. Verify Database.execute_readonly_sql rejects mutating SQL
    db = Database(isolated_settings.db_path)
    for unsafe_sql in [
        "DROP TABLE telemetry_metrics",
        "DELETE FROM incidents",
        "INSERT INTO audit_logs VALUES ('1','2','3','4','5','6','7')",
        "UPDATE incidents SET status='healed'",
    ]:
        with pytest.raises(ValueError):
            db.execute_readonly_sql(unsafe_sql)


# ---------------------------------------------------------------------------
# Local / Colab / Ollama OpenAI-compatible routing
# ---------------------------------------------------------------------------
def _local_settings(base: Settings, url: str = "http://colab.test/v1") -> Settings:
    return dataclasses.replace(
        base,
        local_llm_base_url=url,
        local_llm_api_key="colab-secret",
        local_fast_model="zeron-sre-fast",
        local_reasoning_model="zeron-sre-reasoning",
    )


def _ollama_ok_transport(seen: list[httpx.Request]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": f"[{body['model']}] triage ok"}}]},
        )

    return httpx.MockTransport(handler)


def test_model_router_routes_to_local_llm_base_url_with_zero_cost(isolated_settings: Settings):
    settings = _local_settings(isolated_settings)
    assert settings.llm_mode == "local_ollama"
    db = Database(settings.db_path)
    seen: list[httpx.Request] = []
    router = ModelRouter(db=db, settings=settings, http_transport=_ollama_ok_transport(seen))

    fast = asyncio.run(router.execute("telemetry_detective", "fast", "triage logs", lambda: {"fb": True}))
    reason = asyncio.run(router.execute("code_archaeologist", "reasoning", "find root cause", lambda: {"fb": True}))

    assert [str(r.url) for r in seen] == ["http://colab.test/v1/chat/completions"] * 2
    assert seen[0].headers["authorization"] == "Bearer colab-secret"
    assert [json.loads(r.content)["model"] for r in seen] == ["zeron-sre-fast", "zeron-sre-reasoning"]

    assert fast["used_live"] is True and fast["used_local"] is True
    assert fast["content"] == "[zeron-sre-fast] triage ok"
    assert fast["model_name"] == "zeron-sre-fast"
    assert reason["model_name"] == "zeron-sre-reasoning"
    assert fast["cost_usd"] == 0.0 and reason["cost_usd"] == 0.0

    spans = db.get_llmops_spans()
    assert len(spans) == 2
    assert all(sp.cost_usd == 0.0 and sp.reasoning_baseline_cost_usd > 0 for sp in spans)


def test_local_llm_pipeline_reports_savings_and_health_mode(isolated_settings: Settings):
    settings = _local_settings(isolated_settings)
    app = create_app(settings=settings, start_telemetry_loop=False, mutate_sandbox_files=False)
    seen: list[httpx.Request] = []
    with TestClient(app) as c:
        app.state.rt.router._transport = _ollama_ok_transport(seen)
        assert c.get("/api/health").json()["llm_mode"] == "local_ollama"

        inj = c.post("/api/chaos/inject", json={"scenario": "bad_commit", "auto_investigate": True}).json()
        inc = c.get(f"/api/incidents/{inj['incident_id']}").json()
        assert inc["status"] == "awaiting_approval"
        assert inc["critic_report"]["passed"] is True
        assert len(seen) >= 4

        ops = c.get("/api/llmops/metrics").json()
        assert ops["total_spans"] >= 4
        assert ops["model_router_savings_pct"] == pytest.approx(100.0)


def test_model_router_falls_back_when_local_llm_unreachable(isolated_settings: Settings):
    settings = _local_settings(isolated_settings, url="http://127.0.0.1:9/v1")
    db = Database(settings.db_path)
    attempts: list[httpx.Request] = []

    def refuse(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        raise httpx.ConnectError("connection refused", request=request)

    router = ModelRouter(db=db, settings=settings, http_transport=httpx.MockTransport(refuse))
    res = asyncio.run(router.execute("telemetry_detective", "fast", "triage", lambda: {"summary": "deterministic"}))
    assert res["content"] == {"summary": "deterministic"}
    assert res["used_live"] is False and res["used_local"] is False
    assert res["model_name"] == "zeron-fast-tier"

    # Cooldown: a second call right away skips the dead endpoint instead of stalling again.
    res2 = asyncio.run(router.execute("code_archaeologist", "reasoning", "rca", lambda: {"summary": "det"}))
    assert res2["model_name"] == "zeron-reasoning-tier"
    assert len(attempts) == 1

    # Unconfigured -> deterministic_offline health mode
    offline = dataclasses.replace(settings, local_llm_base_url="")
    assert offline.llm_mode == "deterministic_offline"



def test_parse_llm_json_handles_fences_prose_and_garbage():
    assert parse_llm_json('{"summary": "ok"}') == {"summary": "ok"}
    assert parse_llm_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_llm_json('Here is the result: {"a": {"b": 2}} hope it helps') == {"a": {"b": 2}}
    assert parse_llm_json({"x": 1}) == {"x": 1}
    assert parse_llm_json("plain prose, no json") is None
    assert parse_llm_json("[1, 2]") is None
    assert parse_llm_json("") is None and parse_llm_json(None) is None


def test_local_model_json_is_used_but_critic_gates_unsafe_patch(isolated_settings: Settings):
    """A fine-tuned model's JSON drives narrative fields; its unsafe patch is rejected and the
    bounded retry falls back to the grounded reference patch; hallucinated commits are ignored."""
    settings = _local_settings(isolated_settings)

    def handler(request: httpx.Request) -> httpx.Response:
        prompt = json.loads(request.content)["messages"][-1]["content"]
        if prompt.startswith("Triage telemetry"):
            reply = {"summary": "LOCAL-MODEL: checkout-service N+1 SQL regression", "anomaly_class": "n_plus_one_sql_regression"}
        elif prompt.startswith("Correlate AST"):
            reply = {
                "summary": "LOCAL-MODEL: hydrate_cart_items issues per-SKU queries",
                "root_cause_summary": "LOCAL-MODEL: commit:9a4f added an N+1 inventory query loop in hydrate_cart_items.",
                "suspected_commit_id": "commit:deadbeef",
                "candidate_patch_code": "def hydrate_cart_items(db, q):\n    return eval(q)\n",
                "fix_diff": "+    return eval(q)",
            }
        else:
            reply = {"passed": True}
        content = "```json\n" + json.dumps(reply) + "\n```"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    rt = ZeronRuntime(settings=settings, mutate_sandbox_files=False)
    rt.router._transport = httpx.MockTransport(handler)
    inj = rt.sandbox.inject_fault(ChaosScenario.BAD_COMMIT)
    inc = rt.orchestrator.create_incident(ChaosScenario.BAD_COMMIT, inj)
    final = asyncio.run(rt.orchestrator.run_pipeline(inc.id))

    assert final.telemetry_findings["summary"].startswith("LOCAL-MODEL")
    assert final.telemetry_findings["llm_anomaly_class"] == "n_plus_one_sql_regression"
    assert final.code_findings["llm_parsed"] is True
    assert final.code_findings["suspected_commit_id"] == "commit:9a4f"  # hallucinated ID rejected
    assert final.code_findings["function_name"] == "hydrate_cart_items"  # AST stays grounded

    assert final.critic_report["attempts"] == 2 and final.critic_report["passed"] is True
    assert any(g.status == "critic_rejected" and "eval" in g.reason for g in final.guardrail_events)
    assert "eval(" not in final.mitigation.fix_diff
    assert final.mitigation.root_cause_summary.startswith("LOCAL-MODEL")


# ---------------------------------------------------------------------------
# SRE fine-tuning dataset exporter
# ---------------------------------------------------------------------------
def _load_exporter():
    path = Path(__file__).resolve().parents[2] / "scripts" / "export_sre_dataset.py"
    spec = importlib.util.spec_from_file_location("zeron_export_sre_dataset", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_export_sre_dataset_writes_valid_chat_jsonl(tmp_path: Path):
    exporter = _load_exporter()
    out = tmp_path / "zeron_sre_train.jsonl"
    summary = exporter.export_dataset(out, variants=2, seed=1)

    lines = out.read_text(encoding="utf-8").splitlines()
    assert summary["count"] == len(lines) > 0
    records = [json.loads(line) for line in lines]
    for rec in records:
        roles = [m["role"] for m in rec["messages"]]
        assert roles == ["system", "user", "assistant"]
        assert all(isinstance(m["content"], str) and m["content"].strip() for m in rec["messages"])
        json.loads(rec["messages"][2]["content"])  # assistant target is valid JSON

    tasks = {r["metadata"]["task"] for r in records}
    assert {
        "log_triage",
        "anomaly_classification",
        "root_cause",
        "critic_review",
        "runtime_telemetry",
        "runtime_code_archaeologist",
        "runtime_mitigation",
    } <= tasks
    # Runtime records use the orchestrator's exact prompt builders
    rt_tel = next(r for r in records if r["metadata"]["task"] == "runtime_telemetry")
    assert rt_tel["messages"][1]["content"].startswith("Triage telemetry for ")
    rt_code = next(r for r in records if r["metadata"]["task"] == "runtime_code_archaeologist")
    assert rt_code["messages"][1]["content"].startswith("Correlate AST findings")
    assert {r["metadata"]["tier"] for r in records} == {"fast", "reasoning"}

    rca = next(r for r in records if r["metadata"]["task"] == "root_cause" and r["metadata"]["scenario"] == "bad_commit")
    rca_answer = json.loads(rca["messages"][2]["content"])
    assert rca_answer["function_name"] == "hydrate_cart_items"
    assert rca_answer["fix_diff"].startswith("--- a/sandbox/services/checkout_service.py")
    assert "commit:9a4f" in rca_answer["citations"]

    critic = {
        r["metadata"]["case"]: json.loads(r["messages"][2]["content"])
        for r in records
        if r["metadata"]["task"] == "critic_review" and r["metadata"]["scenario"] == "bad_commit"
    }
    assert critic["safe_reference_fix"]["passed"] is True
    for unsafe in ("eval_injection", "os_system_shell", "drop_table", "missing_timeout"):
        assert critic[unsafe]["passed"] is False
        assert critic[unsafe]["decision"] == "reject_and_retry"



def test_check_local_llm_script_reports_ready_and_unreachable():
    path = Path(__file__).resolve().parents[2] / "scripts" / "check_local_llm.py"
    spec = importlib.util.spec_from_file_location("zeron_check_local_llm", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    models = {"fast": "zeron-sre-fast", "reasoning": "zeron-sre-reasoning"}

    def ok(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": m} for m in models.values()]})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"passed": false}'}}]})

    report = mod.check_endpoint("http://colab.test/v1/", "k", models, transport=httpx.MockTransport(ok))
    assert report["ok"] is True
    assert report["models_listed"] == ["zeron-sre-fast", "zeron-sre-reasoning"]
    assert all(t["json_reply"] for t in report["tiers"].values())

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    bad = mod.check_endpoint("http://127.0.0.1:9/v1", "k", models, transport=httpx.MockTransport(down))
    assert bad["ok"] is False
    assert "ConnectError" in bad["tiers"]["fast"]["error"]



def test_background_inject_streams_pipeline_and_reaches_approval_gate(client: TestClient):
    res = client.post(
        "/api/chaos/inject", json={"scenario": "memory_leak", "auto_investigate": True, "background": True}
    )
    assert res.status_code == 200
    inc_id = res.json()["incident_id"]
    assert inc_id

    status = None
    for _ in range(100):
        status = client.get(f"/api/incidents/{inc_id}").json()["status"]
        if status == "awaiting_approval":
            break
        time.sleep(0.1)
    assert status == "awaiting_approval"
    inc = client.get(f"/api/incidents/{inc_id}").json()
    assert inc["code_findings"]["function_name"] == "get_or_compute_user_embedding"


def test_model_lab_info_and_playground(isolated_settings: Settings):
    # Offline: info works, playground refuses cleanly
    app = create_app(settings=isolated_settings, start_telemetry_loop=False, mutate_sandbox_files=False)
    with TestClient(app) as c:
        info = c.get("/api/model/info").json()
        assert info["llm_mode"] == "deterministic_offline"
        assert info["endpoint"]["configured"] is False
        assert c.post("/api/model/playground", json={"prompt": "hi"}).status_code == 400

    # Local endpoint configured but down -> reachable False; playground via mocked transport
    settings = _local_settings(isolated_settings, url="http://127.0.0.1:9/v1")
    app = create_app(settings=settings, start_telemetry_loop=False, mutate_sandbox_files=False)
    seen: list[httpx.Request] = []
    with TestClient(app) as c:
        info = c.get("/api/model/info").json()
        assert info["llm_mode"] == "local_ollama"
        assert info["endpoint"]["configured"] is True and info["endpoint"]["reachable"] is False
        assert info["fast_model"] == "zeron-sre-fast"

        app.state.rt.router._transport = _ollama_ok_transport(seen)
        pg = c.post("/api/model/playground", json={"prompt": "Triage: OOM in recommendation-worker", "tier": "critic"})
        assert pg.status_code == 200
        body = pg.json()
        assert body["model"] == "zeron-sre-reasoning" and body["tier"] == "critic"
        assert body["content"].startswith("[zeron-sre-reasoning]")
        sys_msg = json.loads(seen[-1].content)["messages"][0]["content"]
        assert "Critic Verifier" in sys_msg



def test_stale_persisted_graph_is_reseeded_but_keeps_learned_postmortems(isolated_settings: Settings):
    from backend.app.graphrag import HybridGraphRAG, seed_fingerprint

    db = Database(isolated_settings.db_path)
    g1 = HybridGraphRAG(graph_path=isolated_settings.graph_path, db=db)
    assert g1.graph.graph["seed_fingerprint"] == seed_fingerprint()

    # Simulate a graph file written by an older version with a stale commit diff
    raw = json.loads(isolated_settings.graph_path.read_text(encoding="utf-8"))
    raw["graph"]["seed_fingerprint"] = "old-version"
    for node in raw["nodes"]:
        if node.get("id") == "commit:9a4f":
            node["metadata"]["fix_diff"] = "--- a/services/checkout/cart_loader.py"
    isolated_settings.graph_path.write_text(json.dumps(raw), encoding="utf-8")

    g2 = HybridGraphRAG(graph_path=isolated_settings.graph_path, db=db)
    meta = g2.graph.nodes["commit:9a4f"]["metadata"]
    assert meta["fix_diff"].startswith("--- a/sandbox/services/checkout_service.py")
    assert g2.graph.graph["seed_fingerprint"] == seed_fingerprint()
