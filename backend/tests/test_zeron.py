"""Comprehensive pytest suite for ZERON enterprise AI SRE platform."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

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


def test_full_end_to_end_live_remediation_copilot_sql_and_benchmark_eval(client: TestClient):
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

    q_audio = client.post(
        "/api/copilot/ask",
        data={"incident_id": inc_id},
        files={"audio": ("voice.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
    )
    assert q_audio.status_code == 200
    assert q_audio.json()["transcribed_from_audio"] is True

    # 3. Approve & Self-Heal -> applies live remediation to sandbox/services/checkout_service.py!
    heal = client.post(f"/api/incidents/{inc_id}/approve", json={"approved_by": "lead-sre@zeron.ai"})
    assert heal.status_code == 200
    hdata = heal.json()
    assert hdata["status"] == "healed"
    assert hdata["remediation_applied"]["probe"]["fault_active"] is False
    assert hdata["remediation_applied"]["probe"]["db_queries_executed"] == 2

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
