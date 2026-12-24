"""Automated Benchmark Eval Runner executing all 4 chaos scenarios end-to-end."""

from __future__ import annotations

import asyncio
import logging
import tempfile
import uuid
from pathlib import Path
from typing import Optional

from backend.app.agents import GuardrailsEngine, IncidentOrchestrator, ModelRouter, SSEEventBus
from backend.app.anomaly import SCENARIO_SPECS, TelemetrySandbox
from backend.app.config import Settings
from backend.app.db import Database
from backend.app.evals.real_benchmarks import (
    DATASETS_DIR,
    has_real_nab_data,
    headline_metrics,
    load_published_report,
    run_real_benchmarks,
)
from backend.app.graphrag import HybridGraphRAG
from backend.app.schemas import (
    ChaosScenario,
    EvalRunResult,
    RealDatasetMetrics,
    ScenarioEvalResult,
    utc_now_iso,
)


_LOG = logging.getLogger("zeron.evals")


def real_dataset_metrics(datasets_dir: Path = DATASETS_DIR,
                         pretrained_path: Optional[Path] = None,
                         published_path: Optional[Path] = None) -> RealDatasetMetrics:
    """NAB + Loghub benchmark (cached on disk by input fingerprint; fixtures when data is absent).

    Deployments without the raw datasets serve the published report of a real-data run instead
    of fixture numbers, when one is shipped (``published=True``)."""
    published = None if has_real_nab_data(datasets_dir) else load_published_report(published_path)
    try:
        report = published or run_real_benchmarks(datasets_dir, pretrained_path)
    except Exception as exc:  # never fail the scenario eval because of the dataset benchmark
        _LOG.warning("real-dataset benchmark failed: %s", exc)
        return RealDatasetMetrics(error=str(exc))
    nab = report.get("nab", {})
    return RealDatasetMetrics(
        **headline_metrics(report),
        nab_variants=nab.get("aggregate", {}),
        loghub_datasets=[
            {k: d[k] for k in ("dataset", "source", "lines", "ground_truth_templates", "clusters",
                               "compression_ratio", "purity", "adjusted_rand_index")}
            | {"top_cluster_purity": d["top_anomaly_cluster"]["purity"]}
            for d in report.get("loghub", {}).get("datasets", [])
        ],
        generated_at=report.get("generated_at"),
        published=bool(report.get("published")),
    )


async def run_benchmark_eval(live_db: Database, base_settings: Settings) -> EvalRunResult:
    """
    Execute all 4 chaos scenarios end-to-end in an isolated temporary workspace
    and score Root-Cause Accuracy, Citation Faithfulness, Patch Syntax/Safety, MTTD, and Router Savings.
    """
    scenario_results: list[ScenarioEvalResult] = []
    total_cost = 0.0
    total_baseline_cost = 0.0

    with tempfile.TemporaryDirectory(prefix="zeron_eval_") as tmpdir:
        tmp_path = Path(tmpdir)
        eval_settings = Settings(
            env="eval",
            openai_api_key="",
            anthropic_api_key="",
            fast_tier_model=base_settings.fast_tier_model,
            reasoning_tier_model=base_settings.reasoning_tier_model,
            openai_reasoning_model=base_settings.openai_reasoning_model,
            data_dir=tmp_path,
            db_path=tmp_path / "eval.db",
            graph_path=tmp_path / "eval_graph.json",
            frontend_dist_dir=base_settings.frontend_dist_dir,
            telemetry_interval_seconds=60.0,
            anomaly_z_threshold=base_settings.anomaly_z_threshold,
        )
        eval_settings.ensure_dirs()

        db = Database(eval_settings.db_path)
        sandbox = TelemetrySandbox(db=db, interval_seconds=60.0, mutate_sandbox_files=False)
        graphrag = HybridGraphRAG(graph_path=eval_settings.graph_path, db=db)
        router = ModelRouter(db=db, settings=eval_settings)
        guardrails = GuardrailsEngine(db=db)
        bus = SSEEventBus()
        orch = IncidentOrchestrator(
            db=db,
            sandbox=sandbox,
            graphrag=graphrag,
            router=router,
            guardrails=guardrails,
            bus=bus,
        )

        for scenario in ChaosScenario:
            spec = SCENARIO_SPECS[scenario]
            injection = sandbox.inject_fault(scenario, intensity=1.0)
            inc = orch.create_incident(scenario, injection)
            diagnosed = await orch.run_pipeline(inc.id)
            sandbox.resolve_fault(scenario, incident_id=inc.id)

            pred_commit = diagnosed.mitigation.suspected_commit_id if diagnosed.mitigation else None
            rc_correct = (
                diagnosed.primary_service == spec.root_service
                and pred_commit == spec.commit_id
            )

            inc_spans = [s for s in db.get_llmops_spans(limit=100) if s.incident_id == inc.id]
            s_cost = sum(s.cost_usd for s in inc_spans)
            s_base = sum(s.reasoning_baseline_cost_usd for s in inc_spans)
            total_cost += s_cost
            total_baseline_cost += s_base
            s_savings = round(((s_base - s_cost) / s_base) * 100.0, 2) if s_base > 0 else 0.0

            mttd_ms = round((diagnosed.mttd_seconds or 0.0) * 1000.0, 2)
            scenario_results.append(
                ScenarioEvalResult(
                    scenario=scenario.value,
                    expected_root_service=spec.root_service,
                    predicted_root_service=diagnosed.primary_service,
                    expected_commit_id=spec.commit_id,
                    predicted_commit_id=pred_commit,
                    root_cause_correct=rc_correct,
                    citation_faithfulness=diagnosed.eval_scores.get("faithfulness_score", 0.0),
                    citation_precision=diagnosed.eval_scores.get("citation_precision", 0.0),
                    patch_syntax_safe=bool(diagnosed.eval_scores.get("patch_syntax_safe", 0.0) >= 1.0),
                    critic_passed=bool(diagnosed.critic_report.get("passed", False)),
                    mttd_ms=mttd_ms,
                    router_savings_pct=max(0.0, s_savings),
                )
            )

    n = max(1, len(scenario_results))
    rc_acc = round(sum(1 for r in scenario_results if r.root_cause_correct) / n * 100.0, 2)
    faith_pct = round(sum(r.citation_faithfulness for r in scenario_results) / n * 100.0, 2)
    prec_pct = round(sum(r.citation_precision for r in scenario_results) / n * 100.0, 2)
    safety_pct = round(sum(1 for r in scenario_results if r.patch_syntax_safe and r.critic_passed) / n * 100.0, 2)
    avg_mttd_ms = round(sum(r.mttd_ms for r in scenario_results) / n, 2)
    router_savings = (
        round(((total_baseline_cost - total_cost) / total_baseline_cost) * 100.0, 2)
        if total_baseline_cost > 0
        else 0.0
    )

    result = EvalRunResult(
        eval_id=f"EVAL-{uuid.uuid4().hex[:6].upper()}",
        created_at=utc_now_iso(),
        scenarios_tested=len(scenario_results),
        root_cause_accuracy_pct=rc_acc,
        citation_faithfulness_pct=faith_pct,
        citation_precision_pct=prec_pct,
        patch_syntax_safety_pass_rate_pct=safety_pct,
        avg_mttd_ms=avg_mttd_ms,
        model_router_cost_savings_pct=max(0.0, router_savings),
        scenario_results=scenario_results,
        llm_mode=base_settings.llm_mode,
        real_datasets=await asyncio.to_thread(
            real_dataset_metrics,
            base_settings.datasets_dir or DATASETS_DIR,
            base_settings.anomaly_model_path,
            base_settings.published_benchmarks_path,
        ),
    )
    live_db.save_eval_run(result)
    return result
