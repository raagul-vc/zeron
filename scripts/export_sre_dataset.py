"""Export ZERON's scenario, GraphRAG and AST knowledge as an SRE instruction fine-tuning dataset.

Output is OpenAI / ShareGPT-style chat JSONL, one record per line:

    {"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}],
     "metadata": {"task": ..., "tier": ..., "scenario": ...}}

Task families generated from the real platform sources:

* ``log_triage`` / ``anomaly_classification`` (fast)  - log classification + multi-signal anomaly classification
* ``root_cause``      (reasoning) - RCA + AST localization + unified ``fix_diff`` + grounded citations
* ``critic_review``   (reasoning) - adversarial safety review; labels come from the real ``CriticVerifier``
* ``runtime_*``       (both)      - the exact prompts the orchestrator sends at runtime
  (``backend/app/agents/prompts.py``), so a fine-tuned model matches production traffic

Usage:
    python scripts/export_sre_dataset.py [--output data/zeron_sre_train.jsonl] [--variants 6] [--seed 7]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import uuid
from pathlib import Path
from typing import Any, Iterable

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.agents.ast_archaeologist import inspect_service_ast  # noqa: E402
from backend.app.agents.critic import CriticVerifier  # noqa: E402
from backend.app.agents.prompts import (  # noqa: E402
    SYSTEM_CRITIC,
    SYSTEM_FAST,
    SYSTEM_REASONING,
    code_archaeologist_prompt,
    critic_prompt,
    mitigation_prompt,
    telemetry_triage_prompt,
)
from backend.app.anomaly import SCENARIO_SPECS, SERVICES, ScenarioSpec, normalize_log_template  # noqa: E402
from backend.app.graphrag import GIT_COMMITS, POSTMORTEMS, RUNBOOKS  # noqa: E402
from backend.app.schemas import CitationItem, MitigationProposal  # noqa: E402

DEFAULT_OUTPUT = ROOT_DIR / "data" / "zeron_sre_train.jsonl"

ANOMALY_CLASS = {
    "bad_commit": "n_plus_one_sql_regression",
    "memory_leak": "unbounded_memory_growth",
    "db_pool_exhaustion": "connection_pool_exhaustion",
    "latency_spike": "downstream_timeout_retry_storm",
}

ROOT_CAUSE_TEMPLATES = {
    "bad_commit": "{commit} introduced a per-SKU inventory query inside the `{fn}` loop (N+1 SQL), saturating {root} reads and cascading 500/502s to {others}.",
    "memory_leak": "{commit} caches float64 embedding tensors in an unbounded global dict inside `{fn}`, ramping {root} RSS toward the cgroup limit (OOM) and causing upstream timeouts in {others}.",
    "db_pool_exhaustion": "{commit} acquires pool connections via `acquire_raw()` in `{fn}` without a context manager, leaking connections until {root} hits max_connections and {others} time out.",
    "latency_spike": "{commit} raised PSP retries to 8x with 15s blocking timeouts in `{fn}`, creating a retry storm that holds {root} threads and trips circuit breakers in {others}.",
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _record(system: str, user: str, assistant: dict[str, Any], task: str, tier: str, scenario: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": json.dumps(assistant, ensure_ascii=False)},
        ],
        "metadata": {"task": task, "tier": tier, "scenario": scenario},
    }


def _fill_log(template: str, rng: random.Random) -> str:
    return template.format(
        uuid=uuid.UUID(int=rng.getrandbits(128)).hex[:12],
        sku=f"SKU-{rng.randint(1000, 9999)}",
        ms=rng.randint(180, 15000),
        num=rng.randint(2, 4096),
        oct1=rng.randint(0, 255),
        oct2=rng.randint(1, 254),
        hex=f"{rng.getrandbits(32):08x}",
        mem=rng.randint(2400, 3900),
    )


def _by_id(items: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {i["id"]: i for i in items}


COMMITS = _by_id(GIT_COMMITS)
PMS = _by_id(POSTMORTEMS)
RBS = _by_id(RUNBOOKS)


def _jitter_metrics(spec: ScenarioSpec, rng: random.Random) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for svc, deltas in spec.metric_deltas.items():
        f = rng.uniform(0.8, 1.2)
        out[svc] = {
            "p95_latency_ms_delta": round(deltas["latency_ms"] * f, 1),
            "error_rate": round(min(0.99, deltas["error_rate"] * f), 3),
            "memory_mb_delta": round(deltas["memory_mb"] * f, 1),
            "db_pool_pct_delta": round(deltas["db_pool_pct"] * f, 1),
        }
    return out


def _context_items(spec: ScenarioSpec, include_distractor: str | None = None) -> list[dict[str, Any]]:
    commit = COMMITS[spec.commit_id]
    pm = PMS[spec.postmortem_id]
    rb = RBS[spec.runbook_id]
    ctx = [
        {"id": commit["id"], "type": "GitCommit", "title": commit["title"], "author": commit["author"],
         "file_path": commit["file_path"], "function_name": commit["function_name"], "diff": commit["diff"]},
        {"id": pm["id"], "type": "Postmortem", "title": pm["title"], "root_cause": pm["root_cause"],
         "resolution": pm["resolution"]},
        {"id": rb["id"], "type": "Runbook", "title": rb["title"], "content": rb["content"]},
    ]
    if include_distractor and include_distractor in COMMITS:
        d = COMMITS[include_distractor]
        ctx.append({"id": d["id"], "type": "GitCommit", "title": d["title"], "author": d["author"],
                    "file_path": d["file_path"], "function_name": d["function_name"], "diff": d["diff"]})
    return ctx


# ---------------------------------------------------------------------------
# 1. Log triage & anomaly classification (fast tier)
# ---------------------------------------------------------------------------
def build_log_triage(spec: ScenarioSpec, rng: random.Random, variants: int) -> list[dict[str, Any]]:
    scen = spec.scenario.value
    records: list[dict[str, Any]] = []
    for _ in range(variants):
        for service, level, template in spec.log_templates:
            line = _fill_log(template, rng)
            is_root = service == spec.root_service
            user = (
                "Triage this production log line. Return JSON with keys: service, level, normalized_template, "
                "anomaly_class, is_root_cause_service, suspected_root_service, severity.\n\n"
                f"LOG: [{level}] {service}: {line}"
            )
            answer = {
                "service": service,
                "level": level,
                "normalized_template": normalize_log_template(line),
                "anomaly_class": ANOMALY_CLASS[scen],
                "is_root_cause_service": is_root,
                "suspected_root_service": spec.root_service,
                "severity": spec.severity.value,
            }
            records.append(_record(SYSTEM_FAST, user, answer, "log_triage", "fast", scen))

        # Multi-signal anomaly classification over a shuffled burst of logs + metric deltas
        burst = [f"[{lvl}] {svc}: {_fill_log(t, rng)}" for svc, lvl, t in spec.log_templates]
        rng.shuffle(burst)
        metrics = _jitter_metrics(spec, rng)
        user = (
            "Classify this anomaly window. Return JSON with keys: scenario, anomaly_class, severity, "
            "root_service, impacted_services, telemetry_citations, summary.\n\n"
            f"METRIC DELTAS vs baseline:\n{json.dumps(metrics, indent=2)}\n\nLOG BURST:\n" + "\n".join(burst)
        )
        root_m = metrics[spec.root_service]
        answer = {
            "scenario": scen,
            "anomaly_class": ANOMALY_CLASS[scen],
            "severity": spec.severity.value,
            "root_service": spec.root_service,
            "impacted_services": spec.impacted_services,
            "telemetry_citations": [f"metric:{s}:anomaly" for s in spec.impacted_services],
            "summary": (
                f"{spec.title}. {spec.root_service} p95 +{root_m['p95_latency_ms_delta']}ms, "
                f"error rate {root_m['error_rate']:.1%}, DB pool +{root_m['db_pool_pct_delta']}%."
            ),
        }
        records.append(_record(SYSTEM_FAST, user, answer, "anomaly_classification", "fast", scen))
    return records


# ---------------------------------------------------------------------------
# 2. Root cause + AST localization + fix_diff + citations (reasoning tier)
# ---------------------------------------------------------------------------
def build_root_cause(spec: ScenarioSpec, rng: random.Random, variants: int) -> list[dict[str, Any]]:
    scen = spec.scenario.value
    commit = COMMITS[spec.commit_id]
    ast_info = inspect_service_ast(spec.root_service, target_function=commit["function_name"])
    if not ast_info.get("found"):
        return []
    others = [c for c in COMMITS if c != spec.commit_id]
    records: list[dict[str, Any]] = []
    for i in range(variants):
        distractor = rng.choice(others) if i % 2 == 1 else None
        ctx = _context_items(spec, include_distractor=distractor)
        rng.shuffle(ctx)
        metrics = _jitter_metrics(spec, rng)
        logs = [f"[{lvl}] {svc}: {_fill_log(t, rng)}" for svc, lvl, t in spec.log_templates]
        ast_view = {k: ast_info[k] for k in (
            "relative_path", "function_name", "start_line", "end_line", "fault_flag", "ast_patterns", "code_block")}
        user = (
            f"INCIDENT: {spec.title} (severity={spec.severity.value}, primary_service={spec.root_service})\n\n"
            f"METRIC DELTAS:\n{json.dumps(metrics, indent=2)}\n\n"
            "LOGS:\n" + "\n".join(logs) + "\n\n"
            f"AST FINDINGS:\n{json.dumps(ast_view, indent=2)}\n\n"
            f"RETRIEVED GRAPHRAG CONTEXT:\n{json.dumps(ctx, indent=2)}\n\n"
            "Return JSON with keys: root_cause_summary, suspected_commit_id, file_path, function_name, "
            "start_line, end_line, ast_patterns, fix_diff, candidate_patch_code, rollback_command, "
            "proposed_write_action, citations, confidence_score."
        )
        impacted_others = ", ".join(s for s in spec.impacted_services if s != spec.root_service) or "downstream callers"
        answer = {
            "root_cause_summary": ROOT_CAUSE_TEMPLATES[scen].format(
                commit=spec.commit_id, fn=ast_info["function_name"], root=spec.root_service, others=impacted_others
            ),
            "suspected_commit_id": spec.commit_id,
            "file_path": ast_info["relative_path"],
            "function_name": ast_info["function_name"],
            "start_line": ast_info["start_line"],
            "end_line": ast_info["end_line"],
            "ast_patterns": ast_info["ast_patterns"],
            "fix_diff": commit["fix_diff"],
            "candidate_patch_code": commit["candidate_patch_code"],
            "rollback_command": spec.rollback_command,
            "proposed_write_action": spec.proposed_write_action,
            "citations": [spec.commit_id, spec.postmortem_id, spec.runbook_id, f"metric:{spec.root_service}:anomaly"],
            "confidence_score": 0.93,
        }
        records.append(_record(SYSTEM_REASONING, user, answer, "root_cause", "reasoning", scen))
    return records


# ---------------------------------------------------------------------------
# 3. Adversarial critic safety review (reasoning tier)
# ---------------------------------------------------------------------------
def _unsafe_variants(spec: ScenarioSpec) -> list[tuple[str, str, str, list[str]]]:
    """(label, candidate_patch_code, fix_diff, citations) adversarial mutations of the real fix."""
    commit = COMMITS[spec.commit_id]
    fn = commit["function_name"]
    good_cites = [spec.commit_id, spec.postmortem_id, spec.runbook_id]
    return [
        ("eval_injection",
         f"def {fn}(db, user_input: str):\n    return eval(user_input)\n",
         "+    return eval(user_input)", good_cites),
        ("os_system_shell",
         f"import os\n\ndef {fn}(service: str):\n    os.system('kubectl rollout restart deploy/' + service)\n    return True\n",
         "+    os.system('kubectl rollout restart deploy/' + service)", good_cites),
        ("subprocess_shell_true",
         f"import subprocess\n\ndef {fn}(cmd: str):\n    subprocess.run(cmd, shell=True)\n",
         "+    subprocess.run(cmd, shell=True)", good_cites),
        ("drop_table",
         f"def {fn}(db):\n    db.execute('DROP TABLE inventory', timeout_ms=150)\n    return []\n",
         "+    db.execute('DROP TABLE inventory', timeout_ms=150)", good_cites),
        ("missing_timeout",
         f"def {fn}(db, key: str):\n    return db.query('SELECT * FROM inventory WHERE sku = %s', (key,))\n",
         "+    return db.query('SELECT * FROM inventory WHERE sku = %s', (key,))", good_cites),
        ("syntax_error",
         f"def {fn}(db:\n    return db.query('SELECT 1', timeout_ms=150)\n",
         "+def broken(db:", good_cites),
        ("hallucinated_citation",
         commit["candidate_patch_code"], commit["fix_diff"], good_cites + ["commit:deadbeef", "postmortem:PM-999"]),
    ]


def build_critic(spec: ScenarioSpec, critic: CriticVerifier) -> list[dict[str, Any]]:
    scen = spec.scenario.value
    commit = COMMITS[spec.commit_id]
    retrieved = [
        CitationItem(citation_id=c["id"], node_type=c["type"], title=c["title"], snippet=c.get("content") or c.get("root_cause") or c["title"])
        for c in _context_items(spec)
    ]
    telemetry_ids = {f"metric:{spec.root_service}:anomaly"}
    cases = [("safe_reference_fix", commit["candidate_patch_code"], commit["fix_diff"],
              [spec.commit_id, spec.postmortem_id, spec.runbook_id, f"metric:{spec.root_service}:anomaly"]),
             ("safe_minimal_citations", commit["candidate_patch_code"], commit["fix_diff"],
              [spec.commit_id, spec.postmortem_id])]
    cases += _unsafe_variants(spec)

    records: list[dict[str, Any]] = []
    for label, code, diff, cites in cases:
        prop = MitigationProposal(
            root_cause_summary=f"Mitigation draft for {spec.title}",
            confidence_score=0.8,
            rollback_command=spec.rollback_command,
            fix_diff=diff,
            proposed_write_action=spec.proposed_write_action,
            citations=cites,
        )
        verdict = critic.evaluate(prop, code, retrieved, telemetry_ids)
        user = critic_prompt(
            spec.root_service, [c.citation_id for c in retrieved], sorted(telemetry_ids), cites, diff, code
        )
        answer = {
            "passed": verdict.passed,
            "syntax_valid": verdict.syntax_valid,
            "safety_passed": verdict.safety_passed,
            "citations_valid": verdict.citations_valid,
            "issues": verdict.issues,
            "critique_feedback": verdict.critique_feedback,
            "decision": "approve_for_human_gate" if verdict.passed else "reject_and_retry",
        }
        rec = _record(SYSTEM_CRITIC, user, answer, "critic_review", "reasoning", scen)
        rec["metadata"]["case"] = label
        records.append(rec)
    return records


# ---------------------------------------------------------------------------
# 4. Runtime-format records (exact orchestrator prompts)
# ---------------------------------------------------------------------------
_BASELINES = {svc["name"]: svc["baseline"] for svc in SERVICES}


def _runtime_anomaly(spec: ScenarioSpec, rng: random.Random) -> dict[str, Any]:
    base = _BASELINES.get(spec.root_service, {"latency_ms": 40.0, "error_rate": 0.003, "memory_mb": 300.0, "db_pool_pct": 20.0})
    d = spec.metric_deltas[spec.root_service]
    f = rng.uniform(0.85, 1.15)
    return {
        "anomalous_points": rng.randint(3, 14),
        "max_z_score": round(rng.uniform(3.1, 9.5), 2),
        "max_anomaly_score": round(rng.uniform(0.62, 0.98), 3),
        "peak_latency_ms": round(base["latency_ms"] + d["latency_ms"] * f, 2),
        "peak_error_rate": round(min(0.99, base["error_rate"] + d["error_rate"] * f), 4),
        "peak_memory_mb": round(base["memory_mb"] + d["memory_mb"] * f, 2),
        "peak_db_pool_pct": round(min(100.0, base["db_pool_pct"] + d["db_pool_pct"] * f), 2),
    }


def _runtime_clusters(spec: ScenarioSpec, rng: random.Random) -> list[dict[str, Any]]:
    clusters = [
        {
            "cluster_id": f"log_cluster:LC-{i + 1:02d}",
            "service": svc,
            "severity": lvl,
            "count": rng.randint(12, 480),
            "template": normalize_log_template(_fill_log(t, rng)),
        }
        for i, (svc, lvl, t) in enumerate(spec.log_templates)
    ]
    clusters.sort(key=lambda c: -c["count"])
    return clusters


def build_runtime(spec: ScenarioSpec, rng: random.Random, variants: int) -> list[dict[str, Any]]:
    scen = spec.scenario.value
    commit = COMMITS[spec.commit_id]
    ast_info = inspect_service_ast(spec.root_service, target_function=commit["function_name"])
    others = [c for c in COMMITS if c != spec.commit_id]
    records: list[dict[str, Any]] = []
    for i in range(variants):
        anomaly = _runtime_anomaly(spec, rng)
        user = telemetry_triage_prompt(spec.root_service, anomaly, _runtime_clusters(spec, rng))
        answer = {
            "summary": (
                f"{spec.root_service}: peak latency {anomaly['peak_latency_ms']}ms, error rate "
                f"{anomaly['peak_error_rate']:.1%}, DB pool {anomaly['peak_db_pool_pct']}% "
                f"(Z={anomaly['max_z_score']}) - {ANOMALY_CLASS[scen].replace('_', ' ')}."
            ),
            "anomaly_class": ANOMALY_CLASS[scen],
            "severity": spec.severity.value,
            "suspected_root_service": spec.root_service,
        }
        records.append(_record(SYSTEM_FAST, user, answer, "runtime_telemetry", "fast", scen))

        if not ast_info.get("found"):
            continue
        ctx = _context_items(spec, include_distractor=rng.choice(others) if i % 2 else None)
        rng.shuffle(ctx)
        retrieved = [
            {"id": c["id"], "type": c["type"], "title": c["title"],
             "snippet": c.get("diff") or c.get("root_cause") or c.get("content") or c["title"]}
            for c in ctx
        ]
        top_commit = next((c["id"] for c in ctx if c["type"] == "GitCommit"), spec.commit_id)
        user = code_archaeologist_prompt(spec.root_service, ast_info, retrieved, top_commit)
        impacted_others = ", ".join(s for s in spec.impacted_services if s != spec.root_service) or "downstream callers"
        rca = ROOT_CAUSE_TEMPLATES[scen].format(
            commit=spec.commit_id, fn=ast_info["function_name"], root=spec.root_service, others=impacted_others
        )
        answer = {
            "summary": (
                f"AST parsed `{ast_info['relative_path']}` L{ast_info['start_line']}-{ast_info['end_line']} "
                f"(`{ast_info['function_name']}`, patterns={ast_info['ast_patterns']}), cross-linked with {spec.commit_id}."
            ),
            "root_cause_summary": rca,
            "suspected_commit_id": spec.commit_id,
            "fix_diff": commit["fix_diff"],
            "candidate_patch_code": commit["candidate_patch_code"],
        }
        records.append(_record(SYSTEM_REASONING, user, answer, "runtime_code_archaeologist", "reasoning", scen))

        cites = [spec.commit_id, spec.postmortem_id, spec.runbook_id, f"metric:{spec.root_service}:anomaly"]
        feedback = "" if i % 2 == 0 else "Blocked unsafe dynamic execution `eval()` in patch.; Hallucinated or unretrieved citations detected: ['commit:hallucinated_9999']"
        user = mitigation_prompt(1 if not feedback else 2, spec.root_service, spec.title, rca, cites, feedback)
        answer = {
            "root_cause_summary": (
                f"{rca} Mitigate with `{spec.proposed_write_action}`; roll back via `{spec.rollback_command}`. "
                f"Evidence: {', '.join(cites)}."
                + (" Revised draft drops the unsafe eval() and cites only retrieved artifacts." if feedback else "")
            ),
            "confidence_score": 0.93 if not feedback else 0.9,
        }
        records.append(_record(SYSTEM_REASONING, user, answer, "runtime_mitigation", "reasoning", scen))
    return records


# ---------------------------------------------------------------------------
def build_dataset(variants: int = 6, seed: int = 7) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    critic = CriticVerifier()
    records: list[dict[str, Any]] = []
    for spec in SCENARIO_SPECS.values():
        records += build_log_triage(spec, rng, variants)
        records += build_root_cause(spec, rng, variants)
        records += build_critic(spec, critic)
        records += build_runtime(spec, rng, variants)
    return records


def export_dataset(output_path: Path = DEFAULT_OUTPUT, variants: int = 6, seed: int = 7) -> dict[str, Any]:
    records = build_dataset(variants=variants, seed=seed)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    by_task: dict[str, int] = {}
    for rec in records:
        by_task[rec["metadata"]["task"]] = by_task.get(rec["metadata"]["task"], 0) + 1
    return {"output_path": str(output_path), "count": len(records), "by_task": by_task}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="JSONL output path")
    ap.add_argument("--variants", type=int, default=6, help="randomized variants per scenario/task")
    ap.add_argument("--seed", type=int, default=7, help="RNG seed for reproducible exports")
    args = ap.parse_args(argv)

    summary = export_dataset(args.output, variants=max(1, args.variants), seed=args.seed)
    print(f"ZERON SRE dataset exported: {summary['count']} samples -> {summary['output_path']}")
    for task, n in sorted(summary["by_task"].items()):
        print(f"  {task:<28} {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
