"""Shared agent prompts.

The orchestrator (runtime) and ``scripts/export_sre_dataset.py`` (fine-tuning data) both build prompts
from these functions, so a model fine-tuned on the exported dataset sees exactly the prompt format
it will receive in production.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Optional

DEFAULT_SYSTEM = "You are ZERON, an autonomous SRE AI agent."

SYSTEM_FAST = (
    "You are ZERON-SRE (fast tier), an autonomous SRE triage agent. Classify logs and telemetry "
    "into the correct service, severity and anomaly class. Respond with a single JSON object only."
)
SYSTEM_REASONING = (
    "You are ZERON-SRE (reasoning tier), an autonomous SRE root-cause agent. Correlate telemetry, "
    "AST code findings and retrieved GraphRAG context (commits, postmortems, runbooks). Cite only IDs "
    "present in the provided context, propose a minimal safe unified diff with explicit timeouts, and "
    "respond with a single JSON object only."
)
SYSTEM_CRITIC = (
    "You are ZERON-SRE Critic Verifier, an adversarial safety reviewer. Reject patches that use "
    "eval/exec, os.system, subprocess shell=True, destructive SQL (DROP/TRUNCATE/unbounded DELETE), "
    "DB/HTTP calls without an explicit timeout, invalid Python syntax, or citations not present in the "
    "retrieved context. Respond with a single JSON object only."
)

AST_VIEW_KEYS = ("relative_path", "function_name", "start_line", "end_line", "fault_flag", "ast_patterns", "code_block")


def _dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, default=str)


def telemetry_triage_prompt(service: str, anomaly_summary: dict[str, Any], clusters: Iterable[dict[str, Any]]) -> str:
    cluster_view = [
        {k: c.get(k) for k in ("cluster_id", "service", "severity", "count", "template")} for c in clusters
    ]
    return (
        f"Triage telemetry for {service}.\n\n"
        f"ANOMALY SUMMARY:\n{_dumps(anomaly_summary)}\n\n"
        f"TOP LOG CLUSTERS:\n{_dumps(cluster_view)}\n\n"
        "Return JSON with keys: summary, anomaly_class, severity, suspected_root_service."
    )


def code_archaeologist_prompt(
    service: str,
    ast_info: dict[str, Any],
    retrieved: Iterable[dict[str, Any]],
    candidate_commit_id: Optional[str],
) -> str:
    ast_view = {k: ast_info.get(k) for k in AST_VIEW_KEYS}
    return (
        f"Correlate AST findings with GraphRAG context for {service} "
        f"(top retrieved commit: {candidate_commit_id or 'none'}).\n\n"
        f"AST FINDINGS:\n{_dumps(ast_view)}\n\n"
        f"RETRIEVED GRAPHRAG CONTEXT:\n{_dumps(list(retrieved))}\n\n"
        "Return JSON with keys: summary, root_cause_summary, suspected_commit_id, fix_diff, candidate_patch_code."
    )


def mitigation_prompt(
    attempt: int,
    service: str,
    title: str,
    root_cause_hint: str,
    citations: list[str],
    feedback: str,
) -> str:
    return (
        f"Attempt {attempt} mitigation for {service}: {title}.\n\n"
        f"ROOT-CAUSE EVIDENCE: {root_cause_hint}\n"
        f"GROUNDED CITATIONS: {citations}\n"
        f"CRITIC FEEDBACK FROM PREVIOUS ATTEMPT: {feedback or 'none'}\n\n"
        "Return JSON with keys: root_cause_summary, confidence_score."
    )


def critic_prompt(
    service: str,
    retrieved_ids: list[str],
    telemetry_ids: list[str],
    citations: list[str],
    fix_diff: str,
    candidate_code: str,
) -> str:
    code = candidate_code if candidate_code.endswith("\n") else candidate_code + "\n"
    return (
        f"Review this mitigation for {service} before the human approval gate.\n\n"
        f"RETRIEVED CONTEXT IDS: {retrieved_ids}\n"
        f"VERIFIED TELEMETRY IDS: {sorted(telemetry_ids)}\n"
        f"PROPOSED CITATIONS: {citations}\n\n"
        f"FIX DIFF:\n{fix_diff}\n\nCANDIDATE PATCH CODE:\n```python\n{code}```\n\n"
        "Return JSON with keys: passed, syntax_valid, safety_passed, citations_valid, issues, critique_feedback, decision."
    )
