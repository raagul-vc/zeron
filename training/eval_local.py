"""Evaluate the fine-tuned ZERON model vs. its base model on the held-out split.

Metrics per task family:
  * json_valid      - reply parses to a JSON object (what the orchestrator needs)
  * key_field       - the decisive field matches (service / root service / commit / critic verdict / ...)
  * patch_safe      - (root-cause tasks) model-drafted patch passes ZERON's real CriticVerifier
  * exact_patch     - (root-cause tasks) patch matches the reference fix exactly

Usage:
    python training/eval_local.py                  # fine-tuned + base comparison
    python training/eval_local.py --skip-base
Writes training/outputs/zeron-sre-lora/eval_report.json (+ eval_samples.jsonl).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
for p in (ROOT_DIR, ROOT_DIR / "training"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from backend.app.agents.critic import CriticVerifier  # noqa: E402
from backend.app.agents.orchestrator import parse_llm_json  # noqa: E402
from backend.app.schemas import CitationItem, MitigationProposal  # noqa: E402
from zeron_infer import DEFAULT_ADAPTER, ZeronModel  # noqa: E402

KEY_FIELDS = {
    "log_triage": "anomaly_class",
    "anomaly_classification": "root_service",
    "root_cause": "suspected_commit_id",
    "critic_review": "passed",
    "runtime_telemetry": "suspected_root_service",
    "runtime_code_archaeologist": "suspected_commit_id",
    "runtime_mitigation": None,
    # real-data tasks (scripts/ingest_real_datasets.py)
    "real_log_triage": "event_template",
    "real_log_burst_summary": "cluster_count",
    "real_anomaly_window": "is_anomalous",
    "real_bug_localization_fix": "file_path",
    "real_critic_review": "passed",
}
PATCH_TASKS = {"root_cause", "runtime_code_archaeologist"}
DIFF_TASKS = {"real_bug_localization_fix"}


def _diff_parses(diff: Any) -> bool:
    """Added lines of a unified diff, dedented, are valid Python (ast.parse)."""
    import ast
    import textwrap

    if not isinstance(diff, str) or "+" not in diff:
        return False
    added = [ln[1:] for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    try:
        ast.parse(textwrap.dedent("\n".join(added)))
        return True
    except SyntaxError:
        return False


def _patch_safe(pred: dict[str, Any], target: dict[str, Any]) -> bool:
    code = pred.get("candidate_patch_code")
    if not isinstance(code, str) or not code.strip():
        return False
    cid = target.get("suspected_commit_id") or "commit:none"
    prop = MitigationProposal(
        root_cause_summary="eval",
        confidence_score=0.9,
        rollback_command="echo ok",
        fix_diff=pred.get("fix_diff") if isinstance(pred.get("fix_diff"), str) else "",
        proposed_write_action="eval",
        citations=[cid],
    )
    ctx = [CitationItem(citation_id=cid, node_type="GitCommit", title="t", snippet="s")]
    return CriticVerifier().evaluate(prop, code, ctx, set()).passed


def score(model: ZeronModel, records: list[dict[str, Any]], label: str, samples_out=None) -> dict[str, Any]:
    stats: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    total_tokens = 0
    total_secs = 0.0
    for i, rec in enumerate(records, 1):
        task = rec["metadata"]["task"]
        target = json.loads(rec["messages"][-1]["content"])
        res = model.chat(rec["messages"][:-1])
        total_tokens += res["completion_tokens"]
        total_secs += res["seconds"]
        pred = parse_llm_json(res["text"])
        s = stats[task]
        s["n"] += 1
        s["json_valid"] += pred is not None
        key = KEY_FIELDS.get(task)
        if pred is not None:
            if key is None:
                s["key_field"] += bool(isinstance(pred.get("root_cause_summary"), str) and len(pred["root_cause_summary"]) > 30)
            else:
                s["key_field"] += pred.get(key) == target.get(key)
            if task in DIFF_TASKS:
                s["diff_ast_ok"] += _diff_parses(pred.get("fix_diff"))
                s["function_match"] += pred.get("function_name") == target.get("function_name")
            if task in PATCH_TASKS:
                s["patch_safe"] += _patch_safe(pred, target)
                s["exact_patch"] += (pred.get("candidate_patch_code") or "").strip() == target["candidate_patch_code"].strip()
        if samples_out is not None:
            samples_out.write(json.dumps({
                "model": label, "task": task, "scenario": rec["metadata"]["scenario"],
                "json_valid": pred is not None, "reply": res["text"][:4000],
            }, ensure_ascii=False) + "\n")
        print(f"  [{label}] {i}/{len(records)} {task:<28} json={'Y' if pred is not None else 'N'} "
              f"{res['completion_tokens']}tok {res['seconds']}s", flush=True)

    by_task = {}
    agg = defaultdict(float)
    for task, s in sorted(stats.items()):
        n = s["n"]
        row = {"n": int(n), "json_valid_pct": round(100 * s["json_valid"] / n, 1), "key_field_pct": round(100 * s["key_field"] / n, 1)}
        if task in DIFF_TASKS:
            row["diff_ast_parse_pct"] = round(100 * s["diff_ast_ok"] / n, 1)
            row["function_match_pct"] = round(100 * s["function_match"] / n, 1)
        if task in PATCH_TASKS:
            row["patch_safe_pct"] = round(100 * s["patch_safe"] / n, 1)
            row["exact_patch_pct"] = round(100 * s["exact_patch"] / n, 1)
        by_task[task] = row
        for k in ("n", "json_valid", "key_field"):
            agg[k] += s[k]
    return {
        "by_task": by_task,
        "overall": {
            "n": int(agg["n"]),
            "json_valid_pct": round(100 * agg["json_valid"] / agg["n"], 1),
            "key_field_pct": round(100 * agg["key_field"] / agg["n"], 1),
            "tokens_per_sec": round(total_tokens / total_secs, 1) if total_secs else 0.0,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    ap.add_argument("--precision", default="4bit", choices=["4bit", "fp16"])
    ap.add_argument("--skip-base", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--per-task", type=int, default=0, help="evaluate at most N samples per task family")
    args = ap.parse_args()

    meta = json.loads((args.adapter / "train_meta.json").read_text(encoding="utf-8"))
    base = meta["base_model"]
    with (args.adapter / "val.jsonl").open(encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    if args.per_task:
        seen: dict[str, int] = defaultdict(int)
        kept = []
        for r in records:
            t = r["metadata"]["task"]
            if seen[t] < args.per_task:
                seen[t] += 1
                kept.append(r)
        records = kept
    if args.limit:
        records = records[: args.limit]

    report: dict[str, Any] = {"base_model": base, "adapter": str(args.adapter.relative_to(ROOT_DIR)), "val_samples": len(records)}
    t0 = time.time()
    with (args.adapter / "eval_samples.jsonl").open("w", encoding="utf-8", newline="\n") as samples:
        tuned = ZeronModel(base, args.adapter, precision=args.precision)
        report["fine_tuned"] = score(tuned, records, "fine-tuned", samples)
        del tuned
        if not args.skip_base:
            import torch

            torch.cuda.empty_cache()
            base_model = ZeronModel(base, None, precision=args.precision)
            report["base"] = score(base_model, records, "base", samples)
    report["eval_runtime_sec"] = round(time.time() - t0, 1)

    out = args.adapter / "eval_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + "=" * 78)
    for label in ("fine_tuned", "base"):
        if label in report:
            o = report[label]["overall"]
            print(f"{label:<11} json_valid={o['json_valid_pct']:>5}%  key_field={o['key_field_pct']:>5}%  {o['tokens_per_sec']} tok/s")
    print("=" * 78)
    for task, row in report["fine_tuned"]["by_task"].items():
        b = report.get("base", {}).get("by_task", {}).get(task, {})
        extra = f"  patch_safe={row['patch_safe_pct']}% exact={row['exact_patch_pct']}%" if "patch_safe_pct" in row else ""
        print(f"{task:<28} n={row['n']:<3} json={row['json_valid_pct']:>5}% key={row['key_field_pct']:>5}%"
              f"{extra}   (base key={b.get('key_field_pct', '-')}%)")
    print(f"report -> {out}")


if __name__ == "__main__":
    main()
