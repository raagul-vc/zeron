"""Standalone CLI runner for ZERON's 4-scenario benchmark evaluation suite."""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import get_settings  # noqa: E402
from backend.app.db import Database  # noqa: E402
from backend.app.evals.runner import run_benchmark_eval  # noqa: E402


async def _main() -> None:
    settings = get_settings()
    with tempfile.TemporaryDirectory(prefix="zeron_cli_eval_") as tmpdir:
        tmp_db = Database(Path(tmpdir) / "cli_eval.db")
        result = await run_benchmark_eval(live_db=tmp_db, base_settings=settings)

    print(f"\nZERON Benchmark Eval: {result.eval_id}")
    print("-" * 72)
    print(f"Root-Cause Accuracy      : {result.root_cause_accuracy_pct:.1f}%")
    print(f"Citation Faithfulness    : {result.citation_faithfulness_pct:.1f}%")
    print(f"Citation Precision       : {result.citation_precision_pct:.1f}%")
    print(f"Patch Syntax/Safety Pass : {result.patch_syntax_safety_pass_rate_pct:.1f}%")
    print(f"Mean Time to Diagnose    : {result.avg_mttd_ms:.2f} ms")
    print(f"Model Router Savings     : {result.model_router_cost_savings_pct:.2f}%")
    print("-" * 72)
    for sc in result.scenario_results:
        status = "PASS" if (sc.root_cause_correct and sc.critic_passed and sc.patch_syntax_safe) else "FAIL"
        print(
            f"[{status}] {sc.scenario:<20} | root={sc.predicted_root_service:<22} | "
            f"commit={sc.predicted_commit_id} | mttd={sc.mttd_ms:.1f}ms"
        )


if __name__ == "__main__":
    asyncio.run(_main())
