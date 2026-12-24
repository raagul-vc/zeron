"""Shared pytest configuration."""

from __future__ import annotations

import pytest

from backend.app.evals import real_benchmarks as rb
from backend.app.evals import runner


@pytest.fixture(autouse=True)
def _hermetic_real_dataset_benchmarks(monkeypatch, tmp_path_factory):
    """POST /api/llmops/run-eval benchmarks NAB + Loghub. In tests, always use the deterministic
    fixtures from an empty directory (never the developer's downloaded data) and the fast
    Z-score-only NAB variant, so the suite stays hermetic and quick."""
    empty = tmp_path_factory.mktemp("datasets")

    def fast(_datasets_dir=None, _pretrained_path=None, **_kwargs):
        return {
            "generated_at": "test",
            "nab": rb.benchmark_nab(empty, None, variants=("zscore_only",)),
            "loghub": rb.benchmark_loghub(empty),
        }

    monkeypatch.setattr(runner, "run_real_benchmarks", fast)
