"""Configuration management for ZERON."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


ROOT_DIR = Path(__file__).resolve().parents[2]
_load_dotenv(ROOT_DIR / ".env")


@dataclass
class Settings:
    env: str
    openai_api_key: str
    anthropic_api_key: str
    fast_tier_model: str
    reasoning_tier_model: str
    openai_reasoning_model: str
    data_dir: Path
    db_path: Path
    graph_path: Path
    frontend_dist_dir: Path
    telemetry_interval_seconds: float
    anomaly_z_threshold: float
    # Local / Colab / Ollama OpenAI-compatible endpoint (optional; takes priority over cloud keys)
    local_llm_base_url: str = ""
    local_llm_api_key: str = "ollama"
    local_fast_model: str = "zeron-sre-fast"
    local_reasoning_model: str = "zeron-sre-reasoning"
    local_llm_timeout_seconds: float = 180.0
    # Optional pre-trained artifacts (see scripts/train_ml_models.py / notebooks/). None = live models only;
    # get_settings() points them at models/ so tests that build Settings directly stay deterministic.
    anomaly_model_path: Optional[Path] = None
    graph_embeddings_path: Optional[Path] = None
    # Real public datasets cached by scripts/ingest_real_datasets.py (None -> <repo>/data/datasets)
    datasets_dir: Optional[Path] = None
    # Recorded real-data benchmark served when the datasets are not downloaded (cloud deploys)
    published_benchmarks_path: Optional[Path] = None

    @property
    def llm_mode(self) -> str:
        if self.local_llm_base_url:
            return "local_ollama"
        if self.openai_api_key or self.anthropic_api_key:
            return "live"
        return "deterministic_offline"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.graph_path.parent.mkdir(parents=True, exist_ok=True)


def _optional_path(env_key: str, default: Path) -> Optional[Path]:
    """Env override; "off"/"none" disables the artifact."""
    raw = os.getenv(env_key, "").strip()
    if raw.lower() in {"off", "none", "0", "false"}:
        return None
    return Path(raw) if raw else default


def get_settings() -> Settings:
    data_dir = Path(os.getenv("ZERON_DATA_DIR", str(ROOT_DIR / "data")))
    s = Settings(
        env=os.getenv("ZERON_ENV", "development"),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
        fast_tier_model=os.getenv("FAST_TIER_MODEL", "gpt-4o-mini"),
        reasoning_tier_model=os.getenv("REASONING_TIER_MODEL", "claude-3-5-sonnet-20241022"),
        openai_reasoning_model=os.getenv("OPENAI_REASONING_MODEL", "gpt-4o"),
        data_dir=data_dir,
        db_path=Path(os.getenv("ZERON_DB_PATH", str(data_dir / "zeron.db"))),
        graph_path=Path(os.getenv("ZERON_GRAPH_PATH", str(data_dir / "knowledge_graph.json"))),
        frontend_dist_dir=Path(
            os.getenv("ZERON_FRONTEND_DIST", str(ROOT_DIR / "frontend" / "dist"))
        ),
        telemetry_interval_seconds=float(os.getenv("TELEMETRY_INTERVAL_SECONDS", "2.0")),
        anomaly_z_threshold=float(os.getenv("ANOMALY_Z_THRESHOLD", "2.7")),
        local_llm_base_url=os.getenv("LOCAL_LLM_BASE_URL", "").strip().rstrip("/"),
        local_llm_api_key=os.getenv("LOCAL_LLM_API_KEY", "ollama") or "ollama",
        local_fast_model=os.getenv("LOCAL_FAST_MODEL", "zeron-sre-fast") or "zeron-sre-fast",
        local_reasoning_model=os.getenv("LOCAL_REASONING_MODEL", "zeron-sre-reasoning") or "zeron-sre-reasoning",
        local_llm_timeout_seconds=float(os.getenv("LOCAL_LLM_TIMEOUT_SECONDS", "180") or 180),
        anomaly_model_path=_optional_path("ZERON_ANOMALY_MODEL", ROOT_DIR / "models" / "anomaly_iforest.joblib"),
        graph_embeddings_path=_optional_path("ZERON_GRAPH_EMBEDDINGS", ROOT_DIR / "models" / "graph_embeddings.npz"),
        datasets_dir=Path(os.getenv("ZERON_DATASETS_DIR", str(ROOT_DIR / "data" / "datasets"))),
        published_benchmarks_path=_optional_path(
            "ZERON_PUBLISHED_BENCHMARKS", ROOT_DIR / "models" / "real_benchmarks_published.json"
        ),
    )
    s.ensure_dirs()
    return s
