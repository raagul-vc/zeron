"""Pydantic v2 schemas for ZERON enterprise AI SRE platform."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ChaosScenario(str, Enum):
    BAD_COMMIT = "bad_commit"
    MEMORY_LEAK = "memory_leak"
    DB_POOL_EXHAUSTION = "db_pool_exhaustion"
    LATENCY_SPIKE = "latency_spike"


class IncidentStatus(str, Enum):
    DETECTING = "detecting"
    INVESTIGATING = "investigating"
    AWAITING_APPROVAL = "awaiting_approval"
    HEALED = "healed"


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"


class MetricPoint(BaseModel):
    timestamp: str
    service: str
    latency_ms: float
    error_rate: float
    memory_mb: float
    db_pool_pct: float
    is_anomaly: bool = False
    anomaly_score: float = 0.0
    z_score: float = 0.0


class LogCluster(BaseModel):
    cluster_id: str
    template: str
    count: int
    severity: str
    sample_message: str
    service: str
    relevance: float


class LogCompressionSummary(BaseModel):
    raw_log_count: int
    compressed_cluster_count: int
    compression_ratio: float
    clusters: list[LogCluster] = Field(default_factory=list)


class CitationItem(BaseModel):
    citation_id: str
    node_type: str
    title: str
    snippet: str
    service: Optional[str] = None
    score: float = 0.0
    rrf_score: float = 0.0
    vector_score: float = 0.0
    semantic_score: float = 0.0
    bm25_score: float = 0.0
    graph_score: float = 0.0
    graph_hops: int = 99
    hop_distance: int = 99
    metadata: dict[str, Any] = Field(default_factory=dict)


class GuardrailEvent(BaseModel):
    event_id: str
    incident_id: str
    action_name: str
    status: Literal[
        "write_action_blocked",
        "approved_executed",
        "citation_verified",
        "citation_warning",
        "critic_rejected",
        "critic_approved",
    ]
    reason: str
    timestamp: str
    actor: str = "guardrail_gate"


class AgentStepTrace(BaseModel):
    node: str
    status: Literal["started", "completed", "blocked", "retried"]
    summary: str
    model_tier: str = "system"
    model_name: str = "zeron-engine"
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    timestamp: str = Field(default_factory=utc_now_iso)
    payload: dict[str, Any] = Field(default_factory=dict)


class MitigationProposal(BaseModel):
    root_cause_summary: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    affected_services: list[str] = Field(default_factory=list)
    blast_radius_services: list[str] = Field(default_factory=list)
    suspected_commit_id: Optional[str] = None
    suspected_file: Optional[str] = None
    suspected_function: Optional[str] = None
    rollback_command: str
    fix_diff: str
    proposed_write_action: str
    citations: list[str] = Field(default_factory=list)


class IncidentRecord(BaseModel):
    id: str
    title: str
    scenario: str
    primary_service: str
    impacted_services: list[str] = Field(default_factory=list)
    status: IncidentStatus
    severity: Severity
    created_at: str
    updated_at: str
    diagnosed_at: Optional[str] = None
    healed_at: Optional[str] = None
    mttd_seconds: Optional[float] = None
    mttr_seconds: Optional[float] = None
    anomaly_summary: dict[str, Any] = Field(default_factory=dict)
    log_compression: Optional[LogCompressionSummary] = None
    telemetry_findings: dict[str, Any] = Field(default_factory=dict)
    code_findings: dict[str, Any] = Field(default_factory=dict)
    critic_report: dict[str, Any] = Field(default_factory=dict)
    mitigation: Optional[MitigationProposal] = None
    retrieved_context: list[CitationItem] = Field(default_factory=list)
    guardrail_events: list[GuardrailEvent] = Field(default_factory=list)
    agent_trace: list[AgentStepTrace] = Field(default_factory=list)
    eval_scores: dict[str, float] = Field(default_factory=dict)
    remediation_result: dict[str, Any] = Field(default_factory=dict)
    learned_postmortem_id: Optional[str] = None


class ChaosInjectRequest(BaseModel):
    scenario: ChaosScenario
    intensity: float = Field(default=1.0, ge=0.3, le=2.5)
    auto_investigate: bool = True
    # When true, return immediately with the incident id and run the agent pipeline in the
    # background; progress streams over GET /api/incidents/{id}/stream.
    background: bool = False


class ModelPlaygroundRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)
    tier: Literal["fast", "reasoning", "critic"] = "fast"
    max_tokens: int = Field(default=700, ge=16, le=2048)


class ChaosInjectResponse(BaseModel):
    status: str
    scenario: ChaosScenario
    target_service: str
    impacted_services: list[str]
    incident_id: Optional[str] = None
    message: str


class ApproveIncidentRequest(BaseModel):
    approved_by: str = "oncall-sre@zeron.ai"
    notes: str = "Approved via ZERON War-Room HITL gate"


class ApproveIncidentResponse(BaseModel):
    incident_id: str
    status: IncidentStatus
    mttd_seconds: Optional[float] = None
    mttr_seconds: Optional[float] = None
    learned_postmortem_id: str
    resolved_faults: list[str]
    remediation_applied: dict[str, Any] = Field(default_factory=dict)
    message: str


class GraphNode(BaseModel):
    id: str
    label: str
    node_type: str
    service: Optional[str] = None
    blast_status: Literal["root", "impacted", "healthy"] = "healthy"
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    source: str
    target: str
    relation: str
    in_blast_radius: bool = False


class GraphResponse(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    active_incident_id: Optional[str] = None
    root_service: Optional[str] = None
    impacted_services: list[str] = Field(default_factory=list)
    search_hits: list[CitationItem] = Field(default_factory=list)
    stats: dict[str, int] = Field(default_factory=dict)


class GraphSearchRequest(BaseModel):
    query: str
    service: Optional[str] = None
    top_k: int = Field(default=8, ge=1, le=25)


class CopilotAskRequest(BaseModel):
    query: str
    incident_id: Optional[str] = None
    service: Optional[str] = None


class CopilotAskResponse(BaseModel):
    query: str
    transcribed_from_audio: bool = False
    answer: str
    citations: list[CitationItem] = Field(default_factory=list)
    telemetry_table: list[dict[str, Any]] = Field(default_factory=list)
    graph_hits: list[CitationItem] = Field(default_factory=list)
    sql_query_used: Optional[str] = None
    model_tier: str
    model_name: str
    latency_ms: float


class LLMOpsSpan(BaseModel):
    span_id: str
    trace_id: str
    incident_id: Optional[str] = None
    agent_node: str
    model_tier: str
    model_name: str
    latency_ms: float
    duration_ms: float = 0.0
    tokens_in: int
    tokens_out: int
    cost_usd: float
    reasoning_baseline_cost_usd: float
    timestamp: str


class ScenarioEvalResult(BaseModel):
    scenario: str
    expected_root_service: str
    predicted_root_service: str
    expected_commit_id: str
    predicted_commit_id: Optional[str] = None
    root_cause_correct: bool
    citation_faithfulness: float
    citation_precision: float
    patch_syntax_safe: bool
    critic_passed: bool
    mttd_ms: float
    router_savings_pct: float


class RealDatasetMetrics(BaseModel):
    """Detection-layer scores on real public datasets (NAB + Loghub); see backend/app/evals/real_benchmarks.py."""

    nab_source: Optional[str] = None  # "real" | "fixture" | "mixed"
    nab_best_variant: Optional[str] = None
    nab_precision: Optional[float] = None
    nab_recall: Optional[float] = None
    nab_f1: Optional[float] = None
    loghub_source: Optional[str] = None
    loghub_compression_ratio: Optional[float] = None
    loghub_purity: Optional[float] = None
    loghub_top_cluster_purity: Optional[float] = None
    nab_variants: dict[str, dict[str, float]] = Field(default_factory=dict)
    loghub_datasets: list[dict[str, Any]] = Field(default_factory=list)
    generated_at: Optional[str] = None
    # True when served from models/real_benchmarks_published.json (a recorded run on the real
    # datasets) because this deployment does not have the raw datasets downloaded.
    published: bool = False
    error: Optional[str] = None


class EvalRunResult(BaseModel):
    eval_id: str
    created_at: str
    scenarios_tested: int
    root_cause_accuracy_pct: float
    citation_faithfulness_pct: float
    citation_precision_pct: float
    patch_syntax_safety_pass_rate_pct: float
    avg_mttd_ms: float
    model_router_cost_savings_pct: float
    scenario_results: list[ScenarioEvalResult] = Field(default_factory=list)
    llm_mode: Optional[str] = None
    real_datasets: Optional[RealDatasetMetrics] = None


class LLMOpsMetricsResponse(BaseModel):
    total_spans: int
    total_tokens: int
    total_cost_usd: float
    baseline_reasoning_cost_usd: float
    model_router_savings_pct: float
    avg_mttd_seconds: float
    avg_mttr_seconds: float
    guardrail_interceptions: int
    citation_faithfulness_score: float
    citation_precision_score: float
    log_compression_ratio: float
    tier_split: dict[str, dict[str, Any]]
    guardrail_logs: list[GuardrailEvent]
    recent_spans: list[LLMOpsSpan]
    latest_eval: Optional[EvalRunResult] = None
