export type ChaosScenario =
  | 'bad_commit'
  | 'memory_leak'
  | 'db_pool_exhaustion'
  | 'latency_spike';

export type IncidentStatus =
  | 'detecting'
  | 'investigating'
  | 'awaiting_approval'
  | 'healed';

export interface MetricPoint {
  timestamp: string;
  service: string;
  latency_ms: number;
  error_rate: number;
  memory_mb: number;
  db_pool_pct: number;
  is_anomaly: boolean;
  anomaly_score: number;
  z_score: number;
}

export interface LogCluster {
  cluster_id: string;
  template: string;
  count: number;
  severity: string;
  sample_message: string;
  service: string;
  relevance: number;
}

export interface LogCompressionSummary {
  raw_log_count: number;
  compressed_cluster_count: number;
  compression_ratio: number;
  clusters: LogCluster[];
}

export interface CitationItem {
  citation_id: string;
  node_type: string;
  title: string;
  snippet: string;
  service?: string | null;
  score: number;
  rrf_score: number;
  vector_score: number;
  semantic_score: number;
  bm25_score: number;
  graph_score: number;
  graph_hops: number;
  hop_distance: number;
  metadata: Record<string, unknown>;
}

export interface GuardrailEvent {
  event_id: string;
  incident_id: string;
  action_name: string;
  status:
    | 'write_action_blocked'
    | 'approved_executed'
    | 'citation_verified'
    | 'citation_warning'
    | 'critic_rejected'
    | 'critic_approved';
  reason: string;
  timestamp: string;
  actor: string;
}

export interface AgentStepTrace {
  node: string;
  status: 'started' | 'completed' | 'blocked' | 'retried';
  summary: string;
  model_tier: string;
  model_name: string;
  latency_ms: number;
  tokens_in: number;
  tokens_out: number;
  cost_usd: number;
  timestamp: string;
  payload: Record<string, unknown>;
}

export interface MitigationProposal {
  root_cause_summary: string;
  confidence_score: number;
  affected_services: string[];
  blast_radius_services: string[];
  suspected_commit_id?: string | null;
  suspected_file?: string | null;
  suspected_function?: string | null;
  rollback_command: string;
  fix_diff: string;
  proposed_write_action: string;
  citations: string[];
}

export interface IncidentRecord {
  id: string;
  title: string;
  scenario: string;
  primary_service: string;
  impacted_services: string[];
  status: IncidentStatus;
  severity: 'critical' | 'high' | 'medium';
  created_at: string;
  updated_at: string;
  diagnosed_at?: string | null;
  healed_at?: string | null;
  mttd_seconds?: number | null;
  mttr_seconds?: number | null;
  anomaly_summary: Record<string, number>;
  log_compression?: LogCompressionSummary | null;
  telemetry_findings: Record<string, unknown>;
  code_findings: Record<string, unknown>;
  critic_report?: {
    passed?: boolean;
    attempts?: number;
    syntax_valid?: boolean;
    safety_passed?: boolean;
    citations_valid?: boolean;
    issues?: string[];
    feedback?: string;
  };
  mitigation?: MitigationProposal | null;
  retrieved_context: CitationItem[];
  guardrail_events: GuardrailEvent[];
  agent_trace: AgentStepTrace[];
  eval_scores: Record<string, number>;
  remediation_result?: Record<string, unknown>;
  learned_postmortem_id?: string | null;
}

export interface GraphNode {
  id: string;
  label: string;
  node_type: string;
  service?: string | null;
  blast_status: 'root' | 'impacted' | 'healthy';
  metadata: Record<string, unknown>;
}

export interface GraphEdge {
  source: string;
  target: string;
  relation: string;
  in_blast_radius: boolean;
}

export interface GraphResponse {
  nodes: GraphNode[];
  edges: GraphEdge[];
  active_incident_id?: string | null;
  root_service?: string | null;
  impacted_services: string[];
  search_hits?: CitationItem[];
  stats: Record<string, number>;
}

export interface CopilotAskResponse {
  query: string;
  transcribed_from_audio?: boolean;
  answer: string;
  citations: CitationItem[];
  telemetry_table: Array<Record<string, unknown>>;
  graph_hits?: CitationItem[];
  sql_query_used?: string | null;
  model_tier: string;
  model_name: string;
  latency_ms: number;
}

export interface LLMOpsSpan {
  span_id: string;
  trace_id: string;
  incident_id?: string | null;
  agent_node: string;
  model_tier: string;
  model_name: string;
  latency_ms: number;
  duration_ms: number;
  tokens_in: number;
  tokens_out: number;
  cost_usd: number;
  reasoning_baseline_cost_usd: number;
  timestamp: string;
}

export interface ScenarioEvalResult {
  scenario: string;
  expected_root_service: string;
  predicted_root_service: string;
  expected_commit_id: string;
  predicted_commit_id?: string | null;
  root_cause_correct: boolean;
  citation_faithfulness: number;
  citation_precision: number;
  patch_syntax_safe: boolean;
  critic_passed: boolean;
  mttd_ms: number;
  router_savings_pct: number;
}

export interface EvalRunResult {
  eval_id: string;
  created_at: string;
  scenarios_tested: number;
  root_cause_accuracy_pct: number;
  citation_faithfulness_pct: number;
  citation_precision_pct: number;
  patch_syntax_safety_pass_rate_pct: number;
  avg_mttd_ms: number;
  model_router_cost_savings_pct: number;
  scenario_results: ScenarioEvalResult[];
  llm_mode?: string | null;
  real_datasets?: RealDatasetMetrics | null;
}

export interface LoghubBenchmarkRow {
  dataset: string;
  source: 'real' | 'fixture' | string;
  lines: number;
  ground_truth_templates: number;
  clusters: number;
  compression_ratio: number;
  purity: number;
  adjusted_rand_index: number;
  top_cluster_purity: number;
}

export interface RealDatasetMetrics {
  nab_source?: 'real' | 'fixture' | 'mixed' | string | null;
  nab_best_variant?: string | null;
  nab_precision?: number | null;
  nab_recall?: number | null;
  nab_f1?: number | null;
  loghub_source?: string | null;
  loghub_compression_ratio?: number | null;
  loghub_purity?: number | null;
  loghub_top_cluster_purity?: number | null;
  nab_variants: Record<string, { precision: number; recall: number; f1: number }>;
  loghub_datasets: LoghubBenchmarkRow[];
  generated_at?: string | null;
  published?: boolean;
  error?: string | null;
}

export interface LLMOpsMetricsResponse {
  total_spans: number;
  total_tokens: number;
  total_cost_usd: number;
  baseline_reasoning_cost_usd: number;
  model_router_savings_pct: number;
  avg_mttd_seconds: number;
  avg_mttr_seconds: number;
  guardrail_interceptions: number;
  citation_faithfulness_score: number;
  citation_precision_score: number;
  log_compression_ratio: number;
  tier_split: Record<string, { calls: number; tokens: number; cost_usd: number; avg_latency_ms: number }>;
  guardrail_logs: GuardrailEvent[];
  recent_spans: LLMOpsSpan[];
  latest_eval?: EvalRunResult | null;
}

export interface HealthResponse {
  status: string;
  version?: string;
  system_state: 'HEALTHY' | 'INCIDENT ACTIVE';
  active_faults: Record<string, number>;
  active_incident_id?: string | null;
  graph_nodes: number;
  graph_edges: number;
  llm_mode: 'local_ollama' | 'live' | 'deterministic_offline' | string;
}

export interface TrainLogEntry {
  step?: number;
  epoch?: number;
  loss?: number;
  eval_loss?: number;
  learning_rate?: number;
}

export interface TrainMeta {
  base_model: string;
  dataset?: string;
  train_samples: number;
  val_samples: number;
  epochs: number;
  learning_rate: number;
  lora_rank: number;
  train_loss: number;
  final_eval_loss: number;
  train_runtime_sec: number;
  gpu: string;
  peak_vram_gb: number;
  log_history: TrainLogEntry[];
}

export interface EvalTaskRow {
  n: number;
  json_valid_pct: number;
  key_field_pct: number;
  patch_safe_pct?: number;
  exact_patch_pct?: number;
}

export interface EvalSide {
  by_task: Record<string, EvalTaskRow>;
  overall: { n: number; json_valid_pct: number; key_field_pct: number; tokens_per_sec: number };
}

export interface EvalReport {
  base_model: string;
  val_samples: number;
  fine_tuned: EvalSide;
  base?: EvalSide;
  eval_runtime_sec?: number;
}

export interface ModelServerHealth {
  status: string;
  base_model: string;
  adapter?: string | null;
  precision: string;
  served_models: string[];
  requests: number;
  tokens_per_sec: number;
  uptime_sec: number;
}

export interface ModelInfo {
  llm_mode: string;
  fast_model: string;
  reasoning_model: string;
  endpoint: {
    configured: boolean;
    reachable: boolean;
    base_url?: string;
    models?: string[];
    server?: ModelServerHealth;
    error?: string;
  };
  training: TrainMeta | null;
  eval: EvalReport | null;
}

export type PlaygroundTier = 'fast' | 'reasoning' | 'critic';

export interface PlaygroundResponse {
  model: string;
  tier: PlaygroundTier;
  content: string;
  parsed_json: Record<string, unknown> | null;
  latency_ms: number;
  usage: { prompt_tokens?: number; completion_tokens?: number; total_tokens?: number };
}

export interface LiveEvent {
  id: number;
  event: string;
  timestamp: string;
  node?: string;
  tier?: string;
  model_name?: string;
  latency_ms?: number;
  summary?: string;
  attempt?: number;
  error?: string;
}
