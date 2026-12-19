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
  vector_score: number;
  hop_distance: number;
  metadata: Record<string, unknown>;
}

export interface GuardrailEvent {
  event_id: string;
  incident_id: string;
  action_name: string;
  status: 'write_action_blocked' | 'approved_executed' | 'citation_verified' | 'citation_warning';
  reason: string;
  timestamp: string;
  actor: string;
}

export interface AgentStepTrace {
  node: string;
  status: 'started' | 'completed' | 'blocked';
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
  mitigation?: MitigationProposal | null;
  retrieved_context: CitationItem[];
  guardrail_events: GuardrailEvent[];
  agent_trace: AgentStepTrace[];
  eval_scores: Record<string, number>;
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
  stats: Record<string, number>;
}

export interface CopilotAskResponse {
  query: string;
  answer: string;
  citations: CitationItem[];
  telemetry_table: Array<Record<string, unknown>>;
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
  tokens_in: number;
  tokens_out: number;
  cost_usd: number;
  reasoning_baseline_cost_usd: number;
  timestamp: string;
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
}

export interface HealthResponse {
  status: string;
  system_state: 'HEALTHY' | 'INCIDENT ACTIVE';
  active_faults: Record<string, number>;
  active_incident_id?: string | null;
  graph_nodes: number;
  graph_edges: number;
  llm_mode: string;
}
