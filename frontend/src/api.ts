import type {
  ChaosScenario,
  CitationItem,
  CopilotAskResponse,
  EvalRunResult,
  GraphResponse,
  HealthResponse,
  IncidentRecord,
  LLMOpsMetricsResponse,
  MetricPoint,
  ModelInfo,
  PlaygroundResponse,
  PlaygroundTier,
} from './types';

const API_BASE =
  (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_URL?.replace(/\/$/, '') || '';

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status} ${res.statusText}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () => requestJson<HealthResponse>('/api/health'),
  getLiveTelemetry: (service?: string, limit = 120) =>
    requestJson<{
      active_faults: Record<string, number>;
      snapshots: Array<Record<string, unknown>>;
      series: MetricPoint[];
    }>(`/api/telemetry/live?limit=${limit}${service ? `&service=${encodeURIComponent(service)}` : ''}`),
  getIncidents: () => requestJson<IncidentRecord[]>('/api/incidents'),
  getIncident: (id: string) => requestJson<IncidentRecord>(`/api/incidents/${id}`),
  injectChaos: (scenario: ChaosScenario) =>
    requestJson<{
      status: string;
      scenario: ChaosScenario;
      target_service: string;
      impacted_services: string[];
      incident_id?: string | null;
      message: string;
    }>('/api/chaos/inject', {
      method: 'POST',
      body: JSON.stringify({ scenario, intensity: 1.0, auto_investigate: true, background: true }),
    }),
  revertSandbox: () =>
    requestJson<{ status: string; reverted_files: number; cleared_faults: string[] }>('/api/sandbox/revert', {
      method: 'POST',
    }),
  approveIncident: (id: string, approvedBy = 'oncall-sre@zeron.ai') =>
    requestJson<{
      incident_id: string;
      status: string;
      mttd_seconds?: number | null;
      mttr_seconds?: number | null;
      learned_postmortem_id: string;
      resolved_faults: string[];
      message: string;
    }>(`/api/incidents/${id}/approve`, {
      method: 'POST',
      body: JSON.stringify({ approved_by: approvedBy }),
    }),
  getGraph: (incidentId?: string | null) =>
    requestJson<GraphResponse>(
      `/api/graph${incidentId ? `?incident_id=${encodeURIComponent(incidentId)}` : ''}`
    ),
  searchGraph: (query: string, service?: string, topK = 8) =>
    requestJson<CitationItem[]>('/api/graph/search', {
      method: 'POST',
      body: JSON.stringify({ query, service: service || null, top_k: topK }),
    }),
  askCopilot: (query: string, incidentId?: string | null, service?: string | null) =>
    requestJson<CopilotAskResponse>('/api/copilot/ask', {
      method: 'POST',
      body: JSON.stringify({ query, incident_id: incidentId || null, service: service || null }),
    }),
  /** Voice query: recorded audio (webm/wav) + optional browser (Web Speech) transcript as fallback text. */
  askCopilotAudio: async (audio: Blob, filename: string, fallbackText?: string, incidentId?: string | null) => {
    const form = new FormData();
    form.append('audio', audio, filename);
    if (fallbackText) form.append('query', fallbackText);
    if (incidentId) form.append('incident_id', incidentId);
    // No Content-Type header: the browser sets the multipart boundary.
    const res = await fetch(`${API_BASE}/api/copilot/ask`, { method: 'POST', body: form });
    if (!res.ok) {
      const text = await res.text();
      throw new Error(`${res.status} ${res.statusText}: ${text}`);
    }
    return (await res.json()) as CopilotAskResponse;
  },
  baseUrl: API_BASE,
  postmortemUrl: (incidentId: string) => `${API_BASE}/api/incidents/${encodeURIComponent(incidentId)}/postmortem.md`,
  getModelInfo: () => requestJson<ModelInfo>('/api/model/info'),
  runPlayground: (prompt: string, tier: PlaygroundTier, maxTokens = 700) =>
    requestJson<PlaygroundResponse>('/api/model/playground', {
      method: 'POST',
      body: JSON.stringify({ prompt, tier, max_tokens: maxTokens }),
    }),
  getLLMOpsMetrics: () => requestJson<LLMOpsMetricsResponse>('/api/llmops/metrics'),
  runBenchmarkEval: () =>
    requestJson<EvalRunResult>('/api/llmops/run-eval', {
      method: 'POST',
    }),
};

export function subscribeIncidentStream(
  incidentId: string,
  onEvent: (eventType: string, payload: Record<string, unknown>) => void
): () => void {
  const es = new EventSource(`${API_BASE}/api/incidents/${incidentId}/stream`);
  const handler = (ev: MessageEvent) => {
    try {
      const parsed = JSON.parse(ev.data);
      onEvent(ev.type, parsed);
    } catch {
      // ignore malformed keep-alives
    }
  };
  for (const evtName of ['node_started', 'node_completed', 'critic_rejected', 'awaiting_approval', 'incident_healed', 'pipeline_failed']) {
    es.addEventListener(evtName, handler);
  }
  es.onerror = () => {
    // Allow browser native reconnect or polling fallback
  };
  return () => es.close();
}
