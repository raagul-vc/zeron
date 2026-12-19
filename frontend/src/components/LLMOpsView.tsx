import { Cpu, ShieldAlert, Timer, TrendingDown } from 'lucide-react';
import type { LLMOpsMetricsResponse } from '../types';

interface Props {
  metrics: LLMOpsMetricsResponse | null;
}

export function LLMOpsView({ metrics }: Props) {
  if (!metrics) {
    return (
      <div className="panel mono" style={{ color: 'var(--text-muted)' }}>
        Loading LLMOps & OpenTelemetry metrics...
      </div>
    );
  }

  const fastBucket = metrics.tier_split['fast'];
  const reasonBucket = metrics.tier_split['reasoning'];
  const totalCalls = (fastBucket?.calls || 0) + (reasonBucket?.calls || 0);
  const fastPct = totalCalls ? Math.round(((fastBucket?.calls || 0) / totalCalls) * 100) : 0;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* KPI Cards */}
      <div className="grid-kpi">
        <div className="panel">
          <div className="panel-title" style={{ marginBottom: 8 }}>
            <Timer size={15} color="var(--cyan)" />
            <span>Avg MTTD</span>
          </div>
          <div className="mono" style={{ fontSize: 26, fontWeight: 700, color: 'var(--cyan)' }}>
            {metrics.avg_mttd_seconds.toFixed(2)}s
          </div>
          <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 4 }}>
            Avg MTTR: {metrics.avg_mttr_seconds.toFixed(2)}s
          </div>
        </div>

        <div className="panel">
          <div className="panel-title" style={{ marginBottom: 8 }}>
            <TrendingDown size={15} color="var(--emerald)" />
            <span>Router Cost Savings</span>
          </div>
          <div className="mono" style={{ fontSize: 26, fontWeight: 700, color: 'var(--emerald)' }}>
            {metrics.model_router_savings_pct.toFixed(1)}%
          </div>
          <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 4 }}>
            Fast {fastPct}% / Reasoning {100 - fastPct}% split
          </div>
        </div>

        <div className="panel">
          <div className="panel-title" style={{ marginBottom: 8 }}>
            <Cpu size={15} color="var(--cyan)" />
            <span>Citation Faithfulness</span>
          </div>
          <div className="mono" style={{ fontSize: 26, fontWeight: 700, color: '#f8fafc' }}>
            {(metrics.citation_faithfulness_score * 100).toFixed(0)}%
          </div>
          <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 4 }}>
            Precision {(metrics.citation_precision_score * 100).toFixed(0)}% • Log Comp{' '}
            {(metrics.log_compression_ratio * 100).toFixed(1)}%
          </div>
        </div>

        <div className="panel">
          <div className="panel-title" style={{ marginBottom: 8 }}>
            <ShieldAlert size={15} color="var(--amber)" />
            <span>Guardrail Interceptions</span>
          </div>
          <div className="mono" style={{ fontSize: 26, fontWeight: 700, color: 'var(--amber)' }}>
            {metrics.guardrail_interceptions}
          </div>
          <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 4 }}>
            {metrics.total_spans} OTel spans • {metrics.total_tokens} tokens
          </div>
        </div>
      </div>

      {/* OTel Agent Span Breakdown */}
      <div className="panel">
        <div className="panel-header">
          <div className="panel-title">
            <Cpu size={16} color="var(--cyan)" />
            <span>OpenTelemetry Agent Spans & Model Router Breakdown</span>
          </div>
          <span className="badge emerald">
            Spend ${metrics.total_cost_usd.toFixed(4)} vs ${metrics.baseline_reasoning_cost_usd.toFixed(4)} baseline
          </span>
        </div>

        <div style={{ overflowX: 'auto' }}>
          <table className="table-compact">
            <thead>
              <tr>
                <th>Span ID</th>
                <th>Agent Node</th>
                <th>Tier</th>
                <th>Model</th>
                <th>Latency</th>
                <th>Tokens (In/Out)</th>
                <th>Cost (USD)</th>
              </tr>
            </thead>
            <tbody>
              {metrics.recent_spans.slice(0, 15).map((s) => (
                <tr key={s.span_id}>
                  <td style={{ color: 'var(--text-muted)' }}>{s.span_id}</td>
                  <td style={{ color: 'var(--text-primary)' }}>{s.agent_node}</td>
                  <td>
                    <span className={`badge ${s.model_tier === 'fast' ? 'emerald' : 'cyan'}`}>
                      {s.model_tier}
                    </span>
                  </td>
                  <td>{s.model_name}</td>
                  <td>{s.latency_ms} ms</td>
                  <td>
                    {s.tokens_in} / {s.tokens_out}
                  </td>
                  <td>${s.cost_usd.toFixed(5)}</td>
                </tr>
              ))}
              {metrics.recent_spans.length === 0 && (
                <tr>
                  <td colSpan={7} style={{ color: 'var(--text-muted)' }}>
                    No LLM spans recorded yet. Inject a fault or query Copilot to inspect spans.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Guardrail Audit Trail */}
      <div className="panel">
        <div className="panel-header">
          <div className="panel-title">
            <ShieldAlert size={16} color="var(--amber)" />
            <span>Guardrail Policy Audit Log</span>
          </div>
        </div>
        {metrics.guardrail_logs.length > 0 ? (
          metrics.guardrail_logs.slice(0, 12).map((g) => (
            <div key={g.event_id} className="log-row">
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                <span className="mono" style={{ fontSize: 11, color: 'var(--text-primary)' }}>
                  {g.incident_id} • {g.action_name}
                </span>
                <span
                  className={`badge ${
                    g.status === 'write_action_blocked'
                      ? 'amber'
                      : g.status === 'approved_executed' || g.status === 'citation_verified'
                      ? 'emerald'
                      : 'crimson'
                  }`}
                >
                  {g.status}
                </span>
              </div>
              <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{g.reason}</div>
            </div>
          ))
        ) : (
          <div className="mono" style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            No guardrail events yet.
          </div>
        )}
      </div>
    </div>
  );
}
