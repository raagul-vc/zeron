import { useState } from 'react';
import { Activity, CheckCircle2, Cpu, Database, Play, ShieldAlert, Timer, TrendingDown, XCircle } from 'lucide-react';
import type { LLMOpsMetricsResponse } from '../types';
import { RealDatasetPanel } from './RealDatasetPanel';

interface Props {
  metrics: LLMOpsMetricsResponse | null;
  onRunEval: () => Promise<void>;
}

type SubTab = 'overview' | 'datasets' | 'spans' | 'guardrails';

const GOOD = new Set(['approved_executed', 'citation_verified', 'critic_approved']);
const BLOCKED = new Set(['write_action_blocked', 'critic_rejected']);

export function LLMOpsView({ metrics, onRunEval }: Props) {
  const [runningEval, setRunningEval] = useState(false);
  const [evalError, setEvalError] = useState<string | null>(null);
  const [tab, setTab] = useState<SubTab>('overview');

  if (!metrics) {
    return <div className="panel empty-note">Loading LLMOps &amp; OpenTelemetry metrics…</div>;
  }

  const fast = metrics.tier_split['fast'];
  const reasoning = metrics.tier_split['reasoning'];
  const totalCalls = (fast?.calls || 0) + (reasoning?.calls || 0);
  const fastPct = totalCalls ? Math.round(((fast?.calls || 0) / totalCalls) * 100) : 0;
  const ev = metrics.latest_eval;

  const triggerEval = async () => {
    setRunningEval(true);
    setEvalError(null);
    try {
      await onRunEval();
      setTab('overview');
    } catch (e) {
      setEvalError(e instanceof Error ? e.message : String(e));
    } finally {
      setRunningEval(false);
    }
  };

  const tabs: Array<{ id: SubTab; label: string; icon: typeof Cpu; count?: number }> = [
    { id: 'overview', label: 'Overview', icon: Activity },
    { id: 'datasets', label: 'Real datasets', icon: Database },
    { id: 'spans', label: 'Agent spans', icon: Cpu, count: metrics.total_spans },
    { id: 'guardrails', label: 'Guardrails', icon: ShieldAlert, count: metrics.guardrail_logs.length },
  ];

  return (
    <div className="stack">
      {/* KPI strip */}
      <div className="kpi-strip">
        <Kpi icon={Timer} tone="cyan" label="Avg MTTD" value={`${metrics.avg_mttd_seconds.toFixed(2)}s`} sub={`MTTR ${metrics.avg_mttr_seconds.toFixed(2)}s`} />
        <Kpi icon={TrendingDown} tone="emerald" label="Router savings" value={`${metrics.model_router_savings_pct.toFixed(1)}%`} sub={`fast ${fastPct}% · reasoning ${100 - fastPct}%`} />
        <Kpi icon={CheckCircle2} tone="violet" label="Citation faithfulness" value={`${(metrics.citation_faithfulness_score * 100).toFixed(0)}%`} sub={`precision ${(metrics.citation_precision_score * 100).toFixed(0)}% · logs −${(metrics.log_compression_ratio * 100).toFixed(1)}%`} />
        <Kpi icon={ShieldAlert} tone="amber" label="Guardrail blocks" value={String(metrics.guardrail_interceptions)} sub={`${metrics.total_spans} spans · ${metrics.total_tokens.toLocaleString()} tok`} />
        <Kpi icon={Database} tone="cyan" label="NAB F1 (real)" value={ev?.real_datasets?.nab_f1 != null ? `${(ev.real_datasets.nab_f1 * 100).toFixed(1)}%` : '—'} sub={ev?.real_datasets?.loghub_compression_ratio != null ? `Loghub −${(ev.real_datasets.loghub_compression_ratio * 100).toFixed(1)}% lines` : 'run the eval'} />
      </div>

      <div className="panel" style={{ paddingBottom: 14 }}>
        <div className="subtab-bar">
          <div className="seg" role="tablist" aria-label="LLMOps sections">
            {tabs.map((t) => {
              const Icon = t.icon;
              return (
                <button key={t.id} role="tab" aria-selected={tab === t.id} className={tab === t.id ? 'on' : ''} onClick={() => setTab(t.id)}>
                  <Icon size={12} />
                  {t.label}
                  {t.count != null && <span className="seg-count">{t.count}</span>}
                </button>
              );
            })}
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            {ev && <span className="badge cyan mono">{ev.eval_id}</span>}
            <button className="btn btn-heal" onClick={() => void triggerEval()} disabled={runningEval}>
              {runningEval ? <span className="spinner" /> : <Play size={14} />}
              {runningEval ? 'Running eval…' : 'Run Benchmark Eval'}
            </button>
          </div>
        </div>
        {evalError && <div className="mono" style={{ color: '#fbbf24', fontSize: 11, marginTop: 8 }}>Eval failed: {evalError}</div>}

        <div className="subtab-body">
          {tab === 'overview' && (
            ev ? (
              <>
                <div className="score-grid">
                  <ScoreRing label="Root-cause accuracy" pct={ev.root_cause_accuracy_pct} />
                  <ScoreRing label="Patch syntax & safety" pct={ev.patch_syntax_safety_pass_rate_pct} />
                  <ScoreRing label="Citation faithfulness" pct={ev.citation_faithfulness_pct} />
                  <ScoreRing label="Citation precision" pct={ev.citation_precision_pct} />
                  <ScoreRing label="Router savings" pct={ev.model_router_cost_savings_pct} />
                  <div className="score-ring-card">
                    <div className="mono score-big">{ev.avg_mttd_ms.toFixed(0)}<small>ms</small></div>
                    <div className="score-label">avg MTTD</div>
                  </div>
                </div>
                <div className="scroll-box">
                  <table className="table-compact">
                    <thead>
                      <tr>
                        <th>Scenario</th>
                        <th>Root service</th>
                        <th>Commit</th>
                        <th>Faithful</th>
                        <th>Safety</th>
                        <th>MTTD</th>
                      </tr>
                    </thead>
                    <tbody>
                      {ev.scenario_results.map((sc) => (
                        <tr key={sc.scenario}>
                          <td style={{ color: 'var(--text-primary)' }}>{sc.scenario}</td>
                          <td>
                            {sc.root_cause_correct ? <CheckCircle2 size={11} color="var(--emerald)" /> : <XCircle size={11} color="var(--crimson)" />}{' '}
                            {sc.predicted_root_service}
                          </td>
                          <td style={{ color: 'var(--cyan)' }}>{sc.predicted_commit_id || '—'}</td>
                          <td>{(sc.citation_faithfulness * 100).toFixed(0)}%</td>
                          <td>
                            <span className={`badge ${sc.patch_syntax_safe && sc.critic_passed ? 'emerald' : 'crimson'}`}>
                              {sc.patch_syntax_safe && sc.critic_passed ? 'PASS' : 'FAIL'}
                            </span>
                          </td>
                          <td>{sc.mttd_ms} ms</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            ) : (
              <div className="empty-note">Run the benchmark eval: 4 chaos scenarios end-to-end plus the NAB / Loghub real-dataset benchmark.</div>
            )
          )}

          {tab === 'datasets' && <RealDatasetPanel data={ev?.real_datasets} llmMode={ev?.llm_mode} embedded />}

          {tab === 'spans' && (
            <>
              <div className="tier-split">
                {Object.entries(metrics.tier_split).map(([tier, b]) => (
                  <div key={tier} className="tier-card">
                    <span className={`badge ${tier === 'fast' ? 'emerald' : 'cyan'}`}>{tier}</span>
                    <span className="mono">{b.calls} calls</span>
                    <span className="mono">{b.tokens.toLocaleString()} tok</span>
                    <span className="mono">{b.avg_latency_ms} ms avg</span>
                    <span className="mono">${b.cost_usd.toFixed(4)}</span>
                  </div>
                ))}
                <span className="badge emerald" style={{ alignSelf: 'center' }}>
                  ${metrics.total_cost_usd.toFixed(4)} vs ${metrics.baseline_reasoning_cost_usd.toFixed(4)} baseline
                </span>
              </div>
              <div className="scroll-box tall">
                <table className="table-compact sticky-head">
                  <thead>
                    <tr>
                      <th>Agent</th>
                      <th>Tier</th>
                      <th>Model</th>
                      <th>Duration</th>
                      <th>Tokens in/out</th>
                      <th>Cost</th>
                      <th>Incident</th>
                    </tr>
                  </thead>
                  <tbody>
                    {metrics.recent_spans.map((s) => (
                      <tr key={s.span_id} title={`${s.span_id} · trace ${s.trace_id}`}>
                        <td style={{ color: 'var(--text-primary)' }}>{s.agent_node}</td>
                        <td><span className={`badge ${s.model_tier === 'fast' ? 'emerald' : 'cyan'}`}>{s.model_tier}</span></td>
                        <td style={s.model_name.startsWith('zeron-sre') ? { color: 'var(--violet-soft)', fontWeight: 600 } : undefined}>
                          {s.model_name.startsWith('zeron-sre') ? `★ ${s.model_name}` : s.model_name}
                        </td>
                        <td>{s.duration_ms || s.latency_ms} ms</td>
                        <td>{s.tokens_in} / {s.tokens_out}</td>
                        <td>${s.cost_usd.toFixed(5)}</td>
                        <td style={{ color: 'var(--text-muted)' }}>{s.incident_id || '—'}</td>
                      </tr>
                    ))}
                    {metrics.recent_spans.length === 0 && (
                      <tr>
                        <td colSpan={7} className="empty-note">No spans yet. Inject a fault or ask the Copilot.</td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </>
          )}

          {tab === 'guardrails' && (
            <div className="scroll-box tall audit-list">
              {metrics.guardrail_logs.map((g) => (
                <div key={g.event_id} className={`audit-row ${GOOD.has(g.status) ? 'ok' : BLOCKED.has(g.status) ? 'warn' : 'err'}`}>
                  <div className="audit-top">
                    <span className="mono audit-action">
                      <b>{g.incident_id}</b> · {g.action_name}
                    </span>
                    <span className={`badge ${GOOD.has(g.status) ? 'emerald' : BLOCKED.has(g.status) ? 'amber' : 'crimson'}`}>{g.status}</span>
                  </div>
                  <div className="audit-reason">{g.reason}</div>
                  <div className="mono audit-meta">{g.actor} · {new Date(g.timestamp).toLocaleTimeString()}</div>
                </div>
              ))}
              {metrics.guardrail_logs.length === 0 && <div className="empty-note">No guardrail events yet.</div>}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function Kpi({ icon: Icon, tone, label, value, sub }: { icon: typeof Cpu; tone: string; label: string; value: string; sub: string }) {
  return (
    <div className={`kpi-mini tone-${tone}`}>
      <div className="kpi-mini-top">
        <Icon size={13} />
        <span>{label}</span>
      </div>
      <div className="kpi-mini-value mono">{value}</div>
      <div className="kpi-mini-sub mono">{sub}</div>
    </div>
  );
}

function ScoreRing({ label, pct }: { label: string; pct: number }) {
  const r = 26;
  const c = 2 * Math.PI * r;
  const v = Math.max(0, Math.min(100, pct));
  const color = v >= 90 ? '#10b981' : v >= 60 ? '#22d3ee' : v >= 30 ? '#f59e0b' : '#ef4444';
  return (
    <div className="score-ring-card">
      <svg width="64" height="64" viewBox="0 0 64 64" aria-hidden="true">
        <circle cx="32" cy="32" r={r} fill="none" stroke="#1e293b" strokeWidth="6" />
        <circle
          cx="32" cy="32" r={r} fill="none" stroke={color} strokeWidth="6" strokeLinecap="round"
          strokeDasharray={`${(v / 100) * c} ${c}`} transform="rotate(-90 32 32)" className="ring-anim"
        />
        <text x="32" y="36" textAnchor="middle" className="ring-text">{v.toFixed(0)}%</text>
      </svg>
      <div className="score-label">{label}</div>
    </div>
  );
}
