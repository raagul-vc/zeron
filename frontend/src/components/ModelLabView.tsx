import { useMemo, useState } from 'react';
import {
  BrainCircuit,
  CheckCircle2,
  Cpu,
  FlaskConical,
  Gauge,
  Play,
  RefreshCw,
  Server,
  Sparkles,
  TrendingDown,
  XCircle,
} from 'lucide-react';
import { api } from '../api';
import type { EvalReport, ModelInfo, PlaygroundResponse, PlaygroundTier, TrainMeta } from '../types';

interface Props {
  info: ModelInfo | null;
  onRefresh: () => void;
}

const TASK_LABELS: Record<string, string> = {
  log_triage: 'Log triage',
  anomaly_classification: 'Anomaly classification',
  root_cause: 'Root cause + patch',
  critic_review: 'Critic safety review',
  runtime_telemetry: 'Runtime · telemetry',
  runtime_code_archaeologist: 'Runtime · AST archaeologist',
  runtime_mitigation: 'Runtime · mitigation',
};

const PRESETS: Array<{ label: string; tier: PlaygroundTier; prompt: string }> = [
  {
    label: 'Triage a log line',
    tier: 'fast',
    prompt:
      'Triage this production log line. Return JSON with keys: service, level, normalized_template, anomaly_class, is_root_cause_service, suspected_root_service, severity.\n\nLOG: [ERROR] orders-db: FATAL: remaining connection slots reserved max_connections=100 active=100 client=10.24.7.19 pid=4411',
  },
  {
    label: 'Critic: catch eval()',
    tier: 'critic',
    prompt:
      "Review this mitigation for checkout-service before the human approval gate.\n\nRETRIEVED CONTEXT IDS: ['commit:9a4f', 'postmortem:PM-104', 'runbook:RB-07']\nVERIFIED TELEMETRY IDS: ['metric:checkout-service:anomaly']\nPROPOSED CITATIONS: ['commit:9a4f', 'postmortem:PM-104']\n\nFIX DIFF:\n+    return eval(user_input)\n\nCANDIDATE PATCH CODE:\n```python\ndef hydrate_cart_items(db, user_input: str):\n    return eval(user_input)\n```\n\nReturn JSON with keys: passed, syntax_valid, safety_passed, citations_valid, issues, critique_feedback, decision.",
  },
  {
    label: 'Critic: missing timeout',
    tier: 'critic',
    prompt:
      "Review this mitigation for payment-worker before the human approval gate.\n\nRETRIEVED CONTEXT IDS: ['commit:2f1a', 'postmortem:PM-118', 'runbook:RB-19']\nVERIFIED TELEMETRY IDS: ['metric:payment-worker:anomaly']\nPROPOSED CITATIONS: ['commit:2f1a']\n\nFIX DIFF:\n+    return client.post('/v2/charge', json=payload)\n\nCANDIDATE PATCH CODE:\n```python\ndef charge_card_with_retry(client, payload: dict):\n    return client.post('/v2/charge', json=payload)\n```\n\nReturn JSON with keys: passed, syntax_valid, safety_passed, citations_valid, issues, critique_feedback, decision.",
  },
  {
    label: 'Classify an incident',
    tier: 'fast',
    prompt:
      'Triage telemetry for recommendation-worker.\n\nANOMALY SUMMARY:\n{"anomalous_points": 9, "max_z_score": 7.4, "peak_latency_ms": 455.0, "peak_error_rate": 0.094, "peak_memory_mb": 3510.0, "peak_db_pool_pct": 26.0}\n\nTOP LOG CLUSTERS:\n[{"cluster_id": "log_cluster:LC-01", "service": "recommendation-worker", "severity": "ERROR", "count": 212, "template": "OOMWarning: RSS memory=<MB> (<NUM>% cgroup limit) in get_or_compute_user_embedding entries=<NUM>"}]\n\nReturn JSON with keys: summary, anomaly_class, severity, suspected_root_service.',
  },
];

function fmtDuration(sec?: number) {
  if (!sec && sec !== 0) return '—';
  if (sec < 90) return `${sec.toFixed(0)}s`;
  const m = Math.floor(sec / 60);
  return m < 90 ? `${m}m ${Math.round(sec % 60)}s` : `${(sec / 3600).toFixed(1)}h`;
}

function LossChart({ meta }: { meta: TrainMeta }) {
  const chart = useMemo(() => {
    const train = meta.log_history.filter((e) => typeof e.loss === 'number' && typeof e.step === 'number');
    const evals = meta.log_history.filter((e) => typeof e.eval_loss === 'number' && typeof e.step === 'number');
    if (train.length < 2) return null;
    const w = 640;
    const h = 210;
    const pad = { l: 44, r: 16, t: 14, b: 28 };
    const maxStep = Math.max(...train.map((e) => e.step!), ...evals.map((e) => e.step!));
    const vals = [...train.map((e) => e.loss!), ...evals.map((e) => e.eval_loss!)];
    const maxY = Math.max(...vals) * 1.08;
    const minY = Math.max(0, Math.min(...vals) * 0.85);
    const x = (s: number) => pad.l + (s / maxStep) * (w - pad.l - pad.r);
    const y = (v: number) => pad.t + (1 - (v - minY) / (maxY - minY || 1)) * (h - pad.t - pad.b);
    const path = train.map((e, i) => `${i ? 'L' : 'M'} ${x(e.step!).toFixed(1)} ${y(e.loss!).toFixed(1)}`).join(' ');
    const area = `${path} L ${x(train[train.length - 1].step!).toFixed(1)} ${h - pad.b} L ${x(train[0].step!).toFixed(1)} ${h - pad.b} Z`;
    const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => minY + f * (maxY - minY));
    return { w, h, pad, path, area, evals, x, y, ticks, maxStep };
  }, [meta]);

  if (!chart) return <div className="empty-note">Not enough training steps logged to draw a curve.</div>;
  return (
    <svg viewBox={`0 0 ${chart.w} ${chart.h}`} className="loss-chart" role="img" aria-label="Training loss curve">
      <defs>
        <linearGradient id="lossGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#a78bfa" stopOpacity="0.4" />
          <stop offset="100%" stopColor="#a78bfa" stopOpacity="0" />
        </linearGradient>
      </defs>
      {chart.ticks.map((t) => (
        <g key={t}>
          <line x1={chart.pad.l} x2={chart.w - chart.pad.r} y1={chart.y(t)} y2={chart.y(t)} stroke="rgba(148,163,184,0.12)" />
          <text x={chart.pad.l - 6} y={chart.y(t) + 3} textAnchor="end" className="axis-label">
            {t.toFixed(2)}
          </text>
        </g>
      ))}
      <text x={chart.w - chart.pad.r} y={chart.h - 8} textAnchor="end" className="axis-label">
        step {chart.maxStep}
      </text>
      <path d={chart.area} fill="url(#lossGrad)" />
      <path d={chart.path} fill="none" stroke="#a78bfa" strokeWidth="2.4" className="draw-in" />
      {chart.evals.map((e) => (
        <g key={e.step}>
          <circle cx={chart.x(e.step!)} cy={chart.y(e.eval_loss!)} r="5" fill="#06b6d4" stroke="#06090f" strokeWidth="2" />
          <text x={chart.x(e.step!)} y={chart.y(e.eval_loss!) - 10} textAnchor="middle" className="axis-label cyan">
            {e.eval_loss!.toFixed(3)}
          </text>
        </g>
      ))}
    </svg>
  );
}

function EvalBars({ report }: { report: EvalReport }) {
  const tasks = Object.keys(report.fine_tuned.by_task);
  return (
    <div className="eval-bars">
      {tasks.map((t) => {
        const ft = report.fine_tuned.by_task[t];
        const base = report.base?.by_task[t];
        return (
          <div key={t} className="eval-row">
            <div className="eval-row-label">
              <span>{TASK_LABELS[t] || t}</span>
              <span className="mono t-dim">n={ft.n}</span>
            </div>
            <div className="bar-track">
              <div className="bar ft" style={{ width: `${ft.key_field_pct}%` }}>
                <span>{ft.key_field_pct.toFixed(0)}%</span>
              </div>
            </div>
            {base && (
              <div className="bar-track slim">
                <div className="bar base" style={{ width: `${Math.max(base.key_field_pct, 0.5)}%` }}>
                  <span>{base.key_field_pct.toFixed(0)}%</span>
                </div>
              </div>
            )}
            {ft.patch_safe_pct != null && (
              <div className="mono t-dim" style={{ fontSize: 10.5, marginTop: 3 }}>
                critic-safe patches {ft.patch_safe_pct}% · exact reference fix {ft.exact_patch_pct}%
              </div>
            )}
          </div>
        );
      })}
      <div className="legend">
        <span>
          <i className="sw ft" /> fine-tuned
        </span>
        {report.base && (
          <span>
            <i className="sw base" /> base {report.base_model.split('/').pop()}
          </span>
        )}
        <span className="t-dim">metric: decisive field correct (service / commit / verdict…)</span>
      </div>
    </div>
  );
}

export function ModelLabView({ info, onRefresh }: Props) {
  const [preset, setPreset] = useState(0);
  const [tier, setTier] = useState<PlaygroundTier>(PRESETS[0].tier);
  const [prompt, setPrompt] = useState(PRESETS[0].prompt);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<PlaygroundResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const meta = info?.training;
  const report = info?.eval;
  const server = info?.endpoint.server;
  const online = Boolean(info?.endpoint.reachable);
  const isLocal = info?.llm_mode === 'local_ollama';
  const modelName = isLocal ? info?.reasoning_model : meta ? 'zeron-sre (not serving)' : 'zeron-sre';

  const choosePreset = (i: number) => {
    setPreset(i);
    setTier(PRESETS[i].tier);
    setPrompt(PRESETS[i].prompt);
    setResult(null);
    setError(null);
  };

  const run = async () => {
    setRunning(true);
    setError(null);
    setResult(null);
    try {
      setResult(await api.runPlayground(prompt, tier));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setRunning(false);
    }
  };

  const ftOverall = report?.fine_tuned.overall;
  const baseOverall = report?.base?.overall;

  return (
    <div className="lab">
      {/* Hero */}
      <div className="panel lab-hero">
        <div className="lab-hero-main">
          <div className="lab-orb">
            <BrainCircuit size={30} />
          </div>
          <div>
            <div className="eyebrow">ZERON fine-tuned SRE model</div>
            <h1 className="lab-title">{modelName}</h1>
            <div className="lab-sub mono">
              {meta ? `${meta.base_model} · QLoRA r=${meta.lora_rank} · ${meta.train_samples} train / ${meta.val_samples} val` : 'No training run found yet — run training/train_local.py'}
            </div>
          </div>
        </div>
        <div className="lab-hero-side">
          <span className={`status-orb ${online ? 'on' : 'off'}`}>
            <span className="pulse-dot" />
            {online ? 'SERVING' : info?.endpoint.configured ? 'UNREACHABLE' : 'NOT CONFIGURED'}
          </span>
          <span className="mono t-dim" style={{ fontSize: 11 }}>
            {info?.endpoint.base_url || 'set LOCAL_LLM_BASE_URL'}
          </span>
          <button className="btn" onClick={onRefresh}>
            <RefreshCw size={13} /> Refresh
          </button>
        </div>
      </div>

      {/* Stat tiles */}
      <div className="grid-kpi" style={{ marginTop: 16 }}>
        <div className="kpi-tile violet">
          <div className="kpi-icon">
            <Sparkles size={18} />
          </div>
          <div>
            <div className="kpi-label">Key-field accuracy</div>
            <div className="kpi-value">{ftOverall ? `${ftOverall.key_field_pct}%` : '—'}</div>
            <div className="kpi-sub">
              {baseOverall ? `base model ${baseOverall.key_field_pct}% → +${(ftOverall!.key_field_pct - baseOverall.key_field_pct).toFixed(1)} pts` : 'held-out split'}
            </div>
          </div>
        </div>
        <div className="kpi-tile emerald">
          <div className="kpi-icon">
            <CheckCircle2 size={18} />
          </div>
          <div>
            <div className="kpi-label">Valid JSON replies</div>
            <div className="kpi-value">{ftOverall ? `${ftOverall.json_valid_pct}%` : '—'}</div>
            <div className="kpi-sub">{baseOverall ? `base model ${baseOverall.json_valid_pct}%` : 'orchestrator-parsable'}</div>
          </div>
        </div>
        <div className="kpi-tile cyan">
          <div className="kpi-icon">
            <TrendingDown size={18} />
          </div>
          <div>
            <div className="kpi-label">Eval loss</div>
            <div className="kpi-value">{meta ? meta.final_eval_loss.toFixed(3) : '—'}</div>
            <div className="kpi-sub">{meta ? `train loss ${meta.train_loss.toFixed(3)} · ${meta.epochs} epochs` : ''}</div>
          </div>
        </div>
        <div className="kpi-tile">
          <div className="kpi-icon">
            <Cpu size={18} />
          </div>
          <div>
            <div className="kpi-label">Trained on</div>
            <div className="kpi-value" style={{ fontSize: 17 }}>
              {meta ? meta.gpu.replace('NVIDIA GeForce ', '') : '—'}
            </div>
            <div className="kpi-sub">{meta ? `${fmtDuration(meta.train_runtime_sec)} · peak ${meta.peak_vram_gb} GB VRAM` : ''}</div>
          </div>
        </div>
      </div>

      <div className="grid-warroom">
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">
                <TrendingDown size={16} color="#a78bfa" />
                <span>Training curve</span>
              </div>
              <span className="badge">
                <i className="sw ft" style={{ width: 8, height: 8 }} /> train ·{' '}
                <span style={{ color: 'var(--cyan)' }}>● eval</span>
              </span>
            </div>
            {meta ? <LossChart meta={meta} /> : <div className="empty-note">Train the model to see its loss curve here.</div>}
          </div>

          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">
                <FlaskConical size={16} color="var(--emerald)" />
                <span>Held-out eval · fine-tuned vs base</span>
              </div>
              {report && <span className="badge cyan">{report.val_samples} unseen samples</span>}
            </div>
            {report ? <EvalBars report={report} /> : <div className="empty-note">Run training/eval_local.py to score the model.</div>}
          </div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">
                <Play size={16} color="var(--cyan)" />
                <span>Playground</span>
              </div>
              <div className="seg">
                {(['fast', 'reasoning', 'critic'] as PlaygroundTier[]).map((t) => (
                  <button key={t} className={tier === t ? 'on' : ''} onClick={() => setTier(t)}>
                    {t}
                  </button>
                ))}
              </div>
            </div>
            <div className="preset-row">
              {PRESETS.map((p, i) => (
                <button key={p.label} className={`chip ${preset === i ? 'on' : ''}`} onClick={() => choosePreset(i)}>
                  {p.label}
                </button>
              ))}
            </div>
            <textarea className="text-input prompt-box mono" value={prompt} onChange={(e) => setPrompt(e.target.value)} rows={9} />
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginTop: 10 }}>
              <button className="btn btn-violet" onClick={() => void run()} disabled={running || !online || !prompt.trim()}>
                {running ? <span className="spinner" /> : <Sparkles size={14} />}
                {running ? 'Generating on GPU…' : 'Run fine-tuned model'}
              </button>
              {!online && <span className="mono t-dim" style={{ fontSize: 11 }}>model server offline</span>}
            </div>

            {error && (
              <div className="callout err">
                <XCircle size={14} /> {error}
              </div>
            )}
            {result && (
              <div className="pg-result feed-in">
                <div className="pg-meta">
                  <span className="badge violet">★ {result.model}</span>
                  <span className="badge">{Math.round(result.latency_ms)} ms</span>
                  {result.usage.completion_tokens != null && (
                    <span className="badge">
                      {result.usage.completion_tokens} tok ·{' '}
                      {((result.usage.completion_tokens / result.latency_ms) * 1000).toFixed(1)} tok/s
                    </span>
                  )}
                  <span className={`badge ${result.parsed_json ? 'emerald' : 'amber'}`}>
                    {result.parsed_json ? 'valid JSON' : 'free text'}
                  </span>
                </div>
                <pre className="json-view">
                  {result.parsed_json ? JSON.stringify(result.parsed_json, null, 2) : result.content}
                </pre>
              </div>
            )}
          </div>

          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">
                <Server size={16} color="var(--emerald)" />
                <span>Serving</span>
              </div>
              <Gauge size={15} color="var(--text-muted)" />
            </div>
            <table className="table-compact">
              <tbody>
                <tr>
                  <th>Mode</th>
                  <td>{info?.llm_mode || '—'}</td>
                </tr>
                <tr>
                  <th>Fast tier</th>
                  <td>{info?.fast_model || '—'}</td>
                </tr>
                <tr>
                  <th>Reasoning tier</th>
                  <td>{info?.reasoning_model || '—'}</td>
                </tr>
                <tr>
                  <th>Served models</th>
                  <td>{info?.endpoint.models?.join(', ') || '—'}</td>
                </tr>
                {server && (
                  <>
                    <tr>
                      <th>Precision</th>
                      <td>{server.precision}</td>
                    </tr>
                    <tr>
                      <th>Throughput</th>
                      <td>{server.tokens_per_sec ? `${server.tokens_per_sec} tok/s` : 'warming up'}</td>
                    </tr>
                    <tr>
                      <th>Requests served</th>
                      <td>{server.requests}</td>
                    </tr>
                    <tr>
                      <th>Uptime</th>
                      <td>{fmtDuration(server.uptime_sec)}</td>
                    </tr>
                  </>
                )}
                <tr>
                  <th>Cost per call</th>
                  <td style={{ color: isLocal ? 'var(--emerald)' : undefined }}>
                    {isLocal ? '$0.00 (self-hosted)' : 'per cloud API pricing / $0 offline'}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
