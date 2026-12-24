import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BrainCircuit,
  CheckCircle2,
  Clock3,
  Download,
  DollarSign,
  Gauge,
  Radio,
  Code2,
  FileDiff,
  GitBranch,
  Layers,
  Shield,
  ShieldCheck,
  Terminal,
} from 'lucide-react';
import { api } from '../api';
import type {
  AgentStepTrace,
  GraphResponse,
  IncidentRecord,
  LiveEvent,
  MetricPoint,
  ModelInfo,
} from '../types';

interface Props {
  incident: IncidentRecord | null;
  incidents: IncidentRecord[];
  onSelectIncident: (inc: IncidentRecord) => void;
  liveSeries: MetricPoint[];
  graph: GraphResponse | null;
  onApproveHeal: (id: string) => void;
  approving: boolean;
  onAskCitation: (citationId: string) => void;
  liveEvents: LiveEvent[];
  runningNodes: string[];
  modelInfo: ModelInfo | null;
}

const isFineTuned = (model?: string) => Boolean(model && model.startsWith('zeron-sre'));

function shortModel(model?: string) {
  if (!model) return '';
  if (isFineTuned(model)) return '★ fine-tuned';
  if (model.startsWith('zeron-') && model.endsWith('-tier')) return 'offline';
  const m = model.replace('claude-3-5-sonnet-20241022', 'claude-3.5').replace('gpt-4o-mini', '4o-mini');
  return m.length > 11 ? `${m.slice(0, 10)}…` : m;
}

const EVENT_STYLE: Record<string, { tag: string; tone: string }> = {
  node_started: { tag: 'START', tone: 'cyan' },
  node_completed: { tag: 'DONE', tone: 'emerald' },
  critic_rejected: { tag: 'REJECT', tone: 'amber' },
  awaiting_approval: { tag: 'GATE', tone: 'amber' },
  incident_healed: { tag: 'HEALED', tone: 'emerald' },
  pipeline_failed: { tag: 'FAIL', tone: 'crimson' },
};

function LiveFeed({ events, running }: { events: LiveEvent[]; running: string[] }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (ref.current) ref.current.scrollTop = ref.current.scrollHeight;
  }, [events.length]);
  return (
    <div className="panel">
      <div className="panel-header">
        <div className="panel-title">
          <Radio size={16} color={running.length ? 'var(--crimson)' : 'var(--cyan)'} />
          <span>Live Agent Feed (SSE)</span>
        </div>
        {running.length > 0 ? (
          <span className="badge crimson live-badge">
            <span className="pulse-dot" /> {running.length} agent{running.length > 1 ? 's' : ''} thinking
          </span>
        ) : (
          <span className="badge">{events.length} events</span>
        )}
      </div>
      <div className="terminal" ref={ref}>
        {events.length === 0 && (
          <div className="terminal-line muted">$ waiting for incident stream… inject a fault to watch agents reason live</div>
        )}
        {events.map((e) => {
          const st = EVENT_STYLE[e.event] || { tag: e.event.toUpperCase(), tone: 'muted' };
          return (
            <div key={e.id} className="terminal-line feed-in">
              <span className="t-time">{e.timestamp.slice(11, 19)}</span>
              <span className={`t-tag ${st.tone}`}>{st.tag}</span>
              {e.node && <span className="t-node">{e.node}</span>}
              {e.attempt && <span className="t-dim">#{e.attempt}</span>}
              {e.model_name && (
                <span className={`t-model ${isFineTuned(e.model_name) ? 'ft' : ''}`}>
                  {isFineTuned(e.model_name) ? '★ ' : ''}
                  {e.model_name}
                </span>
              )}
              {e.latency_ms != null && <span className="t-dim">{Math.round(e.latency_ms)}ms</span>}
              {(e.summary || e.error) && <span className="t-msg">{e.error || e.summary}</span>}
            </div>
          );
        })}
        {running.map((n) => (
          <div key={`run-${n}`} className="terminal-line">
            <span className="t-time">········</span>
            <span className="t-tag cyan">RUN</span>
            <span className="t-node">{n}</span>
            <span className="typing">
              <i />
              <i />
              <i />
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

function Kpi({ icon, label, value, sub, tone }: { icon: React.ReactNode; label: string; value: string; sub?: string; tone?: string }) {
  return (
    <div className={`kpi-tile ${tone || ''}`}>
      <div className="kpi-icon">{icon}</div>
      <div>
        <div className="kpi-label">{label}</div>
        <div className="kpi-value">{value}</div>
        {sub && <div className="kpi-sub">{sub}</div>}
      </div>
    </div>
  );
}

const PIPELINE_NODES = [
  { id: 'anomaly_ml', label: 'Anomaly ML', x: 66, y: 85 },
  { id: 'graphrag_context', label: 'GraphRAG', x: 196, y: 85 },
  { id: 'telemetry_detective', label: 'Telemetry Det.', x: 342, y: 42 },
  { id: 'code_archaeologist', label: 'AST Arch.', x: 342, y: 128 },
  { id: 'mitigation_strategist', label: 'Mitigation', x: 488, y: 85 },
  { id: 'critic_verifier', label: 'Critic Judge', x: 626, y: 85 },
  { id: 'guardrail_gate', label: 'Guardrail', x: 764, y: 85 },
  { id: 'healed', label: 'Self-Healed', x: 896, y: 85 },
];

const SERVICE_LAYOUT: Record<string, { x: number; y: number }> = {
  'service:api-gateway': { x: 95, y: 110 },
  'service:auth-service': { x: 255, y: 38 },
  'service:checkout-service': { x: 255, y: 110 },
  'service:recommendation-worker': { x: 255, y: 182 },
  'service:payment-worker': { x: 425, y: 70 },
  'service:orders-db': { x: 425, y: 155 },
};

export function WarRoomView({
  incident,
  incidents,
  onSelectIncident,
  liveSeries,
  graph,
  onApproveHeal,
  approving,
  onAskCitation,
  liveEvents,
  runningNodes,
  modelInfo,
}: Props) {
  const [selectedNodeId, setSelectedNodeId] = useState<string>('critic_verifier');

  const stepByNode = useMemo(() => {
    const map: Record<string, AgentStepTrace> = {};
    for (const s of incident?.agent_trace || []) {
      map[s.node] = s;
    }
    return map;
  }, [incident]);

  const activeStep = stepByNode[selectedNodeId] || incident?.agent_trace[incident.agent_trace.length - 1] || null;

  const sparkService = incident?.primary_service || 'checkout-service';
  const sparkPoints = useMemo(() => {
    return liveSeries.filter((p) => p.service === sparkService).slice(-36);
  }, [liveSeries, sparkService]);

  const sparkSvg = useMemo(() => {
    if (sparkPoints.length < 2) return null;
    const w = 520;
    const h = 115;
    const maxLat = Math.max(120, ...sparkPoints.map((p) => p.latency_ms));
    const pts = sparkPoints.map((p, i) => {
      const x = (i / (sparkPoints.length - 1)) * (w - 20) + 10;
      const y = h - 14 - (p.latency_ms / maxLat) * (h - 28);
      return { x, y, p };
    });
    const pathD = pts.map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`).join(' ');
    const areaD = `${pathD} L ${pts[pts.length - 1].x.toFixed(1)} ${h - 14} L ${pts[0].x.toFixed(1)} ${h - 14} Z`;
    const hasAnomaly = sparkPoints.some((p) => p.is_anomaly);
    return { pts, pathD, areaD, w, h, hasAnomaly };
  }, [sparkPoints]);

  const serviceNodes = useMemo(
    () => (graph?.nodes || []).filter((n) => n.node_type === 'Service'),
    [graph]
  );

  const serviceEdges = useMemo(() => {
    const ids = new Set(serviceNodes.map((n) => n.id));
    return (graph?.edges || []).filter((e) => ids.has(e.source) && ids.has(e.target));
  }, [graph, serviceNodes]);

  const codeFindings = incident?.code_findings || {};
  const critic = incident?.critic_report;
  const trace = incident?.agent_trace || [];
  const llmCost = trace.reduce((acc, s) => acc + (s.cost_usd || 0), 0);
  const ftCalls = trace.filter((s) => isFineTuned(s.model_name)).length;
  const agentModel =
    ftCalls > 0 ? 'Fine-tuned' : modelInfo?.llm_mode === 'live' ? 'Cloud' : trace.length ? 'Deterministic' : '—';

  return (
    <div>
      {incidents.length > 0 && (
        <div className="incident-strip">
          <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>INCIDENTS:</span>
          {incidents.slice(0, 6).map((inc) => (
            <button
              key={inc.id}
              onClick={() => onSelectIncident(inc)}
              className={`badge ${incident?.id === inc.id ? 'cyan' : ''}`}
              style={{ cursor: 'pointer' }}
            >
              <span>{inc.id}</span>
              <span>•</span>
              <span style={{ color: inc.status === 'healed' ? 'var(--emerald)' : 'var(--amber)' }}>
                {inc.status}
              </span>
            </button>
          ))}
        </div>
      )}

      <div className="grid-kpi" style={{ marginBottom: 16 }}>
        <Kpi
          icon={<Gauge size={18} />}
          label="Incident"
          value={incident ? incident.status.replace('_', ' ').toUpperCase() : 'STANDBY'}
          sub={incident ? `${incident.id} · ${incident.severity}` : 'no active incident'}
          tone={!incident ? '' : incident.status === 'healed' ? 'emerald' : runningNodes.length ? 'crimson' : 'amber'}
        />
        <Kpi
          icon={<Clock3 size={18} />}
          label="MTTD / MTTR"
          value={incident?.mttd_seconds != null ? `${incident.mttd_seconds}s` : runningNodes.length ? 'live…' : '—'}
          sub={incident?.mttr_seconds != null ? `healed in ${incident.mttr_seconds}s` : 'time to diagnose'}
          tone="cyan"
        />
        <Kpi
          icon={<ShieldCheck size={18} />}
          label="Critic Verifier"
          value={critic ? (critic.passed ? 'PASSED' : 'BLOCKED') : '—'}
          sub={critic ? `${critic.attempts || 1} attempt(s) · conf ${incident?.mitigation ? Math.round(incident.mitigation.confidence_score * 100) : 0}%` : 'syntax · safety · citations'}
          tone={critic ? (critic.passed ? 'emerald' : 'crimson') : ''}
        />
        <Kpi
          icon={ftCalls ? <BrainCircuit size={18} /> : <DollarSign size={18} />}
          label="Agent LLM"
          value={agentModel}
          sub={trace.length ? `${ftCalls}/${trace.filter((s) => s.tokens_in > 0).length} calls · $${llmCost.toFixed(4)}` : modelInfo?.reasoning_model || ''}
          tone={ftCalls ? 'violet' : ''}
        />
      </div>

      {/* Hero 1: Interactive Live Multi-Agent Pipeline SVG */}
      <div className="panel">
        <div className="panel-header">
          <div className="panel-title">
            <Activity size={16} color="var(--cyan)" />
            <span>Autonomous Multi-Agent Pipeline + Critic Verifier (SSE Live)</span>
          </div>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            {critic && (
              <span className={`badge ${critic.passed ? 'emerald' : 'amber'}`}>
                <ShieldCheck size={12} />
                Critic {critic.passed ? 'PASS' : 'RETRY'} ({critic.attempts || 1}x)
              </span>
            )}
            {incident?.mttd_seconds != null && (
              <span className="badge cyan">MTTD: {incident.mttd_seconds}s</span>
            )}
            {incident?.mttr_seconds != null && (
              <span className="badge emerald">MTTR: {incident.mttr_seconds}s</span>
            )}
            <span className={`badge ${incident?.status === 'healed' ? 'emerald' : incident ? 'amber' : ''}`}>
              {incident ? incident.status.toUpperCase() : 'STANDBY — INJECT CHAOS TO TRIGGER'}
            </span>
          </div>
        </div>

        <div className="hscroll">
        <svg className="pipeline-svg" viewBox="0 0 965 172" style={{ width: '100%', height: 158, display: 'block' }}>
          <defs>
            <marker id="arrowCyan" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
              <path d="M0,0 L6,3 L0,6 Z" fill="#06B6D4" />
            </marker>
            <marker id="arrowSlate" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
              <path d="M0,0 L6,3 L0,6 Z" fill="#475569" />
            </marker>
          </defs>

          {[
            ['anomaly_ml', 'graphrag_context'],
            ['graphrag_context', 'telemetry_detective'],
            ['graphrag_context', 'code_archaeologist'],
            ['telemetry_detective', 'mitigation_strategist'],
            ['code_archaeologist', 'mitigation_strategist'],
            ['mitigation_strategist', 'critic_verifier'],
            ['critic_verifier', 'guardrail_gate'],
            ['guardrail_gate', 'healed'],
          ].map(([fromId, toId]) => {
            const a = PIPELINE_NODES.find((n) => n.id === fromId)!;
            const b = PIPELINE_NODES.find((n) => n.id === toId)!;
            const active = Boolean(stepByNode[toId]);
            const flowing = runningNodes.includes(toId);
            return (
              <line
                key={`${fromId}-${toId}`}
                className={flowing ? 'edge-flow' : undefined}
                x1={a.x + 52}
                y1={a.y}
                x2={b.x - 54}
                y2={b.y}
                stroke={flowing ? '#a78bfa' : active ? '#06B6D4' : '#334155'}
                strokeWidth={active || flowing ? 2.2 : 1.5}
                strokeDasharray={flowing ? '6 5' : active ? undefined : '4 4'}
                markerEnd={active ? 'url(#arrowCyan)' : 'url(#arrowSlate)'}
              />
            );
          })}

          {PIPELINE_NODES.map((node) => {
            const step = stepByNode[node.id];
            const isSelected = selectedNodeId === node.id;
            const running = runningNodes.includes(node.id);
            const ft = isFineTuned(step?.model_name);
            let stroke = '#334155';
            let fill = '#0D131F';
            let textCol = '#94A3B8';
            if (step?.status === 'completed' || step?.status === 'retried') {
              stroke = node.id === 'healed' ? '#10B981' : '#06B6D4';
              fill = node.id === 'healed' ? 'rgba(16,185,129,0.14)' : 'rgba(6,182,212,0.12)';
              textCol = '#E2E8F0';
            } else if (step?.status === 'blocked') {
              stroke = '#F59E0B';
              fill = 'rgba(245,158,11,0.14)';
              textCol = '#FDE68A';
            }
            if (running) {
              stroke = '#a78bfa';
              fill = 'rgba(139,92,246,0.18)';
              textCol = '#ede9fe';
            } else if (ft && step) {
              stroke = '#a78bfa';
            }
            return (
              <g
                key={node.id}
                transform={`translate(${node.x - 52}, ${node.y - 24})`}
                style={{ cursor: 'pointer' }}
                className={running ? 'node-running' : undefined}
                onClick={() => setSelectedNodeId(node.id)}
              >
                <rect
                  width={104}
                  height={48}
                  rx={10}
                  fill={fill}
                  stroke={isSelected ? '#F8FAFC' : stroke}
                  strokeWidth={isSelected ? 2 : 1.5}
                />
                <text
                  x={52}
                  y={21}
                  textAnchor="middle"
                  fill={textCol}
                  fontSize="11"
                  fontWeight="700"
                  fontFamily="Inter, sans-serif"
                >
                  {node.label}
                </text>
                <text
                  x={52}
                  y={37}
                  textAnchor="middle"
                  fill={step ? stroke : '#64748B'}
                  fontSize="9.5"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {running
                    ? 'thinking…'
                    : step
                    ? `${Math.round(step.latency_ms)}ms • ${shortModel(step.model_name) || step.model_tier}`
                    : 'idle'}
                </text>
              </g>
            );
          })}
        </svg>
        </div>

        {activeStep && (
          <div
            style={{
              marginTop: 8,
              padding: '10px 12px',
              borderRadius: 8,
              background: 'rgba(6, 9, 15, 0.72)',
              border: '1px solid var(--border-slate)',
              display: 'flex',
              justifyContent: 'space-between',
              gap: 12,
              flexWrap: 'wrap',
              alignItems: 'center',
            }}
          >
            <div style={{ flex: 1, minWidth: 260 }}>
              <div className="mono" style={{ fontSize: 11, color: 'var(--cyan)', marginBottom: 3 }}>
                NODE TRACE: {activeStep.node} [{activeStep.model_name}]
                {isFineTuned(activeStep.model_name) && <span className="ft-pill">★ FINE-TUNED</span>}
              </div>
              <div style={{ fontSize: 13, color: 'var(--text-primary)' }}>{activeStep.summary}</div>
            </div>
            <div style={{ display: 'flex', gap: 8 }}>
              <span className="badge">{activeStep.latency_ms} ms</span>
              <span className="badge cyan">{activeStep.model_tier}</span>
              {activeStep.tokens_in + activeStep.tokens_out > 0 && (
                <span className="badge">{activeStep.tokens_in + activeStep.tokens_out} tok</span>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Main 2-column grid */}
      <div className="grid-warroom">
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <LiveFeed events={liveEvents} running={runningNodes} />

          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">
                <Activity size={16} color={sparkSvg?.hasAnomaly ? 'var(--crimson)' : 'var(--emerald)'} />
                <span>Real-Time Anomaly Sparkline ({sparkService})</span>
              </div>
              <span className={`badge ${sparkSvg?.hasAnomaly ? 'crimson' : 'emerald'}`}>
                {sparkSvg?.hasAnomaly ? 'ISOLATION FOREST + Z-SCORE SPIKE' : 'BASELINE NOMINAL'}
              </span>
            </div>

            {sparkSvg ? (
              <svg viewBox={`0 0 ${sparkSvg.w} ${sparkSvg.h}`} style={{ width: '100%', height: 120 }}>
                <defs>
                  <linearGradient id="sparkGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop
                      offset="0%"
                      stopColor={sparkSvg.hasAnomaly ? '#EF4444' : '#10B981'}
                      stopOpacity="0.35"
                    />
                    <stop
                      offset="100%"
                      stopColor={sparkSvg.hasAnomaly ? '#EF4444' : '#10B981'}
                      stopOpacity="0.0"
                    />
                  </linearGradient>
                </defs>
                <path d={sparkSvg.areaD} fill="url(#sparkGrad)" />
                <path
                  d={sparkSvg.pathD}
                  fill="none"
                  stroke={sparkSvg.hasAnomaly ? '#EF4444' : '#10B981'}
                  strokeWidth="2.4"
                />
                {sparkSvg.pts.map((pt, idx) =>
                  pt.p.is_anomaly ? (
                    <circle key={idx} cx={pt.x} cy={pt.y} r="3.6" fill="#EF4444" stroke="#06090F" strokeWidth="1.2" />
                  ) : null
                )}
              </svg>
            ) : (
              <div className="mono" style={{ fontSize: 12, color: 'var(--text-muted)', padding: 20 }}>
                Collecting rolling telemetry ticks...
              </div>
            )}

            <div style={{ marginTop: 12 }}>
              <div className="panel-header" style={{ marginBottom: 8 }}>
                <span className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                  TF-IDF COMPRESSED LOG SIGNATURES
                </span>
                {incident?.log_compression && (
                  <span className="badge cyan">
                    {incident.log_compression.raw_log_count} logs → {incident.log_compression.compressed_cluster_count}{' '}
                    clusters ({(incident.log_compression.compression_ratio * 100).toFixed(1)}%)
                  </span>
                )}
              </div>

              {(incident?.log_compression?.clusters || []).length > 0 ? (
                incident!.log_compression!.clusters.slice(0, 4).map((cl) => (
                  <div key={cl.cluster_id} className="log-row">
                    <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                      <span className="mono" style={{ fontSize: 11, color: cl.severity === 'ERROR' ? 'var(--crimson)' : 'var(--amber)' }}>
                        {cl.cluster_id} • {cl.service} • {cl.severity}
                      </span>
                      <span className="badge">{cl.count}× occurrences</span>
                    </div>
                    <div className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)', wordBreak: 'break-word' }}>
                      {cl.template}
                    </div>
                  </div>
                ))
              ) : (
                <div className="mono" style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  No fault log clusters active. Inject a chaos scenario to watch TF-IDF log compression.
                </div>
              )}
            </div>
          </div>

          {/* Interactive GraphRAG Blast Radius SVG */}
          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">
                <GitBranch size={16} color="var(--amber)" />
                <span>2-Hop GraphRAG Blast Radius</span>
              </div>
              <div style={{ display: 'flex', gap: 6 }}>
                <span className="badge crimson">Root</span>
                <span className="badge amber">Impacted</span>
                <span className="badge emerald">Healthy</span>
              </div>
            </div>

            <div className="hscroll">
            <svg className="blast-svg" viewBox="0 0 530 220" style={{ width: '100%', height: 215 }}>
              {serviceEdges.map((e, idx) => {
                const src = SERVICE_LAYOUT[e.source];
                const dst = SERVICE_LAYOUT[e.target];
                if (!src || !dst) return null;
                return (
                  <line
                    key={idx}
                    x1={src.x}
                    y1={src.y}
                    x2={dst.x}
                    y2={dst.y}
                    stroke={e.in_blast_radius ? '#F59E0B' : '#334155'}
                    strokeWidth={e.in_blast_radius ? 2.2 : 1.3}
                    strokeDasharray={e.in_blast_radius ? undefined : '4 3'}
                  />
                );
              })}

              {serviceNodes.map((n) => {
                const pos = SERVICE_LAYOUT[n.id];
                if (!pos) return null;
                const col =
                  n.blast_status === 'root'
                    ? '#EF4444'
                    : n.blast_status === 'impacted'
                    ? '#F59E0B'
                    : '#10B981';
                const fill =
                  n.blast_status === 'root'
                    ? 'rgba(239,68,68,0.22)'
                    : n.blast_status === 'impacted'
                    ? 'rgba(245,158,11,0.16)'
                    : 'rgba(16,185,129,0.1)';
                return (
                  <g key={n.id} transform={`translate(${pos.x}, ${pos.y})`}>
                    {n.blast_status === 'root' && (
                      <circle r="30" fill="none" stroke="#EF4444" strokeOpacity="0.45" strokeWidth="2">
                        <animate attributeName="r" values="24;34;24" dur="1.8s" repeatCount="indefinite" />
                        <animate attributeName="opacity" values="0.7;0.1;0.7" dur="1.8s" repeatCount="indefinite" />
                      </circle>
                    )}
                    <rect
                      x={-66}
                      y={-18}
                      width={132}
                      height={36}
                      rx={8}
                      fill={fill}
                      stroke={col}
                      strokeWidth={n.blast_status === 'healthy' ? 1.3 : 2}
                    />
                    <text
                      x={0}
                      y={4}
                      textAnchor="middle"
                      fill="#F8FAFC"
                      fontSize="11"
                      fontWeight="600"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {n.label}
                    </text>
                  </g>
                );
              })}
            </svg>
            </div>
          </div>
        </div>

        {/* Right Column: AST Root-Cause, Critic & HITL Patch Card */}
        <div className="panel" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div className="panel-header" style={{ marginBottom: 0 }}>
            <div className="panel-title">
              <FileDiff size={16} color="var(--cyan)" />
              <span>AST Diagnosis, Critic & HITL Patch Gate</span>
            </div>
            {incident?.mitigation && (
              <span className="badge cyan">
                Confidence {(incident.mitigation.confidence_score * 100).toFixed(0)}%
              </span>
            )}
          </div>

          {!incident ? (
            <div style={{ padding: '36px 16px', textAlign: 'center', color: 'var(--text-secondary)' }}>
              <Layers size={34} color="var(--cyan)" style={{ marginBottom: 10 }} />
              <div style={{ fontSize: 15, fontWeight: 600, marginBottom: 6 }}>War-Room Ready</div>
              <div style={{ fontSize: 13, color: 'var(--text-muted)' }}>
                Select a chaos fault in the top command bar and click <strong>Inject Fault</strong> to stream
                anomaly ML, 2-hop GraphRAG, Python AST inspection, Critic safety verification, and HITL gating.
              </div>
            </div>
          ) : (
            <>
              <div>
                <div style={{ fontSize: 15, fontWeight: 700, marginBottom: 6 }}>{incident.title}</div>
                <p style={{ margin: 0, fontSize: 13, lineHeight: 1.55, color: 'var(--text-secondary)' }}>
                  {incident.mitigation?.root_cause_summary || (
                    <span className="shimmer-text">Agents correlating telemetry, AST and GraphRAG evidence…</span>
                  )}
                </p>
              </div>

              {/* AST Localization Badge Strip */}
              {Boolean(codeFindings.function_name) && (
                <div
                  style={{
                    padding: '8px 10px',
                    borderRadius: 8,
                    background: 'rgba(6, 182, 212, 0.07)',
                    border: '1px solid rgba(6, 182, 212, 0.25)',
                    display: 'flex',
                    alignItems: 'center',
                    gap: 8,
                    flexWrap: 'wrap',
                  }}
                >
                  <Code2 size={14} color="var(--cyan)" />
                  <span className="mono" style={{ fontSize: 11, color: '#e2e8f0' }}>
                    {String(codeFindings.file_path)}:{String(codeFindings.start_line || '')}–
                    {String(codeFindings.end_line || '')} ({String(codeFindings.function_name)})
                  </span>
                  {Array.isArray(codeFindings.ast_patterns) &&
                    (codeFindings.ast_patterns as string[]).map((pat) => (
                      <span key={pat} className="badge amber">
                        AST: {pat}
                      </span>
                    ))}
                </div>
              )}

              {/* Citations */}
              {incident.mitigation && incident.mitigation.citations.length > 0 && (
                <div>
                  <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 6 }}>
                    VERIFIED EVIDENCE CITATIONS (CLICK TO ASK COPILOT):
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    {incident.mitigation.citations.map((cid) => (
                      <button
                        key={cid}
                        className="badge cyan"
                        style={{ cursor: 'pointer' }}
                        onClick={() => onAskCitation(cid)}
                      >
                        {cid}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Unified Fix Diff */}
              {incident.mitigation?.fix_diff && (
                <div>
                  <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 6 }}>
                    PROPOSED UNIFIED GIT FIX PR ({incident.mitigation.suspected_file || 'patch'}):
                  </div>
                  <div className="diff-box">
                    {incident.mitigation.fix_diff.split('\n').map((line, i) => {
                      const cls =
                        line.startsWith('+') && !line.startsWith('+++')
                          ? 'diff-line-add'
                          : line.startsWith('-') && !line.startsWith('---')
                          ? 'diff-line-del'
                          : 'diff-line-ctx';
                      return (
                        <span key={i} className={cls}>
                          {line || ' '}
                        </span>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Rollback Command */}
              {incident.mitigation?.rollback_command && (
                <div>
                  <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 6 }}>
                    ROLLBACK / MITIGATION COMMAND:
                  </div>
                  <div
                    className="mono"
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 8,
                      padding: '8px 10px',
                      borderRadius: 8,
                      background: '#04070d',
                      border: '1px solid var(--border-slate)',
                      fontSize: 11,
                      color: '#bae6fd',
                      overflowX: 'auto',
                    }}
                  >
                    <Terminal size={13} />
                    <span>{incident.mitigation.rollback_command}</span>
                  </div>
                </div>
              )}

              {/* Guardrail Status & HITL Approval */}
              <div
                style={{
                  marginTop: 'auto',
                  padding: 12,
                  borderRadius: 10,
                  border: `1px solid ${
                    incident.status === 'healed'
                      ? 'rgba(16,185,129,0.42)'
                      : 'rgba(245,158,11,0.42)'
                  }`,
                  background:
                    incident.status === 'healed'
                      ? 'rgba(16,185,129,0.08)'
                      : 'rgba(245,158,11,0.08)',
                }}
              >
                {incident.status === 'investigating' || incident.status === 'detecting' ? (
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                    <span className="spinner" />
                    <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
                      Investigation in progress — the guardrail gate opens once the Critic approves a patch.
                    </div>
                  </div>
                ) : incident.status === 'healed' ? (
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      <CheckCircle2 size={18} color="var(--emerald)" />
                      <div>
                        <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--emerald)' }}>
                          Incident Healed & Live Sandbox Patched
                        </div>
                        <div className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                          Stored {incident.learned_postmortem_id} into GraphRAG memory
                        </div>
                      </div>
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                      <span className="badge emerald">MTTR {incident.mttr_seconds}s</span>
                      <a
                        className="btn btn-cyan"
                        href={api.postmortemUrl(incident.id)}
                        download={`${incident.id}-postmortem.md`}
                        title="Timeline, MTTD/MTTR, blast radius, AST culprit, critic report, applied diff, citations"
                        style={{ textDecoration: 'none' }}
                      >
                        <Download size={14} />
                        Download Postmortem (.md)
                      </a>
                    </div>
                  </div>
                ) : (
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, flex: 1 }}>
                      <Shield size={18} color="var(--amber)" />
                      <div>
                        <div style={{ fontSize: 13, fontWeight: 700, color: '#fde68a' }}>
                          Guardrail Gate: write_action_blocked
                        </div>
                        <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                          Autonomous mutation paused pending human operator authorization.
                        </div>
                      </div>
                    </div>
                    <button
                      className="btn btn-heal"
                      onClick={() => onApproveHeal(incident.id)}
                      disabled={approving}
                    >
                      <AlertTriangle size={14} />
                      {approving ? 'Healing...' : 'Approve & Self-Heal'}
                    </button>
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
