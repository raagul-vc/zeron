import { useEffect, useMemo, useRef, useState } from 'react';
import { BookOpen, Box, FileWarning, GitCommitHorizontal, Link2, Search, Server, Sparkles, X } from 'lucide-react';
import { api } from '../api';
import type { CitationItem, GraphNode, GraphResponse } from '../types';

interface Props {
  graph: GraphResponse | null;
}

type NodeType = 'Service' | 'Endpoint' | 'GitCommit' | 'Postmortem' | 'Runbook';

const TYPE_META: Record<NodeType, { color: string; label: string; icon: typeof Server }> = {
  Service: { color: '#22d3ee', label: 'Services', icon: Server },
  Endpoint: { color: '#64748b', label: 'Endpoints', icon: Box },
  GitCommit: { color: '#a78bfa', label: 'Commits', icon: GitCommitHorizontal },
  Postmortem: { color: '#fb7185', label: 'Postmortems', icon: FileWarning },
  Runbook: { color: '#34d399', label: 'Runbooks', icon: BookOpen },
};
const TYPES = Object.keys(TYPE_META) as NodeType[];
const BLAST_COLOR = { root: '#ef4444', impacted: '#f59e0b', healthy: '#10b981' } as const;
const SATELLITE_ORDER: Record<string, number> = { Endpoint: 0, GitCommit: 1, Runbook: 2, Postmortem: 3 };

const W = 1000;
const H = 640;
const CX = W / 2;
const CY = H / 2;

interface Placed {
  node: GraphNode;
  x: number;
  y: number;
}

/** Deterministic hub layout: services on a ring, each service's evidence fanned outward around it. */
function layout(nodes: GraphNode[]): Map<string, Placed> {
  const out = new Map<string, Placed>();
  const services = nodes.filter((n) => n.node_type === 'Service');
  const ringR = Math.min(W, H) * 0.25;
  const angleOf = new Map<string, number>();
  services.forEach((s, i) => {
    const a = -Math.PI / 2 + (i / Math.max(1, services.length)) * Math.PI * 2;
    angleOf.set(s.service || s.label, a);
    out.set(s.id, { node: s, x: CX + ringR * Math.cos(a), y: CY + ringR * Math.sin(a) });
  });

  const groups = new Map<string, GraphNode[]>();
  const orphans: GraphNode[] = [];
  for (const n of nodes) {
    if (n.node_type === 'Service') continue;
    const key = n.service || '';
    if (!angleOf.has(key)) {
      orphans.push(n);
      continue;
    }
    groups.set(key, [...(groups.get(key) || []), n]);
  }
  for (const [svc, members] of groups) {
    members.sort((a, b) => (SATELLITE_ORDER[a.node_type] ?? 9) - (SATELLITE_ORDER[b.node_type] ?? 9) || a.id.localeCompare(b.id));
    const base = angleOf.get(svc)!;
    const hub = out.get(services.find((s) => (s.service || s.label) === svc)!.id)!;
    const span = Math.min(Math.PI * 0.95, 0.42 * members.length);
    const r = 92 + Math.max(0, members.length - 5) * 6;
    members.forEach((m, i) => {
      const t = members.length === 1 ? 0 : i / (members.length - 1) - 0.5;
      const a = base + t * span;
      out.set(m.id, { node: m, x: hub.x + r * Math.cos(a), y: hub.y + r * Math.sin(a) });
    });
  }
  orphans.forEach((n, i) => {
    const a = (i / Math.max(1, orphans.length)) * Math.PI * 2;
    out.set(n.id, { node: n, x: CX + 40 * Math.cos(a), y: CY + 40 * Math.sin(a) });
  });
  return out;
}

function NodeShape({ type, r, fill, stroke, strokeWidth, dashed }: {
  type: string; r: number; fill: string; stroke: string; strokeWidth: number; dashed?: boolean;
}) {
  const common = { fill, stroke, strokeWidth, strokeDasharray: dashed ? '3 2' : undefined };
  if (type === 'GitCommit') return <rect x={-r} y={-r} width={r * 2} height={r * 2} transform="rotate(45)" rx={2} {...common} />;
  if (type === 'Postmortem' || type === 'Runbook') return <rect x={-r} y={-r} width={r * 2} height={r * 2} rx={3} {...common} />;
  return <circle r={r} {...common} />;
}

const META_KEYS: Array<[string, string]> = [
  ['title', 'Title'], ['file_path', 'File'], ['function_name', 'Function'], ['line_number', 'Line'],
  ['author', 'Author'], ['root_cause', 'Root cause'], ['resolution', 'Resolution'], ['content', 'Runbook'],
  ['tier', 'Tier'], ['language', 'Language'], ['endpoint', 'Endpoint'], ['created_at', 'Created'],
];

export function GraphExplorerView({ graph }: Props) {
  const stageRef = useRef<HTMLDivElement>(null);
  // On narrow screens the canvas scrolls sideways: start centred on the graph
  useEffect(() => {
    const el = stageRef.current;
    if (el && el.scrollWidth > el.clientWidth) el.scrollLeft = (el.scrollWidth - el.clientWidth) / 2;
  }, [graph == null]);
  const [query, setQuery] = useState('checkout-service N+1 SQL timeout');
  const [serviceFilter, setServiceFilter] = useState('');
  const [hits, setHits] = useState<CitationItem[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [hovered, setHovered] = useState<string | null>(null);
  const [hiddenTypes, setHiddenTypes] = useState<Set<string>>(new Set());

  const nodes = graph?.nodes || [];
  const edges = graph?.edges || [];
  const placed = useMemo(() => layout(nodes), [nodes]);
  const services = useMemo(() => nodes.filter((n) => n.node_type === 'Service').map((n) => n.service || n.label), [nodes]);
  const displayHits = hits ?? graph?.search_hits ?? [];
  const hitRank = useMemo(() => new Map(displayHits.map((h, i) => [h.citation_id, i + 1])), [displayHits]);

  const neighbours = useMemo(() => {
    const m = new Map<string, Set<string>>();
    for (const e of edges) {
      if (!m.has(e.source)) m.set(e.source, new Set());
      if (!m.has(e.target)) m.set(e.target, new Set());
      m.get(e.source)!.add(e.target);
      m.get(e.target)!.add(e.source);
    }
    return m;
  }, [edges]);

  const focus = hovered || selected;
  const focusSet = focus ? new Set([focus, ...(neighbours.get(focus) || [])]) : null;
  const selectedNode = selected ? nodes.find((n) => n.id === selected) : undefined;

  const runQuery = async () => {
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.searchGraph(query, serviceFilter || undefined, 8);
      setHits(res);
      if (res[0]) setSelected(res[0].citation_id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  const toggleType = (t: string) =>
    setHiddenTypes((prev) => {
      const next = new Set(prev);
      if (next.has(t)) next.delete(t);
      else next.add(t);
      return next;
    });

  const maxBm25 = Math.max(1e-6, ...displayHits.map((h) => h.bm25_score ?? 0));
  const typeCount = (t: string) => nodes.filter((n) => n.node_type === t).length;

  return (
    <div className="graph-layout">
      {/* ---------------- graph canvas ---------------- */}
      <section className="panel graph-canvas-panel">
        <div className="panel-header">
          <div className="panel-title">
            <Sparkles size={16} color="var(--cyan)" />
            <span>Knowledge Graph</span>
            {graph?.root_service && <span className="badge crimson">root: {graph.root_service}</span>}
          </div>
          <div className="type-legend">
            {TYPES.map((t) => {
              const Icon = TYPE_META[t].icon;
              const off = hiddenTypes.has(t);
              return (
                <button
                  key={t}
                  className={`legend-chip ${off ? 'off' : ''}`}
                  onClick={() => toggleType(t)}
                  title={off ? `Show ${TYPE_META[t].label}` : `Hide ${TYPE_META[t].label}`}
                  style={{ ['--chip' as string]: TYPE_META[t].color }}
                >
                  <Icon size={11} />
                  {TYPE_META[t].label} <b>{typeCount(t)}</b>
                </button>
              );
            })}
          </div>
        </div>

        <div className="graph-stage" ref={stageRef}>
          {nodes.length === 0 ? (
            <div className="empty-note">Loading knowledge graph…</div>
          ) : (
            <svg viewBox={`0 0 ${W} ${H}`} className="kg-svg" role="img" aria-label="ZERON knowledge graph">
              <defs>
                <radialGradient id="kgGlow" cx="50%" cy="50%" r="50%">
                  <stop offset="0%" stopColor="rgba(34,211,238,0.10)" />
                  <stop offset="100%" stopColor="rgba(34,211,238,0)" />
                </radialGradient>
                <filter id="kgBlur" x="-50%" y="-50%" width="200%" height="200%">
                  <feGaussianBlur stdDeviation="5" />
                </filter>
              </defs>
              <circle cx={CX} cy={CY} r={Math.min(W, H) * 0.25} fill="url(#kgGlow)" stroke="rgba(148,163,184,0.08)" strokeDasharray="4 6" />

              {edges.map((e, i) => {
                const a = placed.get(e.source);
                const b = placed.get(e.target);
                if (!a || !b) return null;
                if (hiddenTypes.has(a.node.node_type) || hiddenTypes.has(b.node.node_type)) return null;
                const touchesFocus = focus && (e.source === focus || e.target === focus);
                const dim = focusSet && !touchesFocus;
                const isServiceLink = a.node.node_type === 'Service' && b.node.node_type === 'Service';
                const stroke = touchesFocus ? '#22d3ee' : e.in_blast_radius && isServiceLink ? '#f59e0b' : 'rgba(148,163,184,0.22)';
                return (
                  <line
                    key={i}
                    x1={a.x} y1={a.y} x2={b.x} y2={b.y}
                    stroke={stroke}
                    strokeWidth={touchesFocus ? 2 : isServiceLink ? 1.6 : 0.9}
                    strokeOpacity={dim ? 0.18 : 1}
                    className={e.in_blast_radius && isServiceLink && !dim ? 'edge-flow' : undefined}
                  />
                );
              })}

              {[...placed.values()].map(({ node, x, y }) => {
                if (hiddenTypes.has(node.node_type)) return null;
                const meta = TYPE_META[node.node_type as NodeType] || TYPE_META.Endpoint;
                const isService = node.node_type === 'Service';
                const r = isService ? 17 : node.node_type === 'Endpoint' ? 5 : 8;
                const rank = hitRank.get(node.id);
                const isSel = node.id === selected;
                const dim = focusSet && !focusSet.has(node.id);
                const learned = node.node_type === 'Postmortem' && String(node.label).includes('Self-Learned');
                const ring = isService ? BLAST_COLOR[node.blast_status] : meta.color;
                return (
                  <g
                    key={node.id}
                    transform={`translate(${x},${y})`}
                    className="kg-node"
                    opacity={dim ? 0.25 : 1}
                    onMouseEnter={() => setHovered(node.id)}
                    onMouseLeave={() => setHovered(null)}
                    onClick={() => setSelected(isSel ? null : node.id)}
                  >
                    {(rank || isSel || (isService && node.blast_status === 'root')) && (
                      <circle r={r + 9} fill={isService && node.blast_status === 'root' ? '#ef4444' : '#22d3ee'} opacity={0.35} filter="url(#kgBlur)" />
                    )}
                    <NodeShape
                      type={node.node_type}
                      r={r}
                      fill={isService ? 'rgba(13,19,31,0.95)' : meta.color}
                      stroke={isSel ? '#ffffff' : ring}
                      strokeWidth={isService ? 2.5 : isSel ? 2 : 1}
                      dashed={learned}
                    />
                    {isService && (
                      <>
                        <circle r={4} fill={BLAST_COLOR[node.blast_status]} />
                        <text y={r + 15} textAnchor="middle" className="kg-label">{node.label}</text>
                      </>
                    )}
                    {!isService && (isSel || hovered === node.id) && (
                      <text y={-r - 7} textAnchor="middle" className="kg-label kg-label-sm">
                        {node.id.length > 34 ? `${node.id.slice(0, 33)}…` : node.id}
                      </text>
                    )}
                    {rank && (
                      <g transform={`translate(${r + 3},${-r - 3})`}>
                        <circle r={7} fill="#0891b2" stroke="#06090f" strokeWidth={1.5} />
                        <text y={3} textAnchor="middle" className="kg-rank">{rank}</text>
                      </g>
                    )}
                  </g>
                );
              })}
            </svg>
          )}
          <div className="graph-footnote mono">
            <span><i style={{ background: BLAST_COLOR.root }} /> root</span>
            <span><i style={{ background: BLAST_COLOR.impacted }} /> impacted</span>
            <span><i style={{ background: BLAST_COLOR.healthy }} /> healthy</span>
            <span>dashed = self-learned postmortem · numbers = search rank · click a node to inspect</span>
          </div>
        </div>
      </section>

      {/* ---------------- side: search + inspector ---------------- */}
      <aside className="graph-side">
        <section className="panel">
          <div className="panel-title" style={{ marginBottom: 10 }}>
            <Search size={15} color="var(--cyan)" />
            <span>Hybrid RRF Search</span>
          </div>
          <div className="search-row">
            <input
              className="text-input mono"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && void runQuery()}
              placeholder="symptom, service, commit…"
              aria-label="GraphRAG query"
            />
            <button className="btn btn-cyan" onClick={() => void runQuery()} disabled={loading} aria-label="Search">
              {loading ? <span className="spinner" /> : <Search size={14} />}
            </button>
          </div>
          <select className="select-input mono" style={{ width: '100%', marginTop: 8 }} value={serviceFilter} onChange={(e) => setServiceFilter(e.target.value)}>
            <option value="">Auto-detect service</option>
            {services.map((s) => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
          {error && <div className="mono" style={{ color: '#fbbf24', fontSize: 11, marginTop: 8 }}>{error}</div>}

          <div className="score-legend mono">
            <span><i className="sg" /> graph</span>
            <span><i className="sb" /> bm25</span>
            <span><i className="ss" /> semantic</span>
          </div>
          <ol className="hit-list">
            {displayHits.map((h, i) => {
              const g = h.graph_score ?? 0;
              const b = (h.bm25_score ?? 0) / maxBm25;
              const s = h.semantic_score ?? h.vector_score ?? 0;
              const tot = Math.max(1e-6, g + b + s);
              const color = TYPE_META[h.node_type as NodeType]?.color || '#94a3b8';
              return (
                <li key={h.citation_id}>
                  <button
                    className={`hit-row ${selected === h.citation_id ? 'active' : ''}`}
                    onClick={() => setSelected(h.citation_id)}
                    onMouseEnter={() => setHovered(h.citation_id)}
                    onMouseLeave={() => setHovered(null)}
                  >
                    <span className="hit-rank">{i + 1}</span>
                    <span className="hit-body">
                      <span className="hit-top">
                        <span className="mono hit-id" style={{ color }}>{h.citation_id}</span>
                        <span className="mono hit-rrf">{(h.rrf_score ?? h.score).toFixed(3)}</span>
                      </span>
                      <span className="hit-title">{h.title}</span>
                      <span className="hit-bar" title={`graph ${g.toFixed(2)} · bm25 ${(h.bm25_score ?? 0).toFixed(2)} · semantic ${s.toFixed(2)} · hops ${h.graph_hops === 99 ? '∞' : h.graph_hops}`}>
                        <i className="sg" style={{ width: `${(g / tot) * 100}%` }} />
                        <i className="sb" style={{ width: `${(b / tot) * 100}%` }} />
                        <i className="ss" style={{ width: `${(s / tot) * 100}%` }} />
                      </span>
                    </span>
                  </button>
                </li>
              );
            })}
            {displayHits.length === 0 && <li className="empty-note">Search to rank evidence.</li>}
          </ol>
        </section>

        <section className="panel inspector">
          {selectedNode ? (
            <>
              <div className="inspector-head">
                <span className="badge" style={{ color: TYPE_META[selectedNode.node_type as NodeType]?.color }}>
                  {selectedNode.node_type}
                </span>
                <span className={`badge ${selectedNode.blast_status === 'root' ? 'crimson' : selectedNode.blast_status === 'impacted' ? 'amber' : 'emerald'}`}>
                  {selectedNode.blast_status}
                </span>
                <button className="icon-btn" onClick={() => setSelected(null)} aria-label="Close inspector">
                  <X size={13} />
                </button>
              </div>
              <div className="inspector-title">{selectedNode.label}</div>
              <div className="mono inspector-id">{selectedNode.id}</div>
              <dl className="kv">
                {selectedNode.service && (
                  <>
                    <dt>Service</dt>
                    <dd className="mono">{selectedNode.service}</dd>
                  </>
                )}
                {META_KEYS.filter(([k]) => selectedNode.metadata?.[k] != null && String(selectedNode.metadata[k]) !== '' && String(selectedNode.metadata[k]) !== selectedNode.label).map(([k, label]) => (
                  <FragmentKV key={k} label={label} value={String(selectedNode.metadata[k])} />
                ))}
              </dl>
              {(neighbours.get(selectedNode.id)?.size || 0) > 0 && (
                <>
                  <div className="inspector-sub"><Link2 size={11} /> Connected</div>
                  <div className="chip-wrap">
                    {[...(neighbours.get(selectedNode.id) || [])].map((nid) => (
                      <button key={nid} className="mini-chip mono" onClick={() => setSelected(nid)}>{nid}</button>
                    ))}
                  </div>
                </>
              )}
            </>
          ) : (
            <div className="empty-note" style={{ padding: '18px 4px' }}>
              Click any node or search result to inspect its evidence, metadata and connections.
            </div>
          )}
        </section>
      </aside>
    </div>
  );
}

function FragmentKV({ label, value }: { label: string; value: string }) {
  return (
    <>
      <dt>{label}</dt>
      <dd>{value.length > 420 ? `${value.slice(0, 419)}…` : value}</dd>
    </>
  );
}
