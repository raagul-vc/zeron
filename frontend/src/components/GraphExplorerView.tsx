import { useState } from 'react';
import { GitBranch, Search, Sparkles } from 'lucide-react';
import { api } from '../api';
import type { CitationItem, GraphResponse } from '../types';

interface Props {
  graph: GraphResponse | null;
}

export function GraphExplorerView({ graph }: Props) {
  const [query, setQuery] = useState('checkout-service N+1 SQL timeout');
  const [serviceFilter, setServiceFilter] = useState('');
  const [hits, setHits] = useState<CitationItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [nodeFilter, setNodeFilter] = useState('');

  const runQuery = async () => {
    if (!query.trim()) return;
    setLoading(true);
    try {
      const res = await api.searchGraph(query, serviceFilter || undefined, 8);
      setHits(res);
    } finally {
      setLoading(false);
    }
  };

  const filteredNodes = (graph?.nodes || []).filter((n) => {
    const q = nodeFilter.toLowerCase();
    return (
      !q ||
      n.id.toLowerCase().includes(q) ||
      n.label.toLowerCase().includes(q) ||
      n.node_type.toLowerCase().includes(q)
    );
  });

  const displayHits = hits.length > 0 ? hits : graph?.search_hits || [];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div className="panel">
        <div className="panel-header">
          <div className="panel-title">
            <Sparkles size={16} color="var(--cyan)" />
            <span>Hybrid GraphRAG Explorer (2-Hop Graph + BM25 + TF-IDF Cosine RRF)</span>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            {Object.entries(graph?.stats || {}).map(([k, v]) => (
              <span key={k} className="badge">
                {k}: {v}
              </span>
            ))}
          </div>
        </div>

        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginBottom: 14 }}>
          <input
            className="text-input mono"
            style={{ flex: 1, minWidth: 240 }}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && void runQuery()}
            placeholder="Query services, commits, runbooks, or postmortem symptoms..."
          />
          <select
            className="select-input mono"
            value={serviceFilter}
            onChange={(e) => setServiceFilter(e.target.value)}
          >
            <option value="">Auto-detect service</option>
            <option value="checkout-service">checkout-service</option>
            <option value="orders-db">orders-db</option>
            <option value="payment-worker">payment-worker</option>
            <option value="recommendation-worker">recommendation-worker</option>
            <option value="api-gateway">api-gateway</option>
            <option value="auth-service">auth-service</option>
          </select>
          <button className="btn btn-cyan" onClick={() => void runQuery()} disabled={loading}>
            <Search size={14} />
            {loading ? 'Retrieving...' : 'Run Hybrid RRF Search'}
          </button>
        </div>

        {displayHits.length > 0 && (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(330px, 1fr))', gap: 10 }}>
            {displayHits.map((h) => (
              <div key={h.citation_id} className="log-row" style={{ marginBottom: 0 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6, flexWrap: 'wrap', gap: 4 }}>
                  <span className="badge cyan">{h.citation_id}</span>
                  <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
                    <span className="badge">hops {h.graph_hops === 99 ? '∞' : h.graph_hops}</span>
                    <span className="badge">graph {(h.graph_score ?? 0).toFixed(2)}</span>
                    <span className="badge">bm25 {(h.bm25_score ?? 0).toFixed(2)}</span>
                    <span className="badge emerald">sem {(h.semantic_score ?? h.vector_score ?? 0).toFixed(2)}</span>
                    <span className="badge amber">rrf {(h.rrf_score ?? h.score).toFixed(3)}</span>
                  </div>
                </div>
                <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 4 }}>{h.title}</div>
                <div className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                  {h.snippet}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="panel">
        <div className="panel-header">
          <div className="panel-title">
            <GitBranch size={16} color="var(--amber)" />
            <span>Service, Commit, Runbook & Self-Learned Postmortem Graph</span>
          </div>
          <input
            className="text-input mono"
            style={{ width: 260 }}
            value={nodeFilter}
            onChange={(e) => setNodeFilter(e.target.value)}
            placeholder="Filter nodes..."
          />
        </div>

        <div style={{ overflowX: 'auto' }}>
          <table className="table-compact">
            <thead>
              <tr>
                <th>Node ID</th>
                <th>Type</th>
                <th>Service</th>
                <th>Blast Status</th>
                <th>Label</th>
              </tr>
            </thead>
            <tbody>
              {filteredNodes.map((n) => (
                <tr key={n.id}>
                  <td style={{ color: 'var(--cyan)' }}>{n.id}</td>
                  <td>{n.node_type}</td>
                  <td>{n.service || '-'}</td>
                  <td>
                    <span
                      className={`badge ${
                        n.blast_status === 'root'
                          ? 'crimson'
                          : n.blast_status === 'impacted'
                          ? 'amber'
                          : 'emerald'
                      }`}
                    >
                      {n.blast_status}
                    </span>
                  </td>
                  <td style={{ color: 'var(--text-secondary)' }}>{n.label}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
