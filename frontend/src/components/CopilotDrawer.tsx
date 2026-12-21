import { useEffect, useState } from 'react';
import { Bot, Database, Mic, MicOff, Send, X } from 'lucide-react';
import { api } from '../api';
import type { CopilotAskResponse } from '../types';

interface Props {
  open: boolean;
  onClose: () => void;
  incidentId?: string | null;
  prefillQuery?: string;
}

const QUICK_CHIPS = [
  'Which service has the highest p95 latency?',
  'Compare errors before vs after healing',
  'Which recent git commit broke checkout-service?',
];

export function CopilotDrawer({ open, onClose, incidentId, prefillQuery }: Props) {
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [listening, setListening] = useState(false);
  const [history, setHistory] = useState<CopilotAskResponse[]>([]);

  useEffect(() => {
    if (prefillQuery && open) {
      setQuery(prefillQuery);
      void submitQuery(prefillQuery);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prefillQuery]);

  const submitQuery = async (textOverride?: string) => {
    const q = (textOverride ?? query).trim();
    if (!q || loading) return;
    setLoading(true);
    try {
      const resp = await api.askCopilot(q, incidentId);
      setHistory((prev) => [resp, ...prev]);
      if (!textOverride) setQuery('');
    } finally {
      setLoading(false);
    }
  };

  const toggleVoiceMic = () => {
    const win = window as unknown as {
      SpeechRecognition?: new () => {
        lang: string;
        interimResults: boolean;
        onresult: (ev: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void;
        onend: () => void;
        start: () => void;
      };
      webkitSpeechRecognition?: new () => {
        lang: string;
        interimResults: boolean;
        onresult: (ev: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void;
        onend: () => void;
        start: () => void;
      };
    };
    const SpeechRec = win.SpeechRecognition || win.webkitSpeechRecognition;
    if (!SpeechRec) {
      const fallback = 'Which service has the highest p95 latency?';
      setQuery(fallback);
      void submitQuery(fallback);
      return;
    }
    const rec = new SpeechRec();
    rec.lang = 'en-US';
    rec.interimResults = false;
    setListening(true);
    rec.onresult = (ev) => {
      const spoken = ev.results?.[0]?.[0]?.transcript || '';
      if (spoken) {
        setQuery(spoken);
        void submitQuery(spoken);
      }
    };
    rec.onend = () => setListening(false);
    rec.start();
  };

  if (!open) return null;

  return (
    <aside className="copilot-drawer">
      <div className="panel-header" style={{ padding: '16px 18px', borderBottom: '1px solid var(--border-slate)', marginBottom: 0 }}>
        <div className="panel-title">
          <Bot size={17} color="var(--cyan)" />
          <span>ZERON SRE Copilot</span>
        </div>
        <button className="btn" style={{ padding: '5px 8px' }} onClick={onClose} aria-label="Close Copilot">
          <X size={15} />
        </button>
      </div>

      <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--border-slate)', display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div style={{ display: 'flex', gap: 8 }}>
          <input
            className="text-input"
            style={{ flex: 1 }}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && void submitQuery()}
            placeholder="Ask about latency, commits, postmortems..."
          />
          <button
            className={`btn ${listening ? 'btn-chaos' : ''}`}
            onClick={toggleVoiceMic}
            title="Voice query (Web Speech API)"
          >
            {listening ? <MicOff size={15} /> : <Mic size={15} />}
          </button>
          <button className="btn btn-cyan" onClick={() => void submitQuery()} disabled={loading}>
            <Send size={14} />
          </button>
        </div>

        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          {QUICK_CHIPS.map((chip) => (
            <button
              key={chip}
              className="badge"
              style={{ cursor: 'pointer' }}
              onClick={() => void submitQuery(chip)}
            >
              {chip}
            </button>
          ))}
        </div>
      </div>

      <div style={{ flex: 1, overflowY: 'auto', padding: 16, display: 'flex', flexDirection: 'column', gap: 14 }}>
        {history.length === 0 && (
          <div className="mono" style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            Grounded in Read-Only SQL Telemetry Inspector + Hybrid GraphRAG RRF. Ask any incident question or click a quick chip above.
          </div>
        )}

        {history.map((item, idx) => (
          <div key={idx} className="panel" style={{ padding: 12 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
              <span className="mono" style={{ fontSize: 11, color: 'var(--cyan)' }}>
                Q: {item.query}
              </span>
              <span className="badge">{item.latency_ms}ms</span>
            </div>

            <div style={{ fontSize: 13, lineHeight: 1.55, whiteSpace: 'pre-wrap', marginBottom: 10 }}>
              {item.answer}
            </div>

            {item.sql_query_used && (
              <div
                className="mono"
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 6,
                  padding: '6px 8px',
                  borderRadius: 6,
                  background: '#04070d',
                  border: '1px solid var(--border-slate)',
                  fontSize: 10,
                  color: '#94a3b8',
                  marginBottom: 8,
                  overflowX: 'auto',
                }}
              >
                <Database size={11} color="var(--cyan)" />
                <span>{item.sql_query_used}</span>
              </div>
            )}

            {item.citations.length > 0 && (
              <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap', marginBottom: 10 }}>
                {item.citations.map((c) => (
                  <span key={c.citation_id} className="badge cyan" title={c.snippet}>
                    {c.citation_id} (rrf {(c.rrf_score ?? c.score).toFixed(3)})
                  </span>
                ))}
              </div>
            )}

            {item.telemetry_table.length > 0 && (
              <div style={{ overflowX: 'auto' }}>
                <table className="table-compact">
                  <thead>
                    <tr>
                      {Object.keys(item.telemetry_table[0]).slice(0, 4).map((col) => (
                        <th key={col}>{col}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {item.telemetry_table.slice(0, 4).map((row, rIdx) => (
                      <tr key={rIdx}>
                        {Object.keys(item.telemetry_table[0]).slice(0, 4).map((col) => (
                          <td key={col}>{String(row[col])}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        ))}
      </div>
    </aside>
  );
}
