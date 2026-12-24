import { useEffect, useRef, useState } from 'react';
import { AlertTriangle, AudioLines, Bot, Database, Mic, Send, Square, X } from 'lucide-react';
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

const MAX_RECORD_MS = 15000;

type SpeechRecognitionLike = {
  lang: string;
  interimResults: boolean;
  continuous: boolean;
  onresult: ((ev: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
  onerror: (() => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
};

function speechRecognitionCtor(): (new () => SpeechRecognitionLike) | null {
  const w = window as unknown as {
    SpeechRecognition?: new () => SpeechRecognitionLike;
    webkitSpeechRecognition?: new () => SpeechRecognitionLike;
  };
  return w.SpeechRecognition || w.webkitSpeechRecognition || null;
}

function pickAudioMime(): { mime: string; ext: string } {
  const candidates: Array<[string, string]> = [
    ['audio/webm;codecs=opus', 'webm'],
    ['audio/webm', 'webm'],
    ['audio/ogg;codecs=opus', 'ogg'],
    ['audio/mp4', 'mp4'],
  ];
  for (const [mime, ext] of candidates) {
    if (typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported?.(mime)) return { mime, ext };
  }
  return { mime: '', ext: 'webm' };
}

export function CopilotDrawer({ open, onClose, incidentId, prefillQuery }: Props) {
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [recording, setRecording] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<CopilotAskResponse[]>([]);

  const recorderRef = useRef<MediaRecorder | null>(null);
  const speechRef = useRef<SpeechRecognitionLike | null>(null);
  const speechTextRef = useRef('');
  const timersRef = useRef<number[]>([]);

  useEffect(() => {
    if (prefillQuery && open) {
      setQuery(prefillQuery);
      void submitQuery(prefillQuery);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prefillQuery]);

  // Release the microphone if the drawer unmounts mid-recording.
  useEffect(() => () => stopRecording(true), []); // eslint-disable-line react-hooks/exhaustive-deps

  const clearTimers = () => {
    timersRef.current.forEach((t) => window.clearInterval(t));
    timersRef.current = [];
  };

  const submitQuery = async (textOverride?: string) => {
    const q = (textOverride ?? query).trim();
    if (!q || loading) return;
    setLoading(true);
    setError(null);
    try {
      const resp = await api.askCopilot(q, incidentId);
      setHistory((prev) => [resp, ...prev]);
      if (!textOverride) setQuery('');
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  const submitAudio = async (blob: Blob, ext: string) => {
    const fallback = speechTextRef.current.trim();
    setLoading(true);
    setError(null);
    try {
      const resp = await api.askCopilotAudio(blob, `voice.${ext}`, fallback || undefined, incidentId);
      setHistory((prev) => [resp, ...prev]);
      setQuery('');
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      setError(
        msg.startsWith('422')
          ? 'No speech-to-text available on the server and the browser gave no transcript. Type your question instead.'
          : msg
      );
    } finally {
      setLoading(false);
    }
  };

  /** Web Speech only (no MediaRecorder): transcribe in the browser and send as text. */
  const startWebSpeechOnly = () => {
    const Ctor = speechRecognitionCtor();
    if (!Ctor) {
      setError('Voice input is not supported in this browser. Type your question instead.');
      return;
    }
    const rec = new Ctor();
    rec.lang = 'en-US';
    rec.interimResults = false;
    rec.continuous = false;
    rec.onresult = (ev) => {
      const spoken = ev.results?.[0]?.[0]?.transcript || '';
      if (spoken) {
        setQuery(spoken);
        void submitQuery(spoken);
      }
    };
    rec.onerror = () => setError('Speech recognition failed. Type your question instead.');
    rec.onend = () => setRecording(false);
    speechRef.current = rec;
    setRecording(true);
    rec.start();
  };

  const startRecording = async () => {
    setError(null);
    if (typeof MediaRecorder === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      startWebSpeechOnly();
      return;
    }
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch {
      setError('Microphone permission denied.');
      return;
    }
    const { mime, ext } = pickAudioMime();
    const recorder = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream);
    const chunks: BlobPart[] = [];
    recorder.ondataavailable = (ev) => ev.data.size > 0 && chunks.push(ev.data);
    recorder.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      clearTimers();
      setRecording(false);
      const blob = new Blob(chunks, { type: mime || 'audio/webm' });
      if (blob.size > 0 && !(recorder as MediaRecorder & { _cancelled?: boolean })._cancelled) {
        void submitAudio(blob, ext);
      }
    };

    // Parallel browser transcript, sent along as the fallback 'query' text.
    speechTextRef.current = '';
    const Ctor = speechRecognitionCtor();
    if (Ctor) {
      try {
        const rec = new Ctor();
        rec.lang = 'en-US';
        rec.interimResults = false;
        rec.continuous = true;
        rec.onresult = (ev) => {
          speechTextRef.current = Array.from(ev.results as ArrayLike<ArrayLike<{ transcript: string }>>)
            .map((r) => r[0]?.transcript || '')
            .join(' ');
        };
        rec.onerror = () => undefined;
        rec.onend = null;
        rec.start();
        speechRef.current = rec;
      } catch {
        speechRef.current = null;
      }
    }

    recorderRef.current = recorder;
    recorder.start();
    setRecording(true);
    setElapsed(0);
    const t0 = Date.now();
    timersRef.current.push(
      window.setInterval(() => {
        const ms = Date.now() - t0;
        setElapsed(Math.floor(ms / 1000));
        if (ms >= MAX_RECORD_MS) stopRecording();
      }, 250)
    );
  };

  function stopRecording(cancel = false) {
    const rec = recorderRef.current;
    if (rec && rec.state !== 'inactive') {
      if (cancel) (rec as MediaRecorder & { _cancelled?: boolean })._cancelled = true;
      rec.stop();
    }
    recorderRef.current = null;
    try {
      speechRef.current?.stop();
    } catch {
      /* already stopped */
    }
    speechRef.current = null;
    clearTimers();
  }

  const toggleVoice = () => {
    if (recording) stopRecording();
    else void startRecording();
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
            className={`btn ${recording ? 'btn-chaos recording-pulse' : ''}`}
            onClick={toggleVoice}
            disabled={loading && !recording}
            title={recording ? 'Stop and send' : 'Voice query (records audio for Whisper; browser speech as fallback)'}
            aria-label={recording ? 'Stop recording' : 'Start voice query'}
          >
            {recording ? <Square size={14} /> : <Mic size={15} />}
          </button>
          <button className="btn btn-cyan" onClick={() => void submitQuery()} disabled={loading}>
            <Send size={14} />
          </button>
        </div>

        {recording && (
          <div className="mono" style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 11, color: 'var(--red, #f87171)' }}>
            <span className="rec-dot" /> Recording… {elapsed}s / {MAX_RECORD_MS / 1000}s — click ■ to send
          </div>
        )}
        {loading && !recording && (
          <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>Thinking…</div>
        )}
        {error && (
          <div className="mono" role="alert" style={{ display: 'flex', gap: 6, alignItems: 'flex-start', fontSize: 11, color: '#fbbf24' }}>
            <AlertTriangle size={12} style={{ flexShrink: 0, marginTop: 1 }} /> <span>{error}</span>
          </div>
        )}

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
              <span className="mono" style={{ fontSize: 11, color: 'var(--cyan)', minWidth: 0, overflowWrap: 'anywhere' }}>
                Q: {item.query}
              </span>
              <span style={{ display: 'flex', gap: 5, flexShrink: 0 }}>
                {item.transcribed_from_audio && (
                  <span className="badge cyan" title="Server-side speech-to-text (Whisper)">
                    <AudioLines size={10} style={{ marginRight: 3, verticalAlign: -1 }} />
                    Transcribed from audio
                  </span>
                )}
                <span className="badge">{item.latency_ms}ms</span>
              </span>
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
