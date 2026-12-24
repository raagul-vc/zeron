import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ShieldCheck } from 'lucide-react';
import { api, subscribeIncidentStream } from './api';
import { CommandPalette, type PaletteAction } from './components/CommandPalette';
import { CopilotDrawer } from './components/CopilotDrawer';
import { GraphExplorerView } from './components/GraphExplorerView';
import { LeftRail, type NavTab } from './components/LeftRail';
import { LLMOpsView } from './components/LLMOpsView';
import { ModelLabView } from './components/ModelLabView';
import { TopCommandBar } from './components/TopCommandBar';
import { WarRoomView } from './components/WarRoomView';
import type {
  ChaosScenario,
  GraphResponse,
  HealthResponse,
  IncidentRecord,
  LiveEvent,
  LLMOpsMetricsResponse,
  MetricPoint,
  ModelInfo,
} from './types';

export function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('warroom');
  const [scenario, setScenario] = useState<ChaosScenario>('bad_commit');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [incidents, setIncidents] = useState<IncidentRecord[]>([]);
  const [activeIncident, setActiveIncident] = useState<IncidentRecord | null>(null);
  const [liveSeries, setLiveSeries] = useState<MetricPoint[]>([]);
  const [graph, setGraph] = useState<GraphResponse | null>(null);
  const [llmops, setLlmops] = useState<LLMOpsMetricsResponse | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [injecting, setInjecting] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [approving, setApproving] = useState(false);
  const [copilotOpen, setCopilotOpen] = useState(false);
  const [copilotPrefill, setCopilotPrefill] = useState<string | undefined>(undefined);
  const [liveEvents, setLiveEvents] = useState<LiveEvent[]>([]);
  const [runningNodes, setRunningNodes] = useState<string[]>([]);
  const [toast, setToast] = useState<{ tone: 'ok' | 'warn' | 'err'; text: string } | null>(null);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const eventSeq = useRef(0);

  const flash = useCallback((tone: 'ok' | 'warn' | 'err', text: string) => {
    setToast({ tone, text });
    window.setTimeout(() => setToast(null), 4200);
  }, []);

  const refreshAll = useCallback(async (focusIncidentId?: string | null) => {
    try {
      const [h, incs, telem, gr, ops] = await Promise.all([
        api.getHealth(),
        api.getIncidents(),
        api.getLiveTelemetry(),
        api.getGraph(focusIncidentId),
        api.getLLMOpsMetrics(),
      ]);
      setHealth(h);
      setIncidents(incs);
      setLiveSeries(telem.series);
      setGraph(gr);
      setLlmops(ops);

      if (focusIncidentId) {
        const found = incs.find((i) => i.id === focusIncidentId);
        if (found) setActiveIncident(found);
      } else if (incs.length > 0) {
        setActiveIncident((prev) => {
          if (!prev) return incs[0];
          return incs.find((i) => i.id === prev.id) || incs[0];
        });
      }
    } catch {
      // Keep polling resilient
    }
  }, []);

  const refreshModel = useCallback(async () => {
    try {
      setModelInfo(await api.getModelInfo());
    } catch {
      // backend may be restarting
    }
  }, []);

  useEffect(() => {
    void refreshAll();
    const timer = window.setInterval(() => {
      void refreshAll(activeIncident?.id);
    }, 2500);
    return () => window.clearInterval(timer);
  }, [refreshAll, activeIncident?.id]);

  useEffect(() => {
    void refreshModel();
    const timer = window.setInterval(() => void refreshModel(), 6000);
    return () => window.clearInterval(timer);
  }, [refreshModel]);

  // Live SSE agent feed for the focused incident (history replays on connect)
  useEffect(() => {
    setLiveEvents([]);
    setRunningNodes([]);
    if (!activeIncident?.id) return;
    const incId = activeIncident.id;
    const unsub = subscribeIncidentStream(incId, (eventType, packet) => {
      const data = (packet.data || {}) as Record<string, unknown>;
      const node = typeof data.node === 'string' ? data.node : undefined;
      const evt: LiveEvent = {
        id: ++eventSeq.current,
        event: eventType,
        timestamp: String(packet.timestamp || new Date().toISOString()),
        node,
        tier: typeof data.model_tier === 'string' ? data.model_tier : typeof data.tier === 'string' ? data.tier : undefined,
        model_name: typeof data.model_name === 'string' ? data.model_name : undefined,
        latency_ms: typeof data.latency_ms === 'number' ? data.latency_ms : undefined,
        summary: typeof data.summary === 'string' ? data.summary : undefined,
        attempt: typeof data.attempt === 'number' ? data.attempt : undefined,
        error: typeof data.error === 'string' ? data.error : undefined,
      };
      setLiveEvents((prev) => [...prev.slice(-80), evt]);
      if (eventType === 'node_started' && node) {
        setRunningNodes((prev) => (prev.includes(node) ? prev : [...prev, node]));
      } else if ((eventType === 'node_completed' || eventType === 'critic_rejected') && node) {
        setRunningNodes((prev) => prev.filter((n) => n !== node));
      } else if (eventType === 'awaiting_approval' || eventType === 'incident_healed' || eventType === 'pipeline_failed') {
        setRunningNodes([]);
      }
      if (eventType === 'pipeline_failed') flash('err', `Pipeline failed: ${evt.error || 'unknown error'}`);
      if (eventType !== 'node_started') void refreshAll(incId);
    });
    return unsub;
  }, [activeIncident?.id, refreshAll, flash]);

  const handleInjectFault = async (override?: ChaosScenario) => {
    setInjecting(true);
    try {
      const sc = override ?? scenario;
      if (override) setScenario(override);
      const res = await api.injectChaos(sc);
      setActiveTab('warroom');
      flash('warn', `Chaos injected on ${res.target_service} — agents investigating ${res.incident_id ?? ''}`);
      await refreshAll(res.incident_id);
    } catch (e) {
      flash('err', `Inject failed: ${(e as Error).message}`);
    } finally {
      setInjecting(false);
    }
  };

  const handleResetSandbox = async () => {
    setResetting(true);
    try {
      const r = await api.revertSandbox();
      flash('ok', `Sandbox reset — ${r.reverted_files} file(s) reverted`);
      await refreshAll(activeIncident?.id);
    } catch (e) {
      flash('err', `Reset failed: ${(e as Error).message}`);
    } finally {
      setResetting(false);
    }
  };

  const handleApproveHeal = async (id: string) => {
    setApproving(true);
    try {
      const r = await api.approveIncident(id);
      flash('ok', `${r.incident_id} healed — MTTR ${r.mttr_seconds ?? '?'}s, learned ${r.learned_postmortem_id}`);
      await refreshAll(id);
    } catch (e) {
      flash('err', `Approval failed: ${(e as Error).message}`);
    } finally {
      setApproving(false);
    }
  };

  const handleRunEval = async () => {
    await api.runBenchmarkEval();
    await refreshAll(activeIncident?.id);
  };

  const handleAskCitation = (citationId: string) => {
    setCopilotPrefill(`Explain evidence ${citationId} and how it relates to this incident.`);
    setCopilotOpen(true);
  };

  const handleRunEvalFromPalette = async () => {
    setActiveTab('llmops');
    flash('warn', 'Running benchmark eval — 4 chaos scenarios + NAB/Loghub…');
    try {
      await handleRunEval();
      flash('ok', 'Benchmark eval complete');
    } catch (e) {
      flash('err', `Eval failed: ${(e as Error).message}`);
    }
  };

  // Global keyboard shortcuts: Ctrl/Cmd+K palette, 1-4 tabs (ignored while typing)
  useEffect(() => {
    const tabs: NavTab[] = ['warroom', 'graphrag', 'llmops', 'modellab'];
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((o) => !o);
        return;
      }
      const t = e.target as HTMLElement | null;
      const typing = !!t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable);
      if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
      const n = Number(e.key);
      if (n >= 1 && n <= 4) setActiveTab(tabs[n - 1]);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const investigating = runningNodes.length > 0 || activeIncident?.status === 'investigating' || activeIncident?.status === 'detecting';

  const paletteActions = useMemo<PaletteAction[]>(() => {
    const scen: Array<[ChaosScenario, string]> = [
      ['bad_commit', 'Bad commit — N+1 SQL 500s'],
      ['memory_leak', 'Memory leak — RSS OOM ramp'],
      ['db_pool_exhaustion', 'DB pool exhaustion — cascade'],
      ['latency_spike', 'Latency spike — PSP timeout'],
    ];
    const busy = injecting || investigating;
    const inc = activeIncident;
    return [
      { id: 'tab-warroom', group: 'Navigate', label: 'Go to War Room', keys: '1', run: () => setActiveTab('warroom') },
      { id: 'tab-graph', group: 'Navigate', label: 'Go to GraphRAG explorer', keys: '2', run: () => setActiveTab('graphrag') },
      { id: 'tab-llmops', group: 'Navigate', label: 'Go to LLMOps & evals', keys: '3', run: () => setActiveTab('llmops') },
      { id: 'tab-lab', group: 'Navigate', label: 'Go to Model Lab', keys: '4', run: () => setActiveTab('modellab') },
      ...scen.map(([id, label]) => ({
        id: `inject-${id}`,
        group: 'Chaos',
        label: `Inject: ${label}`,
        hint: busy ? 'agents busy' : undefined,
        disabled: busy,
        run: () => void handleInjectFault(id),
      })),
      { id: 'reset', group: 'Chaos', label: 'Reset sandbox to clean state', disabled: resetting, run: () => void handleResetSandbox() },
      {
        id: 'approve',
        group: 'Incident',
        label: inc ? `Approve & heal ${inc.id}` : 'Approve & heal (no incident)',
        hint: inc?.status,
        disabled: !inc || inc.status !== 'awaiting_approval' || approving,
        run: () => inc && void handleApproveHeal(inc.id),
      },
      {
        id: 'postmortem',
        group: 'Incident',
        label: inc ? `Download postmortem.md for ${inc.id}` : 'Download postmortem (no incident)',
        disabled: !inc,
        run: () => inc && window.open(api.postmortemUrl(inc.id), '_blank', 'noopener'),
      },
      { id: 'copilot', group: 'Incident', label: copilotOpen ? 'Close SRE Copilot' : 'Open SRE Copilot', run: () => setCopilotOpen((o) => !o) },
      { id: 'eval', group: 'Evaluate', label: 'Run benchmark eval (scenarios + NAB/Loghub)', run: () => void handleRunEvalFromPalette() },
      { id: 'docs', group: 'Evaluate', label: 'Open API docs (/docs)', run: () => window.open(`${api.baseUrl}/docs`, '_blank', 'noopener') },
    ];
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [injecting, investigating, resetting, approving, activeIncident, copilotOpen]);

  return (
    <div className="app-shell">
      <div className="aurora" aria-hidden="true" />
      <TopCommandBar
        health={health}
        modelInfo={modelInfo}
        scenario={scenario}
        onScenarioChange={setScenario}
        onInjectFault={() => void handleInjectFault()}
        onResetSandbox={() => void handleResetSandbox()}
        injecting={injecting || investigating}
        resetting={resetting}
        copilotOpen={copilotOpen}
        onToggleCopilot={() => setCopilotOpen((o) => !o)}
        onOpenPalette={() => setPaletteOpen(true)}
        onOpenModelLab={() => setActiveTab('modellab')}
      />

      <div className="workspace">
        <LeftRail activeTab={activeTab} onSelectTab={setActiveTab} />

        <main className="main-content" key={activeTab}>
          {activeTab === 'warroom' && (
            <WarRoomView
              incident={activeIncident}
              incidents={incidents}
              onSelectIncident={(inc) => setActiveIncident(inc)}
              liveSeries={liveSeries}
              graph={graph}
              onApproveHeal={(id) => void handleApproveHeal(id)}
              approving={approving}
              onAskCitation={handleAskCitation}
              liveEvents={liveEvents}
              runningNodes={runningNodes}
              modelInfo={modelInfo}
            />
          )}

          {activeTab === 'graphrag' && <GraphExplorerView graph={graph} />}

          {activeTab === 'llmops' && <LLMOpsView metrics={llmops} onRunEval={handleRunEval} />}

          {activeTab === 'modellab' && <ModelLabView info={modelInfo} onRefresh={() => void refreshModel()} />}
        </main>
      </div>

      <CopilotDrawer
        open={copilotOpen}
        onClose={() => setCopilotOpen(false)}
        incidentId={activeIncident?.id}
        prefillQuery={copilotPrefill}
      />

      {activeIncident?.status === 'awaiting_approval' && (
        <div className="mobile-approve" role="region" aria-label="Pending approval">
          <div className="mobile-approve-text">
            <span className="pulse-dot" />
            <span className="mono">{activeIncident.id}</span>
            <span>awaiting approval</span>
          </div>
          <button className="btn btn-heal" onClick={() => void handleApproveHeal(activeIncident.id)} disabled={approving}>
            <ShieldCheck size={14} />
            {approving ? 'Healing…' : 'Approve & Heal'}
          </button>
        </div>
      )}

      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} actions={paletteActions} />

      {toast && (
        <div className={`toast toast-${toast.tone}`} role="status">
          {toast.text}
        </div>
      )}
    </div>
  );
}

export default App;
