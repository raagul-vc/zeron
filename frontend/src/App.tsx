import { useCallback, useEffect, useState } from 'react';
import { api, subscribeIncidentStream } from './api';
import { CopilotDrawer } from './components/CopilotDrawer';
import { GraphExplorerView } from './components/GraphExplorerView';
import { LeftRail, type NavTab } from './components/LeftRail';
import { LLMOpsView } from './components/LLMOpsView';
import { TopCommandBar } from './components/TopCommandBar';
import { WarRoomView } from './components/WarRoomView';
import type {
  ChaosScenario,
  GraphResponse,
  HealthResponse,
  IncidentRecord,
  LLMOpsMetricsResponse,
  MetricPoint,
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
  const [injecting, setInjecting] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [approving, setApproving] = useState(false);
  const [copilotOpen, setCopilotOpen] = useState(false);
  const [copilotPrefill, setCopilotPrefill] = useState<string | undefined>(undefined);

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

  useEffect(() => {
    void refreshAll();
    const timer = window.setInterval(() => {
      void refreshAll(activeIncident?.id);
    }, 2500);
    return () => window.clearInterval(timer);
  }, [refreshAll, activeIncident?.id]);

  useEffect(() => {
    if (!activeIncident?.id) return;
    const unsub = subscribeIncidentStream(activeIncident.id, () => {
      void refreshAll(activeIncident.id);
    });
    return unsub;
  }, [activeIncident?.id, refreshAll]);

  const handleInjectFault = async () => {
    setInjecting(true);
    try {
      const res = await api.injectChaos(scenario);
      setActiveTab('warroom');
      await refreshAll(res.incident_id);
    } finally {
      setInjecting(false);
    }
  };

  const handleResetSandbox = async () => {
    setResetting(true);
    try {
      await api.revertSandbox();
      await refreshAll(activeIncident?.id);
    } finally {
      setResetting(false);
    }
  };

  const handleApproveHeal = async (id: string) => {
    setApproving(true);
    try {
      await api.approveIncident(id);
      await refreshAll(id);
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

  return (
    <div className="app-shell">
      <TopCommandBar
        health={health}
        scenario={scenario}
        onScenarioChange={setScenario}
        onInjectFault={() => void handleInjectFault()}
        onResetSandbox={() => void handleResetSandbox()}
        injecting={injecting}
        resetting={resetting}
        copilotOpen={copilotOpen}
        onToggleCopilot={() => setCopilotOpen((o) => !o)}
      />

      <div className="workspace">
        <LeftRail activeTab={activeTab} onSelectTab={setActiveTab} />

        <main className="main-content">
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
            />
          )}

          {activeTab === 'graphrag' && <GraphExplorerView graph={graph} />}

          {activeTab === 'llmops' && <LLMOpsView metrics={llmops} onRunEval={handleRunEval} />}
        </main>
      </div>

      <CopilotDrawer
        open={copilotOpen}
        onClose={() => setCopilotOpen(false)}
        incidentId={activeIncident?.id}
        prefillQuery={copilotPrefill}
      />
    </div>
  );
}

export default App;
