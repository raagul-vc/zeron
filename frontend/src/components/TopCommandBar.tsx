import { Flame, Bot, RotateCcw, ShieldAlert, ShieldCheck, Zap } from 'lucide-react';
import type { ChaosScenario, HealthResponse } from '../types';

interface Props {
  health: HealthResponse | null;
  scenario: ChaosScenario;
  onScenarioChange: (s: ChaosScenario) => void;
  onInjectFault: () => void;
  onResetSandbox: () => void;
  injecting: boolean;
  resetting: boolean;
  copilotOpen: boolean;
  onToggleCopilot: () => void;
}

const SCENARIO_LABELS: Record<ChaosScenario, string> = {
  bad_commit: 'Bad Commit (N+1 SQL 500s)',
  memory_leak: 'Memory Leak (RSS OOM Ramp)',
  db_pool_exhaustion: 'DB Pool Exhaustion (Cascade)',
  latency_spike: 'Latency Spike (PSP Timeout)',
};

const LLM_MODE_BADGES: Record<string, { label: string; tone: string; title: string }> = {
  local_ollama: { label: 'LLM: LOCAL / COLAB', tone: 'emerald', title: 'Routing to LOCAL_LLM_BASE_URL (Ollama / vLLM / Colab) at $0.00 per call' },
  live: { label: 'LLM: CLOUD', tone: 'cyan', title: 'Routing to Anthropic / OpenAI API keys' },
  deterministic_offline: { label: 'LLM: OFFLINE', tone: 'amber', title: 'No model configured: deterministic offline engine' },
};

export function TopCommandBar({
  health,
  scenario,
  onScenarioChange,
  onInjectFault,
  onResetSandbox,
  injecting,
  resetting,
  copilotOpen,
  onToggleCopilot,
}: Props) {
  const isIncident = health?.system_state === 'INCIDENT ACTIVE';
  const llmBadge = health?.llm_mode ? LLM_MODE_BADGES[health.llm_mode] : undefined;

  return (
    <header className="top-bar">
      <div className="brand-group">
        <div className="brand-emblem">
          <div className="brand-badge">
            <Zap size={18} />
          </div>
          <span>ZERON</span>
          <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', letterSpacing: '0.04em' }}>
            AUTONOMOUS AI SRE {health?.version ? `v${health.version}` : ''}
          </span>
        </div>

        <div className={`health-pill ${isIncident ? 'incident' : 'healthy'}`}>
          <span className="pulse-dot" />
          {isIncident ? <ShieldAlert size={13} /> : <ShieldCheck size={13} />}
          <span>{health?.system_state || 'HEALTHY'}</span>
        </div>

        {llmBadge && (
          <span className={`badge ${llmBadge.tone} mono`} title={llmBadge.title}>
            {llmBadge.label}
          </span>
        )}
      </div>

      <div className="controls-group">
        <select
          aria-label="Chaos Scenario"
          className="select-input mono"
          value={scenario}
          onChange={(e) => onScenarioChange(e.target.value as ChaosScenario)}
        >
          {(Object.keys(SCENARIO_LABELS) as ChaosScenario[]).map((sc) => (
            <option key={sc} value={sc}>
              {SCENARIO_LABELS[sc]}
            </option>
          ))}
        </select>

        <button className="btn btn-chaos" onClick={onInjectFault} disabled={injecting}>
          <Flame size={15} />
          {injecting ? 'Injecting & Investigating...' : 'Inject Fault'}
        </button>

        <button
          className="btn"
          onClick={onResetSandbox}
          disabled={resetting}
          title="Revert sandbox code patches & clear faults"
        >
          <RotateCcw size={14} />
          {resetting ? 'Resetting...' : 'Reset Sandbox'}
        </button>

        <button
          className={`btn ${copilotOpen ? 'btn-cyan' : ''}`}
          onClick={onToggleCopilot}
        >
          <Bot size={15} />
          AI Copilot
        </button>
      </div>
    </header>
  );
}
