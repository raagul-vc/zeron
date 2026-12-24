import { Bot, Command, Flame, BrainCircuit, RotateCcw, ShieldAlert, ShieldCheck, Zap } from 'lucide-react';
import type { ChaosScenario, HealthResponse, ModelInfo } from '../types';

interface Props {
  health: HealthResponse | null;
  modelInfo: ModelInfo | null;
  onOpenModelLab: () => void;
  scenario: ChaosScenario;
  onScenarioChange: (s: ChaosScenario) => void;
  onInjectFault: () => void;
  onResetSandbox: () => void;
  injecting: boolean;
  resetting: boolean;
  copilotOpen: boolean;
  onToggleCopilot: () => void;
  onOpenPalette: () => void;
}

const SCENARIO_LABELS: Record<ChaosScenario, string> = {
  bad_commit: 'Bad Commit (N+1 SQL 500s)',
  memory_leak: 'Memory Leak (RSS OOM Ramp)',
  db_pool_exhaustion: 'DB Pool Exhaustion (Cascade)',
  latency_spike: 'Latency Spike (PSP Timeout)',
};

export function TopCommandBar({
  health,
  modelInfo,
  onOpenModelLab,
  scenario,
  onScenarioChange,
  onInjectFault,
  onResetSandbox,
  injecting,
  resetting,
  copilotOpen,
  onToggleCopilot,
  onOpenPalette,
}: Props) {
  const isIncident = health?.system_state === 'INCIDENT ACTIVE';
  const mode = modelInfo?.llm_mode || health?.llm_mode;
  const reachable = modelInfo?.endpoint.reachable;
  const chip =
    mode === 'local_ollama'
      ? {
          tone: reachable ? 'emerald' : 'amber',
          label: reachable ? `FINE-TUNED · ${modelInfo?.reasoning_model ?? 'local'}` : 'LOCAL MODEL OFFLINE',
          title: reachable
            ? `Agents run on your fine-tuned model at ${modelInfo?.endpoint.base_url} — $0.00 per call`
            : 'LOCAL_LLM_BASE_URL unreachable: agents fall back to the deterministic engine',
        }
      : mode === 'live'
      ? { tone: 'cyan', label: 'CLOUD LLM', title: 'Routing to Anthropic / OpenAI API keys' }
      : mode
      ? { tone: 'amber', label: 'OFFLINE ENGINE', title: 'No model configured: deterministic offline engine' }
      : null;

  return (
    <header className="top-bar">
      <div className="brand-group">
        <div className="brand-emblem">
          <div className="brand-badge">
            <Zap size={18} />
          </div>
          <span className="brand-word">ZERON</span>
          <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', letterSpacing: '0.04em' }}>
            AUTONOMOUS AI SRE {health?.version ? `v${health.version}` : ''}
          </span>
        </div>

        <div className={`health-pill ${isIncident ? 'incident' : 'healthy'}`}>
          <span className="pulse-dot" />
          {isIncident ? <ShieldAlert size={13} /> : <ShieldCheck size={13} />}
          <span>{health?.system_state || 'HEALTHY'}</span>
        </div>

        {chip && (
          <button className={`model-chip ${chip.tone}`} title={chip.title} aria-label={chip.label} onClick={onOpenModelLab}>
            <span className="pulse-dot" />
            <BrainCircuit size={13} />
            <span className="mono model-chip-label">{chip.label}</span>
          </button>
        )}
      </div>

      <div className="controls-group">
        <button className="btn palette-trigger" onClick={onOpenPalette} title="Command palette (Ctrl+K)">
          <Command size={14} />
          <kbd>Ctrl K</kbd>
        </button>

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
          <span className="btn-label-full">{injecting ? 'Agents investigating…' : 'Inject Fault'}</span>
          <span className="btn-label-short">{injecting ? 'Investigating…' : 'Inject'}</span>
        </button>

        <button
          className="btn"
          aria-label="Reset sandbox"
          onClick={onResetSandbox}
          disabled={resetting}
          title="Revert sandbox code patches & clear faults"
        >
          <RotateCcw size={14} />
          <span className="btn-label">{resetting ? 'Resetting...' : 'Reset Sandbox'}</span>
        </button>

        <button
          className={`btn ${copilotOpen ? 'btn-cyan' : ''}`}
          onClick={onToggleCopilot}
          aria-label="AI Copilot"
        >
          <Bot size={15} />
          <span className="btn-label">AI Copilot</span>
        </button>
      </div>
    </header>
  );
}
