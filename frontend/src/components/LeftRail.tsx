import { Activity, BrainCircuit, Cpu, GitBranch } from 'lucide-react';

export type NavTab = 'warroom' | 'graphrag' | 'llmops' | 'modellab';

interface Props {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
}

const ITEMS: Array<{ id: NavTab; label: string; icon: typeof Activity }> = [
  { id: 'warroom', label: 'WAR ROOM', icon: Activity },
  { id: 'graphrag', label: 'GRAPHRAG', icon: GitBranch },
  { id: 'llmops', label: 'LLMOPS', icon: Cpu },
  { id: 'modellab', label: 'MODEL LAB', icon: BrainCircuit },
];

export function LeftRail({ activeTab, onSelectTab }: Props) {
  return (
    <aside className="left-rail">
      {ITEMS.map((item) => {
        const Icon = item.icon;
        return (
          <button
            key={item.id}
            className={`rail-btn ${activeTab === item.id ? 'active' : ''}`}
            onClick={() => onSelectTab(item.id)}
            title={item.label}
            aria-current={activeTab === item.id ? 'page' : undefined}
          >
            <Icon size={20} />
            <span>{item.label}</span>
          </button>
        );
      })}
    </aside>
  );
}
