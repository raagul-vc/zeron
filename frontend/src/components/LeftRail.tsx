import { Activity, Cpu, GitBranch } from 'lucide-react';

export type NavTab = 'warroom' | 'graphrag' | 'llmops';

interface Props {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
}

export function LeftRail({ activeTab, onSelectTab }: Props) {
  const items: Array<{ id: NavTab; label: string; icon: typeof Activity }> = [
    { id: 'warroom', label: 'WAR ROOM', icon: Activity },
    { id: 'graphrag', label: 'GRAPHRAG', icon: GitBranch },
    { id: 'llmops', label: 'LLMOPS', icon: Cpu },
  ];

  return (
    <aside className="left-rail">
      {items.map((item) => {
        const Icon = item.icon;
        return (
          <button
            key={item.id}
            className={`rail-btn ${activeTab === item.id ? 'active' : ''}`}
            onClick={() => onSelectTab(item.id)}
            title={item.label}
          >
            <Icon size={20} />
            <span>{item.label}</span>
          </button>
        );
      })}
    </aside>
  );
}
