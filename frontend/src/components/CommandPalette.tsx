import { useEffect, useMemo, useRef, useState } from 'react';
import { Command, CornerDownLeft, Search } from 'lucide-react';

export interface PaletteAction {
  id: string;
  group: string;
  label: string;
  hint?: string;
  keys?: string;
  disabled?: boolean;
  run: () => void;
}

interface Props {
  open: boolean;
  onClose: () => void;
  actions: PaletteAction[];
}

function score(label: string, q: string): number {
  if (!q) return 1;
  const l = label.toLowerCase();
  const idx = l.indexOf(q);
  if (idx >= 0) return 100 - idx;
  // subsequence match
  let i = 0;
  for (const ch of l) if (ch === q[i]) i++;
  return i === q.length ? 10 : 0;
}

export function CommandPalette({ open, onClose, actions }: Props) {
  const [query, setQuery] = useState('');
  const [cursor, setCursor] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (open) {
      setQuery('');
      setCursor(0);
      window.setTimeout(() => inputRef.current?.focus(), 0);
    }
  }, [open]);

  const results = useMemo(() => {
    const q = query.trim().toLowerCase();
    return actions
      .map((a) => ({ a, s: Math.max(score(a.label, q), score(`${a.group} ${a.label}`, q) - 1) }))
      .filter((x) => x.s > 0)
      .sort((x, y) => (q ? y.s - x.s : 0))
      .map((x) => x.a);
  }, [actions, query]);

  useEffect(() => setCursor(0), [query]);

  useEffect(() => {
    const el = listRef.current?.querySelector<HTMLElement>(`[data-idx="${cursor}"]`);
    el?.scrollIntoView({ block: 'nearest' });
  }, [cursor]);

  if (!open) return null;

  const exec = (a?: PaletteAction) => {
    if (!a || a.disabled) return;
    onClose();
    a.run();
  };

  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setCursor((c) => Math.min(results.length - 1, c + 1));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setCursor((c) => Math.max(0, c - 1));
    } else if (e.key === 'Enter') {
      e.preventDefault();
      exec(results[cursor]);
    } else if (e.key === 'Escape') {
      e.preventDefault();
      onClose();
    }
  };

  let lastGroup = '';
  return (
    <div className="palette-backdrop" onMouseDown={onClose}>
      <div className="palette" role="dialog" aria-modal="true" aria-label="Command palette" onMouseDown={(e) => e.stopPropagation()} onKeyDown={onKey}>
        <div className="palette-input">
          <Search size={15} />
          <input
            ref={inputRef}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Type a command — inject, reset, eval, graph, copilot…"
            aria-label="Search commands"
          />
          <kbd>Esc</kbd>
        </div>
        <div className="palette-list" ref={listRef}>
          {results.length === 0 && <div className="empty-note">No matching command.</div>}
          {results.map((a, i) => {
            const header = !query && a.group !== lastGroup ? a.group : null;
            lastGroup = a.group;
            return (
              <div key={a.id}>
                {header && <div className="palette-group">{header}</div>}
                <button
                  data-idx={i}
                  className={`palette-item ${i === cursor ? 'active' : ''}`}
                  disabled={a.disabled}
                  onMouseEnter={() => setCursor(i)}
                  onClick={() => exec(a)}
                >
                  <span className="palette-label">
                    {a.label}
                    {a.hint && <small>{a.hint}</small>}
                  </span>
                  {a.keys ? <kbd>{a.keys}</kbd> : i === cursor ? <CornerDownLeft size={13} /> : null}
                </button>
              </div>
            );
          })}
        </div>
        <div className="palette-foot mono">
          <span><Command size={11} /> K toggle</span>
          <span>↑↓ navigate</span>
          <span>↵ run</span>
          <span>1–4 switch tabs</span>
        </div>
      </div>
    </div>
  );
}
