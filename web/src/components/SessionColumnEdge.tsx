// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { ChevronLeft } from 'lucide-react';
import { appShortcutAria } from '../hooks/usePanelShortcuts';

/**
 * The hairline on the session column's left edge (2026-11-30): the one line
 * between the project list (or the edge strip) and the session column, open
 * or folded to its rail. The chrome's border token at 1px, the weight of the
 * app's other hairlines. Absolutely placed in the column, so it moves
 * nothing; it starts below the macOS band, so it never runs through the
 * traffic lights. The project list floated over the column by the edge
 * strip covers it (the list sits above the column), so it never shows
 * inside the list. z-[3]: above the column's sticky New session strip
 * (z-[2]), which repaints the chrome and would break the line.
 */
export default function SessionColumnEdge() {
  return (
    <span
      aria-hidden="true"
      data-testid="session-column-edge"
      style={{ top: 'var(--titlebar-h)' }}
      className="pointer-events-none absolute left-0 bottom-0 z-[3] w-px bg-border"
    />
  );
}

/**
 * The open session column's collapse handle (round 3, 2026-11-18): on the
 * column's right edge at its vertical centre, where the folded rail's
 * chevron sits, so folding and unfolding happen under one pointer position.
 * 2026-11-30: in the folded right panel's look (PanelHandle) — a bare 16px
 * chevron at a 2.5 stroke, secondary at rest, its box lighting on hover —
 * instead of the raised pill; inside the column, clear of the rows' times.
 * Hover label with its key, to the right (2026-12-19, reverses the no-tip
 * call).
 */
export function SessionColumnHandle({ label, onCollapse }: { label: string; onCollapse: () => void }) {
  return (
    <button
      type="button"
      data-testid="session-column-handle"
      aria-label={label}
      data-tip={label}
      data-tip-keys="mod+shift+b"
      data-tip-side="right"
      aria-expanded={true}
      aria-keyshortcuts={appShortcutAria('sessions')}
      onClick={onCollapse}
      className="absolute top-[calc(50%+var(--chrome-top)/2)] right-0 z-10 flex h-7 w-5 -translate-y-1/2 items-center justify-center rounded-md text-secondary transition-colors hover:bg-chrome-hover hover:text-primary focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
    >
      <ChevronLeft size={16} strokeWidth={2.5} aria-hidden="true" />
    </button>
  );
}
