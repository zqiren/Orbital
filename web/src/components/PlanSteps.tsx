// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { Check, Circle, CircleDot } from 'lucide-react';

export interface PlanEntry {
  content: string;
  status?: string;
}

/** A worker's plan: one line per step, its status as a mark. The agent's own
 *  words, never translated. Used by a plan's confirm card and by the worker's
 *  activity. */
export default function PlanSteps({ entries }: { entries: PlanEntry[] }) {
  return (
    <ul data-testid="plan-steps" className="space-y-1">
      {entries.map((e, i) => {
        const done = e.status === 'completed';
        const active = e.status === 'in_progress';
        const Mark = done ? Check : active ? CircleDot : Circle;
        return (
          <li key={i} data-status={e.status ?? 'pending'} className="flex items-start gap-2 text-caption">
            <Mark
              size={13}
              aria-hidden
              className={`mt-[3px] shrink-0 ${done ? 'text-success' : active ? 'text-accent' : 'text-muted'}`}
            />
            <span className={`whitespace-pre-wrap break-words ${done ? 'text-secondary' : 'text-primary'}`}>
              {e.content}
            </span>
          </li>
        );
      })}
    </ul>
  );
}

export function planEntriesOf(plan: unknown): PlanEntry[] {
  const raw = plan && typeof plan === 'object' ? (plan as { entries?: unknown }).entries : undefined;
  if (!Array.isArray(raw)) return [];
  return raw
    .filter((e): e is { content: string; status?: unknown } =>
      !!e && typeof e === 'object' && typeof (e as { content?: unknown }).content === 'string')
    .map((e) => ({ content: e.content, status: typeof e.status === 'string' ? e.status : undefined }));
}
