// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Supervisor mode: the session's agent hands the work to workers instead of
 * doing it. The same pill as the new-worktree toggle beside it
 * (`WorktreeToggle`), but live for the whole session: it stays after the
 * first message, and the session remembers it (`SessionListEntry.supervisor`).
 */

import { Users } from './icons';
import { useT } from '../i18n/useT';
import { COMPOSER_DD, COMPOSER_DD_ON } from './composerControls';
import type { AgentAvailability } from '../types';

/**
 * Whether the agent in the seat has anyone to hand work to: another agent of
 * this project that is ready or, for a pinned worker, Orbital with a key. The
 * daemon's dispatch tool offers the same list.
 */
export function canSupervise(
  agents: { slug: string }[],
  pinned: string | null,
  availability: Record<string, AgentAvailability | undefined>,
  managerReady: boolean,
): boolean {
  if (pinned && managerReady) return true;
  return agents.some((a) => {
    const info = availability[a.slug];
    return a.slug !== pinned && !!info && info.ready !== false && !info.update_needed;
  });
}

interface SupervisorToggleProps {
  on: boolean;
  onChange: (on: boolean) => void;
}

export default function SupervisorToggle({ on, onChange }: SupervisorToggleProps) {
  const t = useT();
  const label = t('composer.supervisor');
  return (
    <button
      type="button"
      data-testid="composer-supervisor"
      data-on={on ? 'true' : 'false'}
      aria-pressed={on}
      aria-label={label}
      title={label}
      onClick={() => onChange(!on)}
      className={`${on ? COMPOSER_DD_ON : COMPOSER_DD} max-w-[200px]`}
    >
      <Users size={15} aria-hidden="true" className="shrink-0" />
      <span data-testid="composer-supervisor-label" className="min-w-0 truncate whitespace-nowrap @max-[640px]/composer:hidden">
        {label}
      </span>
    </button>
  );
}
