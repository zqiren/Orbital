// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Supervisor mode, "Delegate only" to the user: the session's agent splits the
 * work among sub-agents (its own, or Orbital's workers when it has none)
 * instead of doing it. Looks and behaves like the worktree toggle beside it
 * (`WorktreeToggle`: its name while off, the highlighted icon alone while on),
 * but holds for the whole session: it stays after the first message, and the
 * session remembers it (`SessionListEntry.supervisor`).
 */

import DelegateIcon from './DelegateIcon';
import { useT } from '../i18n/useT';
import { COMPOSER_DD, COMPOSER_ICON_ON } from './composerControls';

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
      aria-description={t('composer.supervisor.hint')}
      data-tip={label}
      data-tip-note={t('composer.supervisor.hint')}
      data-tip-side="top"
      onClick={() => onChange(!on)}
      className={on ? COMPOSER_ICON_ON : COMPOSER_DD}
    >
      <DelegateIcon className="shrink-0" />
      {!on && (
        <span data-testid="composer-supervisor-label" className="whitespace-nowrap @max-[640px]/composer:hidden">
          {label}
        </span>
      )}
    </button>
  );
}
