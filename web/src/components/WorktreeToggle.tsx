// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Session worktree (2026-12-03, toggle 2026-12-16): where a new session works.
 *
 * One on/off toggle in the composer of a session that has not started: off,
 * the session works in the project folder; on, it gets a new worktree. Shown
 * only when the daemon says the project folder is in a git repository, git
 * is found and a new worktree can be made (not in a repository without a
 * commit). The position is remembered per project on this device. After the
 * first message the choice is fixed and the composer and the sidebar row
 * show a small branch mark (`BranchMark`) instead.
 *
 * Off it shows its name (the icon alone on a narrow composer); on, it is the
 * highlighted icon alone. The hover label says what it does.
 */

import { GitBranch, GitBranchPlus } from './icons';
import { useT } from '../i18n/useT';
import type { SessionWorktree, WorktreeOptions } from '../types';
import { COMPOSER_DD, COMPOSER_ICON_ON } from './composerControls';

/** A checkout's name: its branch, else its folder's name (detached). */
export function checkoutName(path: string, branch: string | null | undefined): string {
  if (branch) return branch;
  const parts = path.replace(/[\\/]+$/, '').split(/[\\/]/);
  return parts[parts.length - 1] || path;
}

/** Whether a new worktree can be made (the toggle shows only then). */
export function canCreateWorktree(options: WorktreeOptions | null | undefined): boolean {
  return !!options && options.available && options.can_create;
}

const storageKey = (projectId: string) => `orbital.newWorktree.${projectId}`;

/** The toggle's remembered position for a project on this device (off by
 *  default; storage can be absent or throw in a locked-down webview). */
export function readNewWorktree(projectId: string): boolean {
  try {
    return localStorage.getItem(storageKey(projectId)) === '1';
  } catch {
    return false;
  }
}

export function writeNewWorktree(projectId: string, on: boolean): void {
  try {
    localStorage.setItem(storageKey(projectId), on ? '1' : '0');
  } catch {
    /* storage unavailable: the toggle still holds for this visit */
  }
}

interface WorktreeToggleProps {
  options: WorktreeOptions | null;
  on: boolean;
  onChange: (on: boolean) => void;
  disabled?: boolean;
}

export default function WorktreeToggle({ options, on, onChange, disabled = false }: WorktreeToggleProps) {
  const t = useT();
  if (!canCreateWorktree(options)) return null;
  const label = t('composer.folder.new');
  return (
    <button
      type="button"
      data-testid="composer-folder"
      data-on={on ? 'true' : 'false'}
      aria-pressed={on}
      aria-label={label}
      aria-description={t('composer.folder.hint')}
      data-tip={label}
      data-tip-note={t('composer.folder.hint')}
      data-tip-side="top"
      onClick={() => onChange(!on)}
      disabled={disabled}
      className={on ? COMPOSER_ICON_ON : COMPOSER_DD}
    >
      <GitBranchPlus size={15} aria-hidden="true" className="shrink-0" />
      {!on && (
        <span data-testid="composer-folder-label" className="whitespace-nowrap @max-[640px]/composer:hidden">
          {label}
        </span>
      )}
    </button>
  );
}

/**
 * The fixed working folder of a started session: a highlighted branch icon in
 * the composer, the branch and path on hover. `compact`: the sidebar row's
 * small quiet form.
 */
export function BranchMark({ worktree, compact = false }: { worktree: SessionWorktree; compact?: boolean }) {
  const t = useT();
  const name = checkoutName(worktree.path, worktree.branch);
  const label = t('composer.folder.mark', { branch: name });
  if (compact) {
    return (
      <span
        data-testid="session-branch-mark"
        title={`${label}\n${worktree.path}`}
        aria-label={label}
        className="inline-flex shrink-0 items-center text-muted"
      >
        <GitBranch size={12} aria-hidden="true" className="shrink-0" />
      </span>
    );
  }
  return (
    <span
      role="img"
      data-testid="composer-branch-mark"
      aria-label={label}
      data-tip={name}
      data-tip-note={worktree.path}
      data-tip-side="top"
      className={`${COMPOSER_ICON_ON} cursor-default`}
    >
      <GitBranch size={15} aria-hidden="true" />
    </span>
  );
}
