// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Session worktree (2026-12-03): where a new session works.
 *
 * Shown in the composer of a session that has not started, only when the
 * project folder is in a git repository and git is found (the daemon says
 * so). Choices: the project folder (at rest), each other checkout of the
 * repository, and a new worktree (not for a repository without a commit).
 * After the first message the choice is fixed and the composer and the
 * sidebar row show a small branch mark (`BranchMark`) instead.
 *
 * Narrow composer: the label goes and the icon stays, like the access level.
 */

import { useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from 'react';
import { Check, ChevronDown, Folder, GitBranch, GitBranchPlus } from 'lucide-react';
import { useT } from '../i18n/useT';
import type { SessionWorktree, WorkingFolderChoice, WorktreeOptions } from '../types';
import { COMPOSER_DD } from './composerControls';
import { menuRows, nextMenuRow } from './PinTargetSelect';

/** A checkout's name: its branch, else its folder's name (detached). */
export function checkoutName(path: string, branch: string | null | undefined): string {
  if (branch) return branch;
  const parts = path.replace(/[\\/]+$/, '').split(/[\\/]/);
  return parts[parts.length - 1] || path;
}

/** Whether the control has anything to offer besides the project folder. */
export function hasFolderChoices(options: WorktreeOptions | null | undefined): boolean {
  if (!options || !options.available) return false;
  return options.can_create || options.worktrees.length > 0;
}

/** The inject body's `worktree` for a choice (none for the project folder). */
export function choiceToInject(choice: WorkingFolderChoice | null | undefined):
  { new: true } | { path: string } | undefined {
  if (!choice || choice.kind === 'project') return undefined;
  if (choice.kind === 'new') return { new: true };
  return { path: choice.path };
}

interface WorkingFolderSelectProps {
  options: WorktreeOptions | null;
  value: WorkingFolderChoice;
  onChange: (choice: WorkingFolderChoice) => void;
  disabled?: boolean;
}

type T = ReturnType<typeof useT>;

/** Options that offer a choice (hasFolderChoices was true). */
export type AvailableWorktreeOptions = Extract<WorktreeOptions, { available: true }>;

/** The choice as shown: a checkout that has since gone (or a new worktree the
 *  repository can no longer make) reads as the project folder. */
export function folderSummary(options: AvailableWorktreeOptions, value: WorkingFolderChoice, t: T) {
  const existing = value.kind === 'existing'
    ? options.worktrees.find((w) => w.path === value.path)
    : undefined;
  const current: WorkingFolderChoice =
    (value.kind === 'existing' && !existing) || (value.kind === 'new' && !options.can_create)
      ? { kind: 'project' }
      : value;
  const label = current.kind === 'project'
    ? t('composer.folder.project')
    : current.kind === 'new'
      ? t('composer.folder.new')
      : checkoutName(current.path, current.branch);
  const Icon = current.kind === 'project' ? Folder : current.kind === 'new' ? GitBranchPlus : GitBranch;
  return { current, label, Icon };
}

const ROW = 'flex w-full min-w-0 items-center gap-2.5 rounded-md px-2.5 py-1.5 text-left text-body text-primary hover:bg-card-hover/50 focus-visible:outline-none focus-visible:bg-card-hover/50 max-md:min-h-[44px]';

/** The folder choices as menu rows; the pill's menu and the phone's `+` menu
 *  (ComposerPhoneMenu) both render these. */
export function WorkingFolderChoices({ options, current, onPick }: {
  options: AvailableWorktreeOptions;
  current: WorkingFolderChoice;
  onPick: (choice: WorkingFolderChoice) => void;
}) {
  const t = useT();
  const tick = <Check size={14} strokeWidth={2.2} aria-hidden="true" className="shrink-0 text-accent" />;
  return (
    <>
      <button
        type="button"
        role="menuitemradio"
        aria-checked={current.kind === 'project'}
        onClick={() => onPick({ kind: 'project' })}
        className={ROW}
      >
        <Folder size={16} aria-hidden="true" className="shrink-0 text-secondary" />
        <span className="min-w-0 flex-1 truncate">{t('composer.folder.project')}</span>
        {current.kind === 'project' && tick}
      </button>
      {options.worktrees.map((w) => {
        const checked = current.kind === 'existing' && current.path === w.path;
        return (
          <button
            key={w.path}
            type="button"
            role="menuitemradio"
            aria-checked={checked}
            title={w.path}
            data-testid="composer-folder-worktree"
            onClick={() => onPick({ kind: 'existing', path: w.path, branch: w.branch })}
            className={ROW}
          >
            <GitBranch size={16} aria-hidden="true" className="shrink-0 text-secondary" />
            <span className="min-w-0 flex-1 truncate">{checkoutName(w.path, w.branch)}</span>
            {checked && tick}
          </button>
        );
      })}
      {options.can_create && (
        <button
          type="button"
          role="menuitemradio"
          aria-checked={current.kind === 'new'}
          data-testid="composer-folder-new"
          onClick={() => onPick({ kind: 'new' })}
          className={ROW}
        >
          <GitBranchPlus size={16} aria-hidden="true" className="shrink-0 text-secondary" />
          <span className="min-w-0 flex-1 truncate">{t('composer.folder.new')}</span>
          {current.kind === 'new' && tick}
        </button>
      )}
    </>
  );
}

export default function WorkingFolderSelect({ options, value, onChange, disabled = false }: WorkingFolderSelectProps) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const [focusOnOpen, setFocusOnOpen] = useState<'checked' | 'last' | null>(null);
  useEffect(() => {
    if (!open || !focusOnOpen) return;
    const rows = menuRows(menuRef.current);
    const target = focusOnOpen === 'last'
      ? rows[rows.length - 1]
      : rows.find((r) => r.getAttribute('aria-checked') === 'true') ?? rows[0];
    target?.focus();
    setFocusOnOpen(null);
  }, [open, focusOnOpen]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (rootRef.current && !e.composedPath().includes(rootRef.current)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      if (rootRef.current?.contains(document.activeElement)) triggerRef.current?.focus();
      setOpen(false);
    };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  if (!options || !options.available || !hasFolderChoices(options)) return null;

  const onTriggerKeyDown = (e: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    e.preventDefault();
    if (!open) setOpen(true);
    setFocusOnOpen(e.key === 'ArrowUp' ? 'last' : 'checked');
  };
  const onMenuKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    const next = nextMenuRow(menuRows(menuRef.current), e.key);
    if (!next) return;
    e.preventDefault();
    next.focus();
  };
  const pick = (next: WorkingFolderChoice) => {
    if (rootRef.current?.contains(document.activeElement)) triggerRef.current?.focus();
    setOpen(false);
    onChange(next);
  };

  const { current, label, Icon } = folderSummary(options, value, t);

  return (
    <div ref={rootRef} className="relative flex shrink-0">
      <button
        type="button"
        ref={triggerRef}
        data-testid="composer-folder"
        data-kind={current.kind}
        onKeyDown={onTriggerKeyDown}
        onClick={() => setOpen(!open)}
        disabled={disabled}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={`${t('composer.folder.aria')}: ${label}`}
        title={current.kind === 'existing' ? current.path : t('composer.folder.aria')}
        className={`${COMPOSER_DD} max-w-[200px] ${open ? 'is-open' : ''}`}
      >
        <Icon size={15} aria-hidden="true" className="shrink-0" />
        <span data-testid="composer-folder-label" className="min-w-0 truncate whitespace-nowrap @max-[440px]/composer:hidden">
          {label}
        </span>
        <ChevronDown size={12} aria-hidden="true" className="shrink-0 text-muted" />
      </button>
      {open && (
        <div
          ref={menuRef}
          role="menu"
          onKeyDown={onMenuKeyDown}
          aria-label={t('composer.folder.aria')}
          // A phone composer has the trigger mid-row: the menu centres on it
          // so a long branch never runs off the screen.
          className="surface-float-pop absolute bottom-full left-0 z-50 mb-2 flex w-max min-w-[200px] max-w-[min(320px,80vw)] flex-col p-1 max-md:left-1/2 max-md:-translate-x-1/2"
        >
          <WorkingFolderChoices options={options} current={current} onPick={pick} />
        </div>
      )}
    </div>
  );
}

/**
 * The fixed working folder of a started session: a branch icon and the
 * branch (truncated; the full name and path on hover). `compact`: the
 * sidebar row's icon-only form.
 */
export function BranchMark({ worktree, compact = false }: { worktree: SessionWorktree; compact?: boolean }) {
  const t = useT();
  const name = checkoutName(worktree.path, worktree.branch);
  const title = `${t('composer.folder.mark', { branch: name })}\n${worktree.path}`;
  return (
    <span
      data-testid={compact ? 'session-branch-mark' : 'composer-branch-mark'}
      title={title}
      aria-label={t('composer.folder.mark', { branch: name })}
      className={compact
        ? 'inline-flex shrink-0 items-center text-muted'
        : 'inline-flex h-8 min-w-0 shrink items-center gap-1.5 px-2 text-caption text-secondary max-md:h-11'}
    >
      <GitBranch size={compact ? 12 : 15} aria-hidden="true" className="shrink-0" />
      {!compact && (
        <span className="min-w-0 max-w-[180px] truncate whitespace-nowrap @max-[440px]/composer:hidden">{name}</span>
      )}
    </span>
  );
}
