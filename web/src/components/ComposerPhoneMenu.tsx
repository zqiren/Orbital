// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The composer's `+` on a phone (2026-12-15). The owner: on a phone "we
 * don't need to expose so many settings — it's mostly done on the laptop."
 * So the phone row keeps attach, the agent and send; the model, the access
 * level and the new-worktree toggle move into this one menu, which opens
 * upward like the row's other menus:
 *
 *   Attach files
 *   Model      <current model>   ›
 *   Access     <current level>   ›
 *   Worktree                     ✓  (an on/off row, like the desktop toggle)
 *   Delegate only                ✓  (the same, for the whole session)
 *
 * Model and Access open their choices in place (a back row on top). The
 * choices are the desktop pills' own (ComposerModelChoices,
 * AccessLevelChoices), so a pick saves exactly as there; the Worktree row
 * flips the same remembered toggle as the desktop WorktreeToggle. Each row
 * shows under the same condition as its pill: no model choice in Orbital
 * (DSH) = no Model row, a pinned worker = no Access row, no new worktree
 * possible = no Worktree row. ChatView renders this `md:hidden`; the desktop
 * `+` still opens the file chooser directly.
 */

import { useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type ReactNode } from 'react';
import { Check, ChevronLeft, ChevronRight, GitBranch, GitBranchPlus, Paperclip, Plus, ShieldAlert, ShieldCheck, Sparkles } from './icons';
import { useT } from '../i18n/useT';
import type { SessionWorktree, WorktreeOptions } from '../types';
import { COMPOSER_ICON_BTN } from './composerControls';
import { menuRows, nextMenuRow } from './PinTargetSelect';
import ProviderLogo from './connect/ProviderLogo';
import { ComposerModelChoices, composerModelSummary, type ComposerModels } from './ComposerModelPicker';
import { AccessLevelChoices } from './AccessLevelSelect';
import DelegateIcon from './DelegateIcon';
import { canCreateWorktree, checkoutName } from './WorktreeToggle';

type Panel = 'root' | 'model' | 'access';

export interface ComposerPhoneMenuProps {
  /** The attach action (the desktop `+`'s). */
  onAttach: () => void;
  /** The model picker's inputs; null = no Model row. */
  model: { target: string | null; targetName?: string | null; models: ComposerModels } | null;
  /** The access level's inputs; null = no Access row (a pinned worker). */
  access: { safeMode: boolean; onChange: (safeMode: boolean) => Promise<boolean> | void } | null;
  /** The new-worktree toggle's inputs before the first message; null = none. */
  folder: { options: WorktreeOptions | null; on: boolean; onChange: (on: boolean) => void } | null;
  /** Delegate only's toggle. */
  supervisor?: { on: boolean; onChange: (on: boolean) => void } | null;
  /** A started session's worktree: shown, not chosen. */
  branch?: SessionWorktree | null;
  className?: string;
}

const ROW =
  'flex w-full min-w-0 items-center gap-2.5 rounded-md px-2.5 py-1.5 text-left text-body text-primary ' +
  'hover:bg-card-hover/50 focus-visible:outline-none focus-visible:bg-card-hover/50 max-md:min-h-[44px]';

/** A settings row: icon, label, the current value on the right, a chevron. */
function SettingRow({ testId, icon, label, value, tone, onClick }: {
  testId: string; icon: ReactNode; label: string; value: ReactNode;
  tone?: 'danger'; onClick: () => void;
}) {
  return (
    <button
      type="button"
      role="menuitem"
      aria-haspopup="true"
      data-testid={testId}
      onClick={onClick}
      className={ROW}
    >
      <span aria-hidden className={`grid w-4 shrink-0 place-items-center ${tone === 'danger' ? 'text-error-text' : 'text-secondary'}`}>
        {icon}
      </span>
      <span className="shrink-0 whitespace-nowrap">{label}</span>
      <span
        data-testid={`${testId}-value`}
        className={`ml-auto min-w-0 truncate pl-3 text-caption ${tone === 'danger' ? 'text-error-text' : 'text-secondary'}`}
      >
        {value}
      </span>
      <ChevronRight size={14} aria-hidden="true" className="shrink-0 text-muted" />
    </button>
  );
}

/** An on/off row: it flips in place and the menu stays open, so the tick
 *  shows the new position. */
function ToggleRow({ testId, icon, label, on, onChange }: {
  testId: string; icon: ReactNode; label: string; on: boolean; onChange: (on: boolean) => void;
}) {
  return (
    <button
      type="button"
      role="menuitemcheckbox"
      aria-checked={on}
      data-testid={testId}
      data-on={on ? 'true' : 'false'}
      onClick={() => onChange(!on)}
      className={ROW}
    >
      <span aria-hidden className={`grid w-4 shrink-0 place-items-center ${on ? 'text-accent' : 'text-secondary'}`}>
        {icon}
      </span>
      <span className="min-w-0 flex-1 truncate">{label}</span>
      {on && <Check size={14} aria-hidden="true" className="shrink-0 text-accent" />}
    </button>
  );
}

export default function ComposerPhoneMenu({ onAttach, model, access, folder, supervisor, branch, className = '' }: ComposerPhoneMenuProps) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const [panel, setPanel] = useState<Panel>('root');
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);

  const close = () => {
    setOpen(false);
    setPanel('root');
  };

  useEffect(() => {
    if (!open) return;
    // composedPath, not contains(): a tapped row may already be unmounted
    // (a row swaps the panel) by the time a contains() check would run.
    const onDown = (e: MouseEvent) => {
      if (rootRef.current && !e.composedPath().includes(rootRef.current)) {
        setOpen(false);
        setPanel('root');
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      // Esc steps back out of a choice list, then closes.
      if (panel !== 'root') { setPanel('root'); return; }
      if (rootRef.current?.contains(document.activeElement)) triggerRef.current?.focus();
      setOpen(false);
    };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [open, panel]);

  const summary = model ? composerModelSummary(model.target, model.targetName, model.models, t) : null;
  const worktreeRow = !!folder && canCreateWorktree(folder.options);

  const onMenuKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    const next = nextMenuRow(menuRows(menuRef.current), e.key);
    if (!next) return;
    e.preventDefault();
    next.focus();
  };

  const openModel = () => {
    model?.models.onMenuOpen?.();
    setPanel('model');
  };

  const title = panel === 'model'
    ? t('pinAgent.model.section.model')
    : t('composer.menu.access');

  return (
    <div ref={rootRef} className={`relative flex shrink-0 ${className}`} data-testid="composer-phone-more">
      <button
        type="button"
        ref={triggerRef}
        data-testid="composer-phone-plus"
        onClick={() => {
          if (open) close();
          else { setPanel('root'); setOpen(true); }
        }}
        aria-label={t('composer.menu.aria')}
        aria-haspopup="menu"
        aria-expanded={open}
        className={`${COMPOSER_ICON_BTN} ${open ? 'bg-card-hover/60 text-primary' : ''}`}
      >
        <Plus size={18} />
      </button>
      {open && (
        <div
          ref={menuRef}
          role={panel === 'model' ? 'dialog' : 'menu'}
          aria-label={panel === 'root' ? t('composer.menu.aria') : title}
          data-testid="composer-phone-menu"
          data-panel={panel}
          data-model-card={panel === 'model' ? '' : undefined}
          onKeyDown={onMenuKeyDown}
          className="surface-float-pop absolute bottom-full left-0 z-50 mb-2 flex w-[min(300px,calc(100vw-2rem))]
                     max-h-[calc(100dvh-7rem)] flex-col overflow-y-auto p-1 text-left"
        >
          {panel === 'root' ? (
            <>
              <button
                type="button"
                role="menuitem"
                data-testid="composer-phone-attach"
                onClick={() => {
                  // The file chooser must open inside this tap (iOS).
                  close();
                  onAttach();
                }}
                className={ROW}
              >
                <span aria-hidden className="grid w-4 shrink-0 place-items-center text-secondary">
                  <Paperclip size={16} />
                </span>
                <span className="min-w-0 flex-1 truncate">{t('chat.attachFiles')}</span>
              </button>
              {summary && (
                <SettingRow
                  testId="composer-phone-model"
                  icon={summary.provider
                    ? <ProviderLogo id={summary.provider} name={summary.providerName} size={16} />
                    : <Sparkles size={16} />}
                  label={t('pinAgent.model.section.model')}
                  value={summary.text}
                  onClick={openModel}
                />
              )}
              {access && (
                <SettingRow
                  testId="composer-phone-access"
                  icon={access.safeMode ? <ShieldCheck size={16} /> : <ShieldAlert size={16} />}
                  label={t('composer.menu.access')}
                  value={access.safeMode ? t('safeMode.label') : t('composer.access.full')}
                  tone={access.safeMode ? undefined : 'danger'}
                  onClick={() => setPanel('access')}
                />
              )}
              {worktreeRow && folder && (
                <ToggleRow
                  testId="composer-phone-folder"
                  icon={<GitBranchPlus size={16} />}
                  label={t('composer.folder.new')}
                  on={folder.on}
                  onChange={folder.onChange}
                />
              )}
              {!worktreeRow && branch && (
                <div
                  data-testid="composer-phone-branch"
                  aria-label={t('composer.folder.mark', { branch: checkoutName(branch.path, branch.branch) })}
                  className={`${ROW} hover:bg-transparent`}
                >
                  <span aria-hidden className="grid w-4 shrink-0 place-items-center text-secondary">
                    <GitBranch size={16} />
                  </span>
                  <span className="shrink-0 whitespace-nowrap">{t('composer.menu.folder')}</span>
                  <span className="ml-auto min-w-0 truncate pl-3 text-caption text-secondary">
                    {checkoutName(branch.path, branch.branch)}
                  </span>
                </div>
              )}
              {supervisor && (
                <ToggleRow
                  testId="composer-phone-supervisor"
                  icon={<DelegateIcon size={16} />}
                  label={t('composer.supervisor')}
                  on={supervisor.on}
                  onChange={supervisor.onChange}
                />
              )}
            </>
          ) : (
            <>
              <button
                type="button"
                data-testid="composer-phone-back"
                onClick={() => setPanel('root')}
                aria-label={t('global.back')}
                className="flex w-full items-center gap-1.5 rounded-md px-2 py-1.5 text-left text-caption font-medium text-secondary
                           hover:bg-card-hover/50 focus-visible:outline-none focus-visible:bg-card-hover/50 max-md:min-h-[44px]"
              >
                <ChevronLeft size={16} aria-hidden="true" className="shrink-0" />
                <span>{title}</span>
              </button>
              <div className="mx-1 mb-1 h-px shrink-0 bg-border/60" aria-hidden />
              {panel === 'model' && model && (
                <ComposerModelChoices target={model.target} models={model.models} onClose={close} />
              )}
              {panel === 'access' && access && (
                <AccessLevelChoices
                  safeMode={access.safeMode}
                  onPick={(next) => {
                    close();
                    if (next !== access.safeMode) void access.onChange(next);
                  }}
                />
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
}
