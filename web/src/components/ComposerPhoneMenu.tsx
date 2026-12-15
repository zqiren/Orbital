// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The composer's `+` on a phone (2026-12-15). The owner: on a phone "we
 * don't need to expose so many settings — it's mostly done on the laptop."
 * So the phone row keeps attach, the agent and send; the model, the access
 * level and the working folder move into this one menu, which opens upward
 * like the row's other menus:
 *
 *   Attach files
 *   Model      <current model>   ›
 *   Access     <current level>   ›
 *   Folder     <current folder>  ›
 *
 * A row opens its choices in place (a back row on top). The choices are the
 * desktop pills' own (ComposerModelChoices, AccessLevelChoices,
 * WorkingFolderChoices), so a pick saves exactly as there. Each row shows
 * under the same condition as its pill: no model choice in Orbital (DSH) = no
 * Model row, a pinned worker = no Access row, no other checkout = no Folder
 * row. ChatView renders this `md:hidden`; the desktop `+` still opens the
 * file chooser directly.
 */

import { useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type ReactNode } from 'react';
import { ChevronLeft, ChevronRight, GitBranch, Paperclip, Plus, ShieldAlert, ShieldCheck, Sparkles } from 'lucide-react';
import { useT } from '../i18n/useT';
import type { SessionWorktree, WorkingFolderChoice, WorktreeOptions } from '../types';
import { COMPOSER_ICON_BTN } from './composerControls';
import { menuRows, nextMenuRow } from './PinTargetSelect';
import ProviderLogo from './connect/ProviderLogo';
import { ComposerModelChoices, composerModelSummary, type ComposerModels } from './ComposerModelPicker';
import { AccessLevelChoices } from './AccessLevelSelect';
import { checkoutName, folderSummary, hasFolderChoices, WorkingFolderChoices } from './WorkingFolderSelect';

type Panel = 'root' | 'model' | 'access' | 'folder';

export interface ComposerPhoneMenuProps {
  /** The attach action (the desktop `+`'s). */
  onAttach: () => void;
  /** The model picker's inputs; null = no Model row. */
  model: { target: string | null; targetName?: string | null; models: ComposerModels } | null;
  /** The access level's inputs; null = no Access row (a pinned worker). */
  access: { safeMode: boolean; onChange: (safeMode: boolean) => Promise<boolean> | void } | null;
  /** The working folder's inputs before the first message; null = none. */
  folder: { options: WorktreeOptions | null; value: WorkingFolderChoice; onChange: (choice: WorkingFolderChoice) => void } | null;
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

export default function ComposerPhoneMenu({ onAttach, model, access, folder, branch, className = '' }: ComposerPhoneMenuProps) {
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
  const folderOptions = folder?.options && folder.options.available && hasFolderChoices(folder.options)
    ? folder.options
    : null;
  const folderNow = folder && folderOptions ? folderSummary(folderOptions, folder.value, t) : null;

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
    : panel === 'access' ? t('composer.menu.access') : t('composer.menu.folder');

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
              {folderNow && (
                <SettingRow
                  testId="composer-phone-folder"
                  icon={<folderNow.Icon size={16} />}
                  label={t('composer.menu.folder')}
                  value={folderNow.label}
                  onClick={() => setPanel('folder')}
                />
              )}
              {!folderNow && branch && (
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
              {panel === 'folder' && folder && folderNow && folderOptions && (
                <WorkingFolderChoices
                  options={folderOptions}
                  current={folderNow.current}
                  onPick={(choice) => {
                    close();
                    folder.onChange(choice);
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
