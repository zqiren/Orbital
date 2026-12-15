// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The composer's access level (layout 2b, 2026-11-29): 安全模式 / 完全访问.
 *
 * It is the project's Safe mode (spec 117), the same field the Project
 * Settings switch flips, offered where the user is about to ask for work.
 * Safe mode governs Orbital's own shell only; a pinned worker keeps its own
 * permission system, so the composer shows this only while Orbital is the
 * target. The explanation is the trigger's hover title, never on-screen text.
 *
 * Narrow composer: the label goes and the shield stays (container query on
 * the composer, `@container/composer` in ChatView).
 */

import { useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from 'react';
import { Check, ChevronDown, ShieldAlert, ShieldCheck } from 'lucide-react';
import { useT } from '../i18n/useT';
import { COMPOSER_DD, COMPOSER_DD_DANGER } from './composerControls';
import { menuRows, nextMenuRow } from './PinTargetSelect';

interface AccessLevelSelectProps {
  /** The project's safe_mode (a missing field reads as on). */
  safeMode: boolean;
  /** Save the pick; resolves false when the save failed. */
  onChange: (safeMode: boolean) => Promise<boolean> | void;
  disabled?: boolean;
}

const ROW = 'flex w-full items-center gap-2.5 rounded-md px-2.5 py-1.5 text-left text-body hover:bg-card-hover/50 focus-visible:outline-none focus-visible:bg-card-hover/50 max-md:min-h-[44px]';

/** The two levels as menu rows; the pill's menu and the phone's `+` menu
 *  (ComposerPhoneMenu) both render these. Full access keeps its warning tone. */
export function AccessLevelChoices({ safeMode, onPick }: { safeMode: boolean; onPick: (safeMode: boolean) => void }) {
  const t = useT();
  return (
    <>
      <button
        type="button"
        role="menuitemradio"
        aria-checked={safeMode}
        onClick={() => onPick(true)}
        className={`${ROW} text-primary`}
      >
        <ShieldCheck size={16} aria-hidden="true" className="shrink-0" />
        <span className="flex-1">{t('safeMode.label')}</span>
        {safeMode && <Check size={14} strokeWidth={2.2} aria-hidden="true" className="shrink-0 text-accent" />}
      </button>
      <button
        type="button"
        role="menuitemradio"
        aria-checked={!safeMode}
        onClick={() => onPick(false)}
        className={`${ROW} text-error-text`}
      >
        <ShieldAlert size={16} aria-hidden="true" className="shrink-0" />
        <span className="flex-1">{t('composer.access.full')}</span>
        {!safeMode && <Check size={14} strokeWidth={2.2} aria-hidden="true" className="shrink-0 text-accent" />}
      </button>
    </>
  );
}

export default function AccessLevelSelect({ safeMode, onChange, disabled = false }: AccessLevelSelectProps) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  // Arrow keys on the closed trigger open the menu and land on a row once
  // it has rendered ('checked', or 'last' for ArrowUp).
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
      // Esc from inside hands the focus back to the trigger (the focused
      // item is about to unmount).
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

  const onTriggerKeyDown = (e: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    e.preventDefault();
    if (!open) setOpen(true);
    setFocusOnOpen(e.key === 'ArrowUp' ? 'last' : 'checked');
  };
  // Inside the menu: Up/Down wrap, Home/End jump; Enter and Space pick (the
  // items are buttons) and Tab still walks them.
  const onMenuKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    const next = nextMenuRow(menuRows(menuRef.current), e.key);
    if (!next) return;
    e.preventDefault();
    next.focus();
  };

  const pick = (next: boolean) => {
    // A keyboard pick leaves the focus on the trigger, not on <body>.
    if (rootRef.current?.contains(document.activeElement)) triggerRef.current?.focus();
    setOpen(false);
    if (next !== safeMode) void onChange(next);
  };

  const Icon = safeMode ? ShieldCheck : ShieldAlert;
  const label = safeMode ? t('safeMode.label') : t('composer.access.full');

  return (
    <div ref={rootRef} className="relative flex shrink-0">
      <button
        type="button"
        ref={triggerRef}
        data-testid="composer-access"
        onKeyDown={onTriggerKeyDown}
        data-level={safeMode ? 'safe' : 'full'}
        onClick={() => setOpen(!open)}
        disabled={disabled}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={`${t('composer.access.aria')}: ${label}`}
        title={t('safeMode.tooltip')}
        className={`${safeMode ? COMPOSER_DD : COMPOSER_DD_DANGER} ${open ? 'is-open' : ''}`}
      >
        <Icon size={15} aria-hidden="true" className="shrink-0" />
        <span data-testid="composer-access-label" className="whitespace-nowrap @max-[440px]/composer:hidden">
          {label}
        </span>
        <ChevronDown size={12} aria-hidden="true" className="shrink-0 text-muted" />
      </button>
      {open && (
        <div
          ref={menuRef}
          role="menu"
          onKeyDown={onMenuKeyDown}
          aria-label={t('composer.access.aria')}
          className="surface-float-pop absolute bottom-full left-0 z-50 mb-2 flex min-w-[200px] flex-col p-1"
        >
          <AccessLevelChoices safeMode={safeMode} onPick={pick} />
        </div>
      )}
    </div>
  );
}
