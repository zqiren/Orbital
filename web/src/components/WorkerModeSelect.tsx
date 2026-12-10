// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The pinned worker's own permission mode (2026-12-09, variant A): its own
 * pill in the slot the Access pill holds for Orbital's agent. It lists THAT
 * agent's modes in the agent's own words (never translated; Orbital's own
 * "Allow all" / "Ask" entries are the exception, see workerModeLabel); the riskiest
 * one uses the warning tone. A pick applies to this conversation and
 * becomes the user's default for that agent. The agent's own description
 * of a mode is the row's hover title, never on-screen text.
 *
 * Narrow composer: the label goes and the shield stays, like the Access
 * pill (container query on the composer, `@container/composer`).
 */

import { useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from 'react';
import { Check, ChevronDown, ShieldAlert, ShieldCheck } from 'lucide-react';
import { useT } from '../i18n/useT';
import { COMPOSER_DD, COMPOSER_DD_DANGER } from './composerControls';
import { menuRows, nextMenuRow } from './PinTargetSelect';
import { workerModeLabel, type WorkerMode } from '../utils/workerMode';

interface WorkerModeSelectProps {
  modes: WorkerMode[];
  /** The mode shown (see shownWorkerMode). */
  value: WorkerMode;
  onChange: (modeId: string) => Promise<boolean> | void;
  disabled?: boolean;
}

export default function WorkerModeSelect({ modes, value, onChange, disabled = false }: WorkerModeSelectProps) {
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

  const pick = (next: string) => {
    // A keyboard pick leaves the focus on the trigger, not on <body>.
    if (rootRef.current?.contains(document.activeElement)) triggerRef.current?.focus();
    setOpen(false);
    if (next !== value.id) void onChange(next);
  };

  const Icon = value.risky ? ShieldAlert : ShieldCheck;
  const label = workerModeLabel(value, t);
  const row = 'flex w-full items-center gap-2.5 rounded-md px-2.5 py-1.5 text-left text-body hover:bg-card-hover/50 focus-visible:outline-none focus-visible:bg-card-hover/50 max-md:min-h-[44px]';

  return (
    <div ref={rootRef} className="relative flex shrink-0">
      <button
        type="button"
        ref={triggerRef}
        data-testid="composer-worker-mode"
        onKeyDown={onTriggerKeyDown}
        data-mode={value.id}
        onClick={() => setOpen(!open)}
        disabled={disabled}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={`${t('composer.mode.aria')}: ${label}`}
        title={value.hint ?? label}
        className={`${value.risky ? COMPOSER_DD_DANGER : COMPOSER_DD} ${open ? 'is-open' : ''}`}
      >
        <Icon size={15} aria-hidden="true" className="shrink-0" />
        <span data-testid="composer-worker-mode-label" className="whitespace-nowrap @max-[440px]/composer:hidden">
          {label}
        </span>
        <ChevronDown size={12} aria-hidden="true" className="shrink-0 text-muted" />
      </button>
      {open && (
        <div
          ref={menuRef}
          role="menu"
          onKeyDown={onMenuKeyDown}
          aria-label={t('composer.mode.aria')}
          className="surface-float-pop absolute bottom-full left-0 z-50 mb-2 flex min-w-[200px] max-w-[min(320px,90vw)] flex-col p-1"
        >
          {modes.map((mode) => {
            const checked = mode.id === value.id;
            const RowIcon = mode.risky ? ShieldAlert : ShieldCheck;
            return (
              <button
                key={mode.id}
                type="button"
                role="menuitemradio"
                aria-checked={checked}
                title={mode.hint}
                onClick={() => pick(mode.id)}
                className={`${row} ${mode.risky ? 'text-error-text' : 'text-primary'}`}
              >
                <RowIcon size={16} aria-hidden="true" className="shrink-0" />
                <span className="flex-1 truncate">{workerModeLabel(mode, t)}</span>
                {checked && <Check size={14} strokeWidth={2.2} aria-hidden="true" className="shrink-0 text-accent" />}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
