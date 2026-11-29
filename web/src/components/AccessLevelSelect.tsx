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

import { useEffect, useRef, useState } from 'react';
import { Check, ChevronDown, ShieldAlert, ShieldCheck } from 'lucide-react';
import { useT } from '../i18n/useT';
import { COMPOSER_DD, COMPOSER_DD_DANGER } from './composerControls';

interface AccessLevelSelectProps {
  /** The project's safe_mode (a missing field reads as on). */
  safeMode: boolean;
  /** Save the pick; resolves false when the save failed. */
  onChange: (safeMode: boolean) => Promise<boolean> | void;
  disabled?: boolean;
}

export default function AccessLevelSelect({ safeMode, onChange, disabled = false }: AccessLevelSelectProps) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (rootRef.current && !e.composedPath().includes(rootRef.current)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  const pick = (next: boolean) => {
    setOpen(false);
    if (next !== safeMode) void onChange(next);
  };

  const Icon = safeMode ? ShieldCheck : ShieldAlert;
  const label = safeMode ? t('safeMode.label') : t('composer.access.full');
  const row = 'flex w-full items-center gap-2.5 rounded-md px-2.5 py-1.5 text-left text-body hover:bg-card-hover/50 focus-visible:outline-none focus-visible:bg-card-hover/50 max-md:min-h-[44px]';

  return (
    <div ref={rootRef} className="relative flex shrink-0">
      <button
        type="button"
        data-testid="composer-access"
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
          role="menu"
          aria-label={t('composer.access.aria')}
          className="surface-float-pop absolute bottom-full left-0 z-50 mb-2 flex min-w-[200px] flex-col p-1"
        >
          <button
            type="button"
            role="menuitemradio"
            aria-checked={safeMode}
            onClick={() => pick(true)}
            className={`${row} text-primary`}
          >
            <ShieldCheck size={16} aria-hidden="true" className="shrink-0" />
            <span className="flex-1">{t('safeMode.label')}</span>
            {safeMode && <Check size={14} strokeWidth={2.2} aria-hidden="true" className="shrink-0 text-accent" />}
          </button>
          <button
            type="button"
            role="menuitemradio"
            aria-checked={!safeMode}
            onClick={() => pick(false)}
            className={`${row} text-error-text`}
          >
            <ShieldAlert size={16} aria-hidden="true" className="shrink-0" />
            <span className="flex-1">{t('composer.access.full')}</span>
            {!safeMode && <Check size={14} strokeWidth={2.2} aria-hidden="true" className="shrink-0 text-accent" />}
          </button>
        </div>
      )}
    </div>
  );
}
