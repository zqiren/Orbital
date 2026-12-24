// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { CircleAlert, Hourglass, Pin } from './icons';
import type { RowState } from './sessionStatus';
import { useT } from '../i18n/useT';

/**
 * The session mark (spec 222 §4.2 + §9.1): what sits in a session row's
 * 14px glyph slot. One colour rule on every surface that shows session
 * state: green spinner = working, accent "?" = needs you, blue dot = finished
 * and not seen (half filled = opened and left before its end, spec 228), amber = failed. A usage limit is a quiet grey hourglass. An
 * idle row shows its pin when pinned, else nothing; an unread pinned row
 * shows the blue dot instead of the pin.
 *
 * The marks are CSS-drawn where they can be (index.css: `.session-spin`,
 * `.session-unread-dot`, `.session-half-mark`), so the Workbench cards and the project list's tree
 * draw the same ones.
 */
export function NeedMark({ size = 13 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true" className="session-need-mark">
      <circle cx="12" cy="12" r="11" fill="currentColor" />
      <path
        d="M9.2 9.1a2.9 2.9 0 0 1 5.6 1c0 1.9-2.8 2.4-2.8 3.8"
        fill="none"
        stroke="var(--color-on-accent, #fff)"
        strokeWidth="2.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="12" cy="17.7" r="1.45" fill="var(--color-on-accent, #fff)" />
    </svg>
  );
}

export interface SessionMarkProps {
  state: RowState;
  pinned?: boolean;
  /** Failed: the error's detail, as the mark's tooltip (older daemons
   *  carry it on `last_terminal_event`). */
  detail?: string | null;
}

export function SessionMark({ state, pinned = false, detail }: SessionMarkProps) {
  const t = useT();
  switch (state.kind) {
    case 'need':
      return (
        <span data-testid="session-mark-need" role="img" aria-label={t('sessionItem.state.need')} className="flex text-accent">
          <NeedMark />
        </span>
      );
    case 'working':
      return (
        <span data-testid="session-mark-working" role="img" aria-label={t('sessionItem.state.working')} className="session-spin" />
      );
    case 'failed':
      return (
        <span
          data-testid="session-mark-failed"
          role="img"
          aria-label={t('sessionItem.failed')}
          title={detail ? t('sessionGlyph.errored.withDetails', { details: detail }) : undefined}
          className="flex text-warning-text"
        >
          <CircleAlert size={13} aria-hidden="true" />
        </span>
      );
    case 'limited':
      return (
        <span data-testid="session-mark-limited" role="img" aria-label={t('sessionItem.limited')} className="flex text-muted">
          <Hourglass size={12} aria-hidden="true" />
        </span>
      );
    case 'unread':
      return (
        <span
          data-testid="session-unread-dot"
          role="img"
          aria-label={t('sessionItem.unread')}
          className="session-unread-dot"
        />
      );
    case 'half':
      return (
        <span data-testid="session-half-mark" role="img" aria-label={t('mark.half')} className="session-half-mark" />
      );
    default:
      return pinned ? (
        <Pin size={10} className="inline text-secondary" fill="currentColor" data-testid="session-pin-glyph" />
      ) : null;
  }
}
