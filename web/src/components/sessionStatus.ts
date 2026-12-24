// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * sessionStatus.ts — maps AgentRunStatus → display glyph + CSS color token.
 *
 * These glyphs come from the V1 mockup. The colours are the readable status
 * tokens in web/src/index.css (spec 145; the bright fills read at ~2:1 on the
 * light sidebar), referenced as CSS variables so they follow the theme:
 *   success-text → #15803D / dark #4ADE80   (running)
 *   accent-text  → #2563EB / dark #539AF8   (waiting, queued, starting)
 *   warning-text → #B45309 / dark #FBBF24   (pending_approval / Blocked, error)
 *   idle         → #A1A1AA                  (idle; resting rows show no glyph)
 */

import type { AgentRunStatus, SessionListEntry, SessionPlan } from '../types';
import type { StringKey } from '../i18n/strings';
import { displayRunStatus } from '../utils/projectStatus';

export interface StatusDisplay {
  glyph: string;
  /** Inline CSS color value (a `var(--color-*)` theme token). */
  color: string;
  /** Human-readable label (used for aria and text). English — this map is
   *  module-level and cannot call the useT() hook. */
  label: string;
  /**
   * Catalog key for `label`, where one exists. A caller that renders the
   * label (none does today — the glyph is aria-hidden and the label is
   * unused) passes this through t() and falls back to `label`, which stays
   * byte-identical English. Only states added after the i18n catalog carry
   * one; the six original labels predate it.
   */
  labelKey?: StringKey;
  /**
   * True for the resting state (idle, and the unknown-status fallback).
   * List rows render no glyph for resting sessions — a repeated ⏸ on every
   * idle row conveys nothing and reads as noise; only differentiating states
   * (running / waiting / blocked / starting / error) light up.
   */
  resting?: boolean;
}

/**
 * Display map covering every AgentRunStatus value. The four primary states
 * (running / waiting / pending_approval / idle) match the V1 mockup exactly.
 * The remaining states (new_session / error) get sensible glyph + label
 * entries so rows that render for them announce correctly (rather than
 * falling back to a misleading "Idle"):
 *   - new_session → accent ◐, "Starting" (active-looking; a session that just began).
 *   - error       → warning ⚠, "Error" (the persistent error indicator is also
 *                   rendered separately via SessionStatusGlyph).
 *   - queued      → accent ◔, "Queued" (spec 081; a first message waiting for
 *                   the project slot — nothing has run yet, so it is NOT
 *                   resting: the row must light up).
 */
const STATUS_DISPLAY_MAP: Record<AgentRunStatus, StatusDisplay> = {
  running: { glyph: '◐', color: 'var(--color-success-text)', label: 'Running' },
  waiting: { glyph: '⟳', color: 'var(--color-accent-text)', label: 'Waiting' },
  // Waiting's blue: both are "not my turn yet". A distinct glyph (a quarter
  // circle, less full than waiting's ⟳ spin) keeps the two readable apart.
  queued: { glyph: '◔', color: 'var(--color-accent-text)', label: 'Queued', labelKey: 'session.status.queued' },
  // pending_approval is rendered as "Blocked" in ALL UI copy per spec.
  pending_approval: { glyph: '⚠', color: 'var(--color-warning-text)', label: 'Blocked' },
  idle: { glyph: '⏸', color: '#A1A1AA', label: 'Idle', resting: true },
  new_session: { glyph: '◐', color: 'var(--color-accent-text)', label: 'Starting' },
  error: { glyph: '⚠', color: 'var(--color-warning-text)', label: 'Error' },
};

const FALLBACK_STATUS: StatusDisplay = { glyph: '⏸', color: '#A1A1AA', label: 'Idle', resting: true };

export function getStatusDisplay(status: AgentRunStatus): StatusDisplay {
  return STATUS_DISPLAY_MAP[status] ?? FALLBACK_STATUS;
}

/**
 * The status a session-list row displays (spec 102): the manager's `status`,
 * or `running` while a worker has an open turn in that session and the
 * manager rests. `worker_running` is additive and may be absent (older
 * daemon) — absent reads as false, so every pre-102 entry renders as before.
 */
export function rowDisplayStatus(
  entry: Pick<SessionListEntry, 'status' | 'worker_running'>,
): AgentRunStatus {
  return displayRunStatus(entry.status, entry.worker_running ?? false);
}

// ── Spec 222: one state per row ─────────────────────────────────────────

/**
 * What a session-list row says, one state at a time (spec 222 §4.2). The
 * mark in the glyph slot, the second line and the time slot are all drawn
 * from this, so a row can never print a state its mark already shows.
 *
 * Precedence: needs you → working → failed → limited → unread (whole or
 * half) → idle.
 * Working sits above failed/limited (the spec's table lists them first):
 * `last_turn` clears only when a later turn ENDS well, so while the retry
 * runs the row would otherwise still say "Failed" over a session that is
 * visibly working again.
 *
 * Every new field may be absent (an older daemon): needs-you then comes from
 * `status === 'pending_approval'` alone, failed from the manager's
 * `last_terminal_event`, working from the status glyph's own rule, and a
 * working row shows no timer it cannot back.
 */
export type RowState =
  | { kind: 'need'; text: string | null; about: 'approval' | 'question' | 'ask' }
  | { kind: 'working'; plan: SessionPlan | null; startedAt: string | null }
  | { kind: 'failed' }
  | { kind: 'limited'; resetsAt: string | null }
  | { kind: 'unread' }
  /** Unread, opened, and left before its end (spec 228). */
  | { kind: 'half' }
  | { kind: 'idle' };

export function sessionRowState(
  entry: Pick<
    SessionListEntry,
    'status' | 'worker_running' | 'needs_you' | 'plan' | 'turn_started_at' | 'last_turn' | 'last_terminal_event'
    | 'reading' | 'last_reply_at'
  >,
  unread: boolean,
  now: number = Date.now(),
): RowState {
  // Left before its end; a newer reply since makes it a full dot again.
  const half = !!entry.reading && entry.reading.reply_at === entry.last_reply_at;
  const rest: RowState = { kind: !unread ? 'idle' : half ? 'half' : 'unread' };
  if (entry.needs_you) {
    return { kind: 'need', text: entry.needs_you.text?.trim() || null, about: entry.needs_you.kind };
  }
  if (entry.status === 'pending_approval') return { kind: 'need', text: null, about: 'approval' };
  const shown = rowDisplayStatus(entry);
  if (!getStatusDisplay(shown).resting && shown !== 'error') {
    const plan = entry.plan && entry.plan.total > 0 ? entry.plan : null;
    return { kind: 'working', plan, startedAt: entry.turn_started_at ?? null };
  }
  if (entry.last_turn?.kind === 'limited') {
    // No event fires when a limit lifts: a reset in the past reads as over.
    const reset = entry.last_turn.resets_at ? Date.parse(entry.last_turn.resets_at) : NaN;
    if (Number.isNaN(reset) || reset > now) return { kind: 'limited', resetsAt: entry.last_turn.resets_at ?? null };
    return rest;
  }
  if (entry.last_turn?.kind === 'failed') return { kind: 'failed' };
  // An older daemon has no last_turn: the manager's error is the only signal.
  if (entry.last_turn === undefined && (entry.last_terminal_event?.type === 'error' || shown === 'error')) {
    return { kind: 'failed' };
  }
  return rest;
}

/** Elapsed working time, short: "12s", "2m", "1h" (zh "12 秒"…). */
export function formatElapsed(
  startedAt: string | null | undefined,
  t: (key: StringKey, vars?: Record<string, string | number>) => string,
  now: number = Date.now(),
): string | null {
  if (!startedAt) return null;
  const at = Date.parse(startedAt);
  if (Number.isNaN(at)) return null;
  const sec = Math.max(0, Math.floor((now - at) / 1000));
  if (sec < 60) return t('sessionItem.elapsed.seconds', { n: sec });
  const min = Math.floor(sec / 60);
  if (min < 60) return t('sessionItem.elapsed.minutes', { n: min });
  return t('sessionItem.elapsed.hours', { n: Math.floor(min / 60) });
}

/** A usage limit's reset, as the time slot shows it: the clock time today,
 *  "12/16 21:00" on another day. null when the agent reported none. */
export function formatResetTime(resetsAt: string | null | undefined, now: number = Date.now()): string | null {
  if (!resetsAt) return null;
  const d = new Date(resetsAt);
  if (Number.isNaN(d.getTime())) return null;
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  const today = new Date(now);
  const sameDay = d.getFullYear() === today.getFullYear() && d.getMonth() === today.getMonth()
    && d.getDate() === today.getDate();
  return sameDay ? `${hh}:${mm}` : `${d.getMonth() + 1}/${d.getDate()} ${hh}:${mm}`;
}
