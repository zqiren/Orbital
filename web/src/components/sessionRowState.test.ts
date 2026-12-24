// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Spec 222 §4.2: one state per row, and the fallback for an older daemon.

import { describe, it, expect } from 'vitest';
import type { SessionListEntry } from '../types';
import { formatElapsed, formatResetTime, sessionRowState } from './sessionStatus';
import { translate } from '../i18n/useT';

function e(extra: Partial<SessionListEntry> = {}): SessionListEntry {
  return { session_id: 's', status: 'idle', session_uuid: null, last_terminal_event: null, ...extra };
}
const plan = { done: 3, total: 5, current: 'Build the fold', entries: [] };
const need = { kind: 'approval' as const, text: '  tail -n 200 daemon.log ', source: 'claude-code' };

describe('sessionRowState — precedence', () => {
  it('needs you beats everything, its text trimmed', () => {
    expect(sessionRowState(e({ needs_you: need, worker_running: true, plan, last_turn: { kind: 'failed', resets_at: null } }), true))
      .toEqual({ kind: 'need', text: 'tail -n 200 daemon.log', about: 'approval' });
  });
  it('working beats a failed or limited last turn (the retry is running)', () => {
    expect(sessionRowState(e({ status: 'running', last_turn: { kind: 'failed', resets_at: null } }), false).kind).toBe('working');
  });
  it('working carries the plan and the turn start', () => {
    expect(sessionRowState(e({ worker_running: true, plan, turn_started_at: '2026-12-15T10:00:00Z' }), false))
      .toEqual({ kind: 'working', plan, startedAt: '2026-12-15T10:00:00Z' });
  });
  it('an empty plan is no plan (the row shows elapsed time)', () => {
    const st = sessionRowState(e({ status: 'running', plan: { done: 0, total: 0, current: null, entries: [] } }), false);
    expect(st).toEqual({ kind: 'working', plan: null, startedAt: null });
  });
  it('limited, then failed, beat unread', () => {
    // A fixed "now" before the reset, so the limit still holds whatever the
    // wall clock says.
    const now = Date.parse('2026-12-15T18:00:00Z');
    expect(sessionRowState(e({ last_turn: { kind: 'limited', resets_at: '2026-12-15T21:00:00Z' } }), true, now))
      .toEqual({ kind: 'limited', resetsAt: '2026-12-15T21:00:00Z' });
    expect(sessionRowState(e({ last_turn: { kind: 'failed', resets_at: null } }), true)).toEqual({ kind: 'failed' });
  });
  it('unread, else idle', () => {
    expect(sessionRowState(e(), true)).toEqual({ kind: 'unread' });
    expect(sessionRowState(e(), false)).toEqual({ kind: 'idle' });
  });
  it('a new daemon saying last_turn: null outranks a stale manager error', () => {
    expect(sessionRowState(e({ last_turn: null, last_terminal_event: { type: 'error', details: 'x', timestamp: '' } as never }), false).kind)
      .toBe('idle');
  });
});

describe('sessionRowState — an older daemon (no new fields)', () => {
  it('pending_approval reads as needs you with no second line', () => {
    expect(sessionRowState(e({ status: 'pending_approval' }), false)).toEqual({ kind: 'need', text: null, about: 'approval' });
  });
  it('a manager error reads as failed', () => {
    expect(sessionRowState(e({ last_terminal_event: { type: 'error', details: 'boom', timestamp: '' } as never }), false).kind)
      .toBe('failed');
  });
  it('running with no turn start: working, no timer', () => {
    expect(sessionRowState(e({ status: 'running' }), false)).toEqual({ kind: 'working', plan: null, startedAt: null });
  });
  it('waiting / starting / queued all read as working', () => {
    for (const status of ['waiting', 'new_session', 'queued'] as const) {
      expect(sessionRowState(e({ status }), false).kind).toBe(status === 'queued' ? 'working' : 'working');
    }
  });
});

describe('formatElapsed / formatResetTime', () => {
  const en = (k: Parameters<typeof translate>[1], v?: Record<string, string | number>) => translate('en', k, v);
  const zh = (k: Parameters<typeof translate>[1], v?: Record<string, string | number>) => translate('zh', k, v);
  const now = Date.parse('2026-12-15T10:00:00Z');
  it('seconds, minutes, hours', () => {
    expect(formatElapsed('2026-12-15T09:59:48Z', en, now)).toBe('12s');
    expect(formatElapsed('2026-12-15T09:57:50Z', en, now)).toBe('2m');
    expect(formatElapsed('2026-12-15T08:30:00Z', en, now)).toBe('1h');
    expect(formatElapsed('2026-12-15T09:57:50Z', zh, now)).toBe('2 分钟');
    expect(formatElapsed(null, en, now)).toBeNull();
  });
  it('reset time: clock today, date on another day, none when absent', () => {
    const local = new Date(now); local.setHours(21, 0, 0, 0);
    expect(formatResetTime(local.toISOString(), now)).toBe('21:00');
    const later = new Date(local.getTime() + 2 * 24 * 3600 * 1000);
    expect(formatResetTime(later.toISOString(), now)).toBe(`${later.getMonth() + 1}/${later.getDate()} 21:00`);
    expect(formatResetTime(null, now)).toBeNull();
  });
});

describe('sessionRowState — a limit whose reset has passed', () => {
  it('reads as over (no event fires at reset time)', () => {
    const now = Date.parse('2026-12-15T10:00:00Z');
    expect(sessionRowState(e({ last_turn: { kind: 'limited', resets_at: '2026-12-15T09:00:00Z' } }), false, now).kind).toBe('idle');
    expect(sessionRowState(e({ last_turn: { kind: 'limited', resets_at: '2026-12-15T11:00:00Z' } }), false, now).kind).toBe('limited');
  });

  it('unread and left before its end is half, until a newer reply; read or working it is not', () => {
    const reading = { reply_at: '2026-12-24T08:00:00Z', stop_at: '2026-12-24T07:00:00Z', block: 1 };
    const row = { status: 'idle' as const, last_terminal_event: null, last_reply_at: reading.reply_at, reading };
    expect(sessionRowState(row, true)).toEqual({ kind: 'half' });
    expect(sessionRowState({ ...row, last_reply_at: '2026-12-24T09:00:00Z' }, true)).toEqual({ kind: 'unread' });
    expect(sessionRowState(row, false)).toEqual({ kind: 'idle' });
    expect(sessionRowState({ ...row, status: 'running' }, true).kind).toBe('working');
  });
});
