// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * Spec 154 §5.1 — the checked state lives in the daemon. `useSeenReplies`
 * keeps spec 108's signature but reads each row's `checked_reply_at` and
 * writes through `POST /api/v2/workbench/checked`, with an optimistic mark in
 * between. The retired per-device localStorage map is neither read nor
 * written (left in place for a downgrade).
 */
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { act, renderHook, waitFor } from '@testing-library/react';

let apiFn = vi.fn();
vi.mock('../config', () => ({
  api: (...args: unknown[]) => apiFn(...args),
  isRemotePhone: false,
}));

import {
  __resetCheckedMarks, effectiveChecked, effectiveMarkedUnread, markChecked, markReading, markUnread,
  resolveMarkedUnread, seenRepliesStorageKey, useSeenReplies,
} from './useSeenReplies';
import type { SessionListEntry } from '../types';

function entry(uuid: string, replyAt: string | null, checked: string | null = null): SessionListEntry {
  return {
    session_id: uuid,
    session_uuid: uuid,
    status: 'idle',
    last_terminal_event: null,
    last_activity_at: replyAt,
    last_user_at: '2026-10-01T00:00:00Z',
    last_reply_at: replyAt,
    checked_reply_at: checked,
  };
}

beforeEach(() => {
  localStorage.clear();
  __resetCheckedMarks();
  apiFn = vi.fn().mockResolvedValue({ status: 'ok' });
});

describe('useSeenReplies — daemon-backed', () => {
  it('seenAt reads the row checked_reply_at', () => {
    const list = [entry('a', '2026-10-01T00:00:10Z', '2026-10-01T00:00:10Z'), entry('b', '2026-10-01T00:00:20Z')];
    const { result } = renderHook(() => useSeenReplies('proj-1', list));
    expect(result.current.seenAt('a')).toBe('2026-10-01T00:00:10Z');
    expect(result.current.seenAt('b')).toBeUndefined();
  });

  it('markChecked POSTs to the daemon and marks at once', async () => {
    const list = [entry('a', '2026-10-01T00:00:10Z')];
    const { result } = renderHook(() => useSeenReplies('proj-1', list));
    act(() => { void markChecked('proj-1', 'a', '2026-10-01T00:00:10Z'); });
    expect(result.current.seenAt('a')).toBe('2026-10-01T00:00:10Z');
    expect(apiFn).toHaveBeenCalledWith('/api/v2/workbench/checked', {
      method: 'POST',
      body: JSON.stringify({ project_id: 'proj-1', session_id: 'a', reply_at: '2026-10-01T00:00:10Z' }),
    });
  });

  it('never reads or writes the retired localStorage map', () => {
    localStorage.setItem(seenRepliesStorageKey('proj-1'), JSON.stringify({ a: '2026-10-01T00:00:10Z' }));
    const list = [entry('a', '2026-10-01T00:00:10Z')];
    const { result } = renderHook(() => useSeenReplies('proj-1', list));
    expect(result.current.seenAt('a')).toBeUndefined();
    act(() => { void markChecked('proj-1', 'a', '2026-10-01T00:00:10Z'); });
    // Left exactly as it was, for a downgrade.
    expect(JSON.parse(localStorage.getItem(seenRepliesStorageKey('proj-1'))!)).toEqual({ a: '2026-10-01T00:00:10Z' });
    expect(localStorage.length).toBe(1);
  });

  it('a failed POST drops the optimistic mark', async () => {
    apiFn = vi.fn().mockRejectedValue(new Error('offline'));
    const ok = await markChecked('proj-1', 'a', '2026-10-01T00:00:10Z');
    expect(ok).toBe(false);
    expect(effectiveChecked('proj-1', 'a', null)).toBeNull();
  });

  it('the effective time is the later of the daemon and the mark', async () => {
    await markChecked('proj-1', 'a', '2026-10-01T00:00:20Z');
    expect(effectiveChecked('proj-1', 'a', '2026-10-01T00:00:10Z')).toBe('2026-10-01T00:00:20Z');
    expect(effectiveChecked('proj-1', 'a', '2026-10-01T00:00:30Z')).toBe('2026-10-01T00:00:30Z');
    await waitFor(() => expect(apiFn).toHaveBeenCalledTimes(1));
  });
});

// #207: mark as unread — a flag in the daemon's checked store, held
// optimistically here until the refetch carries it.
describe('mark as unread', () => {
  it('markUnread POSTs the flag and holds it at once', async () => {
    const p = markUnread('proj-1', 'a');
    expect(effectiveMarkedUnread('proj-1', 'a', false)).toBe(true);
    expect(await p).toBe(true);
    expect(apiFn).toHaveBeenCalledWith('/api/v2/workbench/unread', {
      method: 'POST',
      body: JSON.stringify({ project_id: 'proj-1', session_id: 'a' }),
    });
  });

  it('a failed POST drops the optimistic flag', async () => {
    apiFn = vi.fn().mockRejectedValue(new Error('offline'));
    expect(await markUnread('proj-1', 'a')).toBe(false);
    expect(effectiveMarkedUnread('proj-1', 'a', false)).toBe(false);
  });

  it('without a local flag the daemon value stands', () => {
    expect(effectiveMarkedUnread('proj-1', 'a', true)).toBe(true);
    expect(effectiveMarkedUnread('proj-1', 'a', undefined)).toBe(false);
  });

  it('a check that unmarks POSTs even when the reply was already checked here, and clears the flag', async () => {
    await markChecked('proj-1', 'a', '2026-10-01T00:00:10Z');
    apiFn.mockClear();
    // Deduped as before when nothing is marked.
    await markChecked('proj-1', 'a', '2026-10-01T00:00:10Z');
    expect(apiFn).not.toHaveBeenCalled();
    await markChecked('proj-1', 'a', '2026-10-01T00:00:10Z', true);
    expect(apiFn).toHaveBeenCalledWith('/api/v2/workbench/checked', {
      method: 'POST',
      body: JSON.stringify({ project_id: 'proj-1', session_id: 'a', reply_at: '2026-10-01T00:00:10Z' }),
    });
    expect(effectiveMarkedUnread('proj-1', 'a', true)).toBe(false);
  });

  it('a second unmark of the same reply (the column and the chat both open it) writes once', async () => {
    await markChecked('proj-1', 'a', '2026-10-01T00:00:10Z', true);
    await markChecked('proj-1', 'a', '2026-10-01T00:00:10Z', true);
    expect(apiFn).toHaveBeenCalledTimes(1);
  });

  it('a session with no reply yet is unmarked with no reply time', async () => {
    await markChecked('proj-1', 'n', null, true);
    expect(apiFn).toHaveBeenCalledWith('/api/v2/workbench/checked', {
      method: 'POST',
      body: JSON.stringify({ project_id: 'proj-1', session_id: 'n' }),
    });
    expect(effectiveMarkedUnread('proj-1', 'n', true)).toBe(false);
  });

  it('a failed unmarking check puts the flag back', async () => {
    await markUnread('proj-1', 'a');
    apiFn = vi.fn().mockRejectedValue(new Error('offline'));
    expect(await markChecked('proj-1', 'a', null, true)).toBe(false);
    expect(effectiveMarkedUnread('proj-1', 'a', false)).toBe(true);
  });

  it('the local flag yields to the daemon once it is old (the refetch has landed by then)', () => {
    const flags = new Map([['proj-1\u0000a', { value: true, at: 1_000 }]]);
    expect(resolveMarkedUnread(flags, 'proj-1', 'a', false, 1_000 + 1_000)).toBe(true);
    expect(resolveMarkedUnread(flags, 'proj-1', 'a', false, 1_000 + 60_000)).toBe(false);
  });

  it('useSeenReplies.isMarked reads the row flag and the local one', async () => {
    const list = [{ ...entry('a', '2026-10-01T00:00:10Z'), marked_unread: true }, entry('b', null)];
    const { result } = renderHook(() => useSeenReplies('proj-1', list));
    expect(result.current.isMarked(list[0])).toBe(true);
    expect(result.current.isMarked(list[1])).toBe(false);
    await act(async () => { await markUnread('proj-1', 'b'); });
    expect(result.current.isMarked(list[1])).toBe(true);
  });

  it('a reading position is held at once, cleared by a check, and dropped when the daemon has no route', async () => {
    const reading = { reply_at: '2026-10-01T00:00:10Z', stop_at: '2026-10-01T00:00:10Z', block: 2 };
    const { result } = renderHook(() => useSeenReplies('proj-1', []));
    const of = (r: typeof reading | null) => result.current.readingOf({ ...entry('a', null), reading: r });
    expect(of(reading)).toEqual(reading);
    await act(async () => { await markReading('proj-1', 'a', reading); });
    expect(of(null)).toEqual(reading);
    await act(async () => { await markChecked('proj-1', 'a', reading.reply_at); });
    expect(of(reading)).toBeNull();
    apiFn.mockRejectedValueOnce(new Error('404')); // an older daemon
    await act(async () => { await markReading('proj-1', 'a', { ...reading, block: 5 }); });
    expect(of(null)).toBeNull();
  });
});
