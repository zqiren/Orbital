// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later
import { act, renderHook } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { SessionListEntry } from '../types';
import { __setFirstSend, checkFirstSend, noteSent, noteSessionList, useBeforeFirstSend } from './useFirstSend';

const sess = (extra: Partial<SessionListEntry> = {}) => ({
  session_id: 's', session_uuid: 's', status: 'idle', name: 'Talk', last_terminal_event: null,
  last_user_at: '2026-12-24T10:00:00Z', ...extra,
}) as SessionListEntry;
const before = () => renderHook(() => useBeforeFirstSend()).result.current;
const check = async (lists: Record<string, SessionListEntry[] | null>) => {
  const read = vi.fn(async (id: string) => {
    const l = lists[id];
    if (!l) throw new Error('down');
    return l;
  });
  await act(() => checkFirstSend(Object.keys(lists), read));
  return read;
};

beforeEach(() => { localStorage.clear(); act(() => __setFirstSend()); });

describe('useBeforeFirstSend', () => {
  it('unknown is not first run; empty lists are', async () => {
    expect(before()).toBe(false);
    await check({ a: [], b: [] });
    expect(before()).toBe(true);
  });

  it('imported conversations, automation runs, the Memory session and a session never written in do not count', async () => {
    await check({ a: [
      sess({ origin: 'imported' }), sess({ origin: 'memory' }), sess({ last_user_at: null }),
      sess({ trigger_type: 'schedule' }), sess({ name: "[Triggered by schedule 'Daily' (0 9 * * *)]" }),
    ] });
    expect(before()).toBe(true);
  });

  it('one own session in any project: never, and the lists are not read again', async () => {
    await check({ a: [], b: [sess()] });
    expect(before()).toBe(false);
    act(() => __setFirstSend()); // the next page load
    expect(await check({ a: [] })).not.toHaveBeenCalled();
    expect(before()).toBe(false);
  });

  it('a list that did not answer leaves it unknown', async () => {
    await check({ a: [], b: null });
    expect(before()).toBe(false);
  });

  it('a send, or a list read later that shows one, ends it for good', async () => {
    for (const end of [noteSent, () => noteSessionList([sess()])]) {
      localStorage.clear();
      act(() => __setFirstSend());
      await check({ a: [] });
      expect(before()).toBe(true);
      act(end);
      expect(before()).toBe(false);
      act(() => __setFirstSend());
      await check({ a: [] });
      expect(before()).toBe(false);
    }
  });
});
