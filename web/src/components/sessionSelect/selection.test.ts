// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from 'vitest';
import type { SessionListEntry } from '../../types';
import { EMPTY_SELECTION, isTickable, pruneSelection, rangeSelect, toggleSelect } from './selection';

const all = () => true;
const order = ['a', 'b', 'c', 'd', 'e'];

describe('selection — toggle', () => {
  it('ticks, unticks, and the toggled row becomes the range anchor', () => {
    const s1 = toggleSelect(EMPTY_SELECTION, 'b', all);
    expect([...s1.ids]).toEqual(['b']);
    expect(s1.anchor).toBe('b');
    const s2 = toggleSelect(s1, 'd', all);
    expect([...s2.ids].sort()).toEqual(['b', 'd']);
    expect(s2.anchor).toBe('d');
    const s3 = toggleSelect(s2, 'b', all);
    expect([...s3.ids]).toEqual(['d']);
    expect(s3.anchor).toBe('b');
  });

  it('a row that cannot move is never ticked', () => {
    const s = toggleSelect(EMPTY_SELECTION, 'c', (id) => id !== 'c');
    expect(s).toBe(EMPTY_SELECTION);
  });
});

describe('selection — range (Shift-click)', () => {
  it('adds the rows from the last toggled row to the clicked one, keeping the anchor', () => {
    const s = rangeSelect(toggleSelect(EMPTY_SELECTION, 'b', all), order, 'd', null, all);
    expect([...s.ids].sort()).toEqual(['b', 'c', 'd']);
    expect(s.anchor).toBe('b');
    // Upwards too, and it adds to what is ticked.
    const s2 = rangeSelect(toggleSelect(s, 'e', all), order, 'c', null, all);
    expect([...s2.ids].sort()).toEqual(['b', 'c', 'd', 'e']);
  });

  it('with nothing toggled yet, starts from the open session', () => {
    const s = rangeSelect(EMPTY_SELECTION, order, 'd', 'b', all);
    expect([...s.ids].sort()).toEqual(['b', 'c', 'd']);
    expect(s.anchor).toBe('b');
  });

  it('with no anchor in the list, starts from the first row', () => {
    const s = rangeSelect(EMPTY_SELECTION, order, 'c', 'not-listed', all);
    expect([...s.ids].sort()).toEqual(['a', 'b', 'c']);
  });

  it('skips the rows that cannot move', () => {
    const s = rangeSelect(EMPTY_SELECTION, order, 'e', 'a', (id) => id !== 'c');
    expect([...s.ids].sort()).toEqual(['a', 'b', 'd', 'e']);
  });

  it('a clicked row not in the list only toggles', () => {
    const s = rangeSelect(EMPTY_SELECTION, order, 'zz', 'a', all);
    expect([...s.ids]).toEqual(['zz']);
  });
});

describe('selection — prune', () => {
  it('drops rows no longer listed (moved, deleted) and keeps the same object when nothing changed', () => {
    const s = toggleSelect(toggleSelect(EMPTY_SELECTION, 'a', all), 'b', all);
    expect(pruneSelection(s, new Set(['a', 'b', 'c']))).toBe(s);
    const p = pruneSelection(s, new Set(['b']));
    expect([...p.ids]).toEqual(['b']);
    expect(pruneSelection(p, new Set())).toEqual(EMPTY_SELECTION);
  });
});

describe('selection — what can be ticked', () => {
  const row = (o: Partial<SessionListEntry>): SessionListEntry => ({
    session_id: 's', session_uuid: 'u', status: 'idle', last_terminal_event: null, last_activity_at: null, ...o,
  });
  it('anything the move route takes', () => {
    expect(isTickable(row({}))).toBe(true);
    expect(isTickable(row({ pinned: true }))).toBe(true);
    expect(isTickable(row({ origin: 'queue' }))).toBe(true);
  });
  it('not a session in a worktree, nor the memory session (the move route refuses both)', () => {
    expect(isTickable(row({ worktree: { path: '/w/x', branch: 'orbital/x' } }))).toBe(false);
    expect(isTickable(row({ origin: 'memory' }))).toBe(false);
  });
});
