// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from 'vitest';
import type { SessionListEntry } from '../types';
import type { Route } from '../route';
import { projectNameWeight, sidebarCurrent, sidebarRows, type SidebarRowsInput } from './sidebarRows';
import type { SessionListNode } from './sessionGroups';

const T = Date.UTC(2026, 11, 24);
function s(id: string, hoursAgo: number, extra: Partial<SessionListEntry> = {}): SessionListEntry {
  return {
    session_id: id, session_uuid: id, status: 'idle', name: id, last_terminal_event: null,
    last_activity_at: new Date(T - hoursAgo * 3600_000).toISOString(), ...extra,
  } as SessionListEntry;
}
const run = (id: string, h: number, extra = {}) =>
  s(id, h, { name: "[Triggered by schedule 'Daily' (0 9 * * *)]", trigger_type: 'schedule', ...extra });
const idOf = (n: SessionListNode) => (n.type === 'session' ? n.session.session_id : `group(${n.group.runs.length})`);
function rows(sorted: SessionListEntry[], opts: Partial<SidebarRowsInput> & { unread?: string[] } = {}) {
  const { unread = [], ...rest } = opts;
  const out = sidebarRows({ sorted, unreadOf: (x) => unread.includes(x.session_id), ...rest });
  return { ids: out.rows.map(idOf), hidden: out.hidden };
}
const many = (n: number) => Array.from({ length: n }, (_, i) => s(`c${i}`, i + 1));

describe('sidebarRows — which conversations show', () => {
  it('at rest: the five most recent, the rest behind Show more', () => {
    expect(rows(many(8))).toEqual({ ids: ['c0', 'c1', 'c2', 'c3', 'c4'], hidden: 3 });
    expect(rows(many(5)).hidden).toBe(0);
    expect(rows([])).toEqual({ ids: [], hidden: 0 });
  });

  it('every running and unread one shows however old, filled up to five, in one order by activity', () => {
    const list = many(12);
    list[7] = s('c7', 8, { status: 'running' });
    list[9] = s('c9', 10, { worker_running: true });
    expect(rows(list, { unread: ['c11'] })).toEqual({ ids: ['c0', 'c1', 'c7', 'c9', 'c11'], hidden: 7 });
  });

  it('no cap on them: eight unread show as eight, with nothing added', () => {
    const list = many(12);
    const unread = ['c1', 'c2', 'c4', 'c5', 'c6', 'c8', 'c9', 'c11'];
    expect(rows(list, { unread })).toEqual({ ids: unread, hidden: 4 });
  });

  it('one that waits on the user counts as active', () => {
    const list = many(9);
    list[8] = s('c8', 9, { status: 'pending_approval' });
    list[7] = s('c7', 8, { needs_you: { kind: 'question', text: 'Which?' } } as Partial<SessionListEntry>);
    expect(rows(list).ids).toEqual(['c0', 'c1', 'c2', 'c7', 'c8']);
  });

  it('Show more adds ten each time, on top of whatever is active', () => {
    const list = many(40);
    expect(rows(list, { extra: 10 })).toMatchObject({ hidden: 25 });
    expect(rows(list, { extra: 20 }).ids).toHaveLength(25);
    const unread = list.slice(0, 8).map((x) => x.session_id);
    expect(rows(list, { unread, extra: 10 }).ids).toHaveLength(18);
    expect(rows(list, { extra: 40 })).toMatchObject({ hidden: 0 });
  });

  it('opening a row that shows changes nothing: read or unread, its place and the count hold', () => {
    const list = many(12);
    const before = rows(list, { unread: ['c3', 'c10'] }).ids;
    expect(before).toEqual(['c0', 'c1', 'c2', 'c3', 'c10']);
    // Opened, c10 is read: it is the open one now, not an unread one.
    expect(rows(list, { unread: ['c3'], openId: 'c10' }).ids).toEqual(before);
    expect(rows(list, { unread: ['c3', 'c10'], openId: 'c1' }).ids).toEqual(before);
  });

  it('the filter keeps only running and unread ones, plus the open one', () => {
    const list = many(9);
    list[6] = s('c6', 7, { status: 'running' });
    expect(rows(list, { activeOnly: true, unread: ['c8'] })).toEqual({ ids: ['c6', 'c8'], hidden: 0 });
    expect(rows(list, { activeOnly: true, openId: 'c2' }).ids).toEqual(['c2', 'c6']);
    expect(rows(many(4), { activeOnly: true }).ids).toEqual([]);
  });

  it('an automation is one row at its latest run, active while any run is', () => {
    const list = [...many(6), run('r1', 6.5), run('r2', 30), run('r3', 54)];
    expect(rows(list)).toEqual({ ids: ['c0', 'c1', 'c2', 'c3', 'c4'], hidden: 2 });
    expect(rows(list, { unread: ['r3'] }).ids).toEqual(['c0', 'c1', 'c2', 'c3', 'group(3)']);
    expect(rows(list, { unread: ['r3'], activeOnly: true }).ids).toEqual(['group(3)']);
  });

  it('a pin leads, always shows, and counts towards the five; the filter still filters it', () => {
    const list = [s('p', 500, { pinned: true }), ...many(8)];
    expect(rows(list).ids).toEqual(['p', 'c0', 'c1', 'c2', 'c3']);
    expect(rows(list, { activeOnly: true, unread: ['c5'] }).ids).toEqual(['c5']);
  });

  it('by kind: conversations only, or automation runs only; the open one always', () => {
    const list = [s('a', 1), run('r1', 2), s('b', 3), run('r2', 26)];
    expect(rows(list, { kind: 'chats' }).ids).toEqual(['a', 'b']);
    expect(rows(list, { kind: 'automations' }).ids).toEqual(['group(2)']);
    expect(rows(list, { kind: 'automations', openId: 'b' }).ids).toEqual(['group(2)', 'b']);
  });
});

describe('sidebarCurrent — the one highlighted row', () => {
  const at = (r: Partial<Extract<Route, { name: 'project' }>>): Route => ({ name: 'project', projectId: 'p', ...r });
  const open = () => true;
  const folded = () => false;

  it('a project’s page, and its Tasks and Settings, highlight the project', () => {
    expect(sidebarCurrent(at({}), open)).toEqual({ kind: 'project', projectId: 'p' });
    expect(sidebarCurrent(at({ sessionId: 'x', page: 'settings' }), open)).toEqual({ kind: 'project', projectId: 'p' });
  });
  it('a conversation highlights its row; folded, the project; unfolded, its row again', () => {
    expect(sidebarCurrent(at({ sessionId: 'x' }), open)).toEqual({ kind: 'conversation', projectId: 'p', sessionId: 'x' });
    expect(sidebarCurrent(at({ sessionId: 'x' }), folded)).toEqual({ kind: 'project', projectId: 'p' });
  });
  it('nothing under PROJECTS elsewhere', () => {
    expect(sidebarCurrent({ name: 'workbench' }, open)).toBeNull();
    expect(sidebarCurrent({ name: 'list' }, open)).toBeNull();
  });
});

describe('projectNameWeight — by the name’s script', () => {
  it('Latin 600; Chinese, Japanese, Korean and mixed 500', () => {
    expect(projectNameWeight('Corner Shop')).toBe(600);
    expect(projectNameWeight('Café 2 — Ünïcode')).toBe(600);
    for (const n of ['课程讲义', 'Q4 报告', 'カフェ', '한국어']) expect(projectNameWeight(n)).toBe(500);
  });
});
