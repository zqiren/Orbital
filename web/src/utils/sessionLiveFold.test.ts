// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Spec 222: the live rule, the Earlier fold and title search.

import { describe, it, expect } from 'vitest';
import type { SessionListEntry } from '../types';
import {
  buildSessionList, foldSessionNodes, isLiveSession, leadStarts, matchRange, MIN_VISIBLE_ROWS, searchSessions,
  type SessionListNode,
} from './sessionGroups';

const NOW = Date.UTC(2026, 11, 15, 12, 0, 0);
const DAY = 24 * 60 * 60 * 1000;
const ago = (days: number) => new Date(NOW - days * DAY).toISOString();

function s(id: string, days: number, extra: Partial<SessionListEntry> = {}): SessionListEntry {
  return {
    session_id: id, status: 'idle', session_uuid: null, last_terminal_event: null,
    last_activity_at: ago(days), name: id, ...extra,
  };
}

describe('isLiveSession — every live state keeps a 30-day-old session on top', () => {
  const old = (extra: Partial<SessionListEntry>) => s('old', 30, extra);
  it('pinned', () => expect(isLiveSession(old({ pinned: true }), false, NOW)).toBe(true));
  it('working (manager running)', () => expect(isLiveSession(old({ status: 'running' }), false, NOW)).toBe(true));
  it('working (a worker runs, manager idle)', () =>
    expect(isLiveSession(old({ worker_running: true }), false, NOW)).toBe(true));
  it('needs you (needs_you field)', () =>
    expect(isLiveSession(old({ needs_you: { kind: 'question', text: 'Which?', source: 'codex' } }), false, NOW)).toBe(true));
  it('needs you (manager approval, older daemon)', () =>
    expect(isLiveSession(old({ status: 'pending_approval' }), false, NOW)).toBe(true));
  it('unread', () => expect(isLiveSession(old({}), true, NOW)).toBe(true));
  it('none of these: folded', () => expect(isLiveSession(old({}), false, NOW)).toBe(false));
  it('failed alone does not keep it (it shows as unread until looked at)', () =>
    expect(isLiveSession(old({ last_turn: { kind: 'failed', resets_at: null } }), false, NOW)).toBe(false));
});

describe('isLiveSession — the 7-day window', () => {
  it('6.9 days: live; 7.1 days: folded', () => {
    expect(isLiveSession(s('a', 6.9), false, NOW)).toBe(true);
    expect(isLiveSession(s('b', 7.1), false, NOW)).toBe(false);
  });
  it('no activity time (unknown age): kept', () => {
    expect(isLiveSession(s('a', 0, { last_activity_at: null }), false, NOW)).toBe(true);
  });
});

describe('foldSessionNodes', () => {
  const run = (id: string, days: number) =>
    s(id, days, { name: "[Triggered by schedule 'Daily' (Every day)]", trigger_type: 'schedule' });

  it('keeps order, folds the rest, counts sessions behind the fold', () => {
    const sorted = [s('a', 1), s('b', 9), s('c', 3), s('d', 20)];
    const { nodes } = buildSessionList(sorted, 'all');
    const { live, earlier, earlierCount } = foldSessionNodes(nodes, (x) => isLiveSession(x, false, NOW));
    const ids = (ns: typeof live) => ns.map((n) => (n.type === 'session' ? n.session.session_id : n.group.key));
    expect(ids(live)).toEqual(['a', 'c']);
    expect(ids(earlier)).toEqual(['b', 'd']);
    expect(earlierCount).toBe(2);
  });

  it('an automation group is live while its latest run is inside the window, and counts all runs when folded', () => {
    const recent = buildSessionList([run('r1', 2), run('r2', 9), run('r3', 10)], 'all').nodes;
    expect(foldSessionNodes(recent, (x) => isLiveSession(x, false, NOW)).live).toHaveLength(1);
    const stale = buildSessionList([run('r1', 12), run('r2', 13), run('r3', 14)], 'all').nodes;
    const f = foldSessionNodes(stale, (x) => isLiveSession(x, false, NOW));
    expect(f.live).toHaveLength(0);
    expect(f.earlierCount).toBe(3);
  });

  it('the kept (viewed) session holds its place after it ages out', () => {
    const { nodes } = buildSessionList([s('a', 1), s('b', 30)], 'all');
    const f = foldSessionNodes(nodes, (x) => isLiveSession(x, false, NOW), 'b');
    expect(f.live).toHaveLength(2);
    expect(f.earlierCount).toBe(0);
  });
});

describe('foldSessionNodes — the main list shows at least MIN_VISIBLE_ROWS rows', () => {
  const live = (x: SessionListEntry) => isLiveSession(x, false, NOW);
  const ids = (ns: SessionListNode[]) => ns.map((n) => (n.type === 'session' ? n.session.session_id : n.group.key));
  const run = (id: string, days: number) =>
    s(id, days, { name: "[Triggered by schedule 'Daily' (Every day)]", trigger_type: 'schedule' });
  const olds = (n: number, from = 10) => Array.from({ length: n }, (_, i) => s(`o${i + 1}`, from + i));
  const min = (pinnedRows: number) => Math.max(0, MIN_VISIBLE_ROWS - pinnedRows);

  it('the minimum is five', () => expect(MIN_VISIBLE_ROWS).toBe(5));

  it('no live nodes, 8 old sessions: the 5 newest in the main list, 3 folded', () => {
    const { nodes } = buildSessionList(olds(8), 'all');
    const f = foldSessionNodes(nodes, live, null, min(0));
    expect(ids(f.live)).toEqual(['o1', 'o2', 'o3', 'o4', 'o5']);
    expect(ids(f.earlier)).toEqual(['o6', 'o7', 'o8']);
    expect(f.earlierCount).toBe(3);
  });

  it('2 live + 8 old: the 2 live and the 3 newest old, in the original order', () => {
    // A state-live session (running, 40 days old) sits after the old ones in
    // recency order: the topped-up rows keep their place relative to it.
    const sorted = [s('a', 1), ...olds(8), s('busy', 40, { status: 'running' })];
    const { nodes } = buildSessionList(sorted, 'all');
    const f = foldSessionNodes(nodes, live, null, min(0));
    expect(ids(f.live)).toEqual(['a', 'o1', 'o2', 'o3', 'busy']);
    expect(ids(f.earlier)).toEqual(['o4', 'o5', 'o6', 'o7', 'o8']);
    expect(f.earlierCount).toBe(5);
  });

  it('6 live: no top-up', () => {
    const sorted = [...Array.from({ length: 6 }, (_, i) => s(`l${i}`, i)), ...olds(3)];
    const f = foldSessionNodes(buildSessionList(sorted, 'all').nodes, live, null, min(0));
    expect(f.live).toHaveLength(6);
    expect(ids(f.earlier)).toEqual(['o1', 'o2', 'o3']);
    expect(f.earlierCount).toBe(3);
  });

  it('fewer than 5 sessions, all old: all in the main list, nothing folded', () => {
    const f = foldSessionNodes(buildSessionList(olds(3), 'all').nodes, live, null, min(0));
    expect(ids(f.live)).toEqual(['o1', 'o2', 'o3']);
    expect(f.earlier).toEqual([]);
    expect(f.earlierCount).toBe(0);
  });

  it('pins count toward the 5: 3 pinned, 0 live, 6 old → 2 topped up', () => {
    const sorted = [
      s('p1', 30, { pinned: true }), s('p2', 31, { pinned: true }), s('p3', 32, { pinned: true }),
      ...olds(6),
    ];
    const { pinned, nodes } = buildSessionList(sorted, 'all');
    expect(pinned).toHaveLength(3);
    const f = foldSessionNodes(nodes, live, null, min(pinned.length));
    expect(ids(f.live)).toEqual(['o1', 'o2']);
    expect(f.earlierCount).toBe(4);
  });

  it('a group counts as one row; earlierCount counts the sessions still folded', () => {
    // All old: group(r1..r3) then o1..o6. Five rows = the group + 4 sessions.
    const sorted = [run('r1', 10), run('r2', 11), run('r3', 12), ...olds(6, 13)];
    const { nodes } = buildSessionList(sorted, 'all');
    expect(nodes[0].type).toBe('group');
    const f = foldSessionNodes(nodes, live, null, min(0));
    expect(ids(f.live)).toEqual(['schedule:Daily', 'o1', 'o2', 'o3', 'o4']);
    expect(ids(f.earlier)).toEqual(['o5', 'o6']);
    expect(f.earlierCount).toBe(2);

    // A group still folded counts all its runs.
    const sorted2 = [...olds(5), run('r1', 30), run('r2', 31), run('r3', 32)];
    const f2 = foldSessionNodes(buildSessionList(sorted2, 'all').nodes, live, null, min(0));
    expect(f2.live).toHaveLength(5);
    expect(ids(f2.earlier)).toEqual(['schedule:Daily']);
    expect(f2.earlierCount).toBe(3);
  });

  it('omitting the minimum keeps the old behaviour (nothing topped up)', () => {
    const { nodes } = buildSessionList(olds(8), 'all');
    const f = foldSessionNodes(nodes, live);
    expect(f.live).toEqual([]);
    expect(f.earlierCount).toBe(8);
    expect(foldSessionNodes(nodes, live, null)).toEqual(f);
  });
});

describe('searchSessions', () => {
  it('matches titles case-insensitively, folded ones included, newest first, pins not lifted', () => {
    const sorted = [
      s('pinned-old', 40, { name: 'Release notes v1', pinned: true }),
      s('new', 1, { name: 'release checklist' }),
      s('other', 2, { name: 'unrelated' }),
      s('older', 50, { name: 'Draft RELEASE plan' }),
    ];
    expect(searchSessions(sorted, 'release').map((x) => x.session_id)).toEqual(['new', 'pinned-old', 'older']);
  });

  it('matches a Chinese title in the fold', () => {
    const sorted = [s('a', 1, { name: 'hello' }), s('zh', 40, { name: '我们是不是应该有一个新的发布流程' })];
    expect(searchSessions(sorted, '发布流程').map((x) => x.session_id)).toEqual(['zh']);
  });

  it('an automation is one result (its newest matching run), not one per run', () => {
    const run = (id: string, days: number) =>
      s(id, days, { name: "[Triggered by schedule 'Daily digest' (Every day)]", trigger_type: 'schedule' });
    const sorted = [run('r1', 1), run('r2', 2), run('r3', 30), s('chat', 3, { name: 'digest the logs' })];
    expect(searchSessions(sorted, 'digest').map((x) => x.session_id)).toEqual(['r1', 'chat']);
  });

  it('an empty or blank query matches nothing', () => {
    expect(searchSessions([s('a', 1)], '   ')).toEqual([]);
  });
});

describe('match helpers', () => {
  it('matchRange finds the match, case-insensitively', () => {
    expect(matchRange('Build the Earlier fold', 'earlier')).toEqual({ start: 10, end: 17 });
    expect(matchRange('abc', 'zz')).toBeNull();
  });

  it('leadStarts offers starts before a match past the ellipsis, never mid-word', () => {
    const title = 'a very long session title about the Earlier fold';
    const m = matchRange(title, 'earlier')!;
    const starts = leadStarts(title, m.start);
    // The first start is the furthest back that does not cut a word.
    expect(title.slice(starts[0]).trimStart()).toBe('about the Earlier fold');
    expect(starts[starts.length - 1]).toBe(m.start);
    for (const at of starts.slice(0, -1)) expect(/[A-Za-z0-9]/.test(title[at - 1]) && /[A-Za-z0-9]/.test(title[at])).toBe(false);
  });

  it('leadStarts may start anywhere in Chinese', () => {
    const title = '我们是不是应该有一个新的发布流程';
    expect(leadStarts(title, 12, 4)).toEqual([8, 9, 10, 11, 12]);
  });
});
