// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Spec 222: the live rule, the Earlier fold and title search.

import { describe, it, expect } from 'vitest';
import type { SessionListEntry } from '../types';
import {
  buildSessionList, foldSessionNodes, isLiveSession, leadStarts, matchRange, searchSessions,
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
