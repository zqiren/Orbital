// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from 'vitest';
import type { WorkbenchFeedRow } from '../../types';
import type { FeedState } from '../../hooks/useWorkbenchFeed';
import { buildFeedGroups, unreadCounts } from './feedModel';

const NOW = Date.parse('2026-11-05T10:00:00Z');

function row(over: Partial<WorkbenchFeedRow>): WorkbenchFeedRow {
  return {
    project_id: 'p1',
    session_id: 's',
    session_uuid: null,
    name: 'task',
    agent: null,
    status: 'idle',
    worker_running: false,
    trigger_type: null,
    last_user_at: '2026-11-05T09:00:00Z',
    last_reply_at: '2026-11-05T09:30:00Z',
    last_activity_at: '2026-11-05T09:30:00Z',
    checked_reply_at: null,
    ask: null,
    result_line: null,
    stop: null,
    ...over,
  } as WorkbenchFeedRow;
}

function feed(rows: WorkbenchFeedRow[]): FeedState {
  return {
    rows, recent: [], loaded: true, error: false, pending: [], activity: {},
    held: new Map(), closedAsks: new Set(), composerRestore: null,
    unmarked: new Set(), moves: new Map(), todos: [], ticked: [], tickedTodos: new Set(),
  };
}

describe('unreadCounts — the number beside a project is unread sessions', () => {
  it('counts a session whose reply the user has not checked', () => {
    const groups = buildFeedGroups(feed([row({ session_id: 'a' }), row({ session_id: 'b', project_id: 'p2' })]), new Map(), NOW);
    expect(unreadCounts(groups, NOW)).toEqual({ p1: 1, p2: 1 });
  });

  it('does not count an open ask or an approval that is not also an unchecked reply', () => {
    const ask = row({
      session_id: 'ask-only',
      ask: { id: 'abc123', text: 'Keep it?', created: '2026-11-05T09:00:00Z', due: null, overdue: false, options: [], detail: '' },
      last_reply_at: '2026-11-05T09:30:00Z',
      checked_reply_at: '2026-11-05T09:31:00Z',
    });
    const approval = row({ session_id: 'approval', status: 'pending_approval', last_reply_at: null });
    const sessionless = row({ session_id: null, ask: { id: 'def456', text: 'Which?', created: '2026-11-05T09:00:00Z', due: null, overdue: false, options: [], detail: '' } });
    const groups = buildFeedGroups(feed([ask, approval, sessionless]), new Map(), NOW);
    expect(groups.waiting).toHaveLength(3); // all three are on the Workbench
    expect(unreadCounts(groups, NOW)).toEqual({});
  });

  it('a checked mark on this device removes the session from the count', () => {
    const marks = new Map([['p1\u0000a', '2026-11-05T09:30:00Z']]);
    const groups = buildFeedGroups(feed([row({ session_id: 'a' })]), marks, NOW);
    expect(unreadCounts(groups, NOW)).toEqual({});
  });
});

describe('buildFeedGroups — 等你 is newest first, nothing else', () => {
  const ask = (id: string, overdue: boolean) => ({
    id, text: `q ${id}`, created: '2026-11-01T09:00:00Z', due: overdue ? '2026-11-02' : null, overdue, options: [], detail: ''
  });

  it('sorts waiting cards by their time alone: an overdue ask or an amber card does not jump the queue', () => {
    const rows = [
      row({ session_id: 'old-overdue', ask: ask('aaaaaa', true), last_user_at: '2026-11-05T05:00:00Z', last_reply_at: '2026-11-05T06:00:00Z' }),
      row({ session_id: 'old-amber', stop: { cause: 'usage_limit', resets_at: null }, last_user_at: '2026-11-05T05:00:00Z', last_reply_at: '2026-11-05T07:00:00Z' }),
      row({ session_id: 'newest', last_reply_at: '2026-11-05T09:45:00Z' }),
      row({ session_id: 'middle', last_user_at: '2026-11-05T05:00:00Z', last_reply_at: '2026-11-05T08:00:00Z' }),
    ];
    const groups = buildFeedGroups(feed(rows), new Map(), NOW);
    expect(groups.waiting.map((i) => i.row?.session_id)).toEqual(['newest', 'middle', 'old-amber', 'old-overdue']);
  });

  it('keeps 进行中 as before: pending sends first, then newest', () => {
    const f = feed([
      row({ session_id: 'run-old', status: 'running', last_user_at: '2026-11-05T08:00:00Z', last_reply_at: null }),
      row({ session_id: 'run-new', status: 'running', last_user_at: '2026-11-05T09:00:00Z', last_reply_at: null }),
    ]);
    f.pending = [{ nonce: 'n1', project_id: 'p1', session_id: null, text: 'go', agent: 'orbital', created_at: NOW - 1000 } as FeedState['pending'][number]];
    const groups = buildFeedGroups(f, new Map(), NOW);
    expect(groups.running.map((i) => i.pending ? 'pending' : i.row?.session_id)).toEqual(['pending', 'run-new', 'run-old']);
  });
});

describe('buildFeedGroups — items: one list by recency (2026-11-05)', () => {
  const ask = { id: 'aaaaaa', text: 'Which?', created: '2026-11-05T07:00:00Z', due: null, overdue: false, options: [], detail: '' };

  function pending(nonce: string, at: number) {
    return { nonce, project_id: null, session_id: null, text: nonce, agent: null, created_at: at } as FeedState['pending'][number];
  }

  it('a pending send is first, newest pending first, even above a newer 等你 card', () => {
    const f = feed([row({ session_id: 'fresh-reply', last_reply_at: '2026-11-05T09:59:00Z' })]);
    f.pending = [pending('older', NOW - 60_000), pending('newer', NOW - 1000)];
    const items = buildFeedGroups(f, new Map(), NOW).items;
    expect(items.map((i) => i.pending?.nonce ?? i.row?.session_id)).toEqual(['newer', 'older', 'fresh-reply']);
  });

  it('a running card whose last_user_at is newer than a waiting card\'s last_reply_at comes before it', () => {
    const f = feed([
      row({ session_id: 'asked', ask, last_reply_at: '2026-11-05T08:00:00Z' }),
      row({ session_id: 'run', status: 'running', last_user_at: '2026-11-05T09:00:00Z', last_reply_at: null }),
    ]);
    const groups = buildFeedGroups(f, new Map(), NOW);
    expect(groups.items.map((i) => i.row?.session_id)).toEqual(['run', 'asked']);
    // The groups themselves are unchanged.
    expect(groups.waiting.map((i) => i.row?.session_id)).toEqual(['asked']);
    expect(groups.running.map((i) => i.row?.session_id)).toEqual(['run']);
  });

  it('a newer reply comes before an older running card', () => {
    const f = feed([
      row({ session_id: 'run', status: 'running', last_user_at: '2026-11-05T08:00:00Z', last_reply_at: null }),
      row({ session_id: 'reply', last_user_at: '2026-11-05T08:30:00Z', last_reply_at: '2026-11-05T09:30:00Z' }),
    ]);
    expect(buildFeedGroups(f, new Map(), NOW).items.map((i) => i.row?.session_id)).toEqual(['reply', 'run']);
  });

  it('a card just answered here sorts by the answer, before the daemon reports the turn', () => {
    const old = row({ session_id: 'old', last_user_at: '2026-11-05T05:00:00Z', last_reply_at: '2026-11-05T06:00:00Z' });
    const f = feed([old, row({ session_id: 'newer', last_reply_at: '2026-11-05T09:00:00Z' })]);
    f.held = new Map([['p1\u0000old', { sawRunning: false, at: NOW - 1000, row: old }]]) as FeedState['held'];
    const items = buildFeedGroups(f, new Map(), NOW).items;
    expect(items.map((i) => [i.row?.session_id, i.dot])).toEqual([['old', 'run'], ['newer', 'new']]);
  });
});

// #207: mark as unread.
describe('marked unread', () => {
  const checked = { checked_reply_at: '2026-11-05T09:30:00Z' };
  it('a row the daemon carries as marked is waiting and counts as unread', () => {
    const groups = buildFeedGroups(feed([row({ session_id: 'a', ...checked, marked_unread: true })]), new Map(), NOW);
    expect(groups.waiting.map((i) => i.row?.session_id)).toEqual(['a']);
    expect(groups.waiting[0].dot).toBe('new');
    expect(unreadCounts(groups, NOW)).toEqual({ p1: 1 });
  });
  it('the local flags apply at once: opened (false) leaves, marked (true) stays', () => {
    const rows = [
      row({ session_id: 'a', ...checked, marked_unread: true }),
      row({ session_id: 'b', ...checked, marked_unread: false }),
    ];
    const flags = new Map([
      ['p1\u0000a', { value: false, at: NOW }],
      ['p1\u0000b', { value: true, at: NOW }],
    ]);
    const groups = buildFeedGroups(feed(rows), new Map(), NOW, flags);
    expect(groups.waiting.map((i) => i.row?.session_id)).toEqual(['b']);
    expect(groups.waiting[0].row?.marked_unread).toBe(true);
    expect(unreadCounts(groups, NOW)).toEqual({ p1: 1 });
  });
});

describe('spec 222: one colour rule on the cards, and needs_you', () => {
  it('a worker waiting on a permission is a "needs you" card, not a running one', () => {
    const r = row({
      session_id: 'w', worker_running: true, last_reply_at: null,
      needs_you: { kind: 'approval', text: 'rm -rf build', source: 'claude-code' },
    });
    const g = buildFeedGroups(feed([r]), new Map(), NOW);
    expect(g.waiting.map((i) => i.dot)).toEqual(['need']);
    expect(g.running).toHaveLength(0);
  });

  it('a question form or an ask: need (accent)', () => {
    const r = row({ session_id: 'q', needs_you: { kind: 'question', text: 'Which DB?', source: 'codex' } });
    expect(buildFeedGroups(feed([r]), new Map(), NOW).items[0].dot).toBe('need');
  });

  it('a failed or limited last turn: fail (amber), still waiting on the user', () => {
    const failed = row({ session_id: 'f', last_turn: { kind: 'failed', resets_at: null } });
    const limited = row({ session_id: 'l', last_turn: { kind: 'limited', resets_at: null } });
    const g = buildFeedGroups(feed([failed, limited]), new Map(), NOW);
    expect(g.waiting.map((i) => i.dot)).toEqual(['fail', 'fail']);
  });

  it('an older daemon (no new fields): a usage-limit stop is fail, a plain reply new, a run run', () => {
    const stop = row({ session_id: 'st', stop: { cause: 'usage_limit', resets_at: null } });
    const plain = row({ session_id: 'pl' });
    const running = row({ session_id: 'rn', status: 'running', last_reply_at: null });
    const dots = Object.fromEntries(buildFeedGroups(feed([stop, plain, running]), new Map(), NOW).items.map((i) => [i.row!.session_id, i.dot]));
    expect(dots).toEqual({ st: 'fail', pl: 'new', rn: 'run' });
  });
});
