// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from 'vitest';
import type { AgentRunStatus, WorkbenchFeedRow, WorkbenchRecentRow } from '../types';
import type { FeedState, PendingTask } from '../hooks/useWorkbenchFeed';
import { buildFeedGroups } from './workbench/feedModel';
import { buildRecent } from './workbench/recentModel';
import { buildSessionTree, EMPTY_TREE, type SessionTreeInput } from './sidebarSessionTree';

const NOW = Date.parse('2026-12-10T10:00:00Z');
const min = (m: number) => new Date(NOW - m * 60_000).toISOString();

/** A finished session whose reply was checked: not on the Workbench. */
function row(over: Partial<WorkbenchFeedRow>): WorkbenchFeedRow {
  return {
    project_id: 'p1', session_id: 's', session_uuid: null, name: 'task', agent: null,
    status: 'idle', worker_running: false, trigger_type: null,
    last_user_at: min(60), last_reply_at: min(50), last_activity_at: min(50),
    checked_reply_at: min(40), ask: null, result_line: null, stop: null,
    ...over,
  } as WorkbenchFeedRow;
}
const unread = (pid: string, sid: string, ago: number, over: Partial<WorkbenchFeedRow> = {}) =>
  row({ project_id: pid, session_id: sid, last_reply_at: min(ago), last_activity_at: min(ago), checked_reply_at: null, name: sid, ...over });
const running = (pid: string, sid: string, ago: number) =>
  row({ project_id: pid, session_id: sid, status: 'running', last_user_at: min(ago), name: sid });
const approval = (pid: string, sid: string, ago: number) =>
  row({ project_id: pid, session_id: sid, status: 'pending_approval', last_reply_at: min(ago), last_user_at: min(ago + 1), name: sid });
const recentRow = (pid: string, sid: string, ago: number): WorkbenchRecentRow => ({
  project_id: pid, project_name: pid, session_id: sid, title: sid, agent: null, updated_at: min(ago),
});

function feed(rows: WorkbenchFeedRow[], recent: WorkbenchRecentRow[] = [], pending: PendingTask[] = []): FeedState {
  return {
    rows, recent, loaded: true, error: false, pending, activity: {},
    held: new Map(), closedAsks: new Set(), composerRestore: null,
    unmarked: new Set(), moves: new Map(), todos: [], ticked: [], tickedTodos: new Set(),
  };
}

const PROJECTS = ['p1', 'p2', 'p3', 'p4'];

function tree(
  f: FeedState,
  over: Partial<SessionTreeInput> = {},
  marks: Map<string, string> = new Map(),
) {
  const groups = buildFeedGroups(f, marks, NOW);
  return buildSessionTree({
    groups, projectIds: PROJECTS, open: null, dotOf: () => 'bg-idle', now: NOW, ...over,
  });
}
const ids = (t: ReturnType<typeof tree>, pid: string) => (t.byProject[pid] ?? []).map((s) => s.sessionId);
const all = (t: ReturnType<typeof tree>) =>
  Object.values(t.byProject).flat().map((s) => `${s.kind}:${s.sessionId}`);

describe('buildSessionTree — which sessions, in which order', () => {
  it('ranks waiting on you, then unread, then running, and lists nothing else', () => {
    const t = tree(feed(
      [running('p1', 'run', 1), unread('p1', 'new', 5), approval('p1', 'need', 30), row({ session_id: 'done' })],
      [recentRow('p1', 'old', 120)],
    ));
    expect(ids(t, 'p1')).toEqual(['need', 'new', 'run']);
    expect(t.byProject.p1.map((s) => s.kind)).toEqual(['need', 'unread', 'running']);
  });

  it('caps the tree at five in total across projects, dropping the lowest priority', () => {
    const t = tree(feed(
      [
        approval('p1', 'a1', 10), unread('p2', 'u1', 5), unread('p3', 'u2', 6),
        running('p4', 'r1', 1), running('p1', 'r2', 2), running('p2', 'r3', 3),
      ],
      [recentRow('p3', 'old', 200)],
    ));
    expect(all(t)).toHaveLength(5);
    expect(all(t)).toEqual(expect.arrayContaining(['need:a1', 'unread:u1', 'unread:u2', 'running:r1', 'running:r2']));
    expect(all(t)).not.toContain('running:r3');
    expect(ids(t, 'p3')).not.toContain('old');
  });

  it('never lists the session open in the chat', () => {
    const t = tree(feed([unread('p1', 'here', 1), unread('p1', 'there', 2)]), {
      open: { projectId: 'p1', sessionId: 'here' },
    });
    expect(ids(t, 'p1')).toEqual(['there']);
  });

  it('keeps project-less (Quick Tasks) sessions out of the tree', () => {
    const t = tree(feed([unread('qt', 'scratch', 1), unread('p2', 'mine', 2)]));
    expect(t.byProject.qt).toBeUndefined();
    expect(ids(t, 'p2')).toEqual(['mine']);
  });

  it('newest first inside a priority; recently active sessions do not fill the room left', () => {
    const t = tree(feed(
      [unread('p1', 'older', 30), unread('p1', 'newer', 3)],
      [recentRow('p2', 'r-new', 60), recentRow('p2', 'r-old', 600)],
    ));
    expect(ids(t, 'p1')).toEqual(['newer', 'older']);
    expect(t.byProject.p2).toBeUndefined();
    expect(all(t)).toHaveLength(2);
  });

  it('with nothing waiting, unread or running, no project has rows', () => {
    const t = tree(feed(
      [row({ project_id: 'p1', session_id: 'checked' }), row({ project_id: 'p2', session_id: 'idle2' })],
      [recentRow('p1', 'checked', 1), recentRow('p3', 'old', 30)],
    ));
    expect(t.byProject).toEqual({});
  });

  it('an unread session, once checked, is gone for good — though it is the most recently active and there is room', () => {
    const f = feed(
      [unread('p1', 'read-me', 1), running('p2', 'busy', 10)],
      [recentRow('p3', 'older', 120)],
    );
    expect(all(tree(f))).toEqual(['unread:read-me', 'running:busy']);

    // The user opens it (its reply is checked here), then opens something else.
    const checked = new Map([[`p1\u0000read-me`, new Date(NOW).toISOString()]]);
    const groups = buildFeedGroups(f, checked, NOW);
    expect(groups.waiting).toHaveLength(0);
    // The Workbench's 最近 brings it straight back, at the top…
    const recent = buildRecent(f, groups, PROJECTS.map((id) => ({ project_id: id, name: id })), Infinity);
    expect(recent[0]).toEqual(expect.objectContaining({ projectId: 'p1', sessionId: 'read-me' }));
    // …but the tree does not: only the running session is left.
    const t = tree(f, { open: { projectId: 'p2', sessionId: 'elsewhere' } }, checked);
    expect(all(t)).toEqual(['running:busy']);
    expect(t.byProject.p1).toBeUndefined();
  });

  it('a running session that finishes becomes unread, and leaves once checked', () => {
    expect(all(tree(feed([running('p1', 'job', 1)])))).toEqual(['running:job']);
    const finished = unread('p1', 'job', 0);
    expect(all(tree(feed([finished])))).toEqual(['unread:job']);
    const checked = new Map([[`p1\u0000job`, new Date(NOW).toISOString()]]);
    expect(all(tree(feed([finished]), {}, checked))).toEqual([]);
  });

  it('a pending send with a session is listed as running', () => {
    const pending: PendingTask = {
      nonce: 'n1', text: 'Write the brief', project_id: 'p3', session_id: 'fresh', agent: null, created_at: NOW - 1000,
    };
    const t = tree(feed([], [], [pending]));
    expect(t.byProject.p3).toEqual([
      expect.objectContaining({ sessionId: 'fresh', kind: 'running', title: 'Write the brief', status: 'running' }),
    ]);
  });

  it('the phone gets no tree at all', () => {
    expect(tree(feed([unread('p1', 'x', 1)]), { phone: true })).toBe(EMPTY_TREE);
  });
});

describe('buildSessionTree — the project dot', () => {
  const statuses = (m: Record<string, Record<string, AgentRunStatus>>) => ({ sessionStatuses: m });

  it('goes neutral when every live session of the project is listed under it', () => {
    const t = tree(feed([running('p1', 'r1', 1), approval('p1', 'a1', 4)]), {
      dotOf: () => 'bg-accent',
    });
    expect(t.carried.has('p1')).toBe(true);
  });

  it('keeps its colour when a live session of the project is not listed (cap reached)', () => {
    const rows = [
      approval('p2', 'a1', 1), approval('p2', 'a2', 2), approval('p3', 'a3', 3),
      approval('p3', 'a4', 4), approval('p4', 'a5', 5), running('p1', 'r-cut', 0),
    ];
    const t = tree(feed(rows), { dotOf: (pid) => (pid === 'p1' ? 'project-dot-working' : 'bg-accent') });
    expect(t.byProject.p1).toBeUndefined();
    expect(t.carried.has('p1')).toBe(false);
    expect(t.carried.has('p2')).toBe(true);
  });

  it('keeps its colour when the listed child is live but another live session is not listed', () => {
    const rows = [
      running('p1', 'r1', 1), running('p2', 'r2', 2), running('p2', 'r3', 3),
      running('p3', 'r4', 4), running('p4', 'r5', 5), running('p1', 'r6', 6),
    ];
    const t = tree(feed(rows), { dotOf: () => 'project-dot-working' });
    expect(ids(t, 'p1')).toEqual(['r1']);
    expect(t.carried.has('p1')).toBe(false); // r6 runs too, unlisted
    expect(t.carried.has('p2')).toBe(true);
  });

  it('keeps its colour when the open session is live (it is never listed)', () => {
    const t = tree(feed([running('p1', 'here', 1), running('p1', 'other', 2)]), {
      open: { projectId: 'p1', sessionId: 'here' },
      dotOf: () => 'project-dot-working',
    });
    expect(ids(t, 'p1')).toEqual(['other']);
    expect(t.carried.has('p1')).toBe(false);
  });

  it('counts a live session known only from the live status map', () => {
    const t = tree(feed([running('p1', 'r1', 1)]), {
      dotOf: () => 'project-dot-working',
      ...statuses({ p1: { r1: 'running', elsewhere: 'running' } }),
    });
    expect(t.carried.has('p1')).toBe(false);
  });

  it('an errored session listed under the project carries the failed (amber) dot', () => {
    // The feed still says running; the live map already says error.
    const t = tree(feed([running('p1', 'broke', 5)]), {
      dotOf: () => 'bg-warning-text',
      ...statuses({ p1: { broke: 'error' } }),
    });
    expect(t.byProject.p1[0]).toEqual(expect.objectContaining({ sessionId: 'broke', kind: 'running', status: 'error' }));
    expect(t.carried.has('p1')).toBe(true);
  });

  it('an errored session with nothing waiting is not listed, and the red dot stays', () => {
    const t = tree(feed([row({ session_id: 'broke', status: 'error' })], [recentRow('p1', 'broke', 5)]), {
      dotOf: () => 'bg-warning-text',
      ...statuses({ p1: { broke: 'error' } }),
    });
    expect(t.byProject.p1).toBeUndefined();
    expect(t.carried.has('p1')).toBe(false);
  });

  it('keeps a red dot when no listed child explains it', () => {
    const t = tree(feed([running('p1', 'r1', 1)]), { dotOf: () => 'bg-warning-text' });
    expect(t.carried.has('p1')).toBe(false);
  });

  it('a project with only unread children and an idle dot is not touched', () => {
    const t = tree(feed([unread('p1', 'u', 1)]));
    expect(t.carried.size).toBe(0);
  });
});

describe('buildSessionTree — the unread pill', () => {
  it('counts only unread sessions not listed beneath the project, and is absent at zero', () => {
    const rows = [
      approval('p2', 'a1', 1), approval('p2', 'a2', 2), approval('p3', 'a3', 3), approval('p3', 'a4', 4),
      unread('p1', 'u-listed', 5), unread('p1', 'u-cut', 6), unread('p4', 'u-cut2', 7),
    ];
    const t = tree(feed(rows));
    expect(ids(t, 'p1')).toEqual(['u-listed']);
    expect(t.pill).toEqual({ p1: 1, p4: 1 });
  });

  it('counts an unread session open in the chat, as today', () => {
    const t = tree(feed([unread('p1', 'here', 1)]), { open: { projectId: 'p1', sessionId: 'here' } });
    expect(t.pill).toEqual({ p1: 1 });
  });
});
