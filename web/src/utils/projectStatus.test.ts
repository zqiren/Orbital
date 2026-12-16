// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect, vi } from 'vitest';
import type { AgentRunStatus } from '../types';
import {
  SUB_AGENTS_RUNNING_EVENTS,
  aggregateProjectStatus,
  approvalsWithFeedWaits,
  createSubAgentsRunningSync,
  displayRunStatus,
  getProjectDotColor,
  sessionStatusOf,
} from './projectStatus';

describe('getProjectDotColor — precedence (spec 095)', () => {
  const dot = (
    status: AgentRunStatus | undefined,
    { approvals = 0, workers = false }: { approvals?: number; workers?: boolean } = {},
  ) =>
    getProjectDotColor(
      'p',
      status ? { p: status } : {},
      approvals ? { p: approvals } : {},
      { p: workers },
    );

  it('shows the working spinner while a worker runs with the manager idle (the green spinner class)', () => {
    expect(dot('idle', { workers: true })).toBe('project-dot-working');
    expect(dot(undefined, { workers: true })).toBe('project-dot-working');
  });

  it('stays grey with the manager idle and no worker running', () => {
    expect(dot('idle')).toBe('bg-idle');
  });

  it('keeps a manager error amber (failed) while a worker runs', () => {
    expect(dot('error', { workers: true })).toBe('bg-warning-text');
  });

  it('keeps pending approvals accent (needs you) over a running worker', () => {
    expect(dot('idle', { approvals: 1, workers: true })).toBe('bg-accent');
  });

  it('is unchanged for manager-running states', () => {
    expect(dot('running')).toBe('project-dot-working');
    expect(dot('waiting')).toBe('project-dot-working');
  });

  it('treats a missing map as no worker running (older callers)', () => {
    expect(getProjectDotColor('p', { p: 'idle' }, {})).toBe('bg-idle');
  });
});

/** A fetch whose responses the test resolves by hand, in any order. */
function manualFetch() {
  const pending: Array<{ projectId: string; resolve: (v: boolean | undefined) => void; reject: (e: unknown) => void }> = [];
  const fetchFlag = vi.fn(
    (projectId: string) =>
      new Promise<boolean | undefined>((resolve, reject) => {
        pending.push({ projectId, resolve, reject });
      }),
  );
  return { fetchFlag, pending };
}

async function settle() {
  for (let i = 0; i < 5; i++) await Promise.resolve();
}

describe('displayRunStatus — header/row status while a worker runs (spec 102)', () => {
  it('reads running while a worker runs and the manager rests', () => {
    expect(displayRunStatus('idle', true)).toBe('running');
    expect(displayRunStatus('new_session', true)).toBe('running');
  });

  it('stays idle with no worker running', () => {
    expect(displayRunStatus('idle', false)).toBe('idle');
    expect(displayRunStatus('new_session', false)).toBe('new_session');
  });

  it('never masks a manager state that is not resting (D2: manager wins)', () => {
    for (const status of ['running', 'waiting', 'pending_approval', 'error', 'queued'] as const) {
      expect(displayRunStatus(status, true)).toBe(status);
      expect(displayRunStatus(status, false)).toBe(status);
    }
  });
});

describe('createSubAgentsRunningSync', () => {
  it('keeps one request in flight per project and queues exactly one more', async () => {
    const { fetchFlag, pending } = manualFetch();
    const apply = vi.fn();
    const sync = createSubAgentsRunningSync(fetchFlag, apply);

    sync.refresh('p');
    sync.refresh('p');
    sync.refresh('p');
    expect(fetchFlag).toHaveBeenCalledTimes(1);

    pending[0].resolve(true);
    await settle();
    // The burst collapsed into one follow-up that starts after the event.
    expect(fetchFlag).toHaveBeenCalledTimes(2);
    pending[1].resolve(false);
    await settle();

    expect(fetchFlag).toHaveBeenCalledTimes(2);
    expect(apply.mock.calls).toEqual([['p', true], ['p', false]]);
  });

  it('runs projects independently', () => {
    const { fetchFlag } = manualFetch();
    const sync = createSubAgentsRunningSync(fetchFlag, vi.fn());
    sync.refresh('a');
    sync.refresh('b');
    expect(fetchFlag.mock.calls.map((c) => c[0])).toEqual(['a', 'b']);
  });

  it('drops a response that lands after a newer one was applied', async () => {
    const { fetchFlag, pending } = manualFetch();
    const apply = vi.fn();
    const sync = createSubAgentsRunningSync(fetchFlag, apply);

    // Hydration issued first (worker still running at that moment)...
    const hydrate = sync.track('p');
    // ...then a terminal event's refetch, which comes back first.
    sync.refresh('p');
    pending[0].resolve(false);
    await settle();
    hydrate(true);

    expect(apply.mock.calls).toEqual([['p', false]]);
  });

  it('reads a missing field (older daemon) as false', async () => {
    const { fetchFlag, pending } = manualFetch();
    const apply = vi.fn();
    const sync = createSubAgentsRunningSync(fetchFlag, apply);
    sync.refresh('p');
    pending[0].resolve(undefined);
    await settle();
    expect(apply).toHaveBeenCalledWith('p', false);
  });

  it('still runs the queued refetch after a failed request', async () => {
    const { fetchFlag, pending } = manualFetch();
    const apply = vi.fn();
    const sync = createSubAgentsRunningSync(fetchFlag, apply);
    sync.refresh('p');
    sync.refresh('p');
    pending[0].reject(new Error('tunnel dropped'));
    await settle();
    expect(fetchFlag).toHaveBeenCalledTimes(2);
    pending[1].resolve(true);
    await settle();
    expect(apply.mock.calls).toEqual([['p', true]]);
  });
});

describe('spec 147: background jobs refresh the running flag', () => {
  it('refetches on the events a job start and end send', async () => {
    // A launcher job is adopted on the registry's next poll, after the worker's
    // turn-end refetch already read false, so fanout.started is the only "now
    // running" signal; the end events cover a wake the guards suppressed.
    const flags = [true, false];
    const fetchFlag = vi.fn(async () => flags.shift() ?? false);
    const apply = vi.fn();
    const sync = createSubAgentsRunningSync(fetchFlag, apply);
    const handlers = new Map<string, () => void>(
      (SUB_AGENTS_RUNNING_EVENTS as readonly string[]).map((t) => [t, () => sync.refresh('p')]),
    );

    handlers.get('fanout.started')?.();
    await vi.waitFor(() => expect(apply).toHaveBeenLastCalledWith('p', true));
    handlers.get('fanout.completed')?.();
    await vi.waitFor(() => expect(apply).toHaveBeenLastCalledWith('p', false));
    expect(fetchFlag).toHaveBeenCalledTimes(2);
    expect(handlers.has('fanout.task_update')).toBe(true);
  });
});

describe('spec 155: per-session status and the project aggregate', () => {
  const dotOf = (status: AgentRunStatus) => getProjectDotColor('p', { p: status }, {}, {});

  it('stays working while either of two sessions runs, grey once both end', () => {
    // A finished (its idle is the newest event) while B still runs.
    expect(aggregateProjectStatus('idle', { A: 'idle', B: 'running' })).toBe('running');
    expect(dotOf(aggregateProjectStatus('idle', { A: 'idle', B: 'running' }))).toBe('project-dot-working');
    expect(aggregateProjectStatus('idle', { A: 'idle', B: 'idle' })).toBe('idle');
    expect(dotOf(aggregateProjectStatus('idle', { A: 'idle', B: 'idle' }))).toBe('bg-idle');
  });

  it('ranks running over waiting over an approval, then the newest event decides', () => {
    expect(aggregateProjectStatus('idle', { A: 'pending_approval', B: 'waiting' })).toBe('waiting');
    expect(aggregateProjectStatus('idle', { A: 'pending_approval' })).toBe('pending_approval');
    expect(aggregateProjectStatus('error', { A: 'error', B: 'idle' })).toBe('error');
    expect(aggregateProjectStatus('idle', { A: 'error', B: 'idle' })).toBe('idle');
  });

  it('with one session (or none known) it is the old one-status rule', () => {
    expect(aggregateProjectStatus('running', undefined)).toBe('running');
    expect(aggregateProjectStatus(undefined, undefined)).toBe('idle');
    expect(aggregateProjectStatus('running', { A: 'idle' })).toBe('idle');
  });

  it('a view reads its own session, not the project', () => {
    const sessions = { p: { A: 'running' as AgentRunStatus, B: 'idle' as AgentRunStatus } };
    const project = { p: 'running' as AgentRunStatus };
    expect(sessionStatusOf('p', 'A', sessions, project)).toBe('running');
    expect(sessionStatusOf('p', 'B', sessions, project)).toBe('idle');
    expect(sessionStatusOf('p', 'C', sessions, project)).toBe('idle');
    expect(sessionStatusOf('p', undefined, sessions, project)).toBe('running');
  });
});

describe('spec 155: a hydrated approval lights the dot', () => {
  it('pending_approval shows the approval colour with no live approval event', () => {
    expect(getProjectDotColor('p', { p: 'pending_approval' }, {}, {})).toBe('bg-accent');
    expect(getProjectDotColor('p', {
      p: aggregateProjectStatus('idle', { A: 'pending_approval', B: 'idle' }),
    }, {}, {})).toBe('bg-accent');
  });
});

describe('approvalsWithFeedWaits (spec 222: a worker waiting lights the dot after a reload)', () => {
  const pending = { p1: 1 };
  it('adds a worker permission or question the feed reports, per project', () => {
    const out = approvalsWithFeedWaits({}, [
      { project_id: 'p2', status: 'idle', needs_you: { kind: 'approval', text: 'ls', source: 'claude-code' } },
      { project_id: 'p2', status: 'idle', needs_you: { kind: 'question', text: 'Which?', source: 'codex' } },
      { project_id: 'p3', status: 'pending_approval', needs_you: null },
    ]);
    expect(out).toEqual({ p2: 2, p3: 1 });
    expect(getProjectDotColor('p2', {}, out, { p2: true })).toBe('bg-accent');
  });
  it('an open ask does not light the dot (it never did)', () => {
    const out = approvalsWithFeedWaits({}, [
      { project_id: 'p2', status: 'idle', needs_you: { kind: 'ask', text: 'Pick a date', source: 'manager' } },
    ]);
    expect(out).toEqual({});
  });
  it('the same wait counted by the live event and the feed counts once; no change returns the same object', () => {
    const rows = [{ project_id: 'p1', status: 'idle', needs_you: { kind: 'approval' as const, text: 'ls', source: 'claude-code' } }];
    expect(approvalsWithFeedWaits(pending, rows)).toBe(pending);
  });
});
