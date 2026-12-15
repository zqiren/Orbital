// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Spec 222: a worker's to-do progress from the live Plan row.

import { describe, it, expect, beforeEach } from 'vitest';
import { __resetWorkbenchFeed, getFeedState, planFromActivity, sessionKeyOf, setPlan } from './useWorkbenchFeed';

beforeEach(() => __resetWorkbenchFeed());

describe('planFromActivity', () => {
  it('reads the call: "{done}/{total} · {current}"', () => {
    expect(planFromActivity({ tool_name: 'Plan', worker_event: 'tool_call', arguments: { description: '3/5 · Build the fold' } }))
      .toEqual({ done: 3, total: 5, current: 'Build the fold', entries: [] });
    expect(planFromActivity({ tool_name: 'Plan', arguments: { description: '5/5' } }))
      .toEqual({ done: 5, total: 5, current: null, entries: [] });
  });

  it('reads the checklist from the result', () => {
    const plan = planFromActivity({
      tool_name: 'Plan', worker_event: 'tool_result',
      result_preview: '✓ Read the code\n✓ Count sessions\n▸ Build the fold\n○ Check search',
    } as never);
    expect(plan).toEqual({
      done: 2, total: 4, current: 'Build the fold',
      entries: [
        { content: 'Read the code', status: 'completed' },
        { content: 'Count sessions', status: 'completed' },
        { content: 'Build the fold', status: 'in_progress' },
        { content: 'Check search', status: 'pending' },
      ],
    });
  });

  it('ignores every other tool and a malformed description', () => {
    expect(planFromActivity({ tool_name: 'Read', arguments: { description: '3/5' } })).toBeNull();
    expect(planFromActivity({ tool_name: 'Plan', arguments: { description: 'soon' } })).toBeNull();
  });
});

describe('setPlan', () => {
  it('a count-only update keeps the checklist it had; the next list replaces it', () => {
    const entries = [
      { content: 'a', status: 'completed' as const },
      { content: 'b', status: 'in_progress' as const },
    ];
    setPlan('p', 's', { done: 1, total: 2, current: 'b', entries });
    setPlan('p', 's', { done: 1, total: 2, current: 'b', entries: [] });
    expect(getFeedState().activity[sessionKeyOf('p', 's')].plan?.entries).toEqual(entries);
    setPlan('p', 's', { done: 2, total: 2, current: null, entries: [{ content: 'a', status: 'completed' }, { content: 'b', status: 'completed' }] });
    expect(getFeedState().activity[sessionKeyOf('p', 's')].plan?.done).toBe(2);
  });
});

describe('planFromActivity — the event names the plan', () => {
  it('reads event.plan for any transport (no Plan row text needed)', () => {
    const plan = { done: 1, total: 3, current: 'Write the tests', entries: [{ content: 'Read', status: 'completed' as const }] };
    expect(planFromActivity({ tool_name: 'TodoWrite', plan } as never)).toEqual(plan);
  });
});
