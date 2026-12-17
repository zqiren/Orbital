// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from 'vitest';
import type { WorkbenchFeedRow, WorkbenchRecentRow } from '../../types';
import { getFeedState, sessionKeyOf } from '../../hooks/useWorkbenchFeed';
import { buildFeedGroups } from './feedModel';
import { buildRecent } from './recentModel';
import { isOwnRow, ownFeed } from './ownModel';

const NOW = Date.parse('2026-12-17T12:00:00Z');

function row(sid: string, over: Partial<WorkbenchFeedRow> = {}): WorkbenchFeedRow {
  return {
    project_id: 'pa', session_id: sid, name: sid, agent: null, status: 'running',
    worker_running: false, last_user_at: '2026-12-17T11:00:00Z', last_reply_at: null,
    checked_reply_at: null, ask: null, result_line: null, stop: null, ...over,
  };
}

const src = { source_id: 'src_1', type: 'github', name: 'GitHub', arrival_id: 'a1' };

function recent(sid: string, over: Partial<WorkbenchRecentRow> = {}): WorkbenchRecentRow {
  return {
    project_id: 'pa', project_name: 'A', session_id: sid, title: sid, agent: null,
    updated_at: '2026-12-17T10:00:00Z', ...over,
  };
}

describe('ownModel — the New session page lists what the user started', () => {
  it('a source task and an automation run are not the user\'s; a 自动 send is', () => {
    expect(isOwnRow(row('a'))).toBe(true);
    expect(isOwnRow(row('b', { routed_by: 'model' }))).toBe(true);
    expect(isOwnRow(row('c', { source: src }))).toBe(false);
    expect(isOwnRow(row('d', { trigger_type: 'schedule' }))).toBe(false);
  });

  it('cards and 最近 drop source and automation sessions; held source rows go too', () => {
    const base = getFeedState();
    const feed = {
      ...base,
      loaded: true,
      rows: [row('mine'), row('gh', { source: src }), row('cron', { trigger_type: 'schedule' })],
      recent: [recent('old'), recent('ghold', { source: src })],
      held: new Map([[sessionKeyOf('pa', 'gh2'), { sawRunning: false, at: NOW, row: row('gh2', { source: src }) }]]),
    };
    const own = ownFeed(feed);
    const groups = buildFeedGroups(own, new Map(), NOW);
    expect(groups.items.map((i) => i.row?.session_id)).toEqual(['mine']);
    const r = buildRecent(own, groups, [{ project_id: 'pa', name: 'A' }]);
    expect(r.map((x) => x.sessionId)).toEqual(['old']);
  });
});
