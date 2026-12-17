// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from 'vitest';
import type { WorkbenchArrivalRow } from '../../../types';
import {
  AUTOMATION_KEY, SOURCE_CAP, SOURCE_MORE_KEY, arrivalDot, buildStage, filterKey, itemsFor, projectCap, routeKey, tileOf,
} from './arrivalsModel';
import { curve, rim, strokeFor } from './geometry';

const NOW = Date.parse('2026-12-17T12:00:00Z');

function row(over: Partial<WorkbenchArrivalRow> & { session_id: string }): WorkbenchArrivalRow {
  return {
    project_id: 'pa', name: 't', agent: null, kind: 'auto', source: null,
    arrived_at: '2026-12-17T10:00:00Z', status: 'idle', worker_running: false,
    last_user_at: '2026-12-17T10:00:00Z', last_reply_at: null, checked_reply_at: null,
    ...over,
  };
}

const gh = { source_id: 'src_gh', type: 'github', name: 'GitHub', arrival_id: 'a1' };
const SOURCES = [{ id: 'src_gh', type: 'github', name: 'GitHub' }, { id: 'src_cal', type: 'calendar', name: 'Mac 日历' }];
const PROJECTS = [
  { project_id: 'pa', is_scratch: false }, { project_id: 'pb', is_scratch: false },
  { project_id: 'pc', is_scratch: false }, { project_id: 'pd', is_scratch: false },
  { project_id: 'scratch', is_scratch: true },
];

describe('arrivalDot — the one colour rule', () => {
  it('working, needs you, failed, finished-unseen, at rest', () => {
    expect(arrivalDot(row({ session_id: 'a', status: 'running' }), new Map(), NOW)).toBe('run');
    expect(arrivalDot(row({ session_id: 'b', needs_you: { kind: 'approval', text: 'x', source: 'manager' } }), new Map(), NOW)).toBe('need');
    expect(arrivalDot(row({ session_id: 'c', last_turn: { kind: 'failed', resets_at: null } }), new Map(), NOW)).toBe('fail');
    expect(arrivalDot(row({ session_id: 'd', last_reply_at: '2026-12-17T11:00:00Z' }), new Map(), NOW)).toBe('new');
    expect(arrivalDot(row({ session_id: 'e', last_reply_at: '2026-12-17T11:00:00Z', checked_reply_at: '2026-12-17T11:00:00Z' }), new Map(), NOW)).toBe(null);
  });

  it('a check made on this device applies at once', () => {
    const r = row({ session_id: 'd', last_reply_at: '2026-12-17T11:00:00Z' });
    const marks = new Map([['pa\u0000d', '2026-12-17T11:00:00Z']]);
    expect(arrivalDot(r, marks, NOW)).toBe(null);
  });
});

describe('buildStage', () => {
  it('one tile per connected source with its count, automations folded into one tile, newest first', () => {
    const m = buildStage({
      rows: [
        row({ session_id: '1', kind: 'source', source: gh, arrived_at: '2026-12-17T09:00:00Z' }),
        row({ session_id: '2', kind: 'automation', trigger_type: 'schedule', arrived_at: '2026-12-17T11:00:00Z', project_id: 'pb' }),
        row({ session_id: '3', kind: 'auto', arrived_at: '2026-12-16T08:00:00Z', project_id: 'scratch' }),
      ],
      sources: SOURCES, projects: PROJECTS, automationName: '自动任务', now: NOW,
    });
    expect(m.items.map((i) => i.row.session_id)).toEqual(['2', '1', '3']);
    expect(m.sources.map((s) => [s.key, s.n])).toEqual([['src_gh', 1], ['src_cal', 0], [AUTOMATION_KEY, 1]]);
    // A 自动 send has no left tile: its thread starts at the router.
    expect(m.items.find((i) => i.row.session_id === '3')!.srcKey).toBe(null);
    expect(m.today).toBe(2);
    expect(m.zero).toBe(false);
    expect(m.ghost).toBe(false);
  });

  it('no automation tile when no run arrived; zero when nothing is on the left', () => {
    const m = buildStage({ rows: [row({ session_id: '1' })], sources: [], projects: PROJECTS, automationName: 'A', now: NOW });
    expect(m.sources).toEqual([]);
    expect(m.zero).toBe(true);
    expect(m.ghost).toBe(false);
    const g = buildStage({ rows: [], sources: [], projects: PROJECTS, automationName: 'A', now: NOW });
    expect(g.ghost && g.zero).toBe(true);
  });

  it('a removed source draws no tile; its rows start at the router', () => {
    const m = buildStage({
      rows: [row({ session_id: '1', kind: 'source', source: { ...gh, source_id: 'gone', removed: true } })],
      sources: SOURCES, projects: PROJECTS, automationName: 'A', now: NOW,
    });
    expect(m.items[0].srcKey).toBe(null);
  });

  it('project tiles: needs-you first, the busiest, the newest; no project last; counts are row counts', () => {
    const m = buildStage({
      rows: [
        row({ session_id: '1', project_id: 'scratch', arrived_at: '2026-12-17T11:59:00Z' }),
        row({ session_id: '2', project_id: 'pa' }), row({ session_id: '3', project_id: 'pa' }),
        row({ session_id: '4', project_id: 'pb', status: 'running' }),
        row({ session_id: '5', project_id: 'pc', needs_you: { kind: 'question', text: 'q', source: 'manager' } }),
      ],
      sources: SOURCES, projects: PROJECTS, automationName: 'A', now: NOW,
    });
    // Two source tiles → 3 project slots: two tiles, then "+N" for the rest.
    expect(m.projects.map((p) => [p.projectId, p.n, p.need, p.work])).toEqual([
      ['pc', 1, 1, 0], ['pa', 2, 0, 0],
    ]);
    expect(m.more).not.toBeNull();
    expect(m.more!.projects.map((p) => p.projectId)).toEqual(['pb', 'scratch']);
    expect(m.more!.n).toBe(2);
    expect(m.projects.length + 1).toBe(projectCap(m.sources.length));
  });

  it('the project stack follows the source stack: min 3, max 5', () => {
    expect([0, 1, 2, 3, 4, 5, 6, 9].map(projectCap)).toEqual([3, 3, 3, 3, 4, 5, 5, 5]);
  });

  it('routes count source → project pairs', () => {
    const m = buildStage({
      rows: [
        row({ session_id: '1', kind: 'source', source: gh, project_id: 'pa' }),
        row({ session_id: '2', kind: 'source', source: gh, project_id: 'pa' }),
        row({ session_id: '3', project_id: 'pa' }),
      ],
      sources: SOURCES, projects: PROJECTS, automationName: 'A', now: NOW,
    });
    expect(m.routes.map((r) => [r.key, r.n]).sort()).toEqual([['src_gh|pa', 2], ['·|pa', 1]].sort());
  });
});

describe('the source column: a cap, and a line under it for folded and new sources', () => {
  const src = (n: number, on = true) => ({ id: `s${n}`, type: 'command', name: `S${n}`, on });
  const fromSrc = (sid: string, n: number, minsAgo: number, project = 'pa') => row({
    session_id: `${sid}-${n}`, kind: 'source', project_id: project,
    source: { source_id: sid, type: 'command', name: sid, arrival_id: `${sid}-${n}` },
    arrived_at: new Date(NOW - minsAgo * 60_000).toISOString(),
  });

  const fresh = (n: number) => ({ ...src(n, false), is_new: true });

  it('off sources (switched off by the user) never get a tile; they fold, and the fold is not a tile', () => {
    const sources = [src(1), src(2), ...Array.from({ length: 10 }, (_, i) => src(i + 3, false))];
    const m = buildStage({
      rows: [row({ session_id: 'cron', kind: 'automation', trigger_type: 'schedule' })],
      sources, projects: PROJECTS, automationName: 'A', now: NOW,
    });
    expect(m.sources.map((s) => s.key)).toEqual(['s1', 's2', AUTOMATION_KEY]);
    expect(m.sourceMore!.sources.map((s) => s.key)).toEqual(['s3', 's4', 's5', 's6', 's7', 's8', 's9', 's10', 's11', 's12']);
    expect(m.sourceMore!.n).toBe(0);
    expect(m.srcRows).toBe(3);
    expect(m.zero).toBe(false);
    expect(m.newSources).toBeNull();
  });

  it('registered and never switched on: listed as new under the column, not folded and not a tile (the owner\'s 10 new + 2 on)', () => {
    const sources = [src(1), src(2), ...Array.from({ length: 10 }, (_, i) => fresh(i + 3))];
    const m = buildStage({
      rows: [row({ session_id: 'cron', kind: 'automation', trigger_type: 'schedule' })],
      sources, projects: PROJECTS, automationName: 'A', now: NOW,
    });
    expect(m.sources.map((s) => s.key)).toEqual(['s1', 's2', AUTOMATION_KEY]);
    expect(m.sourceMore).toBeNull();
    expect(m.newSources!.sources.map((s) => s.key)).toEqual(['s3', 's4', 's5', 's6', 's7', 's8', 's9', 's10', 's11', 's12']);
    expect(m.srcRows).toBe(3);
  });

  it('new, folded and shown side by side; one new source; none new', () => {
    const many = [...Array.from({ length: 6 }, (_, i) => src(i + 1)), src(7, false), fresh(8)];
    const m = buildStage({ rows: [], sources: many, projects: PROJECTS, automationName: 'A', now: NOW });
    expect(m.sources.length).toBe(SOURCE_CAP);
    expect(m.sourceMore!.sources.map((s) => s.key)).toEqual(['s6', 's7']);
    expect(m.newSources!.sources.map((s) => s.key)).toEqual(['s8']);
    expect(m.srcRows).toBe(SOURCE_CAP);
    const none = buildStage({ rows: [], sources: [src(1)], projects: PROJECTS, automationName: 'A', now: NOW });
    expect(none.newSources).toBeNull();
    // Only new sources: no tile, but not the empty catalog either.
    const only = buildStage({ rows: [], sources: [fresh(1)], projects: PROJECTS, automationName: 'A', now: NOW });
    expect(only.srcRows).toBe(0);
    expect(only.zero).toBe(false);
  });

  it('a row from a new source has no thread from the left (its route starts at the router)', () => {
    const m = buildStage({ rows: [fromSrc('s2', 1, 3)], sources: [src(1), fresh(2)], projects: PROJECTS, automationName: 'A', now: NOW });
    expect(m.items[0].srcKey).toBe('s2');
    expect(m.items[0].srcTile).toBe(null);
    expect(m.routes.map((r) => r.key)).toEqual(['·|pa']);
  });

  it('at most five source tiles, newest arrival first, ties in connected order; the rest fold', () => {
    const sources = Array.from({ length: 8 }, (_, i) => src(i + 1));
    const m = buildStage({
      rows: [fromSrc('s7', 1, 5), fromSrc('s7', 2, 50), fromSrc('s3', 1, 20), fromSrc('s8', 1, 60 * 24 * 3, 'pb')],
      sources, projects: PROJECTS, automationName: 'A', now: NOW,
    });
    expect(m.sources.map((s) => [s.key, s.n])).toEqual([['s7', 2], ['s3', 1], ['s8', 1], ['s1', 0], ['s2', 0]]);
    expect(m.sources.length).toBe(SOURCE_CAP);
    expect(m.sourceMore!.sources.map((s) => s.key)).toEqual(['s4', 's5', 's6']);
    expect(m.srcRows).toBe(SOURCE_CAP);
  });

  it('the fold lists sources in the order they would have been drawn: on and past the cap first, then the ones switched off', () => {
    const sources = [src(1, false), ...Array.from({ length: 6 }, (_, i) => src(i + 2)), src(8, false)];
    const m = buildStage({
      rows: [fromSrc('s8', 1, 5), fromSrc('s7', 1, 10), fromSrc('s2', 1, 20)],
      sources, projects: PROJECTS, automationName: 'A', now: NOW,
    });
    expect(m.sources.map((s) => s.key)).toEqual(['s7', 's2', 's3', 's4', 's5']);
    expect(m.sourceMore!.sources.map((s) => s.key)).toEqual(['s6', 's8', 's1']);
  });

  it('a folded source has no thread: its rows start at the router; the fold counts them and filters to them', () => {
    const sources = [...Array.from({ length: 5 }, (_, i) => src(i + 1)), src(6, false), src(7, false)];
    const m = buildStage({
      rows: [
        fromSrc('s1', 1, 1), fromSrc('s2', 1, 2), fromSrc('s3', 1, 3), fromSrc('s4', 1, 4), fromSrc('s5', 1, 5),
        fromSrc('s6', 1, 30, 'pb'), fromSrc('s7', 1, 40, 'pb'), fromSrc('s7', 2, 41, 'pc'),
      ],
      sources, projects: PROJECTS, automationName: 'A', now: NOW,
    });
    expect(m.sourceMore!.n).toBe(3);
    const fold = m.items.filter((i) => i.folded).map((i) => i.row.session_id).sort();
    expect(fold).toEqual(['s6-1', 's7-1', 's7-2']);
    expect(m.items.filter((i) => i.folded).every((i) => i.srcTile === null)).toBe(true);
    // No thread starts at the fold: s6 → pb and s7 → pb share the router's half to pb.
    expect(m.routes.some((x) => x.srcKey === SOURCE_MORE_KEY)).toBe(false);
    const r = m.routes.filter((x) => x.srcKey === null).map((x) => [x.key, x.n]).sort();
    expect(r).toEqual([['·|pb', 2], ['·|pc', 1]]);
    expect(routeKey(m.items.find((i) => i.row.session_id === 's6-1')!)).toBe('·|pb');
    const ids = [...itemsFor({ kind: 'srcMore' }, m)].map((k) => k.split('\u0000')[1]).sort();
    expect(ids).toEqual(['s6-1', 's7-1', 's7-2']);
    expect(filterKey({ kind: 'srcMore' })).toBe(`src:${SOURCE_MORE_KEY}`);
    // A shown source still filters to its own rows only.
    expect([...itemsFor({ kind: 'src', key: 's1' }, m)].length).toBe(1);
  });

  it('no fold while everything on fits; the project cap counts tiles only, not the line under them', () => {
    const three = buildStage({ rows: [row({ session_id: '1' })], sources: [src(1), src(2), src(3)], projects: PROJECTS, automationName: 'A', now: NOW });
    expect(three.sourceMore).toBeNull();
    expect(three.srcRows).toBe(3);
    // 4 on + 2 off + 2 new: four tiles (the fold and the new sources are not
    // tiles), so 4 project slots, not 5.
    const projRows = ['pa', 'pb', 'pc', 'pd', 'pe'].map((p, i) => row({ session_id: `p${i}`, project_id: p }));
    const m = buildStage({
      rows: projRows, sources: [src(1), src(2), src(3), src(4), src(5, false), src(6, false), fresh(7), fresh(8)],
      projects: [...PROJECTS, { project_id: 'pe', is_scratch: false }], automationName: 'A', now: NOW,
    });
    expect(m.srcRows).toBe(4);
    expect(m.sourceMore).not.toBeNull();
    expect(m.newSources).not.toBeNull();
    expect(m.projects.length + (m.more ? 1 : 0)).toBe(projectCap(4));
    expect(projectCap(4)).toBe(4);
  });

  it('every source off and no automation: no tile, only the fold, not the empty catalog', () => {
    const m = buildStage({ rows: [], sources: [src(1, false), src(2, false)], projects: PROJECTS, automationName: 'A', now: NOW });
    expect(m.sources).toEqual([]);
    expect(m.sourceMore!.sources.length).toBe(2);
    expect(m.srcRows).toBe(0);
    expect(m.zero).toBe(false);
  });
});

describe('filters', () => {
  const m = buildStage({
    rows: [
      row({ session_id: '1', kind: 'source', source: gh, project_id: 'pa' }),
      row({ session_id: '2', project_id: 'pb', needs_you: { kind: 'question', text: 'q', source: 'manager' } }),
      row({ session_id: '3', project_id: 'pb' }),
      row({ session_id: '4', project_id: 'pc' }),
      row({ session_id: '5', project_id: 'pd' }),
    ],
    sources: [SOURCES[0]], projects: PROJECTS, automationName: 'A', now: NOW,
  });
  const ids = (s: Set<string>) => [...s].map((k) => k.split('\u0000')[1]).sort();

  it('a source keeps its rows; a project its rows; a "?" its rows waiting on the user', () => {
    expect(ids(itemsFor({ kind: 'src', key: 'src_gh' }, m))).toEqual(['1']);
    expect(ids(itemsFor({ kind: 'proj', projectId: 'pb' }, m))).toEqual(['2', '3']);
    expect(ids(itemsFor({ kind: 'need', projectId: 'pb' }, m))).toEqual(['2']);
  });

  it('"+N" keeps the rows of the folded projects; tileOf names the tile a row lands on', () => {
    const folded = m.more!.projects.map((p) => p.projectId);
    expect(ids(itemsFor({ kind: 'more' }, m)).length).toBe(folded.length);
    expect(tileOf(folded[0], m)).toBe('more');
    expect(tileOf(m.projects[0].projectId, m)).toBe(m.projects[0].projectId);
    expect(tileOf('nowhere', m)).toBe(null);
    expect(filterKey({ kind: 'need', projectId: 'pb' })).toBe('need:pb');
  });
});

describe('geometry', () => {
  it('the curve leaves and arrives horizontally', () => {
    expect(curve(0, 10, 100, 50)).toBe('M0.0 10.0 C58.0 10.0 42.0 50.0 100.0 50.0');
  });

  it('a thread meets the rim on its own side, at an angle clamped towards its tile', () => {
    const c = { x: 200, y: 100 };
    const l = rim('left', 100, c, 34);
    expect(l).toEqual({ x: 166, y: 100 });
    const r = rim('right', 100, c, 34);
    expect(r.x).toBe(234);
    const far = rim('left', 10_000, c, 34);
    expect(far.y).toBeCloseTo(100 + 34 * Math.sin(0.75));
  });

  it('busier routes are a little heavier, capped at five', () => {
    expect([0, 1, 2, 5, 50].map(strokeFor)).toEqual([0.9, 0.9, 1.22, 2.18, 2.18]);
  });
});
