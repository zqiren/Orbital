// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * 2026-12-17 — the Workbench page's model: from the daemon's arrivals
 * (`GET /workbench/arrivals`) and the connected task sources to what the
 * page draws — the list rows with their state mark, the stage's two stacks
 * of tiles, the routes between them and today's count.
 *
 * Every number here is a count of rows the daemon returned; nothing is
 * estimated. The stage shows the same window the list does.
 *
 * Pure: rows, sources, projects, checked marks and "now" are inputs.
 */

import type { Project, WorkbenchArrivalRow, WorkbenchFeedRow } from '../../../types';
import { isAsking, isRunning, isStoppedOnFailure, isUnchecked, isWaiting, laterOf } from '../../../utils/waitingOnYou';
import { resolveMarkedUnread, type UnreadFlags } from '../../../hooks/useSeenReplies';

/** The app's one colour rule (spec 222): green spinner working, blue "?"
 *  needs you, amber failed, blue dot finished and not seen; null = at rest. */
export type ArrivalDot = 'run' | 'need' | 'fail' | 'new' | null;

const DAY_MS = 24 * 60 * 60 * 1000;

/** The key of the automation tile (all automations are one tile). */
export const AUTOMATION_KEY = 'automation';

/** The key of the folded sources (past the cap, and every source that is
 *  switched off): not a tile, one item in the line under the column. */
export const SOURCE_MORE_KEY = 'sources-more';

/** How many source tiles the left column draws at most (the automation
 *  tile comes on top). */
export const SOURCE_CAP = 5;

export interface ArrivalItem {
  key: string;
  row: WorkbenchArrivalRow;
  dot: ArrivalDot;
  /** The left tile it came from: a source id, AUTOMATION_KEY, or null (a
   *  自动 send, or a source removed since). */
  srcKey: string | null;
  /** The tile its thread starts at: srcKey, or null when the source has no
   *  tile (folded or new; its route starts at the router). */
  srcTile: string | null;
  /** From a folded source (the srcMore filter keeps these). */
  folded: boolean;
  time: number;
}

export interface SourceTile {
  key: string;
  /** 'source' tiles carry the source type (its mark); the automation tile none. */
  kind: 'source' | 'automation';
  type: string | null;
  name: string;
  n: number;
}

export interface ProjectTile {
  projectId: string;
  /** Sessions arrived here in the window. */
  n: number;
  /** …waiting on the user (the blue "?" count). */
  need: number;
  /** …working now. */
  work: number;
  /** Newest arrival here (ms). */
  latest: number;
  scratch: boolean;
}

export interface MoreTile {
  projects: ProjectTile[];
  n: number;
}

/** The folded sources, in the order they would have been drawn (on and
 *  past the cap first, then the ones switched off), and their arrivals. */
export interface SourceMoreTile {
  sources: SourceTile[];
  n: number;
}

/** Sources an agent registered that were never switched on: one link in the
 *  line under the column, waiting for the user (no thread; they never ran). */
export interface NewSourcesTile {
  sources: SourceTile[];
}

export interface Route {
  key: string;
  srcKey: string | null;
  projectId: string;
  n: number;
}

export interface StageModel {
  items: ArrivalItem[];
  /** The source tiles drawn (switched on, newest arrival first, at most
   *  SOURCE_CAP), then the automation tile. */
  sources: SourceTile[];
  /** The sources folded into "+N" under the column (past the cap, or
   *  switched off by the user); null when none. */
  sourceMore: SourceMoreTile | null;
  /** Registered and never switched on; null when none. */
  newSources: NewSourcesTile | null;
  /** Tiles the left column draws: source tiles + automation (the line under
   *  the column is not a tile). */
  srcRows: number;
  projects: ProjectTile[];
  more: MoreTile | null;
  routes: Route[];
  today: number;
  /** No source tile and nothing folded or new: the left third shows the
   *  catalog as ghosts. */
  zero: boolean;
  /** Nothing arrived in the window: ghost projects, dashed threads, no list. */
  ghost: boolean;
}

export interface ConnectedSource {
  id: string;
  type: string;
  name: string;
  /** Switched on (absent = on). Off sources always fold. */
  on?: boolean;
  /** Registered from outside and never switched on (with on: false). */
  is_new?: boolean;
}

type Marks = ReadonlyMap<string, string>;
const NO_FLAGS: UnreadFlags = new Map();

const ts = (iso: string | null | undefined): number => {
  const n = iso ? Date.parse(iso) : NaN;
  return Number.isNaN(n) ? -Infinity : n;
};

function asFeedRow(row: WorkbenchArrivalRow): WorkbenchFeedRow {
  return {
    project_id: row.project_id,
    session_id: row.session_id,
    session_uuid: row.session_uuid ?? null,
    name: row.name,
    agent: row.agent,
    status: row.status,
    worker_running: row.worker_running,
    trigger_type: row.trigger_type ?? null,
    last_user_at: row.last_user_at,
    last_reply_at: row.last_reply_at,
    last_activity_at: row.last_activity_at ?? null,
    checked_reply_at: row.checked_reply_at,
    marked_unread: row.marked_unread,
    ask: null,
    result_line: null,
    stop: null,
    needs_you: row.needs_you ?? null,
    last_turn: row.last_turn ?? null,
  };
}

/**
 * The row's mark, by the cards' own rule (feedModel): waiting and asking →
 * need, waiting and failed → fail, running → run, waiting otherwise
 * (unchecked) → new. A checked mark made on this device applies at once.
 */
export function arrivalDot(
  row: WorkbenchArrivalRow, marks: Marks = new Map(), now: number = Date.now(), flags: UnreadFlags = NO_FLAGS,
): ArrivalDot {
  const base = asFeedRow(row);
  const key = row.session_uuid ?? row.session_id;
  const fr: WorkbenchFeedRow = {
    ...base,
    checked_reply_at: laterOf(base.checked_reply_at, marks.get(`${row.project_id}\u0000${key}`)),
    marked_unread: resolveMarkedUnread(flags, row.project_id, key, row.marked_unread, now),
  };
  if (isWaiting(fr, now) && isAsking(fr)) return 'need';
  if (isRunning(fr)) return 'run';
  // A failed run stays amber in this list until it runs again (the list is
  // the record of what arrived, not only of what is unseen).
  if (isStoppedOnFailure(fr)) return 'fail';
  if (isUnchecked(fr, now)) return 'new';
  return null;
}

/** How many project tiles: as many as the tiles the source column draws (so
 *  the two stacks are the same height), never fewer than 3 nor more than 5. */
export function projectCap(sourceRows: number): number {
  return Math.min(5, Math.max(3, sourceRows));
}

/** The left tile an arrival came from. */
export function srcKeyOf(row: WorkbenchArrivalRow, connected: ReadonlySet<string>): string | null {
  if (row.kind === 'automation') return AUTOMATION_KEY;
  if (row.kind === 'source' && row.source && !row.source.removed && connected.has(row.source.source_id)) {
    return row.source.source_id;
  }
  return null;
}

export function buildStage(input: {
  rows: readonly WorkbenchArrivalRow[];
  sources: readonly ConnectedSource[];
  projects: readonly Pick<Project, 'project_id' | 'is_scratch'>[];
  automationName: string;
  marks?: Marks;
  flags?: UnreadFlags;
  now?: number;
}): StageModel {
  const now = input.now ?? Date.now();
  const marks = input.marks ?? new Map();
  const connected = new Set(input.sources.map((s) => s.id));
  const scratch = new Set(input.projects.filter((p) => p.is_scratch).map((p) => p.project_id));
  const items: ArrivalItem[] = input.rows
    .map((row) => {
      const srcKey = srcKeyOf(row, connected);
      return {
        key: `${row.project_id}\u0000${row.session_id}`,
        row,
        dot: arrivalDot(row, marks, now, input.flags ?? NO_FLAGS),
        srcKey,
        srcTile: srcKey,
        folded: false,
        time: ts(row.arrived_at),
      };
    })
    .sort((a, b) => b.time - a.time);

  const count = (key: string) => items.filter((i) => i.srcKey === key).length;
  const latest = (key: string) => items.find((i) => i.srcKey === key)?.time ?? -Infinity;
  // Only sources that are on get a tile: the newest arrival first (ties keep
  // the connected order). Past the cap, and every source that is off, fold.
  const ranked = input.sources
    .map((s, i) => ({ s, i, at: latest(s.id) }))
    .sort((a, b) => (b.at - a.at) || (a.i - b.i));
  const tile = (s: ConnectedSource): SourceTile => ({ key: s.id, kind: 'source', type: s.type, name: s.name, n: count(s.id) });
  const isNew = (s: ConnectedSource) => s.on === false && !!s.is_new;
  const live = ranked.filter((r) => r.s.on !== false);
  const shown = live.slice(0, SOURCE_CAP).map((r) => tile(r.s));
  const shownKeys = new Set(shown.map((s) => s.key));
  // Never switched on: their own tile, not the fold.
  const fresh = input.sources.filter(isNew).map(tile);
  const freshKeys = new Set(fresh.map((s) => s.key));
  // The fold: in the order the tiles would have been drawn (on and past the
  // cap first, then the ones switched off).
  const folded = [...live, ...ranked.filter((r) => r.s.on === false)]
    .map((r) => r.s)
    .filter((s) => !shownKeys.has(s.id) && !freshKeys.has(s.id))
    .map(tile);
  const sources: SourceTile[] = shown;
  const autoRuns = count(AUTOMATION_KEY);
  if (autoRuns > 0) {
    sources.push({ key: AUTOMATION_KEY, kind: 'automation', type: null, name: input.automationName, n: autoRuns });
  }
  const sourceMore: SourceMoreTile | null = folded.length
    ? { sources: folded, n: folded.reduce((a, s) => a + s.n, 0) }
    : null;
  const newSources: NewSourcesTile | null = fresh.length ? { sources: fresh } : null;
  const fold = new Set(folded.map((s) => s.key));
  // A source with no tile (folded, or never ran) has no thread: its rows
  // start at the router.
  for (const i of items) {
    if (!i.srcKey) continue;
    if (fold.has(i.srcKey)) { i.srcTile = null; i.folded = true; } else if (freshKeys.has(i.srcKey)) i.srcTile = null;
  }
  const srcRows = sources.length;

  const byProject = new Map<string, ProjectTile>();
  for (const i of items) {
    const pid = i.row.project_id;
    const tile = byProject.get(pid) ?? {
      projectId: pid, n: 0, need: 0, work: 0, latest: -Infinity, scratch: scratch.has(pid),
    };
    tile.n += 1;
    if (i.dot === 'need') tile.need += 1;
    if (i.dot === 'run') tile.work += 1;
    tile.latest = Math.max(tile.latest, i.time);
    byProject.set(pid, tile);
  }
  // No project last; then whoever needs the user most, the busiest, the newest.
  const all = [...byProject.values()].sort((a, b) => (
    Number(a.scratch) - Number(b.scratch) || b.need - a.need || b.n - a.n || b.latest - a.latest
  ));
  const cap = projectCap(srcRows);
  let projects = all;
  let more: MoreTile | null = null;
  if (all.length > cap) {
    projects = all.slice(0, cap - 1);
    const rest = all.slice(cap - 1);
    more = { projects: rest, n: rest.reduce((a, p) => a + p.n, 0) };
  }

  const routes = new Map<string, Route>();
  for (const i of items) {
    const key = routeKey(i);
    const r = routes.get(key) ?? { key, srcKey: i.srcTile, projectId: i.row.project_id, n: 0 };
    r.n += 1;
    routes.set(key, r);
  }

  return {
    items,
    sources,
    sourceMore,
    newSources,
    srcRows,
    projects,
    more,
    routes: [...routes.values()],
    today: items.filter((i) => now - i.time < DAY_MS).length,
    zero: srcRows === 0 && !sourceMore && !newSources,
    ghost: items.length === 0,
  };
}

/** A route's key: the tile its thread starts at (or the router, '·') and
 *  the project it went to. */
export function routeKey(i: Pick<ArrivalItem, 'srcTile' | 'row'>): string {
  return `${i.srcTile ?? '·'}|${i.row.project_id}`;
}

/** What a hovered or pinned node filters the list to. */
export type StageFilter =
  | { kind: 'src'; key: string }
  | { kind: 'srcMore' }
  | { kind: 'proj'; projectId: string }
  | { kind: 'need'; projectId: string }
  | { kind: 'more' };

export function filterKey(f: StageFilter): string {
  switch (f.kind) {
    case 'src': return `src:${f.key}`;
    case 'srcMore': return `src:${SOURCE_MORE_KEY}`;
    case 'proj': return `proj:${f.projectId}`;
    case 'need': return `need:${f.projectId}`;
    default: return 'more';
  }
}

/** The list rows a filter keeps (by item key). */
export function itemsFor(f: StageFilter, model: Pick<StageModel, 'items' | 'projects'>): Set<string> {
  const shown = new Set(model.projects.map((p) => p.projectId));
  const keep = model.items.filter((i) => {
    switch (f.kind) {
      case 'src': return i.srcKey === f.key;
      case 'srcMore': return i.folded;
      case 'proj': return i.row.project_id === f.projectId;
      case 'need': return i.row.project_id === f.projectId && i.dot === 'need';
      default: return !shown.has(i.row.project_id);
    }
  });
  return new Set(keep.map((i) => i.key));
}

/** The project tile an arrival lands on: its own, else the "+N" tile. */
export function tileOf(projectId: string, model: Pick<StageModel, 'projects' | 'more'>): string | null {
  if (model.projects.some((p) => p.projectId === projectId)) return projectId;
  if (model.more?.projects.some((p) => p.projectId === projectId)) return 'more';
  return null;
}
