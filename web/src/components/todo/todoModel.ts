// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 225 §5.1–5.2 — from the feed store to the To-do page.
 *
 * A to-do is one of:
 *  - a recorded to-do: an ask in a project's `orbital/ASKS.md` (the feed's
 *    `todos`: the open ones; an ask ticked or answered is in `ticked`, the
 *    Done fold). Id `<project_id>/<ask_id>`, stable for a later sync;
 *  - a session that needs the user for a permission or a question (spec 222
 *    `needs_you.kind` approval | question) with no listed to-do of its own.
 *    It has no ring: it leaves when the session stops needing the user.
 *
 * Groups: no project (Quick Tasks) first, then one per project, ordered by
 * its newest item; items newest first (an ask by the day it opened, file
 * order breaking a tie; a session by its last reply). A session with a
 * listed to-do is drawn once, as the to-do, with the session's state mark.
 * To-dos ticked in this client are hidden until the feed agrees.
 *
 * `answerable`: an ask an agent is waiting on (it has a session) or one that
 * offers choices is a question the page's question card steps through; a
 * plain to-do is not.
 *
 * Pure: the store and the project list in, the page's groups out, so the
 * docked list's count and the strip's dot agree with the page.
 */

import type { WorkbenchFeedRow } from '../../types';
import { isRunning } from '../../utils/waitingOnYou';
import { sortRequests, waitsOnMe } from '../../people/model';
import type { PersonRequest } from '../../people/types';
import { todoKey, type FeedState, type TodoEntry } from '../../hooks/useWorkbenchFeed';

export { todoKey };

export interface TodoProject {
  project_id: string;
  name: string;
  is_scratch?: boolean;
}

export interface TodoItem {
  key: string;
  kind: 'ask' | 'session';
  projectId: string;
  /** The ask's id (a recorded to-do); null for a session item. */
  askId: string | null;
  text: string;
  /** The choices the agent offered with an ask; [] when none. */
  options: string[];
  /** Markdown context under an ask's question ("" when none). */
  detail: string;
  sessionId: string | null;
  sessionName: string | null;
  /** The session's worker; null = Orbital. */
  agent: string | null;
  /** The session's mark: the accent "?" or the green spinner. */
  state: 'need' | 'run' | null;
  /** The time the card shows: an ISO instant, or a day when `dateOnly`. */
  time: string | null;
  dateOnly: boolean;
}

export interface TodoGroup {
  projectId: string;
  scratch: boolean;
  name: string;
  items: TodoItem[];
}

export interface TodoModel {
  groups: TodoGroup[];
  /** Spec 226: requests from or to a person that wait on me, on top. */
  requests: PersonRequest[];
  /** The Done fold: ticked in the last 7 days, newest first. */
  done: TodoItem[];
  /** How many to-dos the page lists (the docked list's count). */
  count: number;
}

interface Sortable {
  item: TodoItem;
  at: number;
  order: number;
}

function ms(value: string | null | undefined): number {
  if (!value) return -Infinity;
  const t = Date.parse(value);
  return Number.isNaN(t) ? -Infinity : t;
}

function rowKey(projectId: string, sessionId: string | null | undefined): string {
  return `${projectId}\u0000${sessionId ?? ''}`;
}

function stateOf(row: WorkbenchFeedRow | undefined): TodoItem['state'] {
  if (!row) return null;
  if (row.needs_you || row.status === 'pending_approval') return 'need';
  return isRunning(row) ? 'run' : null;
}

function askItem(t: TodoEntry, rows: Map<string, WorkbenchFeedRow>, done: boolean): TodoItem {
  const row = t.session_id ? rows.get(rowKey(t.project_id, t.session_id)) : undefined;
  return {
    key: todoKey(t.project_id, t.id),
    kind: 'ask',
    projectId: t.project_id,
    askId: t.id,
    text: t.text,
    options: t.options ?? [],
    detail: t.detail ?? '',
    sessionId: t.session_id,
    sessionName: t.session_name ?? row?.name ?? null,
    agent: t.agent ?? row?.agent ?? null,
    state: done ? null : stateOf(row),
    time: (done ? t.closed_at : t.opened) ?? t.opened ?? t.closed_at,
    dateOnly: true,
  };
}

/** Can this to-do be answered on the page? */
export function answerable(item: Pick<TodoItem, 'kind' | 'sessionId' | 'options'>): boolean {
  return item.kind === 'ask' && (!!item.sessionId || item.options.length > 0);
}

/** A session waits on the user for a permission or a question. */
function sessionNeed(row: WorkbenchFeedRow): { kind: string; text: string } | null {
  if (!row.session_id) return null;
  const n = row.needs_you;
  if (n && (n.kind === 'approval' || n.kind === 'question')) return { kind: n.kind, text: n.text };
  // An older daemon: no needs_you, only the manager's pending approval.
  if (!n && row.status === 'pending_approval') return { kind: 'approval', text: '' };
  return null;
}

export function buildTodo(
  feed: FeedState, projects: readonly TodoProject[], people: readonly PersonRequest[] = [],
): TodoModel {
  const requests = sortRequests(people.filter(waitsOnMe));
  const rows = new Map(feed.rows.map((r) => [rowKey(r.project_id, r.session_id), r]));
  const byProject = new Map<string, Sortable[]>();
  const add = (s: Sortable) => {
    const list = byProject.get(s.item.projectId) ?? [];
    list.push(s);
    byProject.set(s.item.projectId, list);
  };

  // A session drawn as its request is not drawn a second time.
  const withTodo = new Set<string>(
    requests.filter((r) => r.project_id && r.session_id).map((r) => rowKey(r.project_id!, r.session_id)),
  );
  for (const t of feed.todos) {
    if (feed.tickedTodos.has(todoKey(t.project_id, t.id))) continue;
    const item = askItem(t, rows, false);
    if (t.session_id) withTodo.add(rowKey(t.project_id, t.session_id));
    add({ item, at: ms(t.opened ?? t.closed_at), order: t.order });
  }
  for (const row of feed.rows) {
    const need = sessionNeed(row);
    if (!need || withTodo.has(rowKey(row.project_id, row.session_id))) continue;
    const time = row.last_reply_at ?? row.last_activity_at ?? row.last_user_at ?? null;
    add({
      item: {
        key: `${row.project_id}/${row.session_id}/${need.kind}`,
        kind: 'session',
        projectId: row.project_id,
        askId: null,
        text: need.text || row.name || '',
        options: [],
        detail: '',
        sessionId: row.session_id,
        sessionName: row.name,
        agent: row.agent,
        state: 'need',
        time,
        dateOnly: false,
      },
      at: ms(time),
      order: 0,
    });
  }

  const info = new Map(projects.map((p) => [p.project_id, p]));
  const groups: Array<TodoGroup & { newest: number }> = [];
  for (const [projectId, list] of byProject) {
    list.sort((a, b) => (b.at - a.at) || (b.order - a.order));
    const p = info.get(projectId);
    groups.push({
      projectId,
      scratch: !!p?.is_scratch,
      name: p?.name ?? projectId,
      items: list.map((s) => s.item),
      newest: list[0]?.at ?? -Infinity,
    });
  }
  groups.sort((a, b) => (Number(b.scratch) - Number(a.scratch)) || (b.newest - a.newest));

  const done = feed.ticked
    .map((t) => ({ item: askItem(t, rows, true), at: ms(t.closed_at), order: t.order }))
    .sort((a, b) => (b.at - a.at) || (b.order - a.order))
    .map((s) => s.item);

  return {
    requests,
    groups: groups.map(({ newest: _newest, ...g }) => g),
    done,
    count: requests.length + groups.reduce((n, g) => n + g.items.length, 0),
  };
}

/**
 * The docked list's count and the strip glyph's dot (spec 225 §5.2.2 item
 * 1): the count is every listed to-do; the dot lights only while a session
 * needs the user, never for recorded to-dos alone (a dot that never goes out
 * means nothing).
 */
export function todoNavSummary(feed: FeedState, people: readonly PersonRequest[] = []): { count: number; needsYou: boolean } {
  const { count, requests } = buildTodo(feed, [], people);
  const needsYou = requests.length > 0 || feed.rows.some((r) => !!r.session_id && (!!r.needs_you || r.status === 'pending_approval'));
  return { count, needsYou };
}
