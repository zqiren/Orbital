// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Session-list shaping for SessionSidebar: the All | Chats | Automations
 * filter, and collapsing an automation's runs into one group.
 *
 * Why: a daily automation mints a session every day, forever. Measured on
 * real projects, 40–63% of all sessions were automation runs. Listing them
 * flat buried the chats; parking them in a section BELOW the chats (the
 * first fix) meant scrolling past hundreds of rows to reach them. An
 * automation is one standing thing with a run history — so it gets one row,
 * and a filter makes either half of the list one click away.
 *
 * Pure and order-preserving: the caller sorts (pinned first, most recent
 * first); nothing here re-sorts, so a group sits where its latest run was.
 */

import type { SessionListEntry } from '../types';
import { classifySessionName } from '../lib/sessionLabel';
import { getStatusDisplay, rowDisplayStatus } from '../components/sessionStatus';

export type SessionFilter = 'all' | 'chats' | 'automations';
export type AutomationKind = 'schedule' | 'file_watch' | 'queue';

export interface AutomationGroup {
  /** `${kind}:${name}` — stable while the trigger keeps its name. */
  key: string;
  kind: AutomationKind;
  /** The trigger's name; null for the queue and for runs the user renamed
   * (the trigger name only survives in the auto-derived session name). */
  name: string | null;
  /** Most recent first — the caller's order. Always 2 or more. */
  runs: SessionListEntry[];
}

export type SessionListNode =
  | { type: 'session'; session: SessionListEntry }
  | { type: 'group'; group: AutomationGroup };

/** Which automation a session belongs to, or null for a conversation.
 * `trigger_type` and `origin` come from the backend and survive a rename; the
 * name-prefix classifier covers rows from a backend that predates them. */
export function automationOf(s: SessionListEntry): { kind: AutomationKind; name: string | null } | null {
  const label = classifySessionName(s.name, s.origin);
  if (s.origin === 'queue' || label.kind === 'queue') return { kind: 'queue', name: null };
  if (label.kind === 'schedule' || label.kind === 'file_watch') {
    return { kind: label.kind, name: label.displayName };
  }
  if (s.trigger_type) return { kind: s.trigger_type, name: null };
  return null;
}

export function isAutomationSession(s: SessionListEntry): boolean {
  return automationOf(s) !== null;
}

export function buildSessionList(
  sorted: readonly SessionListEntry[],
  filter: SessionFilter,
): {
  pinned: SessionListEntry[];
  nodes: SessionListNode[];
  counts: Record<SessionFilter, number>;
} {
  const pinned: SessionListEntry[] = [];
  const nodes: SessionListNode[] = [];
  const groupAt = new Map<string, number>(); // group key → index in `nodes`
  const counts = { all: sorted.length, chats: 0, automations: 0 };

  for (const session of sorted) {
    const automation = automationOf(session);
    counts[automation ? 'automations' : 'chats'] += 1;
    if (filter === 'chats' && automation) continue;
    if (filter === 'automations' && !automation) continue;

    // A pin is the user saying "keep THIS one at the top": it stays an
    // individual row and is not also folded into its automation's group.
    if (session.pinned) {
      pinned.push(session);
      continue;
    }
    if (!automation) {
      nodes.push({ type: 'session', session });
      continue;
    }
    const key = `${automation.kind}:${automation.name ?? ''}`;
    const at = groupAt.get(key);
    if (at === undefined) {
      // First (= most recent) run: holds the group's place in the list.
      groupAt.set(key, nodes.length);
      nodes.push({ type: 'session', session });
      continue;
    }
    const node = nodes[at];
    if (node.type === 'session') {
      // Second run: the placeholder becomes a real group.
      nodes[at] = {
        type: 'group',
        group: { key, kind: automation.kind, name: automation.name, runs: [node.session, session] },
      };
    } else {
      node.group.runs.push(session);
    }
  }
  return { pinned, nodes, counts };
}

// ── Spec 222: only live sessions on top ─────────────────────────────────

/** A session last active within this many days stays in the main list. */
export const LIVE_WINDOW_DAYS = 7;
const LIVE_WINDOW_MS = LIVE_WINDOW_DAYS * 24 * 60 * 60 * 1000;

/** The main list (pinned rows + live nodes, a group being one row) shows at
 *  least this many rows when the project has them: a project opened rarely
 *  has nothing inside the window, and an empty list above "Earlier" hides
 *  everything. The shortfall is filled with the most recent folded nodes. */
export const MIN_VISIBLE_ROWS = 5;

/** Rows the Earlier fold opens at a time ("Show more" adds as many). */
export const EARLIER_PAGE = 25;

/**
 * The live rule (spec 222 §4.1): pinned, working, needs the user, unread, or
 * active in the last 7 days. The state checks come first so no age can hide
 * a session that is doing something or waiting on the user. A session with
 * no activity time is kept (its age is unknown; hiding it could hide a live
 * one). `unread` is the sidebar's own unread answer (checked marks applied).
 */
export function isLiveSession(
  s: SessionListEntry,
  unread: boolean,
  now: number = Date.now(),
): boolean {
  if (s.pinned || unread) return true;
  if (s.needs_you || s.status === 'pending_approval') return true;
  if (!getStatusDisplay(rowDisplayStatus(s)).resting) return true;
  if (!s.last_activity_at) return true;
  const at = Date.parse(s.last_activity_at);
  if (Number.isNaN(at)) return true;
  return now - at <= LIVE_WINDOW_MS;
}

/** How many sessions a node stands for (a group: its runs). */
export function nodeSessionCount(node: SessionListNode): number {
  return node.type === 'session' ? 1 : node.group.runs.length;
}

/**
 * Split the list's nodes into the main list and the Earlier fold, keeping
 * their order. A group is live when any of its runs is (its latest run
 * inside the window is one such case). `keep` is the session being viewed
 * that was live when it was opened: it holds its place even once it has
 * aged out (opening it checked its reply, which can end its "unread").
 *
 * `minRows` is the fewest nodes the main list should hold (the sidebar passes
 * MIN_VISIBLE_ROWS minus its pinned rows): when fewer are live, the first
 * folded nodes in the caller's order (the most recent) are moved up until
 * there are `minRows` or nothing is left folded. They keep their place in the
 * original order. `earlierCount` counts only what stays folded. 0 (the
 * default) means no minimum.
 */
export function foldSessionNodes(
  nodes: readonly SessionListNode[],
  isLive: (s: SessionListEntry) => boolean,
  keep: string | null = null,
  minRows = 0,
): { live: SessionListNode[]; earlier: SessionListNode[]; earlierCount: number } {
  const alive = (s: SessionListEntry) => s.session_id === keep || isLive(s);
  const on = nodes.map((node) =>
    node.type === 'session' ? alive(node.session) : node.group.runs.some(alive),
  );
  let shortfall = minRows - on.filter(Boolean).length;
  for (let i = 0; i < on.length && shortfall > 0; i++) {
    if (!on[i]) {
      on[i] = true;
      shortfall--;
    }
  }
  const live: SessionListNode[] = [];
  const earlier: SessionListNode[] = [];
  let earlierCount = 0;
  for (const [i, node] of nodes.entries()) {
    if (on[i]) live.push(node);
    else {
      earlier.push(node);
      earlierCount += nodeSessionCount(node);
    }
  }
  return { live, earlier, earlierCount };
}

/** The title a row shows for a session (the same chain SessionListItem
 *  draws), for title search. Untitled rows have none to match. */
export function sessionSearchTitle(s: SessionListEntry): string {
  return classifySessionName(s.name, s.origin).displayName ?? '';
}

/**
 * Title search over every session, folded ones included (spec 222 §4.1.3):
 * case-insensitive substring of the row's title, flat, newest first, one row
 * per automation (its newest matching run). Pins are not lifted: results are
 * by recency alone. `sorted` is the sidebar's order (pins first), so it is
 * re-sorted by activity here.
 */
export function searchSessions(
  sorted: readonly SessionListEntry[],
  query: string,
): SessionListEntry[] {
  const q = query.trim().toLocaleLowerCase();
  if (!q) return [];
  const byTime = [...sorted].sort((a, b) => activityMs(b) - activityMs(a));
  const seen = new Set<string>();
  const hits: SessionListEntry[] = [];
  for (const s of byTime) {
    if (!sessionSearchTitle(s).toLocaleLowerCase().includes(q)) continue;
    const automation = automationOf(s);
    if (automation) {
      const key = `${automation.kind}:${automation.name ?? ''}`;
      if (seen.has(key)) continue;
      seen.add(key);
    }
    hits.push(s);
  }
  return hits;
}

function activityMs(s: SessionListEntry): number {
  const t = s.last_activity_at ? Date.parse(s.last_activity_at) : NaN;
  return Number.isNaN(t) ? -Infinity : t;
}

/** Where `query` sits in `title` (case-insensitive), or null. */
export function matchRange(title: string, query: string): { start: number; end: number } | null {
  const q = query.trim();
  if (!q) return null;
  const at = title.toLocaleLowerCase().indexOf(q.toLocaleLowerCase());
  return at < 0 ? null : { start: at, end: at + q.length };
}

/**
 * Where to start a title whose match would sit past the ellipsis: up to
 * `lead` characters before the match, never in the middle of a word (CJK
 * characters are their own words). The caller tries larger leads first and
 * keeps the first one whose match fits.
 */
export function leadStarts(title: string, matchStart: number, maxLead = 12): number[] {
  const word = /[A-Za-z0-9]/;
  const out: number[] = [];
  for (let lead = Math.min(matchStart, maxLead); lead >= 0; lead--) {
    const s = matchStart - lead;
    if (lead > 0 && s > 0 && word.test(title[s - 1]) && word.test(title[s])) continue;
    out.push(s);
  }
  return out;
}
