// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The project list's session tree (2026-12-10): up to five live sessions
 * across all projects, each one line under its own project row, so a session
 * in another project is one click from the list.
 *
 * Which sessions, by priority: waiting on the user (an ask, an approval, a
 * stop the user must fix) → a finished reply nobody checked → running → the
 * most recently active. At most SIDEBAR_SESSION_CAP in total. The session open
 * in the chat is never listed. Project order is the list's own; within a
 * project, rows keep the priority order.
 *
 * Every state comes from the Workbench's own model (feedModel's groups and
 * recentModel's 最近), so the list and the Workbench can never disagree about
 * what is waiting, unread, running or recent.
 *
 * The project row reads what its children do not say:
 *  - its coloured dot turns neutral only when EVERY running / waiting /
 *    errored session of the project is listed beneath it AND a listed child
 *    explains the dot's colour; otherwise it keeps its colour;
 *  - its unread pill counts only unread sessions NOT listed beneath it.
 *
 * Pure: everything is an input. The phone gets no tree (`phone: true`).
 */

import type { AgentRunStatus } from '../types';
import { sessionKeyOf } from '../hooks/useWorkbenchFeed';
import { getStatusDisplay, rowDisplayStatus } from './sessionStatus';
import { isRunning, isUnchecked } from '../utils/waitingOnYou';
import { classifySessionName } from '../lib/sessionLabel';
import type { FeedGroups, FeedItem } from './workbench/feedModel';
import type { RecentItem } from './workbench/recentModel';

export const SIDEBAR_SESSION_CAP = 5;

/** need = waiting on the user; unread = a reply not checked; running; recent. */
export type TreeKind = 'need' | 'unread' | 'running' | 'recent';

export interface TreeSession {
  key: string;
  projectId: string;
  sessionId: string;
  /** The title to draw; null = untitled (the caller supplies the word). */
  title: string | null;
  kind: TreeKind;
  /** A live (non-resting) status for the glyph, or null. */
  status: AgentRunStatus | null;
  /** Spec 180: Orbital chose the project (opening the session clears it). */
  marked: boolean;
}

export interface SessionTree {
  /** Per project, its listed sessions in priority order. */
  byProject: Record<string, TreeSession[]>;
  /** Projects whose dot goes neutral: their children carry the state. */
  carried: ReadonlySet<string>;
  /** Per project: unread sessions NOT listed beneath it (the pill). */
  pill: Record<string, number>;
}

export const EMPTY_TREE: SessionTree = { byProject: {}, carried: new Set(), pill: {} };

export interface SessionTreeInput {
  /** The phone keeps today's list: no tree at all. */
  phone?: boolean;
  groups: FeedGroups;
  /** recentModel's 最近 (already without anything live), newest first. */
  recent: readonly RecentItem[];
  /** Projects that draw a row and may hold children (Quick Tasks excluded:
   *  project-less sessions are not in the tree). */
  projectIds: readonly string[];
  /** The session open in the chat, if any. */
  open: { projectId: string; sessionId: string } | null;
  /** Live per-session statuses (App's map: project → session → status). */
  sessionStatuses?: Readonly<Record<string, Readonly<Record<string, AgentRunStatus>>>>;
  /** The project dot's class as the list would draw it (getProjectDotColor). */
  dotOf: (projectId: string) => string;
  now?: number;
  cap?: number;
}

const live = (s: AgentRunStatus | undefined | null): s is AgentRunStatus =>
  !!s && !getStatusDisplay(s).resting;

function itemTitle(item: FeedItem): string | null {
  if (item.pending) return item.pending.text || null;
  const row = item.row!;
  if (row.trigger_type) return classifySessionName(row.name).displayName ?? row.name;
  return row.name;
}

function itemIds(item: FeedItem): { pid: string | null; sid: string | null } {
  return {
    pid: item.row?.project_id ?? item.pending?.project_id ?? null,
    sid: item.row?.session_id ?? item.pending?.session_id ?? null,
  };
}

export function buildSessionTree(input: SessionTreeInput): SessionTree {
  if (input.phone) return EMPTY_TREE;
  const { groups, recent, open, dotOf } = input;
  const statuses = input.sessionStatuses ?? {};
  const now = input.now ?? Date.now();
  const cap = input.cap ?? SIDEBAR_SESSION_CAP;
  const eligible = new Set(input.projectIds);
  const isOpen = (pid: string, sid: string) =>
    !!open && open.projectId === pid && open.sessionId === sid;
  const liveStatusOf = (pid: string, sid: string): AgentRunStatus | null => {
    const s = statuses[pid]?.[sid];
    return live(s) ? s : null;
  };

  // 1. The candidates, in priority order.
  const picked: TreeSession[] = [];
  const seen = new Set<string>();
  const take = (c: TreeSession) => {
    if (picked.length >= cap || seen.has(c.key)) return;
    if (!eligible.has(c.projectId) || isOpen(c.projectId, c.sessionId)) return;
    seen.add(c.key);
    picked.push(c);
  };
  const fromItem = (item: FeedItem, kind: TreeKind) => {
    const { pid, sid } = itemIds(item);
    if (!pid || !sid) return;
    let status = liveStatusOf(pid, sid);
    if (kind === 'running' && !status) {
      const shown = item.row ? rowDisplayStatus(item.row) : null;
      status = live(shown) ? shown : 'running'; // held / pending: drawn as running
    }
    take({
      key: sessionKeyOf(pid, sid), projectId: pid, sessionId: sid,
      title: itemTitle(item), kind, status, marked: item.marked,
    });
  };
  for (const item of groups.waiting) if (item.dot === 'need') fromItem(item, 'need');
  for (const item of groups.waiting) if (item.dot !== 'need') fromItem(item, 'unread');
  for (const item of groups.running) fromItem(item, 'running');
  for (const r of recent) {
    take({
      key: sessionKeyOf(r.projectId, r.sessionId), projectId: r.projectId, sessionId: r.sessionId,
      title: r.title, kind: 'recent', status: liveStatusOf(r.projectId, r.sessionId), marked: false,
    });
  }

  // 2. Per project, in priority order.
  const byProject: Record<string, TreeSession[]> = {};
  for (const c of picked) (byProject[c.projectId] ??= []).push(c);

  // 3. The pill: unread sessions the tree does not show.
  const pill: Record<string, number> = {};
  for (const item of groups.waiting) {
    const row = item.row;
    if (!row?.session_id || !isUnchecked(row, now)) continue;
    if (seen.has(sessionKeyOf(row.project_id, row.session_id))) continue;
    pill[row.project_id] = (pill[row.project_id] ?? 0) + 1;
  }

  // 4. The dot: neutral only when every live session is listed and a listed
  //    child explains the colour.
  //    "Live" = running, waiting on the user (ask / approval / stop), or a
  //    non-resting status in the live map (running, waiting, queued,
  //    starting, approval, error) — including the open session, which is
  //    never listed and so keeps the dot coloured.
  const liveByProject = new Map<string, Set<string>>();
  const addLive = (pid: string, key: string) => {
    let set = liveByProject.get(pid);
    if (!set) liveByProject.set(pid, (set = new Set()));
    set.add(key);
  };
  for (const item of [...groups.waiting, ...groups.running]) {
    if (item.dot === 'new') continue; // a finished reply is not live
    const { pid, sid } = itemIds(item);
    // A session-less ask is not a session (and never colours the dot).
    if (!pid || !sid) continue;
    addLive(pid, sessionKeyOf(pid, sid));
  }
  for (const [pid, sessions] of Object.entries(statuses)) {
    for (const [sid, s] of Object.entries(sessions)) if (live(s)) addLive(pid, sessionKeyOf(pid, sid));
  }
  const carried = new Set<string>();
  for (const [pid, kids] of Object.entries(byProject)) {
    const liveKeys = liveByProject.get(pid);
    if (!liveKeys || liveKeys.size === 0) continue;
    if (![...liveKeys].every((k) => seen.has(k))) continue;
    const dot = dotOf(pid);
    const explained =
      dot === 'bg-warning-text'
        ? kids.some((k) => k.kind === 'need' || k.status === 'pending_approval')
        : dot === 'bg-success-text'
          ? kids.some((k) => k.kind === 'running' || (!!k.status && isRunning({ status: k.status })))
          : dot === 'bg-error-text'
            ? kids.some((k) => k.status === 'error')
            : false;
    if (explained) carried.add(pid);
  }

  return { byProject, carried, pill };
}
