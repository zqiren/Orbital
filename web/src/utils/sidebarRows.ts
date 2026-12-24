// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The desktop sidebar's rules (2026-12-24): which of a project's
 * conversations show under it, which row carries the highlight, and how
 * heavy a project's name is. Pure, so each rule is tested on its own.
 */

import type { SessionListEntry } from '../types';
import type { Route } from '../route';
import { getStatusDisplay, rowDisplayStatus } from '../components/sessionStatus';
import { buildSessionList, type SessionFilter, type SessionListNode } from './sessionGroups';

/** Rows an open project shows at rest. */
export const SIDEBAR_BASE_ROWS = 5;
/** Rows each click on "Show more" adds. */
export const SIDEBAR_MORE_ROWS = 10;

/** Working, waiting on the user, or answered and not seen: always listed. */
export function isActiveConversation(s: SessionListEntry, unread: boolean): boolean {
  return unread || !!s.needs_you || !getStatusDisplay(rowDisplayStatus(s)).resting;
}

export interface SidebarRowsInput {
  /** Pinned first, then most recent activity first. */
  sorted: readonly SessionListEntry[];
  unreadOf: (s: SessionListEntry) => boolean;
  /** The conversation open in the main area, when it is one of these. */
  openId?: string | null;
  /** The PROJECTS filter: running and unread only. */
  activeOnly?: boolean;
  /** All, conversations only, or automation runs only. */
  kind?: SessionFilter;
  /** Rows added by "Show more". */
  extra?: number;
}

/**
 * Every running and unread conversation (however many) and the open one,
 * filled up to five rows with the most recent others, in the one order: by
 * latest activity, so a row never moves because it was read. The open one
 * counts towards the five like an unread one, so opening a row that is on
 * screen adds and removes nothing. An automation's runs are one row, active
 * while any of them is. A pin still leads the list and always shows.
 */
export function sidebarRows({
  sorted, unreadOf, openId = null, activeOnly = false, kind = 'all', extra = 0,
}: SidebarRowsInput): { rows: SessionListNode[]; hidden: number } {
  const inKind = kind === 'all' ? sorted : sorted.filter((s) => {
    if (s.session_id === openId) return true;
    const { counts } = buildSessionList([s], 'all');
    return kind === 'chats' ? counts.chats > 0 : counts.automations > 0;
  });
  const { pinned, nodes: rest } = buildSessionList(inKind, 'all');
  const nodes: SessionListNode[] = [
    ...pinned.map((session) => ({ type: 'session' as const, session })), ...rest,
  ];
  const sessionsOf = (n: SessionListNode) => (n.type === 'session' ? [n.session] : n.group.runs);
  const on = nodes.map((n, i) =>
    (!activeOnly && i < pinned.length) ||
    sessionsOf(n).some((s) => s.session_id === openId || isActiveConversation(s, unreadOf(s))));
  if (activeOnly) return { rows: nodes.filter((_, i) => on[i]), hidden: 0 };
  let fill = Math.max(0, SIDEBAR_BASE_ROWS - on.filter(Boolean).length) + extra;
  const rows = nodes.filter((_, i) => on[i] || fill-- > 0);
  return { rows, hidden: nodes.length - rows.length };
}

/** The one highlighted row under PROJECTS (and No project), or null. */
export type SidebarCurrent =
  | { kind: 'project'; projectId: string }
  | { kind: 'conversation'; projectId: string; sessionId: string };

/**
 * A project's page (and its Tasks and Settings) highlights the project; a
 * conversation highlights its own row, or the project's while it is folded.
 */
export function sidebarCurrent(route: Route, isOpen: (projectId: string) => boolean): SidebarCurrent | null {
  if (route.name !== 'project') return null;
  const { projectId, sessionId, page } = route;
  if (page !== undefined || sessionId === undefined || !isOpen(projectId)) return { kind: 'project', projectId };
  return { kind: 'conversation', projectId, sessionId };
}

const CJK = /[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff]/;

/** A project's name, open or folded: 600, or 500 where the name has CJK
 *  glyphs (they read a step heavier). By the name's script, not the app's
 *  language. Conversations stay regular, so the two levels never look alike. */
export function projectNameWeight(name: string): 500 | 600 {
  return CJK.test(name) ? 500 : 600;
}
