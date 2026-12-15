// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Shared project status → dot color mapping.
 *
 * Lifted out of Sidebar.tsx (spec 078 §9.3) so EdgeStrip's aggregate dot
 * (§4.4) and Sidebar's per-project rows compute the exact same color for the
 * exact same inputs — byte-for-byte, not two implementations that could
 * drift.
 */

import type { AgentRunStatus, SessionNeedsYou } from '../types';

/** Spec 222: the project dot's "working" mark — the session column's grey
 *  spinner at the dot's size (index.css). Not a colour: green no longer
 *  means running anywhere. */
export const PROJECT_DOT_WORKING = 'project-dot-working';

/**
 * `subAgentsRunning` is run-status's `sub_agents_running` per project: a
 * worker has an open turn. It lights the dot for work no management turn
 * brackets — a pinned dispatch, a queue item assigned to a worker (spec 095).
 * It ranks below a manager error, so worker activity never hides a fault.
 *
 * Spec 222's one colour rule: accent = needs you (an approval), the grey
 * spinner = working, amber = failed. (Before: amber approval, green running,
 * red error.) The `*-text` tokens, not the bright fills: an 8px dot that
 * carries meaning needs 3:1 (spec 145).
 */
export function getProjectDotColor(
  projectId: string,
  agentStatuses: Record<string, AgentRunStatus>,
  pendingApprovals: Record<string, number>,
  subAgentsRunning: Record<string, boolean> = {},
): string {
  const approvalCount = pendingApprovals[projectId] ?? 0;
  if (approvalCount > 0) return 'bg-accent';

  const status = agentStatuses[projectId] ?? 'idle';
  switch (status) {
    // A session paused on an approval (spec 155 aggregate: approval if any),
    // also when the page loaded after the approval.request event went out.
    case 'pending_approval':
      return 'bg-accent';
    case 'running':
    case 'waiting':
      return PROJECT_DOT_WORKING;
    case 'error':
      return 'bg-warning-text';
    default:
      return subAgentsRunning[projectId] ? PROJECT_DOT_WORKING : 'bg-idle';
  }
}

/** Per-session manager statuses of every project: project → session → status. */
export type SessionStatusMap = Record<string, Record<string, AgentRunStatus>>;

/**
 * Spec 155: sessions of a project run in parallel, so the project's status
 * is an aggregate of its sessions' — running if any session is running, else
 * waiting, else pending_approval; otherwise the most recent session event
 * (`last`, the status of the newest agent.status for the project) decides:
 * error red, idle grey. With one session this is the old one-status rule.
 */
export function aggregateProjectStatus(
  last: AgentRunStatus | undefined,
  sessions: Record<string, AgentRunStatus> | undefined,
): AgentRunStatus {
  const values = Object.values(sessions ?? {});
  for (const live of ['running', 'waiting', 'pending_approval'] as const) {
    if (values.includes(live)) return live;
  }
  if (last === 'running' || last === 'waiting' || last === 'pending_approval') {
    // The newest event said live, but every session we know of has settled
    // since (a stale project-level value): the sessions win.
    return values.length > 0 ? 'idle' : last;
  }
  return last ?? 'idle';
}

/**
 * The status of ONE session (what ChatView, its Stop button and the
 * Workbench pane show). Without a session id: the project aggregate.
 */
export function sessionStatusOf(
  projectId: string,
  sessionId: string | undefined,
  sessionStatuses: SessionStatusMap,
  projectStatuses: Record<string, AgentRunStatus>,
): AgentRunStatus {
  if (sessionId === undefined) return projectStatuses[projectId] ?? 'idle';
  return sessionStatuses[projectId]?.[sessionId] ?? 'idle';
}

/**
 * Status a surface should DISPLAY given the manager's status and whether a
 * worker is running (spec 102). A pinned dispatch runs zero management turns,
 * so the manager reads `idle` for the whole run; the header badge and the
 * session-list row glyph show `running` instead. The manager always wins
 * when it has something to say (running / waiting / pending_approval /
 * error / queued) — the worker signal only replaces the resting states, the
 * same precedence as the project dot, so a surfaced fault is never masked.
 *
 * Display-only: `AgentRunStatus` consumers that gate behaviour (composer
 * Stop/Queue, ChatTab run gating) keep reading the raw manager status.
 */
export function displayRunStatus(
  status: AgentRunStatus,
  workersRunning: boolean,
): AgentRunStatus {
  if (workersRunning && (status === 'idle' || status === 'new_session')) {
    return 'running';
  }
  return status;
}

/**
 * WS events after which a project's `sub_agents_running` may have changed:
 * every worker dispatch and terminal, a background job starting or ending,
 * plus manager status changes (a management Stop tears its workers down
 * without a worker event of its own).
 */
export const SUB_AGENTS_RUNNING_EVENTS = [
  'agent.status',
  'sub_agent.dispatched',
  'sub_agent.started',
  'sub_agent.completed',
  'sub_agent.continued',
  'sub_agent.error',
  'sub_agent.failed',
  'sub_agent.stopped',
  'sub_agent.turn_interrupted',
  // Background jobs count as work in flight (spec 147).
  'fanout.started',
  'fanout.task_update',
  'fanout.completed',
] as const;

export interface SubAgentsRunningSync {
  /** Refetch after an event. One request in flight per project; a burst
   *  while it runs collapses into one follow-up issued after it settles. */
  refresh: (projectId: string) => void;
  /** Register a run-status request made elsewhere (the hydration pass);
   *  hand its `sub_agents_running` to the returned function. */
  track: (projectId: string) => (running: boolean | undefined) => void;
}

/**
 * Keeps each project's worker flag in step with run-status, which stays the
 * single source of truth. Responses can come back out of order (hydration and
 * event refetches overlap, and the relay tunnel reorders), so a response
 * issued before one that was already applied is dropped. A missing field (an
 * older daemon) reads as false.
 */
export function createSubAgentsRunningSync(
  fetchFlag: (projectId: string) => Promise<boolean | undefined>,
  apply: (projectId: string, running: boolean) => void,
): SubAgentsRunningSync {
  const issued = new Map<string, number>();
  const applied = new Map<string, number>();
  const inFlight = new Set<string>();
  const queued = new Set<string>();

  function track(projectId: string) {
    const token = (issued.get(projectId) ?? 0) + 1;
    issued.set(projectId, token);
    return (running: boolean | undefined) => {
      if (token < (applied.get(projectId) ?? 0)) return;
      applied.set(projectId, token);
      apply(projectId, running === true);
    };
  }

  function refresh(projectId: string) {
    if (inFlight.has(projectId)) {
      queued.add(projectId);
      return;
    }
    inFlight.add(projectId);
    const settle = track(projectId);
    fetchFlag(projectId)
      .then(settle, () => {})
      .finally(() => {
        inFlight.delete(projectId);
        if (queued.delete(projectId)) refresh(projectId);
      });
  }

  return { refresh, track };
}

/**
 * Spec 222: the approvals the project dot counts, with the waits the daemon
 * reports on the Workbench feed rows added (a worker's permission or question
 * form, or Orbital's own approval). The live `approval.request` count alone
 * misses every wait that opened before this page loaded, so the dot read
 * "working" while a worker waited on the user. Per project, the larger of the
 * two counts (the same wait is in both). An open ASKS.md ask is not counted:
 * the dot never lit for one. Returns `pending` itself when nothing changes.
 */
export function approvalsWithFeedWaits(
  pending: Record<string, number>,
  rows: ReadonlyArray<{ project_id: string; status?: AgentRunStatus | string | null; needs_you?: SessionNeedsYou | null }>,
): Record<string, number> {
  const fromFeed: Record<string, number> = {};
  for (const r of rows) {
    const waits = r.status === 'pending_approval'
      || (!!r.needs_you && r.needs_you.kind !== 'ask');
    if (waits) fromFeed[r.project_id] = (fromFeed[r.project_id] ?? 0) + 1;
  }
  let out: Record<string, number> | null = null;
  for (const [pid, n] of Object.entries(fromFeed)) {
    if (n > (pending[pid] ?? 0)) {
      out ??= { ...pending };
      out[pid] = n;
    }
  }
  return out ?? pending;
}
