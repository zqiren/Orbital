// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { api } from '../config';
import type { SessionListEntry, WebSocketEvent } from '../types';
import { SUB_AGENTS_RUNNING_EVENTS } from '../utils/projectStatus';
import { noteSessionList } from './useFirstSend';
import { useWebSocket } from './useWebSocket';

// Per-project cache: avoids refetch when the user switches between projects
// and returns to one they've already loaded. Keyed by projectId.
const sessionsCache = new Map<string, SessionListEntry[]>();

// Every list on screen shows the same rows: a change made in one place (the
// sidebar, the New session page's Recent) is in all of them at once.
const listListeners = new Set<(projectId: string) => void>();
function publish(projectId: string, rows: SessionListEntry[]): void {
  sessionsCache.set(projectId, rows);
  listListeners.forEach((l) => l(projectId));
}
function patchRows(projectId: string, fn: (rows: SessionListEntry[]) => SessionListEntry[]): void {
  publish(projectId, fn(sessionsCache.get(projectId) ?? []));
}

/** The project's list as last loaded this visit, if it was. */
export function cachedSessions(projectId: string): SessionListEntry[] | undefined {
  return sessionsCache.get(projectId);
}

/** `signal`: aborted once nobody waits for this answer any more. */
async function loadSessions(projectId: string, signal: AbortSignal): Promise<SessionListEntry[]> {
  const resp = await api<{ sessions?: SessionListEntry[] } | SessionListEntry[]>(
    `/api/v2/projects/${encodeURIComponent(projectId)}/sessions`,
    { signal },
  );
  // The endpoint returns { project_id, sessions: [...] }. Unwrap it; also
  // tolerate a bare array defensively so a shape change can't crash a list
  // (sessions.filter) and blank the whole view.
  const data = Array.isArray(resp) ? resp : (resp?.sessions ?? []);
  // Too late: a newer request may already have published.
  if (signal.aborted) return data;
  publish(projectId, data);
  noteSessionList(data);
  return data;
}

// One list request at a time per project, shared by every caller. Three hook
// instances are mounted for the viewed project and a worker turn yields up to
// three events; a large project's list is hundreds of KB, so each of them
// asking on its own meant several full downloads per turn.
interface ListRequest {
  rows: Promise<SessionListEntry[]>;
  /** The WS event it was started for, if one was. */
  event?: WebSocketEvent;
  /** The single request that follows it, once someone asked for one. */
  trailing?: { rows: Promise<SessionListEntry[]>; start: () => void };
}
const listRequests = new Map<string, ListRequest>();
/** How long a request may run before it is given up. `api()` has no timeout,
 *  and one lost with its connection would hold the project's place forever.
 *  Well past a slow answer: under 1 s on a loaded machine, plus the relay. */
export const SESSION_LIST_TIMEOUT_MS = 30_000;

function startRequest(projectId: string, event?: WebSocketEvent): Promise<SessionListEntry[]> {
  const abort = new AbortController();
  let timer: ReturnType<typeof setTimeout> | undefined;
  const rows = new Promise<SessionListEntry[]>((resolve, reject) => {
    timer = setTimeout(() => {
      reject(new Error('Listing sessions timed out'));
      abort.abort(); // frees its connection
    }, SESSION_LIST_TIMEOUT_MS);
    loadSessions(projectId, abort.signal).then(resolve, reject);
  });
  const req: ListRequest = { rows, event };
  listRequests.set(projectId, req);
  // Attached before any caller's own `then`, so whoever acts on the answer
  // already finds the trailing request in place of this one.
  const done = () => {
    clearTimeout(timer);
    listRequests.delete(projectId);
    req.trailing?.start();
  };
  req.rows.then(done, done);
  return req.rows;
}

/** Read a project's session list (and keep it for the next mount). Joins a
 *  request already under way: the trailing one if the list is known to have
 *  changed since the running one started, else the running one. */
export function fetchSessions(projectId: string): Promise<SessionListEntry[]> {
  const req = listRequests.get(projectId);
  return req ? (req.trailing ?? req).rows : startRequest(projectId);
}

/** The list as it is after a change: never answered by a request that was
 *  already running, whose response can predate the change. `event`: the WS
 *  event that told of it; every hook instance hears the same one, and they
 *  share the request the first of them started for it. */
function fetchSessionsAfterChange(projectId: string, event?: WebSocketEvent): Promise<SessionListEntry[]> {
  const req = listRequests.get(projectId);
  if (!req) return startRequest(projectId, event);
  if (event && req.event === event) return req.rows;
  if (!req.trailing) {
    let start!: () => void;
    const rows = new Promise<SessionListEntry[]>((resolve) => {
      start = () => resolve(startRequest(projectId));
    });
    req.trailing = { rows, start };
  }
  return req.trailing.rows;
}

// Optimistic rows (2026-12-02). A session the user just started from the
// project page is open before the daemon lists it: a send to a worker is not
// listed until the worker has started (seconds), so the open chat had no row
// and no selection in the column meanwhile. The opener registers a row here;
// every hook instance of that project shows it after the listed rows' own
// order, until a listing carries the same session_id (the listed row then
// replaces it: never both) or it has waited too long (the send failed and
// the session never came to exist).
interface OptimisticRow { entry: SessionListEntry; addedAt: number }
const optimisticRows = new Map<string, OptimisticRow[]>();
const optimisticListeners = new Set<() => void>();
/** How long a row no listing has confirmed may stay. */
export const OPTIMISTIC_SESSION_TTL_MS = 60_000;

function notifyOptimistic(): void {
  optimisticListeners.forEach((l) => l());
}

/** Show `entry` in `projectId`'s session list until the daemon lists it. */
export function addOptimisticSession(projectId: string, entry: SessionListEntry): void {
  const rows = (optimisticRows.get(projectId) ?? []).filter((r) => r.entry.session_id !== entry.session_id);
  optimisticRows.set(projectId, [...rows, { entry, addedAt: Date.now() }]);
  notifyOptimistic();
}

function dropOptimisticSession(projectId: string, sessionId: string): void {
  const rows = optimisticRows.get(projectId);
  if (!rows || !rows.some((r) => r.entry.session_id === sessionId)) return;
  optimisticRows.set(projectId, rows.filter((r) => r.entry.session_id !== sessionId));
  notifyOptimistic();
}

/** A listing landed: drop the rows it now carries, and the ones that waited
 *  past the limit without ever being listed. */
function settleOptimisticSessions(projectId: string, listed: SessionListEntry[]): void {
  const rows = optimisticRows.get(projectId);
  if (!rows || rows.length === 0) return;
  const ids = new Set(listed.map((x) => x.session_id));
  const now = Date.now();
  const kept = rows.filter((r) => !ids.has(r.entry.session_id) && now - r.addedAt < OPTIMISTIC_SESSION_TTL_MS);
  if (kept.length === rows.length) return;
  optimisticRows.set(projectId, kept);
  notifyOptimistic();
}

/** Test seam. */
export function __resetOptimisticSessions(): void {
  optimisticRows.clear();
  notifyOptimistic();
}

const sessionPath = (projectId: string, sessionId: string) =>
  `/api/v2/agents/${encodeURIComponent(projectId)}/sessions/${encodeURIComponent(sessionId)}`;

/** Show a change to one row now, then PATCH it; a failure refetches the
 *  daemon's own state (never undone locally) and rejects. */
async function patchSession(
  projectId: string, sessionId: string, shown: Partial<SessionListEntry>, body: object = shown,
): Promise<void> {
  patchRows(projectId, (rows) => rows.map((s) => (s.session_id === sessionId ? { ...s, ...shown } : s)));
  try {
    await api(sessionPath(projectId, sessionId), { method: 'PATCH', body: JSON.stringify(body) });
  } catch (e) {
    fetchSessionsAfterChange(projectId).catch(() => { /* the next listing decides */ });
    throw e;
  }
}

function dropRow(projectId: string, sessionId: string): void {
  dropOptimisticSession(projectId, sessionId);
  patchRows(projectId, (rows) => rows.filter((s) => s.session_id !== sessionId));
}

/**
 * What a session row's menu does, for a session of any project. `useSessions`
 * binds these to its project; the New session page's Recent, whose rows come
 * from several, calls them directly.
 */
export const sessionOps = {
  /** Display label only. Resolves to the new name. */
  async rename(projectId: string, sessionId: string, name: string): Promise<string> {
    const trimmed = name.trim();
    if (!trimmed) throw new Error('name must not be empty');
    await patchSession(projectId, sessionId, { name: trimmed });
    return trimmed;
  },
  /** Pin/unpin to the top of the project's list (spec 067). */
  async pin(projectId: string, sessionId: string, pinned: boolean): Promise<boolean> {
    await patchSession(projectId, sessionId, { pinned });
    return pinned;
  },
  /** Removes the JSONL on disk; the row leaves on success. Rejects on failure
   *  (409 for a running session), the lists untouched. `removeWorktree`: the
   *  user ticked "Also delete this worktree" (the daemon removes the session's
   *  Orbital-made worktree even with unfinished work). */
  async remove(projectId: string, sessionId: string, opts?: { removeWorktree?: boolean }): Promise<void> {
    const query = opts?.removeWorktree ? '?remove_worktree=true' : '';
    await api(`${sessionPath(projectId, sessionId)}${query}`, { method: 'DELETE' });
    dropRow(projectId, sessionId);
  },
  /** Spec 180: move to another project (the id does not change). The row
   *  leaves on success; rejects (lists untouched) on failure. `minMs`:
   *  resolve no sooner, so the row's fold-out plays to its end. */
  async move(
    projectId: string, sessionId: string, toProjectId: string, minMs = 0,
  ): Promise<{ project_id: string; session_id: string }> {
    const [res] = await Promise.all([
      api<{ project_id?: string; session_id?: string }>(
        `${sessionPath(projectId, sessionId)}/move`,
        { method: 'POST', body: JSON.stringify({ to_project_id: toProjectId }) },
      ),
      new Promise((r) => setTimeout(r, minMs)),
    ]);
    dropRow(projectId, sessionId);
    return { project_id: res?.project_id || toProjectId, session_id: res?.session_id || sessionId };
  },
};

/**
 * One listed session of each `(project, session)` asked for, from the
 * projects' lists as every other list shows them. Reads a project's list on
 * mount, and again when a session asked for is not in it (it is newer).
 */
export function useListedSessions(
  wanted: ReadonlyArray<{ projectId: string; sessionId: string }>,
): (projectId: string, sessionId: string) => SessionListEntry | undefined {
  const [, bump] = useState(0);
  useEffect(() => {
    const onChange = () => bump((n) => n + 1);
    listListeners.add(onChange);
    return () => { listListeners.delete(onChange); };
  }, []);
  const readRef = useRef(new Set<string>());
  const find = (projectId: string, sessionId: string) =>
    sessionsCache.get(projectId)?.find((s) => s.session_id === sessionId);
  const key = wanted.map((w) => `${w.projectId}\u0000${w.sessionId}`).join('\n');
  useEffect(() => {
    const ask = new Set<string>();
    for (const { projectId, sessionId } of wanted) {
      const row = `${projectId}\u0000${sessionId}`;
      if (!readRef.current.has(projectId) || (!find(projectId, sessionId) && !readRef.current.has(row))) ask.add(projectId);
      readRef.current.add(row);
    }
    for (const id of ask) {
      // Read before and still without the session: it is newer than that list.
      const read = readRef.current.has(id) ? fetchSessionsAfterChange : fetchSessions;
      readRef.current.add(id);
      read(id).catch(() => { /* the row keeps no menu */ });
    }
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps
  return find;
}

// WS events that can change the session list's shape or a row's status.
// `agent.status` covers every runtime transition of a session that has a
// handle; the two `chat.pending_*` events cover a running session's queued
// message dispatching or being recalled. The `sub_agent.*` lifecycle events (shared with the project dot's sync,
// SUB_AGENTS_RUNNING_EVENTS) cover a pinned worker run: it runs zero
// management turns, so no agent.status ever fires for it — neither when its
// first message creates the session (spec 106) nor when its `worker_running`
// flag flips (spec 102). `chat.sub_agent_message` is deliberately NOT here:
// one fires per worker text chunk.
const SESSION_LIST_EVENTS: ReadonlyArray<WebSocketEvent['type']> = [
  ...SUB_AGENTS_RUNNING_EVENTS,
  'chat.pending_dispatched',
  'chat.pending_cancelled',
  // Spec 154: a reply checked on another device (or an ask closed) changes
  // a row's `checked_reply_at`, which the unread dot reads.
  'workbench.changed',
  // Spec 222: a worker starting or ending a wait on the user (permission,
  // question, connector write) and a worker turn starting or ending —
  // `needs_you` / `turn_started_at` / `plan`. Sent only on a change.
  'sub_agent.status',
];

// useSessions
//
// Fetches the per-project session list (GET /api/v2/projects/{pid}/sessions)
// and exposes each entry — including the persistent `last_terminal_event`
// and `last_activity_at` fields — to the UI. Consumers render durable
// per-session indicators (warning glyph for errors, etc.) that survive WS
// disconnects and page reloads, since the backend stores these fields outside
// of WS event flow.
//
// The hook maintains a per-project in-memory cache so switching between
// projects does not trigger an unnecessary blank-loading state (the cached
// data is shown immediately while a background refresh occurs).
//
// WS subscription: any `agent.status`, `chat.pending_*` or `sub_agent.*`
// lifecycle event for this project triggers a (coalesced) refresh — see
// SESSION_LIST_EVENTS. This keeps the list live without polling.
//
// Phase 1B's SessionSidebar / SessionListItem are the primary consumers.
export function useSessions(projectId: string | null) {
  const [sessions, setSessions] = useState<SessionListEntry[]>(() => {
    if (projectId) return sessionsCache.get(projectId) ?? [];
    return [];
  });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // The project whose list has answered (or failed) since this hook asked:
  // until then `sessions` may be the cached list of an earlier visit.
  const [settledFor, setSettledFor] = useState<string | null>(null);
  const ws = useWebSocket();
  // Re-render when an optimistic row is added or settled.
  const [optimisticVersion, setOptimisticVersion] = useState(0);
  useEffect(() => {
    const onChange = () => setOptimisticVersion((n) => n + 1);
    optimisticListeners.add(onChange);
    return () => { optimisticListeners.delete(onChange); };
  }, []);

  // A change published by any list of this project shows here at once.
  useEffect(() => {
    if (!projectId) return;
    const onChange = (id: string) => {
      if (id === projectId) setSessions(sessionsCache.get(projectId) ?? []);
    };
    listListeners.add(onChange);
    return () => { listListeners.delete(onChange); };
  }, [projectId]);

  // The project selected now, for an answer that lands after a switch.
  const projectIdRef = useRef(projectId);
  projectIdRef.current = projectId;
  // The hook's newest ask: `loading` and `error` are about that one.
  const askRef = useRef(0);

  // Wait for a list request and keep this instance's state about it. The rows
  // themselves arrive through `publish`, for the project selected by then.
  const track = useCallback(async (id: string, request: Promise<SessionListEntry[]>) => {
    const ask = ++askRef.current;
    setLoading(true);
    setError(null);
    try {
      const data = await request;
      settleOptimisticSessions(id, data);
      return data;
    } catch (e) {
      if (askRef.current === ask) setError(e instanceof Error ? e.message : 'Failed to list sessions');
      return [];
    } finally {
      if (askRef.current === ask) setLoading(false);
      if (projectIdRef.current === id) setSettledFor(id);
    }
  }, []);

  // The explicit refresh: always answered by a request started after the call.
  const refresh = useCallback(async () => {
    if (!projectId) {
      setSessions([]);
      return [];
    }
    return track(projectId, fetchSessionsAfterChange(projectId));
  }, [projectId, track]);

  // On projectId change: load from cache immediately (no blank flash), then
  // kick off a background refresh.
  useEffect(() => {
    if (!projectId) {
      setSessions([]);
      return;
    }
    const cached = sessionsCache.get(projectId);
    if (cached) {
      setSessions(cached);
    }
    void track(projectId, fetchSessions(projectId));
  }, [projectId, track]);

  // WS subscription: refresh session list when agent status transitions for
  // this project. agent.status covers: new_session, idle, running, waiting,
  // stopped, error, pending_approval — all the events that can change the
  // session list shape or a session's status field.
  //
  // The two chat.pending_* events change a row's last-user fields when a
  // queued message dispatches or is recalled without an agent.status.
  // (Spec 155 removed the spec-081 `queued` row: sessions no longer wait for
  // each other.)
  //
  // The sub_agent.* lifecycle events (spec 106 / 102) are the other case: a
  // pinned worker send persists the session and runs the worker with no
  // management turn at all, so the only events it ever emits are the
  // worker's own. A session whose FIRST message is a pinned send would
  // otherwise never be listed until some unrelated agent.status refetched —
  // and a running worker's row glyph (`worker_running`) would never flip.
  //
  // Events are coalesced per project (spec 106 Q1 / 102 step 8), across every
  // mounted instance: one arriving while a request runs brings exactly one
  // trailing request.
  useEffect(() => {
    if (!projectId) return;
    const handler = (event: WebSocketEvent) => {
      if (!SESSION_LIST_EVENTS.includes(event.type)) return;
      // Every one of these events carries project_id; ignore other projects'.
      if ((event as { project_id?: string }).project_id !== projectId) return;
      void track(projectId, fetchSessionsAfterChange(projectId, event));
    };
    for (const type of SESSION_LIST_EVENTS) ws.on(type, handler);
    return () => {
      for (const type of SESSION_LIST_EVENTS) ws.off(type, handler);
    };
  }, [projectId, track, ws]);

  // The row's actions (sessionOps), bound to this project.
  const mustHave = useCallback((): string => {
    if (!projectId) throw new Error('No project selected');
    return projectId;
  }, [projectId]);
  const renameSession = useCallback(
    async (sessionId: string, name: string) => sessionOps.rename(mustHave(), sessionId, name), [mustHave]);
  const pinSession = useCallback(
    async (sessionId: string, pinned: boolean) => sessionOps.pin(mustHave(), sessionId, pinned), [mustHave]);
  const deleteSession = useCallback(
    async (sessionId: string, opts?: { removeWorktree?: boolean }) => sessionOps.remove(mustHave(), sessionId, opts),
    [mustHave]);
  const moveSession = useCallback(
    async (sessionId: string, toProjectId: string, minMs = 0) =>
      sessionOps.move(mustHave(), sessionId, toProjectId, minMs),
    [mustHave]);

  // Pin the session to a sub-agent (spec 074): the composer's "Talking to"
  // dropdown. `slug` pins/retargets; `null` unpins (explicit null in the
  // PATCH body — the backend treats absence as "leave untouched"). Same
  // optimistic shape as a rename.
  // Spec 212: `accountId` (an agent with two or more accounts) rides the
  // same PATCH, valid only with a non-null pin.
  const pinAgent = useCallback(
    async (sessionId: string, slug: string | null, accountId?: string): Promise<string | null> => {
      await patchSession(mustHave(), sessionId, { pinned_target: slug },
        slug !== null && accountId !== undefined
          ? { pinned_target: slug, account_id: accountId }
          : { pinned_target: slug });
      return slug;
    },
    [mustHave],
  );

  // The listed rows plus the optimistic ones no listing carries yet.
  const shown = useMemo(() => {
    const extra = projectId ? optimisticRows.get(projectId) : undefined;
    if (!extra || extra.length === 0) return sessions;
    const ids = new Set(sessions.map((x) => x.session_id));
    const missing = extra.filter((r) => !ids.has(r.entry.session_id)).map((r) => r.entry);
    return missing.length === 0 ? sessions : [...sessions, ...missing];
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, sessions, optimisticVersion]);

  return { sessions: shown, settled: projectId !== null && settledFor === projectId, loading, error, refresh, renameSession, pinSession, pinAgent, deleteSession, moveSession };
}

// Alias for consumers that prefer the more explicit name.
export const useSessionList = useSessions;
