// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { api } from '../config';
import type { SessionListEntry, WebSocketEvent } from '../types';
import { SUB_AGENTS_RUNNING_EVENTS } from '../utils/projectStatus';
import { useWebSocket } from './useWebSocket';

// Per-project cache: avoids refetch when the user switches between projects
// and returns to one they've already loaded. Keyed by projectId.
const sessionsCache = new Map<string, SessionListEntry[]>();

/** The project's list as last loaded this visit, if it was. */
export function cachedSessions(projectId: string): SessionListEntry[] | undefined {
  return sessionsCache.get(projectId);
}

/** Read a project's session list (and keep it for the next mount). */
export async function fetchSessions(projectId: string): Promise<SessionListEntry[]> {
  const resp = await api<{ sessions?: SessionListEntry[] } | SessionListEntry[]>(
    `/api/v2/projects/${encodeURIComponent(projectId)}/sessions`,
  );
  // The endpoint returns { project_id, sessions: [...] }. Unwrap it; also
  // tolerate a bare array defensively so a shape change can't crash a list
  // (sessions.filter) and blank the whole view.
  const data = Array.isArray(resp) ? resp : (resp?.sessions ?? []);
  sessionsCache.set(projectId, data);
  return data;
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

  // Keep a stable ref to the latest projectId for use in WS handler.
  const projectIdRef = useRef(projectId);
  projectIdRef.current = projectId;
  // Coalescing state for WS-triggered refreshes (spec 106 Q1 / 102 step 8):
  // one list request in flight per hook instance; a burst of events while it
  // runs collapses into exactly one trailing refetch. A pinned turn yields up
  // to three events (dispatched, started, completed) and three hook
  // instances are mounted per project — without this a large project would
  // issue nine full list scans per worker turn.
  const wsInFlightRef = useRef(false);
  const wsQueuedRef = useRef(false);

  const refresh = useCallback(async () => {
    if (!projectId) {
      setSessions([]);
      return [];
    }
    setLoading(true);
    setError(null);
    try {
      const data = await fetchSessions(projectId);
      setSessions(data);
      settleOptimisticSessions(projectId, data);
      return data;
    } catch (e) {
      const msg = e instanceof Error ? e.message : 'Failed to list sessions';
      setError(msg);
      return [];
    } finally {
      setLoading(false);
      setSettledFor(projectId);
    }
  }, [projectId]);

  // Always the latest `refresh` (it is rebound per projectId) so a trailing
  // coalesced refetch that fires after a project switch fetches the project
  // now selected, never the one the burst started under.
  const refreshRef = useRef(refresh);
  refreshRef.current = refresh;

  // The WS-triggered refresh. The explicit `refresh()` returned to callers is
  // NOT routed through this: the rename/pin/delete revert paths rely on an
  // immediate authoritative fetch.
  const coalescedRefresh = useCallback(() => {
    const run = () => {
      wsInFlightRef.current = true;
      void refreshRef.current().finally(() => {
        wsInFlightRef.current = false;
        if (wsQueuedRef.current) {
          wsQueuedRef.current = false;
          if (projectIdRef.current) run();
        }
      });
    };
    if (wsInFlightRef.current) {
      wsQueuedRef.current = true;
      return;
    }
    run();
  }, []);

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
    void refresh();
  }, [projectId, refresh]);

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
  useEffect(() => {
    if (!projectId) return;
    const handler = (event: WebSocketEvent) => {
      if (!SESSION_LIST_EVENTS.includes(event.type)) return;
      // Every one of these events carries project_id; ignore other projects'.
      if ((event as { project_id?: string }).project_id !== projectIdRef.current) return;
      coalescedRefresh();
    };
    for (const type of SESSION_LIST_EVENTS) ws.on(type, handler);
    return () => {
      for (const type of SESSION_LIST_EVENTS) ws.off(type, handler);
    };
  }, [projectId, coalescedRefresh, ws]);

  // Rename a session (display label only). Optimistically updates the local
  // list + cache so the new name shows immediately, then PATCHes the backend.
  // Resolves to the new name; rejects (and reverts) on API failure.
  const renameSession = useCallback(
    async (sessionId: string, name: string): Promise<string> => {
      if (!projectId) throw new Error('No project selected');
      const trimmed = name.trim();
      if (!trimmed) throw new Error('name must not be empty');
      // Optimistic update.
      setSessions((prev) => {
        const next = prev.map((s) =>
          s.session_id === sessionId ? { ...s, name: trimmed } : s,
        );
        sessionsCache.set(projectId, next);
        return next;
      });
      try {
        await api(
          `/api/v2/agents/${encodeURIComponent(projectId)}/sessions/${encodeURIComponent(sessionId)}`,
          {
            method: 'PATCH',
            body: JSON.stringify({ name: trimmed }),
          },
        );
        return trimmed;
      } catch (e) {
        // Revert by refetching authoritative state.
        void refresh();
        throw e;
      }
    },
    [projectId, refresh],
  );

  // Pin/unpin a session to the top of the sidebar (spec 067). Same optimistic
  // shape as renameSession — the row jumps immediately, then the PATCH lands;
  // a failure reverts by refetching authoritative state rather than trying to
  // undo locally, so the list can never disagree with the file on disk.
  const pinSession = useCallback(
    async (sessionId: string, pinned: boolean): Promise<boolean> => {
      if (!projectId) throw new Error('No project selected');
      setSessions((prev) => {
        const next = prev.map((s) =>
          s.session_id === sessionId ? { ...s, pinned } : s,
        );
        sessionsCache.set(projectId, next);
        return next;
      });
      try {
        await api(
          `/api/v2/agents/${encodeURIComponent(projectId)}/sessions/${encodeURIComponent(sessionId)}`,
          {
            method: 'PATCH',
            body: JSON.stringify({ pinned }),
          },
        );
        return pinned;
      } catch (e) {
        void refresh();
        throw e;
      }
    },
    [projectId, refresh],
  );

  // Pin the session to a sub-agent (spec 074): the composer's "Talking to"
  // dropdown. `slug` pins/retargets; `null` unpins (explicit null in the
  // PATCH body — the backend treats absence as "leave untouched"). Same
  // optimistic shape as pinSession; a failure refetches authoritative state.
  const pinAgent = useCallback(
    // Spec 212: `accountId` (an agent with two or more accounts) rides the
    // same PATCH, valid only with a non-null pin.
    async (sessionId: string, slug: string | null, accountId?: string): Promise<string | null> => {
      if (!projectId) throw new Error('No project selected');
      setSessions((prev) => {
        const next = prev.map((s) =>
          s.session_id === sessionId ? { ...s, pinned_target: slug } : s,
        );
        sessionsCache.set(projectId, next);
        return next;
      });
      try {
        await api(
          `/api/v2/agents/${encodeURIComponent(projectId)}/sessions/${encodeURIComponent(sessionId)}`,
          {
            method: 'PATCH',
            body: JSON.stringify(slug !== null && accountId !== undefined
              ? { pinned_target: slug, account_id: accountId }
              : { pinned_target: slug }),
          },
        );
        return slug;
      } catch (e) {
        void refresh();
        throw e;
      }
    },
    [projectId, refresh],
  );

  // Delete a session (removes its JSONL on disk). Removes the row from the
  // local list + cache on success. Rejects on failure (e.g. 409 for a running
  // session) so the caller can surface an error without mutating the list.
  // `removeWorktree`: the user ticked "Also delete this worktree" (the daemon
  // removes the session's Orbital-made worktree even with unfinished work).
  const deleteSession = useCallback(
    async (sessionId: string, opts?: { removeWorktree?: boolean }): Promise<void> => {
      if (!projectId) throw new Error('No project selected');
      const query = opts?.removeWorktree ? '?remove_worktree=true' : '';
      await api(
        `/api/v2/agents/${encodeURIComponent(projectId)}/sessions/${encodeURIComponent(sessionId)}${query}`,
        { method: 'DELETE' },
      );
      dropOptimisticSession(projectId, sessionId);
      setSessions((prev) => {
        const next = prev.filter((s) => s.session_id !== sessionId);
        sessionsCache.set(projectId, next);
        return next;
      });
    },
    [projectId],
  );

  // Spec 180: move a session to another project (its id does not change).
  // The row leaves this list on success; rejects (list untouched) on failure.
  // `minMs`: resolve no sooner, so the row's fold-out plays to its end.
  const moveSession = useCallback(
    async (sessionId: string, toProjectId: string, minMs = 0): Promise<{ project_id: string; session_id: string }> => {
      if (!projectId) throw new Error('No project selected');
      const [res] = await Promise.all([
        api<{ project_id?: string; session_id?: string }>(
          `/api/v2/agents/${encodeURIComponent(projectId)}/sessions/${encodeURIComponent(sessionId)}/move`,
          { method: 'POST', body: JSON.stringify({ to_project_id: toProjectId }) },
        ),
        new Promise((r) => setTimeout(r, minMs)),
      ]);
      dropOptimisticSession(projectId, sessionId);
      setSessions((prev) => {
        const next = prev.filter((s) => s.session_id !== sessionId);
        sessionsCache.set(projectId, next);
        return next;
      });
      return { project_id: res?.project_id || toProjectId, session_id: res?.session_id || sessionId };
    },
    [projectId],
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
