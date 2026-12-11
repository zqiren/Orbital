// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 213: which chat path spans are links. A span shaped like a path is
 * drawn as a link only after the daemon confirms a click would open a file
 * (`POST /projects/{id}/files/check-paths`); until then, and when the answer
 * is `none`, it is plain code.
 *
 * A plain module (no React): `MarkdownContent` reads it through
 * `useSyncExternalStore`. Requests are queued and sent as one call per
 * project + files session after `BATCH_WINDOW_MS`, at most
 * `MAX_PATHS_PER_CALL` paths each; asking again for a key that is queued, in
 * flight or answered costs nothing, so a span re-rendered on every streamed
 * token stays one request.
 *
 * `exact` / `unique` / `ambiguous` last the page's lifetime (a file that
 * goes away later is caught on click: the opener toasts and `drop`s it).
 * `none` lasts `NONE_TTL_MS` and is dropped early for a project when one of
 * its turns ends or a file may have changed: an agent often names a file a
 * moment before writing it.
 */

import { api } from '../config';
import type { WebSocketEvent } from '../types';

export type PathCheckStatus = 'exact' | 'unique' | 'ambiguous' | 'none';

export interface PathCheckAnswer {
  status: PathCheckStatus;
  /** Workspace-relative files the path stands for, in the daemon's order. */
  matches: string[];
}

export type CheckPathsSend = (
  projectId: string,
  filesSession: string | undefined,
  paths: string[],
) => Promise<Record<string, PathCheckAnswer>>;

export const BATCH_WINDOW_MS = 50;
export const MAX_PATHS_PER_CALL = 200;
export const NONE_TTL_MS = 30_000;

const NONE: PathCheckAnswer = { status: 'none', matches: [] };
const STATUSES = new Set<PathCheckStatus>(['exact', 'unique', 'ambiguous', 'none']);

/** `projectId | filesSession | relativePath` (the session part empty outside a worktree session). */
export function pathCheckKey(projectId: string, filesSession: string | undefined, path: string): string {
  return `${projectId}|${filesSession ?? ''}|${path}`;
}

function parseKey(key: string): { projectId: string; filesSession: string | undefined; path: string } {
  const a = key.indexOf('|');
  const b = key.indexOf('|', a + 1);
  const session = key.slice(a + 1, b);
  return { projectId: key.slice(0, a), filesSession: session || undefined, path: key.slice(b + 1) };
}

function wellFormed(answer: unknown): answer is PathCheckAnswer {
  const a = answer as PathCheckAnswer | null | undefined;
  return !!a && STATUSES.has(a.status) && Array.isArray(a.matches)
    && a.matches.every((m) => typeof m === 'string');
}

async function sendCheckPaths(
  projectId: string,
  filesSession: string | undefined,
  paths: string[],
): Promise<Record<string, PathCheckAnswer>> {
  const data = await api<{ results?: Record<string, PathCheckAnswer> }>(
    `/api/v2/projects/${encodeURIComponent(projectId)}/files/check-paths`,
    { method: 'POST', body: JSON.stringify({ paths, session_id: filesSession ?? null }) },
  );
  return data?.results ?? {};
}

export interface PathCheckStore {
  get(key: string): PathCheckAnswer | undefined;
  request(key: string): void;
  subscribe(listener: () => void): () => void;
  /** Forget one answer (the file is gone since it was checked). */
  drop(key: string): void;
  /** Forget a project's `none` answers (a turn ended, a file may have changed). */
  invalidateProject(projectId: string): void;
}

export function createPathCheckStore(
  send: CheckPathsSend = sendCheckPaths,
  now: () => number = Date.now,
): PathCheckStore {
  const answers = new Map<string, { answer: PathCheckAnswer; at: number }>();
  const queued = new Set<string>();
  /** In-flight key → its project's generation when it was sent. */
  const inFlight = new Map<string, number>();
  /** Project → bumped on every invalidation; a `none` sent before it is stale. */
  const generation = new Map<string, number>();
  const listeners = new Set<() => void>();
  let timer: ReturnType<typeof setTimeout> | null = null;

  const notify = () => {
    for (const listener of [...listeners]) listener();
  };

  function get(key: string): PathCheckAnswer | undefined {
    const entry = answers.get(key);
    if (!entry) return undefined;
    if (entry.answer.status === 'none' && now() - entry.at >= NONE_TTL_MS) return undefined;
    return entry.answer;
  }

  function request(key: string): void {
    if (get(key) || queued.has(key) || inFlight.has(key)) return;
    queued.add(key);
    if (timer === null) timer = setTimeout(flush, BATCH_WINDOW_MS);
  }

  function flush(): void {
    timer = null;
    const groups = new Map<string, { projectId: string; filesSession: string | undefined; paths: string[] }>();
    for (const key of queued) {
      const { projectId, filesSession, path } = parseKey(key);
      const group = pathCheckKey(projectId, filesSession, '');
      if (!groups.has(group)) groups.set(group, { projectId, filesSession, paths: [] });
      groups.get(group)!.paths.push(path);
    }
    queued.clear();
    for (const { projectId, filesSession, paths } of groups.values()) {
      for (let i = 0; i < paths.length; i += MAX_PATHS_PER_CALL) {
        void sendChunk(projectId, filesSession, paths.slice(i, i + MAX_PATHS_PER_CALL));
      }
    }
  }

  async function sendChunk(projectId: string, filesSession: string | undefined, paths: string[]) {
    const sentAt = generation.get(projectId) ?? 0;
    const keys = paths.map((p) => pathCheckKey(projectId, filesSession, p));
    for (const key of keys) inFlight.set(key, sentAt);
    let results: Record<string, PathCheckAnswer> | null = null;
    try {
      results = await send(projectId, filesSession, paths);
    } catch {
      // An older daemon without the route, or the network: no link, and
      // asked again once the `none` expires.
      results = null;
    }
    const at = now();
    const stale = (generation.get(projectId) ?? 0) !== sentAt;
    const retry: string[] = [];
    paths.forEach((path, i) => {
      const key = keys[i];
      inFlight.delete(key);
      const raw = results?.[path];
      const answer = wellFormed(raw) ? raw : NONE;
      // The project changed while this was out: a `none` may already be wrong.
      if (answer.status === 'none' && stale) {
        retry.push(key);
        return;
      }
      answers.set(key, { answer, at });
    });
    for (const key of retry) request(key);
    notify();
  }

  function subscribe(listener: () => void): () => void {
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  }

  function drop(key: string): void {
    if (answers.delete(key)) notify();
  }

  function invalidateProject(projectId: string): void {
    generation.set(projectId, (generation.get(projectId) ?? 0) + 1);
    const prefix = `${projectId}|`;
    let changed = false;
    for (const [key, entry] of answers) {
      if (entry.answer.status === 'none' && key.startsWith(prefix)) {
        answers.delete(key);
        changed = true;
      }
    }
    if (changed) notify();
  }

  return { get, request, subscribe, drop, invalidateProject };
}

/** The page's one store. */
export const pathCheckStore = createPathCheckStore();

type WsListen = (type: WebSocketEvent['type'], fn: (event: WebSocketEvent) => void) => void;

/**
 * Drop a project's `none` answers on the events the Files panel refreshes on
 * (FilesView): a tool result, a sub-agent's output, or a run status change
 * (a turn ending). Returns the unsubscribe. Mounted once, in App.
 */
export function listenForPathCheckInvalidation(
  on: WsListen,
  off: WsListen,
  store: Pick<PathCheckStore, 'invalidateProject'> = pathCheckStore,
): () => void {
  const projectOf = (event: WebSocketEvent) => (event as { project_id?: unknown }).project_id;
  const onActivity = (event: WebSocketEvent) => {
    const projectId = projectOf(event);
    if (typeof projectId === 'string' && (event as { category?: string }).category === 'tool_result') {
      store.invalidateProject(projectId);
    }
  };
  const onProjectEvent = (event: WebSocketEvent) => {
    const projectId = projectOf(event);
    if (typeof projectId === 'string') store.invalidateProject(projectId);
  };
  const subscriptions: Array<[WebSocketEvent['type'], (event: WebSocketEvent) => void]> = [
    ['agent.activity', onActivity],
    ['chat.sub_agent_message', onProjectEvent],
    ['agent.status', onProjectEvent],
  ];
  for (const [type, fn] of subscriptions) on(type, fn);
  return () => {
    for (const [type, fn] of subscriptions) off(type, fn);
  };
}
