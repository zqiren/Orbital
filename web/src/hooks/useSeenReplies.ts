// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * useSeenReplies — which reply the user has checked, per session (spec 108,
 * moved into the daemon by spec 154 §5.1).
 *
 * The daemon keeps one checked store for every device (`checked.json`); each
 * session-list and Workbench row carries its `checked_reply_at`. Checking a
 * reply (its end was in view, or ✓ on a Workbench card) POSTs
 * `/api/v2/workbench/checked`, and the daemon broadcasts `workbench.changed`
 * so the other device updates.
 *
 * Between the POST and the refetch that carries the new time, this module
 * holds an optimistic mark per (project, session key) so the dot and the card
 * leave at once. The effective checked time is the later of the row's and the
 * mark. A failed POST drops the mark again.
 *
 * Mark as unread (#207): a flag in the same store (`POST
 * /api/v2/workbench/unread`), carried on each row as `marked_unread`. A check
 * clears it (`markChecked(..., unmark = true)`, which POSTs even when the
 * reply time is already checked here). The flag is held locally too, for
 * FLAG_HOLD_MS — long enough for the refetch the daemon's broadcast causes —
 * after which the row's own value stands again (another device may have
 * changed it since).
 *
 * Reading (spec 228): where the user stopped in a reply they left halfway
 * (`POST /api/v2/workbench/reading`, carried on each row as `reading`). Held
 * locally like the flag, so going straight back lands in the right place. An
 * older daemon answers 404: the hold drops and the row keeps its full dot.
 *
 * Retired (spec 154): the per-device map in
 * `localStorage['orbital:seenReplies:<pid>']`. It is no longer read or
 * written, and it is left in place, so a downgrade finds its old state.
 */

import { useCallback, useSyncExternalStore } from 'react';
import { api } from '../config';
import type { SessionListEntry, SessionReading } from '../types';
import { seenKey } from '../utils/sessionUnread';
import { laterOf } from '../utils/waitingOnYou';

/** The retired spec-108 key (kept for reference and the downgrade test). */
export function seenRepliesStorageKey(projectId: string): string {
  return `orbital:seenReplies:${projectId}`;
}

type Marks = ReadonlyMap<string, string>;
let marks: Marks = new Map();
const listeners = new Set<() => void>();

/** A local marked-unread flag: its value and when it was set (ms). */
export interface UnreadFlag {
  value: boolean;
  at: number;
}
export type UnreadFlags = ReadonlyMap<string, UnreadFlag>;
let flags: UnreadFlags = new Map();

/** A local reading position: null = cleared by a check. */
interface ReadingHold {
  value: SessionReading | null;
  at: number;
}
export type ReadingHolds = ReadonlyMap<string, ReadingHold>;
let readings: ReadingHolds = new Map();

/** How long a local flag outranks the row's own `marked_unread`. */
export const FLAG_HOLD_MS = 15_000;

function markKey(projectId: string, key: string): string {
  return `${projectId}\u0000${key}`;
}

function emit(): void {
  for (const fn of listeners) fn();
}

function subscribe(fn: () => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

function snapshot(): Marks {
  return marks;
}

function flagSnapshot(): UnreadFlags {
  return flags;
}

function readingSnapshot(): ReadingHolds {
  return readings;
}

function setFlag(k: string, flag: UnreadFlag | undefined): void {
  const next = new Map(flags);
  if (flag === undefined) next.delete(k);
  else next.set(k, flag);
  flags = next;
}

function setReading(k: string, hold: ReadingHold | undefined): void {
  const next = new Map(readings);
  if (hold === undefined) next.delete(k);
  else next.set(k, hold);
  readings = next;
}

/** Pure: a row's reading position, a local one younger than FLAG_HOLD_MS first. */
export function resolveReading(
  local: ReadingHolds,
  projectId: string,
  key: string,
  serverValue: SessionReading | null | undefined,
  now: number = Date.now(),
): SessionReading | null {
  const hold = local.get(markKey(projectId, key));
  if (hold && now - hold.at < FLAG_HOLD_MS) return hold.value;
  return serverValue ?? null;
}

/** The user left this session before the end of its reply: keep the place. */
export async function markReading(projectId: string, key: string, reading: SessionReading): Promise<void> {
  const k = markKey(projectId, key);
  const hold: ReadingHold = { value: reading, at: Date.now() };
  setReading(k, hold);
  emit();
  try {
    await api('/api/v2/workbench/reading', {
      method: 'POST',
      // The page may be going away (hidden, closed): let the write finish.
      keepalive: true,
      body: JSON.stringify({ project_id: projectId, session_id: key, ...reading }),
    });
  } catch {
    if (readings.get(k) !== hold) return; // a later check or position stands
    setReading(k, undefined);
    emit();
  }
}

/**
 * Pure: is this session marked unread, given the local flags and the row's
 * own `marked_unread`? A local flag younger than FLAG_HOLD_MS wins.
 */
export function resolveMarkedUnread(
  local: UnreadFlags,
  projectId: string,
  key: string,
  serverValue: boolean | null | undefined,
  now: number = Date.now(),
): boolean {
  const flag = local.get(markKey(projectId, key));
  if (flag && now - flag.at < FLAG_HOLD_MS) return flag.value;
  return !!serverValue;
}

/** The effective marked-unread state of one session. */
export function effectiveMarkedUnread(
  projectId: string,
  key: string,
  serverValue: boolean | null | undefined,
): boolean {
  return resolveMarkedUnread(flags, projectId, key, serverValue);
}

/**
 * Mark as unread (#207): the flag now, the daemon write behind it. Resolves
 * true when the daemon took it; on failure the flag is dropped again.
 */
export async function markUnread(projectId: string, key: string): Promise<boolean> {
  const k = markKey(projectId, key);
  const prev = flags.get(k);
  setFlag(k, { value: true, at: Date.now() });
  setReading(k, { value: null, at: Date.now() }); // it starts over
  emit();
  try {
    await api('/api/v2/workbench/unread', {
      method: 'POST',
      body: JSON.stringify({ project_id: projectId, session_id: key }),
    });
    return true;
  } catch {
    setFlag(k, prev);
    emit();
    return false;
  }
}

/** The optimistic mark for one session, if any. */
export function optimisticChecked(projectId: string, key: string): string | undefined {
  return marks.get(markKey(projectId, key));
}

/** The effective checked time of a row: the later of the daemon's and the mark. */
export function effectiveChecked(
  projectId: string,
  key: string,
  serverValue: string | null | undefined,
): string | null {
  return laterOf(serverValue ?? null, optimisticChecked(projectId, key));
}

/**
 * Record that the user checked `replyAt` in this session: an optimistic
 * mark now, the daemon write behind it. Resolves true when the daemon took
 * it; on failure the mark is dropped (the row badges again).
 *
 * `unmark` (#207): the session is marked unread, and this check clears that
 * too. It always writes (the reply time may already be checked here), and
 * `replyAt` may be null (nothing answered in the session yet).
 */
export async function markChecked(
  projectId: string,
  key: string,
  replyAt: string | null,
  unmark: boolean = false,
): Promise<boolean> {
  const k = markKey(projectId, key);
  const prev = marks.get(k);
  const prevFlag = flags.get(k);
  const timeKnown = replyAt === null || prev === replyAt;
  if (!unmark && timeKnown) return true;
  // A second unmark of the same reply is already in flight (or done).
  if (unmark && timeKnown && prevFlag?.value === false && Date.now() - prevFlag.at < FLAG_HOLD_MS) {
    return true;
  }
  if (replyAt !== null && prev !== replyAt) {
    const next = new Map(marks);
    next.set(k, laterOf(prev, replyAt) ?? replyAt);
    marks = next;
  }
  if (unmark) setFlag(k, { value: false, at: Date.now() });
  const prevReading = readings.get(k);
  setReading(k, { value: null, at: Date.now() });
  emit();
  try {
    await api('/api/v2/workbench/checked', {
      method: 'POST',
      body: JSON.stringify({
        project_id: projectId,
        session_id: key,
        ...(replyAt !== null ? { reply_at: replyAt } : {}),
      }),
    });
    return true;
  } catch {
    const back = new Map(marks);
    if (prev === undefined) back.delete(k);
    else back.set(k, prev);
    marks = back;
    if (unmark) setFlag(k, prevFlag);
    setReading(k, prevReading);
    emit();
    return false;
  }
}

/** Re-render on every optimistic mark (the Workbench and the sidebars). */
export function useCheckedMarks(): Marks {
  return useSyncExternalStore(subscribe, snapshot, snapshot);
}

/** Re-render on every local marked-unread flag (#207). */
export function useUnreadFlags(): UnreadFlags {
  return useSyncExternalStore(subscribe, flagSnapshot, flagSnapshot);
}

/** Re-render on every local reading position (spec 228). */
export function useReadingHolds(): ReadingHolds {
  return useSyncExternalStore(subscribe, readingSnapshot, readingSnapshot);
}

/** Test seam. */
export function __resetCheckedMarks(): void {
  marks = new Map();
  flags = new Map();
  readings = new Map();
  emit();
}

export function useSeenReplies(
  projectId: string | null,
  sessions: readonly SessionListEntry[],
): {
  seenAt: (key: string) => string | undefined;
  /** #207: is this row marked unread (its own flag, or a local one)? */
  isMarked: (s: SessionListEntry) => boolean;
  /** Spec 228: where the user stopped in it (its own, or a local one). */
  readingOf: (s: SessionListEntry) => SessionReading | null;
} {
  const current = useCheckedMarks();
  const localFlags = useUnreadFlags();
  const seenAt = useCallback(
    (key: string) => {
      if (!projectId) return undefined;
      const row = sessions.find((s) => seenKey(s) === key);
      const mark = current.get(markKey(projectId, key));
      return laterOf(row?.checked_reply_at ?? null, mark) ?? undefined;
    },
    [projectId, sessions, current],
  );
  const isMarked = useCallback(
    (s: SessionListEntry) =>
      !!projectId && resolveMarkedUnread(localFlags, projectId, seenKey(s), s.marked_unread),
    [projectId, localFlags],
  );
  const holds = useReadingHolds();
  const readingOf = useCallback(
    (s: SessionListEntry) =>
      projectId ? resolveReading(holds, projectId, seenKey(s), s.reading) : null,
    [projectId, holds],
  );
  return { seenAt, isMarked, readingOf };
}
