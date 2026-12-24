// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Has the user ever sent a message in this install? The starters show only
 * until then (2026-12-24).
 *
 * Read from what the app already has: a session with a message of the user's
 * own in any project's session list. An imported conversation is the user
 * using another agent, and an automation run is nobody typing, so neither
 * counts. App reads every project's list once when it loads; every later
 * reading of a list is looked at too, so a send from another device counts.
 *
 * A yes is final and kept on this device: deleting the sessions afterwards,
 * or having only replied in an imported one, does not bring the starters
 * back, and the lists are not read for this again. Until the answer is known
 * it is "not first run": someone with sessions never sees a flash of them.
 */

import { useSyncExternalStore } from 'react';
import type { SessionListEntry } from '../types';
import { automationOf } from '../utils/sessionGroups';

const KEY = 'orbital:everSent';

/** null = not known yet. */
let sent: boolean | null = readSent();
let sweep = 0;
const listeners = new Set<() => void>();

function readSent(): true | null {
  try {
    return localStorage.getItem(KEY) === '1' ? true : null;
  } catch {
    return null;
  }
}

function set(next: boolean | null): void {
  if (sent === next) return;
  sent = next;
  listeners.forEach((l) => l());
}

/** The daemon accepted a message of the user's. */
export function noteSent(): void {
  if (sent === true) return;
  try {
    localStorage.setItem(KEY, '1');
  } catch {
    /* storage unavailable: the session lists say it on the next load */
  }
  set(true);
}

/** The user typed in this session, in Orbital. An older daemon that sends no
 *  `last_user_at` reads as yes: never a starter for someone with sessions. */
export function isOwnMessageSession(s: SessionListEntry): boolean {
  const kind = automationOf(s)?.kind;
  return s.last_user_at !== null && s.origin !== 'imported' && s.origin !== 'memory'
    && (kind === undefined || kind === 'queue');
}

/** A session list was read. */
export function noteSessionList(sessions: readonly SessionListEntry[]): void {
  if (sent !== true && sessions.some(isOwnMessageSession)) noteSent();
}

/** Lists read at once. */
const CONCURRENCY = 4;

/** Settle the question over these projects: stops at the first yes; "no" only
 *  when every list answered. */
export async function checkFirstSend(
  projectIds: readonly string[],
  read: (projectId: string) => Promise<readonly SessionListEntry[]>,
): Promise<void> {
  if (sent === true || projectIds.length === 0) return;
  const mine = ++sweep;
  const queue = [...projectIds];
  let failed = false;
  const next = async (): Promise<void> => {
    for (let id = queue.shift(); id !== undefined; id = queue.shift()) {
      if (sent === true || mine !== sweep) return;
      try {
        noteSessionList(await read(id));
      } catch {
        failed = true;
      }
    }
  };
  await Promise.all(Array.from({ length: CONCURRENCY }, next));
  if (mine === sweep && (sent as boolean | null) !== true) set(failed ? null : false);
}

/** True only once it is known that the user has never sent a message. */
export function useBeforeFirstSend(): boolean {
  return useSyncExternalStore(
    (fn) => { listeners.add(fn); return () => { listeners.delete(fn); }; },
    () => sent === false,
    () => false,
  );
}

/** Test seam: the state a page load starts from, or a given one. */
export function __setFirstSend(next?: 'before'): void {
  sweep += 1;
  set(next === 'before' ? false : readSent());
}
