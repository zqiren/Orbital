// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 226 — the client's one copy of the people and their requests, shared
 * by the People page, the To-do page, the chat's request cards and the
 * request session's header. Module-level like the Workbench feed: read at
 * connect and reconnect, and again on the global `people.changed` event.
 */

import { useEffect, useState, useSyncExternalStore } from 'react';
import { useWebSocket } from '../hooks/useWebSocket';
import {
  actOnRequest, fetchPeople, fetchRequestMessages, fetchRequests, patchContact, placeRequest, pressError,
  patchMe, type ContactPatch, type PressError,
} from './api';
import type { Contact, PeopleMe, PersonRequest, PersonRequestMark, RequestAction, RequestMessage } from './types';

export interface PeopleState {
  loaded: boolean;
  me: PeopleMe | null;
  contacts: Contact[];
  requests: PersonRequest[];
}

const EMPTY: PeopleState = { loaded: false, me: null, contacts: [], requests: [] };

let state: PeopleState = EMPTY;
const listeners = new Set<() => void>();
function set(next: PeopleState) {
  state = next;
  for (const fn of listeners) fn();
}
const subscribe = (fn: () => void) => { listeners.add(fn); return () => { listeners.delete(fn); }; };
const getSnapshot = () => state;

export function usePeople(): PeopleState {
  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
}

/** The request a session carries: by the session list's mark, else by the
 *  request's own session id (the list may be a step behind). */
export function useSessionRequest(sessionId: string | undefined, mark?: PersonRequestMark | null): PersonRequest | undefined {
  const { requests } = usePeople();
  if (!sessionId) return undefined;
  return requests.find((r) => (mark ? r.id === mark.request_id : r.session_id === sessionId));
}

/** The request's messages as the daemon has them, read again when it
 *  changes; null until they are read. `want` false: not asked for. */
export function useRequestMessages(request: PersonRequest | undefined, want: boolean): RequestMessage[] | null {
  const [messages, setMessages] = useState<RequestMessage[] | null>(null);
  const id = want ? request?.id : undefined;
  const at = request?.updated_at;
  useEffect(() => {
    if (!id) return;
    let live = true;
    fetchRequestMessages(id).then((m) => { if (live) setMessages(m); }, () => {});
    return () => { live = false; };
  }, [id, at]);
  return messages;
}

// Only the newest read lands: two events in a row may answer out of order.
let reads = 0;
export async function refreshPeople(): Promise<void> {
  const mine = ++reads;
  try {
    const [people, requests] = await Promise.all([fetchPeople(), fetchRequests()]);
    if (mine !== reads) return;
    set({
      loaded: true,
      me: people?.me ?? null,
      contacts: Array.isArray(people?.contacts) ? people.contacts : [],
      requests: Array.isArray(requests) ? requests : [],
    });
  } catch {
    // Keep what is on screen; the next event or reconnect reads again.
    if (mine === reads && !state.loaded) set({ ...state, loaded: true });
  }
}

export function putContact(c: Contact): void {
  const known = state.contacts.some((x) => x.id === c.id);
  set({ ...state, contacts: known ? state.contacts.map((x) => (x.id === c.id ? c : x)) : [c, ...state.contacts] });
}

export function dropContact(id: string): void {
  set({ ...state, contacts: state.contacts.filter((c) => c.id !== id) });
}

export function putRequest(r: PersonRequest): void {
  const known = state.requests.some((x) => x.id === r.id);
  set({ ...state, requests: known ? state.requests.map((x) => (x.id === r.id ? r : x)) : [r, ...state.requests] });
}

/** A setting changes at once and goes back if the daemon refuses it. */
export async function updateContact(id: string, patch: ContactPatch): Promise<boolean> {
  const before = state.contacts.find((c) => c.id === id);
  if (!before) return false;
  putContact({ ...before, ...patch, switches: { ...before.switches, ...patch.switches } });
  try {
    putContact(await patchContact(id, patch));
    return true;
  } catch {
    await refreshPeople();
    return false;
  }
}

async function press(work: Promise<PersonRequest>): Promise<PressError | null> {
  try {
    putRequest(await work);
    return null;
  } catch (e) {
    void refreshPeople();
    return pressError(e);
  }
}

/** One decision on a request; why, when the daemon refused it. */
export const decideRequest = (id: string, action: RequestAction) => press(actOnRequest(id, action));
export const putInProject = (id: string, projectId: string) => press(placeRequest(id, projectId));

/** My own name and line, as the people I am connected to see them. */
export async function updateMe(patch: Parameters<typeof patchMe>[0]): Promise<boolean> {
  try {
    set({ ...state, me: await patchMe(patch) });
    return true;
  } catch {
    await refreshPeople();
    return false;
  }
}

/** Test seam. */
export function __setPeople(next: Partial<PeopleState>): void { set({ ...EMPTY, ...next }); }

/** WS wiring, mounted once by the app. */
export function usePeopleSync(enabled = true): void {
  const ws = useWebSocket();
  const connected = ws.connectionState === 'connected';
  useEffect(() => {
    if (enabled && connected) void refreshPeople();
  }, [enabled, connected]);
  useEffect(() => {
    if (!enabled) return;
    const onChanged = () => void refreshPeople();
    ws.on('people.changed', onChanged);
    ws.on('phone.anywhere.changed', onChanged);    // `me.reachable`
    return () => {
      ws.off('people.changed', onChanged);
      ws.off('phone.anywhere.changed', onChanged);
    };
  }, [ws, enabled]);
}
