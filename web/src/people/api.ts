// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/** Spec 226 — one function per route of the People contract (§3.7). */

import { api, ApiError } from '../config';
import type { Contact, Invite, PeopleAnswer, PeopleMe, PersonRequest, RequestAction, RequestMessage } from './types';

const BASE = '/api/v2/people';
const enc = encodeURIComponent;
const json = (method: string, body?: unknown): RequestInit => ({
  method,
  body: body === undefined ? undefined : JSON.stringify(body),
});

export const fetchPeople = () => api<PeopleAnswer>(BASE);
export const fetchRequests = () =>
  api<{ requests: PersonRequest[] }>(`${BASE}/requests`).then((r) => r.requests);

export const fetchRequestMessages = (id: string) =>
  api<{ messages?: RequestMessage[] }>(`${BASE}/requests/${enc(id)}`).then((r) => r.messages ?? []);

export const createInvite = (team: boolean) => api<Invite>(`${BASE}/invites`, json('POST', { team }));
export const joinInvite = (body: { line: string } | { code: string }) =>
  api<{ contact: Contact }>(`${BASE}/join`, json('POST', body)).then((r) => r.contact);

export const acceptContact = (id: string) =>
  api<{ contact: Contact }>(`${BASE}/${enc(id)}/accept`, json('POST')).then((r) => r.contact);
/** My name (empty = the computer account's again) and what I do, as others see them. */
export const patchMe = (patch: Partial<Pick<PeopleMe, 'name' | 'does'>>) =>
  api<{ me: PeopleMe }>(`${BASE}/me`, json('PATCH', patch)).then((r) => r.me);
export const removeContact = (id: string) => api<unknown>(`${BASE}/${enc(id)}`, json('DELETE'));

export type ContactPatch = Partial<Pick<Contact, 'name' | 'projects' | 'fixed_project'>> & {
  switches?: Partial<Contact['switches']>;
};
export const patchContact = (id: string, patch: ContactPatch) =>
  api<{ contact: Contact }>(`${BASE}/${enc(id)}`, json('PATCH', patch)).then((r) => r.contact);

export const actOnRequest = (id: string, action: RequestAction) =>
  api<PersonRequest>(`${BASE}/requests/${enc(id)}/${action}`, json('POST'));
export const placeRequest = (id: string, projectId: string) =>
  api<PersonRequest>(`${BASE}/requests/${enc(id)}/place`, json('POST', { project_id: projectId }));

export type JoinError = 'invalid' | 'expired' | 'unreachable';

/** The join route's error word, wherever in the error detail it sits. */
export function joinError(e: unknown): JoinError {
  const text = e instanceof ApiError ? e.detail : '';
  if (text.includes('expired')) return 'expired';
  if (text.includes('invalid')) return 'invalid';
  return 'unreachable';
}

/** Why a press on a request did not go through. */
export type PressError = 'failed' | 'missing' | 'tooLarge';

export function pressError(e: unknown): PressError {
  const text = e instanceof ApiError ? e.detail : '';
  if (text.includes('file_missing')) return 'missing';
  return text.includes('too_large') ? 'tooLarge' : 'failed';
}

const LINE_RE = /orbital-invite:[A-Za-z0-9_\-=]+/;
const CODE_RE = /^[A-Za-z0-9]{4}[\s\-–—]?[A-Za-z0-9]{4}$/;

/**
 * What the user typed or pasted: an invite line anywhere in the text (a chat
 * app puts words around it), or a short code with or without its dash.
 */
export function parseInvite(text: string): { line: string } | { code: string } | null {
  const line = LINE_RE.exec(text);
  if (line) return { line: line[0] };
  const s = text.trim();
  if (!CODE_RE.test(s)) return null;
  const c = s.replace(/[\s\-–—]/g, '').toUpperCase();
  return { code: `${c.slice(0, 4)}-${c.slice(4)}` };
}
