// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 226 — what the screens derive from a request: its light, the buttons
 * that apply now, whether it waits on me, and its due date in words. Pure.
 */

import type { StringKey } from '../i18n/strings';
import type { PersonRequest, RequestState } from './types';

export type TFn = (key: StringKey, vars?: Record<string, string | number>) => string;

/** Buttons a request can offer. `go`: a held request goes on; the daemon's
 *  route for it is `accept`. */
export type RequestButton = 'place' | 'accept' | 'go' | 'start' | 'deliver' | 'decline';

const FINISHED: ReadonlySet<RequestState> = new Set(['delivered', 'answered', 'declined', 'closed']);

export const isFinished = (r: Pick<PersonRequest, 'state'>) => FINISHED.has(r.state);

export function isUnplaced(r: PersonRequest): boolean {
  return r.direction === 'in' && r.project_id === null && !isFinished(r);
}

export function waitsOnMe(r: PersonRequest): boolean {
  return !isFinished(r) && (r.waiting_on.includes('me') || isUnplaced(r));
}

/** The buttons to show, the main one first, out of the daemon's `actions`:
 *  one main button at most (Start says yes to a changed outcome too), and
 *  Decline beside it only while the request waits on me. */
export function buttonsFor(r: PersonRequest): RequestButton[] {
  const can = (a: PersonRequest['actions'][number]) => r.actions.includes(a);
  const main: RequestButton | null = can('place') ? 'place'
    : r.held && can('accept') ? 'go'
      : can('start') ? 'start'
        : can('accept') ? 'accept'
          : can('deliver') ? 'deliver' : null;
  return [...(main ? [main] : []), ...(can('decline') && waitsOnMe(r) ? ['decline' as const] : [])];
}

/** One light per request, in the session list's colours. */
export type Light = 'need' | 'work' | 'wait' | 'done' | 'off';

export function lightOf(r: PersonRequest): Light {
  if (waitsOnMe(r)) return 'need';
  if (r.state === 'delivered' || r.state === 'answered') return 'done';
  if (isFinished(r)) return 'off';
  if (r.state === 'aligning' || r.state === 'in_progress') return 'work';
  return 'wait';
}

const STATE_KEY: Record<RequestState, StringKey> = {
  sent: 'people.state.sent',
  aligning: 'people.state.aligning',
  agreed: 'people.state.agreed',
  in_progress: 'people.state.inProgress',
  ready: 'people.state.ready',
  delivered: 'people.state.delivered',
  answered: 'people.state.answered',
  waiting: 'people.state.waitingThem',
  declined: 'people.state.declined',
  closed: 'people.state.closed',
};

export function stateWord(r: PersonRequest, t: TFn): string {
  if (isUnplaced(r)) return t('people.state.unplaced');
  if (r.state === 'waiting' && r.waiting_on.includes('me')) return t('people.state.waitingMe');
  return t(STATE_KEY[r.state] ?? 'people.state.sent');
}

const DUE_SOON_MS = 3 * 60 * 60 * 1000;

export interface DueInfo { text: string; tone: 'plain' | 'soon' | 'late' }

/**
 * The due date in words, null when there is none. Late and due soon are
 * computed here too, so a page left open does not go stale between reads.
 * A finished request keeps its date but is never marked.
 */
export function dueInfo(r: PersonRequest, now: number, locale: string, t: TFn): DueInfo | null {
  if (!r.due) return null;
  const at = new Date(r.due);
  const ms = at.getTime();
  if (Number.isNaN(ms)) return null;
  const open = !isFinished(r);
  const when = momentWords(at, new Date(now), locale, t);
  if (open && (r.late || now > ms)) return { text: t('people.due.late', { when }), tone: 'late' };
  const soon = open && (r.due_soon || ms - now <= DUE_SOON_MS);
  return { text: t('people.due.by', { when }), tone: soon ? 'soon' : 'plain' };
}

/** "today 18:00", "Tue 18:00", "Jan 6 09:00". `exact`: always with the hour. */
export function momentWords(at: Date, now: Date, locale: string, t: TFn, exact = false): string {
  const lang = locale === 'zh' ? 'zh-CN' : 'en-US';
  const day = (d: Date) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const days = Math.round((day(at) - day(now)) / 86_400_000);
  let date: string;
  if (days === 0) date = t('people.due.today');
  else if (days === 1) date = t('people.due.tomorrow');
  else if (days > 1 && days < 7) date = new Intl.DateTimeFormat(lang, { weekday: 'short' }).format(at);
  else date = new Intl.DateTimeFormat(lang, { month: 'short', day: 'numeric' }).format(at);
  // A day with no hour given is stored as its last minute.
  if (!exact && at.getHours() === 23 && at.getMinutes() === 59) return date;
  const time = `${String(at.getHours()).padStart(2, '0')}:${String(at.getMinutes()).padStart(2, '0')}`;
  return `${date} ${time}`;
}

/** What waits on me first, then by due date, then newest. */
export function sortRequests(list: readonly PersonRequest[]): PersonRequest[] {
  const due = (r: PersonRequest) => (r.due ? Date.parse(r.due) : Infinity) || Infinity;
  return [...list].sort((a, b) => {
    const need = Number(waitsOnMe(b)) - Number(waitsOnMe(a));
    if (need) return need;
    const da = due(a);
    const db = due(b);
    if (da !== db) return da < db ? -1 : 1;
    return Date.parse(b.updated_at) - Date.parse(a.updated_at);
  });
}

/** The letter in a person's round mark. */
export function initialOf(name: string): string {
  const s = name.trim();
  return s ? Array.from(s)[0].toUpperCase() : '?';
}
