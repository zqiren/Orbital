// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * readState — spec 228 step 1: the rules for where a session opens and when
 * its reply counts as read. Pure; `useReadState` applies them to the page.
 *
 * Opening a session clears nothing. Its mark clears when the end of the
 * newest reply has been in view, or when the user sends a message there (the
 * daemon does that one). Leaving earlier keeps the place.
 */

import type { SessionListEntry, SessionReading } from '../types';
import { isUnchecked, laterOf, type WaitingRow } from './waitingOnYou';

/** The attribute of a drawn reply: its row's own time (`reply_at`). */
export const REPLY_ATTR = 'data-reply-at';
/** The line reading starts at, px below the top of the chat: the words before
 *  it stay in sight. */
export const READING_LINE_PX = 72;

export type ReadRow = WaitingRow & Pick<SessionListEntry, 'reading' | 'first_reply_at'>;

export type Target =
  /** Where the user stopped. */
  | { kind: 'half'; at: string; block: number }
  /** The first reply newer than this time (ms). */
  | { kind: 'new'; after: number }
  /** Marked unread by hand: the newest reply. */
  | { kind: 'newest' };

const ms = (v: string | null | undefined): number => (v ? Date.parse(v) : NaN);

/** An unread reply is there whatever the user marked by hand. */
function hasFreshReply(row: ReadRow): boolean {
  return isUnchecked({ ...row, marked_unread: false });
}

/** Where this session should open; null = at the bottom, as always. */
export function chooseTarget(row: ReadRow): Target | null {
  if (!isUnchecked(row)) return null; // read, working, or nothing in it
  if (row.reading) return { kind: 'half', at: row.reading.stop_at, block: row.reading.block };
  if (hasFreshReply(row)) {
    const from = [ms(row.checked_reply_at), ms(row.last_user_at)].filter((n) => !Number.isNaN(n));
    return { kind: 'new', after: from.length > 0 ? Math.max(...from) : -Infinity };
  }
  return { kind: 'newest' };
}

/**
 * The time the unread part starts at or after. Until the history on screen
 * reaches back to it, an earlier unread reply may exist that the user has not
 * been shown, so nothing is read and no place is kept. null = no such bound:
 * marked by hand, or an older daemon that does not say.
 */
export function unreadBoundary(row: ReadRow): string | null {
  if (row.reading) return row.reading.stop_at;
  if (row.first_reply_at === undefined || !hasFreshReply(row)) return null;
  return laterOf(row.first_reply_at, row.checked_reply_at);
}

export function boundaryLoaded(boundary: string | null, earliestAt: string | null, hasOlder: boolean): boolean {
  if (boundary === null || !hasOlder) return true;
  return ms(earliestAt) <= ms(boundary);
}

/** `el`'s bottom edge is on screen, between the view's top and bottom. */
export function endInView(el: { bottom: number }, view: { top: number; bottom: number }): boolean {
  return el.bottom <= view.bottom + 1 && el.bottom > view.top;
}

export const replyAtOf = (el: Element): string => el.getAttribute(REPLY_ATTR) ?? '';

/** The paragraphs, lists, tables and code blocks of a drawn reply. */
export function blocksOf(reply: Element): Element[] {
  const body = reply.querySelector('.markdown-content');
  return body ? Array.from(body.children) : [];
}

function newestOf(replies: readonly Element[]): Element | null {
  let best: Element | null = null;
  for (const el of replies) if (!best || ms(replyAtOf(el)) >= ms(replyAtOf(best))) best = el;
  return best;
}

/** The element to land on, or null when the page does not have it. */
export function findTarget(target: Target, replies: readonly Element[]): Element | null {
  if (target.kind === 'newest') return newestOf(replies);
  if (target.kind === 'new') return replies.find((el) => ms(replyAtOf(el)) > target.after) ?? null;
  const reply = replies.find((el) => ms(replyAtOf(el)) >= ms(target.at)) ?? null;
  if (!reply || target.block === 0 || replyAtOf(reply) !== target.at) return reply;
  return blocksOf(reply)[target.block] ?? reply;
}

/**
 * Where the reader is: the reply that crosses `line` (px, viewport) and its
 * block there; between replies, the start of the next one. null below the
 * last reply.
 */
export function placeOf(replies: readonly Element[], line: number): Pick<SessionReading, 'stop_at' | 'block'> | null {
  const below = (el: Element) => el.getBoundingClientRect().bottom > line + 1;
  const reply = replies.find(below);
  if (!reply) return null;
  const inside = reply.getBoundingClientRect().top <= line + 1;
  const block = inside ? blocksOf(reply).findIndex(below) : 0;
  return { stop_at: replyAtOf(reply), block: Math.max(0, block) };
}
