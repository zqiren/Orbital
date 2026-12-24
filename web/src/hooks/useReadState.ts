// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * useReadState — spec 228 step 1: open a session where its unread reply
 * starts (or where the user stopped), mark it read once the end of that reply
 * has been in view, and keep the place when the user leaves before that.
 *
 * Opening is one operation per session change. Its ordinary part (follow the
 * bottom) is over at once; a *landing* exists only when there is an unread
 * reply to land on, and it always ends: on the page the open itself fetched,
 * or dropped when the user scrolls or sends, the session goes to work, its
 * history is empty or its fetch fails.
 *
 * The races this closes: a check made while the previous session's messages
 * are still drawn, or before the view has settled, would read a reply nobody
 * saw. So nothing is read unless the history on screen is this session's
 * (`shown`), the reply itself is on the page, no landing is waiting, and
 * everything unread before it is loaded.
 */

import { useCallback, useEffect, useLayoutEffect, useRef, type RefObject } from 'react';
import type { SessionReading } from '../types';
import {
  boundaryLoaded, chooseTarget, endInView, findTarget, placeOf, READING_LINE_PX, REPLY_ATTR, replyAtOf,
  unreadBoundary, type ReadRow, type Target,
} from '../utils/readState';
import { isUnchecked } from '../utils/waitingOnYou';
import { markChecked, markReading } from './useSeenReplies';

/** Which history the drawn messages come from. Set in the same commit that
 *  draws them. */
export interface ShownHistory {
  session: string;
  /** Grows with every load. */
  revision: number;
  source: 'cached' | 'fetched' | 'empty' | 'failed';
}

export interface ReadStateInput {
  projectId: string;
  sessionId: string | undefined;
  /** False in the Workbench's reading pane: it neither lands, reads nor
   *  keeps a place. */
  enabled: boolean;
  /** The session's list row, this client's own marks applied. */
  row: ReadRow | undefined;
  /** The checked-store key of `row`. */
  rowKey: string | undefined;
  /** The session list has answered since this view asked for it. */
  listSettled: boolean;
  /** A turn is in flight here (the manager's or a worker's). */
  working: boolean;
  shown: ShownHistory | null;
  /** Changes on every redraw of the messages. */
  items: unknown;
  /** The earliest loaded row's time, and whether older rows exist. */
  earliestAt: string | null;
  hasOlder: boolean;
  scrollRef: RefObject<HTMLElement | null>;
  /** On a phone it floats over the bottom of the chat. */
  composerRef: RefObject<HTMLElement | null>;
  landAt: (find: () => Element | null, offset: number) => boolean;
  /** The view was placed: what is on the page is not news. */
  onLanded: () => void;
}

interface Opening {
  /** The landing still to be made; undefined = not decided yet. */
  landing: Target | null | undefined;
  /** The revision on screen when the session was opened. */
  from: number;
  landedOn: number;
  /** The user scrolled or sent: the view is theirs. */
  touched: boolean;
  /** Marked unread while open: it stays so until the user leaves. */
  held: boolean;
  marked: boolean | null;
  /** The reply last posted as read, so a failed write is not repeated by
   *  the redraw it causes. */
  tried: string | null;
  /** Where the reader is, for when they leave. */
  place: (SessionReading & { projectId: string; key: string }) | null;
  /** The place last stored, so hiding the page twice writes once. */
  stored: string;
}

export function useReadState(input: ReadStateInput): { check: () => void; touch: () => void } {
  const { projectId, sessionId, enabled } = input;
  const inputRef = useRef(input);
  const openingRef = useRef<Opening | null>(null);

  const step = useCallback((moved: boolean) => {
    const now = inputRef.current;
    const o = openingRef.current;
    const { row, rowKey, shown } = now;
    const el = now.scrollRef.current;
    if (!o || !row || !rowKey || now.sessionId === undefined) return;

    const marked = !!row.marked_unread;
    if (marked && o.marked === false) o.held = true;
    o.marked = marked;

    const unread = isUnchecked(row) && !now.working;
    // A cached list may not know the reply yet: only a list that has answered
    // can say there is nothing to land on.
    if (o.landing === undefined) {
      if (o.touched || now.working) o.landing = null;
      else o.landing = chooseTarget(row) ?? (now.listSettled ? null : undefined);
    } else if (!unread) {
      o.landing = null;
    }
    if (!unread) {
      o.place = null;
      return;
    }
    if (!el || !shown || shown.session !== now.sessionId) return;

    const replies = () => Array.from(el.querySelectorAll(`[${REPLY_ATTR}]`));
    const loaded = boundaryLoaded(unreadBoundary(row), now.earliestAt, now.hasOlder);

    if (o.landing) {
      const target = o.landing;
      const settled = shown.source === 'fetched' && shown.revision > o.from;
      if (shown.source !== 'empty' && o.landedOn !== shown.revision) {
        o.landedOn = shown.revision;
        // Partial: something unread is older than this page. Go to the newest
        // reply; nothing is read until the rest is loaded.
        const find = () => (loaded ? findTarget(target, replies())
          : settled ? findTarget({ kind: 'newest' }, replies()) : null);
        if (now.landAt(find, READING_LINE_PX)) now.onLanded();
      }
      if (settled || shown.source === 'empty' || shown.source === 'failed') o.landing = null;
    }
    if (o.landing !== null || o.held || !loaded) {
      o.place = null;
      return;
    }

    const watching = document.visibilityState === 'visible' && document.hasFocus();
    if (!row.last_reply_at) {
      // Marked unread by hand before anything answered: there is no end to
      // reach, so having it on screen is all there is.
      if (watching && (moved || o.tried !== '')) {
        o.tried = '';
        void markChecked(now.projectId, rowKey, null, true);
      }
      return;
    }

    const drawn = replies();
    const view = el.getBoundingClientRect();
    const composer = now.composerRef.current?.getBoundingClientRect();
    const bottom = composer && composer.height > 0 ? Math.min(view.bottom, composer.top) : view.bottom;
    const last = drawn.find((r) => replyAtOf(r) === row.last_reply_at);
    if (last && endInView(last.getBoundingClientRect(), { top: view.top, bottom }) && watching) {
      const at = replyAtOf(last);
      if (!moved && o.tried === at) return;
      o.tried = at;
      o.place = null;
      void markChecked(now.projectId, rowKey, at, marked);
      return;
    }
    const place = placeOf(drawn, view.top + READING_LINE_PX);
    o.place = place
      ? { projectId: now.projectId, key: rowKey, reply_at: row.last_reply_at, ...place }
      : null;
  }, []);

  /** The user is leaving (or hiding) the page: keep their place. */
  const store = useCallback(() => {
    const o = openingRef.current;
    if (!o?.place) return;
    const { projectId: pid, key, ...reading } = o.place;
    const id = JSON.stringify(reading);
    if (o.stored === id) return;
    o.stored = id;
    void markReading(pid, key, reading);
  }, []);

  // A new opening per session. Declared before the step below, so the commit
  // that switches sessions never checks the new one against the old opening.
  useLayoutEffect(() => {
    if (!enabled || sessionId === undefined) return;
    openingRef.current = {
      landing: undefined, from: inputRef.current.shown?.revision ?? 0, landedOn: -1, touched: false,
      held: false, marked: null, tried: null, place: null, stored: '',
    };
    return () => {
      store();
      openingRef.current = null;
    };
  }, [projectId, sessionId, enabled, store]);

  useLayoutEffect(() => {
    inputRef.current = input;
    step(false);
  }, [step, input.row, input.rowKey, input.listSettled, input.working, input.shown, input.items, // eslint-disable-line react-hooks/exhaustive-deps
    input.earliestAt, input.hasOlder, projectId, sessionId, enabled]);

  useEffect(() => {
    const again = () => step(true);
    const hidden = () => {
      if (document.visibilityState === 'hidden') store();
      else step(true);
    };
    window.addEventListener('focus', again);
    window.addEventListener('resize', again);
    window.addEventListener('pagehide', store);
    document.addEventListener('visibilitychange', hidden);
    return () => {
      window.removeEventListener('focus', again);
      window.removeEventListener('resize', again);
      window.removeEventListener('pagehide', store);
      document.removeEventListener('visibilitychange', hidden);
    };
  }, [step, store]);

  // The chat area itself changing height (a composer that grows, a panel) can
  // bring the end into view with no scroll. Re-wired only when the element
  // changes (it unmounts while a worker is drilled into).
  const watchedRef = useRef<{ el: Element | null; ro: ResizeObserver | null }>({ el: null, ro: null });
  useLayoutEffect(() => {
    const el = input.scrollRef.current;
    if (el === watchedRef.current.el) return;
    watchedRef.current.ro?.disconnect();
    const ro = el && typeof ResizeObserver !== 'undefined' ? new ResizeObserver(() => step(true)) : null;
    if (el) ro?.observe(el);
    watchedRef.current = { el, ro };
  });
  useEffect(() => () => {
    watchedRef.current.ro?.disconnect();
    watchedRef.current = { el: null, ro: null };
  }, []);

  const check = useCallback(() => step(true), [step]);
  const touch = useCallback(() => {
    const o = openingRef.current;
    if (!o) return;
    o.touched = true;
    if (o.landing) o.landing = null;
  }, []);
  return { check, touch };
}

export default useReadState;
