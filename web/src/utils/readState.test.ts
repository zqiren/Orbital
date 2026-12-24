// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/** Spec 228 step 1 — where a session opens and when a reply counts as read. */
import { describe, expect, it } from 'vitest';
import { boundaryLoaded, chooseTarget, endInView, findTarget, placeOf, unreadBoundary, type ReadRow } from './readState';

const NOW = Date.now();
const at = (min: number) => new Date(NOW - 3_600_000 + min * 60_000).toISOString();
const row = (over: Partial<ReadRow> = {}): ReadRow => ({
  status: 'idle', worker_running: false, last_user_at: at(0), last_reply_at: at(9), first_reply_at: at(5),
  checked_reply_at: null, marked_unread: false, reading: null, ...over,
});
/** A reply drawn from `top`, its blocks 100px each (none = an error line). */
function reply(time: string, top: number, blocks = 1): Element {
  const el = document.createElement('div');
  el.setAttribute('data-reply-at', time);
  const rect = (node: Element, t: number, h: number) => {
    node.getBoundingClientRect = () => ({ top: t, bottom: t + h, height: h }) as DOMRect;
  };
  rect(el, top, Math.max(1, blocks) * 100);
  if (blocks > 0) {
    const md = document.createElement('div');
    md.className = 'markdown-content';
    for (let i = 0; i < blocks; i++) {
      const p = document.createElement('p');
      rect(p, top + i * 100, 100);
      md.appendChild(p);
    }
    el.appendChild(md);
  }
  return el;
}

describe('chooseTarget', () => {
  it.each<[string, Partial<ReadRow>, unknown]>([
    ['read', { checked_reply_at: at(9) }, null],
    ['working', { status: 'running' }, null],
    ['a worker working', { worker_running: true }, null],
    ['waiting on an approval', { status: 'pending_approval' }, null],
    ['nothing answered', { last_reply_at: null, first_reply_at: null }, null],
    ['the user spoke last', { last_user_at: at(10) }, null],
    ['never checked: after the user', {}, { kind: 'new', after: Date.parse(at(0)) }],
    ['checked since the user spoke: after that', { checked_reply_at: at(6) }, { kind: 'new', after: Date.parse(at(6)) }],
    ['no user message at all', { last_user_at: null }, { kind: 'new', after: -Infinity }],
    ['half read, also after a newer reply', { reading: { reply_at: at(7), stop_at: at(5), block: 3 } }, { kind: 'half', at: at(5), block: 3 }],
    ['marked by hand', { checked_reply_at: at(9), marked_unread: true }, { kind: 'newest' }],
    ['marked by hand, then a new reply', { checked_reply_at: at(5), marked_unread: true }, { kind: 'new', after: Date.parse(at(5)) }],
  ])('%s', (_n, over, want) => expect(chooseTarget(row(over))).toEqual(want));
});

describe('the unread boundary', () => {
  it.each<[string, Partial<ReadRow>, string | null]>([
    ['the first reply after the user', {}, at(5)],
    ['what was checked, when later', { checked_reply_at: at(7) }, at(7)],
    ['where they stopped', { reading: { reply_at: at(9), stop_at: at(7), block: 0 } }, at(7)],
    ['none when marked by hand', { checked_reply_at: at(9), marked_unread: true }, null],
    ['none from an older daemon', { first_reply_at: undefined }, null],
  ])('%s', (_n, over, want) => expect(unreadBoundary(row(over))).toBe(want));

  it('is loaded when the page reaches back to it, or nothing is older', () => {
    expect(boundaryLoaded(at(5), at(6), true)).toBe(false);
    expect(boundaryLoaded(at(5), at(5), true)).toBe(true);
    expect(boundaryLoaded(at(5), at(1), true)).toBe(true);
    expect(boundaryLoaded(at(5), at(6), false)).toBe(true);
    expect(boundaryLoaded(null, at(6), true)).toBe(true);
    expect(boundaryLoaded(at(5), null, true)).toBe(false);
  });
});

it('endInView: the bottom edge is between the view\'s edges', () => {
  const view = { top: 0, bottom: 500 };
  expect(endInView({ bottom: 500 }, view)).toBe(true);
  expect(endInView({ bottom: 502 }, view)).toBe(false);
  expect(endInView({ bottom: 1 }, view)).toBe(true);
  expect(endInView({ bottom: 0 }, view)).toBe(false); // scrolled past, or not laid out
});

describe('findTarget and placeOf', () => {
  const a = reply(at(5), 0, 2);
  const err = reply(at(7), 200, 0);
  const b = reply(at(9), 400, 4);
  const all = [a, err, b];

  it('finds the reply to open at', () => {
    expect(findTarget({ kind: 'new', after: Date.parse(at(0)) }, all)).toBe(a);
    expect(findTarget({ kind: 'new', after: Date.parse(at(5)) }, all)).toBe(err);
    expect(findTarget({ kind: 'new', after: Date.parse(at(9)) }, all)).toBeNull();
    expect(findTarget({ kind: 'newest' }, all)).toBe(b);
    expect(findTarget({ kind: 'newest' }, [])).toBeNull();
  });

  it('finds the block the user stopped at; one that is gone is the top of the reply', () => {
    expect(findTarget({ kind: 'half', at: at(9), block: 2 }, all)).toBe(b.querySelectorAll('p')[2]);
    expect(findTarget({ kind: 'half', at: at(9), block: 0 }, all)).toBe(b);
    expect(findTarget({ kind: 'half', at: at(9), block: 12 }, all)).toBe(b);
    expect(findTarget({ kind: 'half', at: at(7), block: 2 }, all)).toBe(err);
    // The first reply at or after that time, from its top.
    expect(findTarget({ kind: 'half', at: at(6), block: 1 }, all)).toBe(err);
  });

  it('says where the reader is', () => {
    expect(placeOf(all, 72)).toEqual({ stop_at: at(5), block: 0 });
    expect(placeOf(all, 150)).toEqual({ stop_at: at(5), block: 1 });
    expect(placeOf(all, 210)).toEqual({ stop_at: at(7), block: 0 });
    expect(placeOf(all, 350)).toEqual({ stop_at: at(9), block: 0 }); // between replies: the next one
    expect(placeOf(all, 650)).toEqual({ stop_at: at(9), block: 2 });
    expect(placeOf(all, 900)).toBeNull();
  });

  it('a view placed at a block reads back as that block', () => {
    for (let block = 0; block < 4; block++) {
      expect(placeOf([reply(at(9), 72 - block * 100, 4)], 72)).toEqual({ stop_at: at(9), block });
    }
  });
});
