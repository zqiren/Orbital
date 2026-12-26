// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { act, createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { afterEach, describe, expect, it } from 'vitest';
import type { ChatMessage } from '../types';
import type { DispatchCardItem } from './dispatchCards';
import {
  __resetDispatchCardsStore, publishDispatchCards, retainDispatchCards, useDispatchCards,
} from './dispatchCardsStore';
import { LruCache, RECENT_SESSIONS } from './lruCache';
import {
  __resetSessionMessagesStore, publishSessionMessages, retainSessionMessages, useSessionMessages,
} from './sessionMessagesStore';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const held = <V>(c: LruCache<V>, keys: string) => [...keys].filter((k) => c.peek(k) !== undefined).join('');

describe('LruCache', () => {
  it('drops the least recently used; get counts as a use, peek does not', () => {
    const c = new LruCache<number>({ maxEntries: 3 });
    c.set('a', 1); c.set('b', 2); c.set('c', 3);
    c.get('a');
    c.peek('b');
    c.set('d', 4);
    expect(held(c, 'abcd')).toBe('acd');
    c.set('c', 5); // a rewrite is a use too, and adds no entry
    c.set('e', 6);
    expect(held(c, 'abcde')).toBe('cde');
    expect(c.size).toBe(3);
  });

  it('caps the total size, counting a rewrite once', () => {
    const c = new LruCache<string>({ maxEntries: 100, maxBytes: 10, sizeOf: (v) => v.length });
    c.set('a', 'xxxx'); c.set('b', 'xxxx');
    c.set('b', 'xx'); c.set('c', 'xxxx');
    expect(held(c, 'abc')).toBe('abc'); // 4 + 2 + 4
    c.set('d', 'x');
    expect(held(c, 'abcd')).toBe('bcd');
    c.set('e', 'x'.repeat(50)); // larger than the cap alone: kept until the next
    expect(held(c, 'abcde')).toBe('e');
    c.set('f', 'x');
    expect(held(c, 'abcdef')).toBe('f');
  });

  it('never drops a retained key; the last release makes it the most recent', () => {
    const c = new LruCache<number>({ maxEntries: 2 });
    const first = c.retain('a');
    const second = c.retain('a');
    c.set('a', 1); c.set('b', 2); c.set('c', 3); c.set('d', 4);
    expect(held(c, 'abcd')).toBe('ad');
    first();
    first(); // releasing twice counts once
    c.set('e', 5);
    expect(held(c, 'ade')).toBe('ae');
    second();
    c.set('f', 6);
    expect(held(c, 'aef')).toBe('af');
  });

  it('applies the cap again when a key is released', () => {
    const c = new LruCache<number>({ maxEntries: 1 });
    const a = c.retain('a');
    const b = c.retain('b');
    c.set('a', 1); c.set('b', 2);
    expect(c.size).toBe(2);
    b();
    a();
    expect(held(c, 'ab')).toBe('a');
  });
});

/** Mounts a component reading `read()`; returns what it shows now. */
function mountReader(read: () => unknown) {
  let shown: unknown;
  const root = createRoot(document.createElement('div'));
  function Reader() {
    const value = read();
    return createElement('i', { ref: () => { shown = value; } });
  }
  act(() => root.render(createElement(Reader)));
  return { value: () => shown, unmount: () => act(() => root.unmount()) };
}

afterEach(() => {
  __resetSessionMessagesStore();
  __resetDispatchCardsStore();
});

describe.each([
  {
    name: 'session messages', none: null, make: () => [] as unknown[], retain: retainSessionMessages,
    publish: (k: string, v: unknown[]) => publishSessionMessages(k, v as ChatMessage[]), read: useSessionMessages,
  },
  {
    name: 'dispatch cards', none: [], make: () => [] as unknown[], retain: retainDispatchCards,
    publish: (k: string, v: unknown[]) => publishDispatchCards(k, v as DispatchCardItem[]), read: useDispatchCards,
  },
])('$name store cap', ({ none, make, retain, publish, read }) => {
  const fill = () => act(() => {
    for (let i = 0; i < RECENT_SESSIONS; i++) publish(`other:${i}`, make());
  });
  /** What a component opening this key now would read. */
  const readNow = (key: string) => {
    const r = mountReader(() => read(key));
    const v = r.value();
    r.unmount();
    return v;
  };

  it('keeps the recent sessions and drops the oldest', () => {
    const oldest = make();
    const recent = make();
    publish('p:oldest', oldest);
    publish('p:recent', recent);
    for (let i = 0; i < RECENT_SESSIONS - 1; i++) publish(`other:${i}`, make());
    expect(readNow('p:recent')).toBe(recent);
    expect(readNow('p:oldest')).not.toBe(oldest);
    expect(readNow('p:oldest')).toEqual(none);
  });

  it('a mounted reader keeps its value, and gets a value published after eviction pressure', () => {
    const mine = make();
    publish('p:mine', mine);
    const r = mountReader(() => read('p:mine'));
    fill();
    act(() => publish('other:last', make()));
    expect(r.value()).toBe(mine);
    const next = make();
    act(() => publish('p:mine', next));
    expect(r.value()).toBe(next);
    r.unmount();
    fill();
    expect(readNow('p:mine')).toEqual(none);
  });

  it('the session on screen stays with no reader mounted', () => {
    const mine = make();
    const release = retain('p:mine');
    publish('p:mine', mine);
    fill();
    expect(readNow('p:mine')).toBe(mine);
    release();
    fill();
    expect(readNow('p:mine')).not.toBe(mine);
  });
});
