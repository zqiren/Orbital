// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * Spec 228 step 1 — the opening operation, with the real useAutoScroll over a
 * stand-in transcript whose geometry follows its scrollTop (jsdom has none).
 */
import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const apiMock = vi.fn(async (..._a: unknown[]) => ({}) as unknown);
vi.mock('../config', () => ({ api: (...a: unknown[]) => apiMock(...a) }));

import { useAutoScroll } from './useAutoScroll';
import { useReadState, type ReadStateInput, type ShownHistory } from './useReadState';
import { __resetCheckedMarks } from './useSeenReplies';
import type { ReadRow } from '../utils/readState';

const NOW = Date.now();
const at = (min: number) => new Date(NOW - 3_600_000 + min * 60_000).toISOString();
const VIEW = 500;

/** A transcript: each entry is a reply (`at`) or other rows, `h` px tall. */
interface Part { at?: string; h: number; blocks?: number }
function transcript() {
  const el = document.createElement('div');
  document.body.appendChild(el);
  let top = 0;
  let total = 0;
  const clamp = (v: number) => Math.max(0, Math.min(v, total - VIEW));
  Object.defineProperty(el, 'scrollTop', { get: () => top, set: (v: number) => { top = clamp(v); } });
  Object.defineProperty(el, 'scrollHeight', { get: () => Math.max(VIEW, total) });
  Object.defineProperty(el, 'clientHeight', { get: () => VIEW });
  el.getBoundingClientRect = () => ({ top: 0, bottom: VIEW, height: VIEW }) as DOMRect;
  const rect = (node: Element, y: number, h: number) => {
    node.getBoundingClientRect = () => ({ top: y - top, bottom: y + h - top, height: h }) as DOMRect;
  };
  const draw = (parts: Part[]) => {
    el.innerHTML = '';
    total = 0;
    for (const p of parts) {
      const node = document.createElement('div');
      if (p.at) node.setAttribute('data-reply-at', p.at);
      rect(node, total, p.h);
      const n = p.blocks ?? 0;
      if (n > 0) {
        const md = document.createElement('div');
        md.className = 'markdown-content';
        for (let i = 0; i < n; i++) {
          const b = document.createElement('p');
          rect(b, total + (i * p.h) / n, p.h / n);
          md.appendChild(b);
        }
        node.appendChild(md);
      }
      el.appendChild(node);
      total += p.h;
    }
    top = clamp(top);
  };
  return { el, draw, get top() { return top; }, set top(v: number) { top = clamp(v); }, get max() { return total - VIEW; } };
}

const LONG: Part[] = [{ h: 100 }, { at: at(5), h: 2000, blocks: 20 }];
const SHORT: Part[] = [{ h: 900 }, { at: at(5), h: 100, blocks: 1 }];
const unread = (over: Partial<ReadRow> = {}): ReadRow => ({
  status: 'idle', last_user_at: at(1), last_reply_at: at(5), first_reply_at: at(5), checked_reply_at: null,
  marked_unread: false, reading: null, ...over,
});
const shown = (session: string, revision: number, source: ShownHistory['source'] = 'fetched'): ShownHistory =>
  ({ session, revision, source });

let t: ReturnType<typeof transcript>;
let frames: FrameRequestCallback[];
let focused = true;
const flushFrames = () => act(() => { const f = frames; frames = []; f.forEach((cb) => cb(0)); });
const posts = (what: 'checked' | 'reading') =>
  apiMock.mock.calls.filter((c) => c[0] === `/api/v2/workbench/${what}`)
    .map((c) => JSON.parse((c[1] as { body: string }).body));

type Props = Partial<Omit<ReadStateInput, 'scrollRef' | 'composerRef' | 'landAt'>>;
function open(first: Props) {
  const base = {
    projectId: 'p', enabled: true, rowKey: first.sessionId, listSettled: true, working: false, shown: null,
    items: 0, earliestAt: at(0), hasOlder: false, onLanded: () => {}, row: undefined, sessionId: undefined,
  };
  const scrollRef = { current: t.el as HTMLElement };
  const composerRef = { current: null };
  const hook = renderHook((p: Props) => {
    const scroll = useAutoScroll(scrollRef);
    const read = useReadState({
      ...base, ...p, rowKey: p.rowKey ?? p.sessionId, scrollRef, composerRef, landAt: scroll.landAt,
    } as ReadStateInput);
    return { scroll, read };
  }, { initialProps: first });
  let props = first;
  return {
    ...hook,
    set: (next: Props) => { props = { ...props, ...next }; act(() => hook.rerender(props)); },
    /** What ChatView does on a session switch. */
    pin: () => act(() => hook.result.current.scroll.reset()),
    scrollTo: (y: number) => act(() => {
      vi.setSystemTime(Date.now() + 1000);
      t.top = y;
      hook.result.current.scroll.onScroll();
      hook.result.current.read.check();
    }),
  };
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['Date'], now: NOW });
  __resetCheckedMarks();
  apiMock.mockReset().mockResolvedValue({});
  frames = [];
  focused = true;
  vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => { frames.push(cb); return frames.length; });
  vi.spyOn(document, 'hasFocus').mockImplementation(() => focused);
  t = transcript();
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  document.body.innerHTML = '';
});

describe('opening', () => {
  it('a long reply opens at its start, and opening alone reads nothing', () => {
    const v = open({ sessionId: 'a', row: unread() });
    v.pin();
    t.draw(LONG);
    v.set({ shown: shown('a', 1), items: 1 });
    expect(t.top).toBe(100 - 72);
    flushFrames(); // the switch's bottom pin is dead
    expect(t.top).toBe(28);
    expect(posts('checked')).toEqual([]);
    v.scrollTo(t.max);
    expect(posts('checked')).toEqual([{ project_id: 'p', session_id: 'a', reply_at: at(5) }]);
  });

  it('a short reply is read after the landing and not before', () => {
    const v = open({ sessionId: 'a', row: unread() });
    v.pin();
    t.draw(SHORT);
    v.set({ items: 1 }); // drawn, but nothing says whose it is
    expect(posts('checked')).toEqual([]);
    v.set({ shown: shown('a', 1, 'cached') });
    expect(posts('checked')).toEqual([]);
    v.set({ shown: shown('a', 2) });
    expect(posts('checked')).toHaveLength(1);
    expect(v.result.current.scroll.isAtBottom).toBe(true); // and the view still follows
  });

  it('nothing is read while the previous session is still drawn', () => {
    t.draw(SHORT);
    const v = open({ sessionId: 'a', row: unread({ checked_reply_at: at(5) }), shown: shown('a', 1), items: 1 });
    v.set({ sessionId: 'b', row: unread() });
    v.scrollTo(t.max);
    expect(posts('checked')).toEqual([]);
  });

  it('a cached page, then the fetched one: lands on both, done on the second', () => {
    const v = open({ sessionId: 'a', row: unread() });
    t.draw(LONG);
    v.set({ shown: shown('a', 1, 'cached'), items: 1 });
    expect(t.top).toBe(28);
    t.draw([{ h: 700 }, ...LONG]);
    v.set({ shown: shown('a', 2), items: 2 });
    expect(t.top).toBe(728);
    t.draw([{ h: 900 }, ...LONG]);
    v.set({ shown: shown('a', 3), items: 3 }); // a later catch-up does not land again
    expect(t.top).toBe(728);
  });

  it('a half-read session opens at the block the user stopped at', () => {
    const v = open({ sessionId: 'a', row: unread({ reading: { reply_at: at(5), stop_at: at(5), block: 7 } }) });
    t.draw(LONG);
    v.set({ shown: shown('a', 1), items: 1 });
    expect(t.top).toBe(100 + 700 - 72);
  });

  it('the list answering late still lands, unless the user moved first', () => {
    t.draw(LONG);
    const v = open({ sessionId: 'a', shown: shown('a', 1), items: 1, listSettled: false });
    v.set({ row: unread(), listSettled: true });
    expect(t.top).toBe(28);
    const w = open({ sessionId: 'b', listSettled: false });
    t.top = t.max;
    act(() => w.result.current.read.touch());
    w.set({ row: unread(), listSettled: true, shown: shown('b', 1), items: 1 });
    expect(t.top).toBe(t.max);
  });

  it('a cached list that says "read" waits for the fresh one', () => {
    t.draw(LONG);
    const v = open({ sessionId: 'a', row: unread({ checked_reply_at: at(5) }), shown: null, listSettled: false });
    v.set({ shown: shown('a', 1), items: 1 });
    v.set({ row: unread(), listSettled: true });
    expect(t.top).toBe(28);
    expect(posts('checked')).toEqual([]);
  });

  it('a landing lights no "new messages" button and holds its place while content above grows', () => {
    const ros: ResizeObserverCallback[] = [];
    vi.stubGlobal('ResizeObserver', class {
      constructor(cb: ResizeObserverCallback) { ros.push(cb); }
      observe() {} unobserve() {} disconnect() {}
    });
    const landed = vi.fn();
    const v = open({ sessionId: 'a', row: unread(), onLanded: landed });
    t.draw(LONG);
    v.set({ shown: shown('a', 1), items: 1 });
    expect(landed).toHaveBeenCalledTimes(1);
    expect(v.result.current.scroll.showJumpButton).toBe(false);
    t.draw([{ h: 40 }, ...LONG]);
    act(() => ros.forEach((cb) => cb([], {} as ResizeObserver)));
    expect(t.top).toBe(68);
  });
});

describe('an opening never stays pending', () => {
  it.each<[string, Props]>([
    ['a working session', { working: true, shown: shown('a', 1), items: 1 }],
    ['an empty history', { shown: shown('a', 1, 'empty'), items: 1 }],
    ['a fetch that failed on a cached page', { shown: shown('a', 2, 'failed'), items: 1 }],
  ])('%s', (_n, how) => {
    const v = open({ sessionId: 'a', row: unread() });
    v.set(how);
    v.set({ working: false });
    t.draw(SHORT);
    v.set({ shown: shown('a', 3), items: 3 });
    v.scrollTo(t.max);
    expect(posts('checked')).toHaveLength(1);
  });

  it('a session that is working opens at the bottom at once', () => {
    t.draw(LONG);
    const v = open({ sessionId: 'a', row: unread({ status: 'running' }), working: true });
    v.pin();
    v.set({ shown: shown('a', 1), items: 1 });
    flushFrames();
    expect(t.top).toBe(t.max);
  });

  it('one that goes to work while its history loads is not moved later', () => {
    const v = open({ sessionId: 'a', row: unread() });
    v.pin();
    v.set({ working: true });
    t.draw(LONG);
    v.set({ shown: shown('a', 1), items: 1 });
    flushFrames();
    expect(t.top).toBe(t.max);
  });

  it('the user\'s own scroll drops it', () => {
    const v = open({ sessionId: 'a', row: unread() });
    act(() => v.result.current.read.touch());
    t.draw(LONG);
    t.top = 600;
    v.set({ shown: shown('a', 1), items: 1 });
    expect(t.top).toBe(600);
  });
});

describe('what counts as read', () => {
  const settled = (parts: Part[], over: Partial<ReadRow> = {}, p: Props = {}) => {
    t.draw(parts);
    return open({ sessionId: 'a', row: unread(over), shown: shown('a', 1), items: 1, ...p });
  };

  it('not without the window\'s focus; then on its return', () => {
    focused = false;
    const v = open({ sessionId: 'a', row: unread() });
    t.draw(SHORT);
    v.set({ shown: shown('a', 1), items: 1 });
    expect(posts('checked')).toEqual([]);
    focused = true;
    act(() => { window.dispatchEvent(new Event('focus')); });
    expect(posts('checked')).toHaveLength(1);
  });

  it('a newer reply is not read by an older one\'s end', () => {
    const v = open({ sessionId: 'a', row: unread({ last_reply_at: at(8) }) });
    t.draw(SHORT); // the page does not have the newer reply yet
    v.set({ shown: shown('a', 1), items: 1 });
    v.scrollTo(t.max);
    expect(posts('checked')).toEqual([]);
  });

  it('a reply drawn live is read only once the stored history names it', () => {
    const v = settled([{ h: 900 }, { h: 100 }], { checked_reply_at: at(2) });
    v.scrollTo(t.max);
    expect(posts('checked')).toEqual([]);
    t.draw(SHORT);
    v.set({ shown: shown('a', 2), items: 2 });
    v.scrollTo(t.max);
    expect(posts('checked')).toHaveLength(1);
  });

  it('a partial landing goes to the newest reply and reads nothing until the rest is loaded', () => {
    const row = unread({ last_reply_at: at(9), first_reply_at: at(3) });
    const v = open({ sessionId: 'a', row, hasOlder: true, earliestAt: at(6) });
    t.draw([{ h: 900 }, { at: at(9), h: 100, blocks: 1 }]);
    v.set({ shown: shown('a', 1), items: 1 });
    v.scrollTo(t.max);
    expect(posts('checked')).toEqual([]);
    v.set({ sessionId: 'b', row: undefined }); // leaving keeps no place either
    expect(posts('reading')).toEqual([]);
    v.set({ sessionId: 'a', row });
    v.set({ shown: shown('a', 2), items: 2 });
    t.draw([{ at: at(3), h: 300, blocks: 1 }, { h: 900 }, { at: at(9), h: 100, blocks: 1 }]);
    v.set({ earliestAt: at(2), items: 3 });
    v.scrollTo(t.max);
    expect(posts('checked')).toHaveLength(1);
  });

  it('150 tool steps with one reply at the end is not partial', () => {
    const v = open({ sessionId: 'a', row: unread({ first_reply_at: at(5) }), hasOlder: true, earliestAt: at(2) });
    t.draw(SHORT);
    v.set({ shown: shown('a', 1), items: 1 });
    expect(posts('checked')).toHaveLength(1);
  });

  it('marked unread by hand: the flag clears with the reply; marked while open, it holds', () => {
    const v = open({ sessionId: 'a', row: unread({ checked_reply_at: at(5), marked_unread: true }) });
    t.draw(SHORT);
    v.set({ shown: shown('a', 1), items: 1 });
    expect(posts('checked')).toHaveLength(1);
    v.set({ row: unread({ checked_reply_at: at(5) }) });
    v.set({ row: unread({ checked_reply_at: at(5), marked_unread: true }) });
    v.scrollTo(t.max);
    expect(posts('checked')).toHaveLength(1);
    v.set({ sessionId: 'b', row: undefined });
    expect(posts('reading')).toEqual([]);
  });

  it('marked unread with nothing answered: having it on screen clears it', () => {
    const v = open({ sessionId: 'a', row: unread({ last_reply_at: null, first_reply_at: null, marked_unread: true }) });
    v.set({ shown: shown('a', 1, 'empty') });
    expect(posts('checked')).toEqual([{ project_id: 'p', session_id: 'a' }]);
  });

  it('a write that fails is not repeated by the redraw it causes', async () => {
    apiMock.mockRejectedValue(new Error('down'));
    const v = open({ sessionId: 'a', row: unread() });
    t.draw(SHORT);
    v.set({ shown: shown('a', 1), items: 1 });
    await act(async () => {});
    v.set({ items: 2, row: unread() });
    expect(posts('checked')).toHaveLength(1);
    v.scrollTo(t.max);
    expect(posts('checked')).toHaveLength(2);
  });

  it('the reading pane neither lands, reads nor keeps a place', () => {
    t.draw(SHORT);
    const v = open({ sessionId: 'a', row: unread(), shown: shown('a', 1), items: 1, enabled: false });
    v.scrollTo(t.max);
    v.unmount();
    expect(apiMock).not.toHaveBeenCalled();
  });
});

describe('leaving', () => {
  function halfway() {
    const v = open({ sessionId: 'a', row: unread() });
    t.draw(LONG);
    v.set({ shown: shown('a', 1), items: 1 });
    v.scrollTo(700);
    return v;
  }
  const PLACE = { project_id: 'p', session_id: 'a', reply_at: at(5), stop_at: at(5), block: 6 };

  it('to another session, or off the page, keeps the place', () => {
    const v = halfway();
    v.set({ sessionId: 'b', row: undefined });
    expect(posts('reading')).toEqual([PLACE]);
    expect(posts('checked')).toEqual([]);
    v.unmount();
    expect(posts('reading')).toHaveLength(1);
    apiMock.mockClear();
    t.top = 0;
    halfway().unmount();
    expect(posts('reading')).toEqual([PLACE]);
  });

  it('hiding the page keeps it too, once', () => {
    halfway();
    vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('hidden');
    act(() => {
      document.dispatchEvent(new Event('visibilitychange'));
      window.dispatchEvent(new Event('pagehide'));
    });
    expect(posts('reading')).toEqual([PLACE]);
  });

  it('after the end was in view, or before the landing, keeps nothing', () => {
    const v = halfway();
    v.scrollTo(t.max);
    v.set({ row: unread({ checked_reply_at: at(5) }) });
    v.set({ sessionId: 'b', row: unread() });
    v.set({ sessionId: 'c', row: undefined });
    expect(posts('reading')).toEqual([]);
  });
});
