/**
 * ChatView's history window (2026-12-04): the pure limit/offset arithmetic in
 * `utils/chatHistoryWindow` and the scroll-to-top trigger in
 * `hooks/useLoadOnTopReach`. The component-level behaviour is covered in
 * ChatView.test.tsx ("Chat history window: …").
 */
import { describe, it, expect, vi } from 'vitest';
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { createElement, useLayoutEffect, useRef } from 'react';
import {
  earliestHeldIndex,
  fetchPageBefore,
  fetchTailFrom,
  tailLimitFrom,
} from '../utils/chatHistoryWindow';
import { useLoadOnTopReach, TOP_REACH_PX } from '../hooks/useLoadOnTopReach';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const PAGE = 100;

/** A daemon log: `/chat?limit&offset` over `rows`, plus `synthetic` uncounted rows per answer. */
function log(rows: number, synthetic = 0) {
  const state = { rows, calls: [] as Array<{ limit: number; offset: number }> };
  function read(limit: number, offset = 0) {
    state.calls.push({ limit, offset });
    const end = state.rows - offset;
    const start = Math.max(0, end - limit);
    const data: string[] = [];
    for (let i = start; i < end; i++) data.push(`row${i}`);
    for (let s = 0; s < synthetic; s++) data.push(`synthetic${s}`);
    return Promise.resolve({ data, total: state.rows });
  }
  return { state, read };
}

describe('chatHistoryWindow arithmetic', () => {
  it('names the earliest held row and the tail size that reaches it', () => {
    expect(earliestHeldIndex(150, 100)).toBe(50);
    expect(earliestHeldIndex(12, 100)).toBe(0); // short session: all on screen
    expect(earliestHeldIndex(0, 0)).toBe(0);
    expect(tailLimitFrom(0, 308, PAGE)).toBe(308);
    expect(tailLimitFrom(50, 120, PAGE)).toBe(PAGE); // never under one page
  });

  it('fetchTailFrom asks once when no rows landed', async () => {
    const { state, read } = log(150);
    const w = await fetchTailFrom((l) => read(l), 50, 150, PAGE);
    expect(state.calls).toEqual([{ limit: 100, offset: 0 }]);
    expect(w).toMatchObject({ total: 150, loadedOffset: 100 });
    expect(earliestHeldIndex(w.total, w.loadedOffset)).toBe(50);
  });

  it('fetchTailFrom re-reads at the size the new total implies (the long-turn case)', async () => {
    // 12 rows on screen from row 0; a turn wrote 296 more.
    const { state, read } = log(308);
    const w = await fetchTailFrom((l) => read(l), 0, 12, PAGE);
    expect(state.calls.map((c) => c.limit)).toEqual([100, 308]);
    expect(w.data[0]).toBe('row0');
    expect(w.loadedOffset).toBe(308);
    expect(earliestHeldIndex(w.total, w.loadedOffset)).toBe(0);
  });

  it('fetchTailFrom keeps chasing rows that land between reads, then stops', async () => {
    const { state, read } = log(300);
    const growing = (l: number) => {
      const p = read(l);
      state.rows += 5; // the turn is still writing
      return p;
    };
    const w = await fetchTailFrom(growing, 0, 12, PAGE);
    expect(state.calls).toHaveLength(3);
    // Whatever came back is self-consistent: offset is what was asked for.
    expect(w.loadedOffset).toBe(state.calls[2].limit);
    expect(w.total - w.loadedOffset).toBeLessThanOrEqual(5);
  });

  it('fetchTailFrom ignores uncounted synthetic rows when sizing the window', async () => {
    const { state, read } = log(150, 7);
    const w = await fetchTailFrom((l) => read(l), 50, 150, PAGE);
    expect(state.calls).toHaveLength(1);
    expect(w.data).toHaveLength(107);
    expect(w.loadedOffset).toBe(100);
  });

  it('fetchPageBefore reads the page right before the earliest row', async () => {
    const { state, read } = log(250);
    const w = await fetchPageBefore((o, l) => read(l, o), 150, 250, PAGE);
    expect(state.calls).toEqual([{ limit: 100, offset: 100 }]);
    expect(w.data[0]).toBe('row50');
    expect(w.data[w.data.length - 1]).toBe('row149');
    expect(earliestHeldIndex(w.total, w.loadedOffset)).toBe(50);
  });

  it('fetchPageBefore corrects a stale offset after live rows landed', async () => {
    // Window measured at total 150 (earliest 50); 10 rows landed since.
    const { state, read } = log(160);
    const w = await fetchPageBefore((o, l) => read(l, o), 50, 150, PAGE);
    expect(state.calls.map((c) => c.offset)).toEqual([100, 110]);
    expect(w.data[0]).toBe('row0');
    expect(w.data[w.data.length - 1]).toBe('row49');
    expect(earliestHeldIndex(w.total, w.loadedOffset)).toBe(0);
  });
});

describe('useLoadOnTopReach', () => {
  function mount(enabled: { current: boolean }) {
    const geo = { top: 3000, height: 5000 };
    const el = document.createElement('div');
    Object.defineProperty(el, 'scrollTop', { configurable: true, get: () => geo.top });
    Object.defineProperty(el, 'scrollHeight', { configurable: true, get: () => geo.height });
    const onReachTop = vi.fn();
    const handle: { onScroll: () => void } = { onScroll: () => {} };
    function Probe({ on }: { on: boolean }) {
      const ref = useRef<HTMLElement | null>(el);
      const onScroll = useLoadOnTopReach(ref, on, onReachTop);
      useLayoutEffect(() => { handle.onScroll = onScroll; });
      return null;
    }
    const root = createRoot(document.createElement('div'));
    const render = () => act(() => { root.render(createElement(Probe, { on: enabled.current })); });
    render();
    const scroll = (top: number, height = geo.height) => {
      geo.top = top;
      geo.height = height;
      handle.onScroll();
    };
    return { scroll, onReachTop, render };
  }

  it('fires once when the reader scrolls up into the top zone, re-arms after leaving it', () => {
    const { scroll, onReachTop } = mount({ current: true });
    scroll(3000);
    scroll(1000);
    expect(onReachTop).not.toHaveBeenCalled();
    scroll(TOP_REACH_PX - 10);
    expect(onReachTop).toHaveBeenCalledTimes(1);
    scroll(20);
    scroll(0);
    expect(onReachTop).toHaveBeenCalledTimes(1);
    scroll(TOP_REACH_PX + 500); // e.g. the prepend compensation moved the view down
    scroll(0);
    expect(onReachTop).toHaveBeenCalledTimes(2);
  });

  it('does not fire on a downward move, a first event, or a height change', () => {
    const { scroll, onReachTop } = mount({ current: true });
    scroll(0); // first event: nothing to compare with
    scroll(50); // moving down inside the zone (a pin starting from the top)
    scroll(3000, 5000);
    scroll(40, 800); // content swapped: scrollTop clamped up
    expect(onReachTop).not.toHaveBeenCalled();
  });

  it('does not fire while disabled (no more history, or a page in flight)', () => {
    const enabled = { current: false };
    const { scroll, onReachTop, render } = mount(enabled);
    scroll(3000);
    scroll(0);
    expect(onReachTop).not.toHaveBeenCalled();
    enabled.current = true;
    render();
    scroll(3000);
    scroll(10);
    expect(onReachTop).toHaveBeenCalledTimes(1);
  });

  it('treats iOS rubber-banding (negative scrollTop) as the top', () => {
    const { scroll, onReachTop } = mount({ current: true });
    scroll(400);
    scroll(-30);
    expect(onReachTop).toHaveBeenCalledTimes(1);
  });
});
