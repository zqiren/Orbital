import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { formatCapsuleDuration } from '../utils/toolBreakdown';
import { __resetHeldEnds, liveEnd, useHeldEnd, useLiveNow } from './useLiveNow';

describe('useLiveNow', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-11-30T00:00:00.000Z'));
  });
  afterEach(() => vi.useRealTimers());

  it('counts every second with no event arriving: 0, 1, 2 … never a jump', () => {
    // Started 300 ms ago: an arbitrary phase against the wall clock.
    const start = Date.now() - 300;
    const { result } = renderHook(() => useLiveNow(true, start));
    const shown: string[] = [];
    for (let i = 0; i < 12 * 4; i++) {
      act(() => { vi.advanceTimersByTime(250); });
      const d = formatCapsuleDuration(start, liveEnd(result.current, null));
      if (shown[shown.length - 1] !== d) shown.push(d);
    }
    expect(shown).toEqual(['<1s', ...Array.from({ length: 12 }, (_, k) => `${k + 1}s`)]);
  });

  it('stands still when not active', () => {
    const { result } = renderHook(() => useLiveNow(false, 0));
    const before = result.current;
    act(() => { vi.advanceTimersByTime(5000); });
    expect(result.current).toBe(before);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('stops its timer when the step ends', () => {
    const { rerender } = renderHook(({ on }) => useLiveNow(on, 0), { initialProps: { on: true } });
    act(() => { vi.advanceTimersByTime(1500); });
    rerender({ on: false });
    expect(vi.getTimerCount()).toBe(0);
  });

  it('never runs behind the last event', () => {
    expect(liveEnd(1000, 4000)).toBe(4000);
    expect(liveEnd(5000, 4000)).toBe(5000);
    expect(liveEnd(5000, null)).toBe(5000);
  });
});

describe('useLiveNow in a hidden tab', () => {
  let hidden = false;
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-11-30T00:00:00.000Z'));
    hidden = false;
    Object.defineProperty(document, 'hidden', { configurable: true, get: () => hidden });
  });
  afterEach(() => {
    vi.useRealTimers();
    delete (document as unknown as Record<string, unknown>).hidden;
  });
  const setHidden = (v: boolean) => {
    hidden = v;
    document.dispatchEvent(new Event('visibilitychange'));
  };

  it('schedules nothing while hidden and catches up when shown again', () => {
    const start = Date.now();
    const { result } = renderHook(() => useLiveNow(true, start));
    act(() => { vi.advanceTimersByTime(2600); });
    expect(formatCapsuleDuration(start, result.current)).toBe('3s');
    act(() => { setHidden(true); });
    act(() => { vi.advanceTimersByTime(1100); });
    expect(vi.getTimerCount()).toBe(0);
    const frozen = result.current;
    act(() => { vi.advanceTimersByTime(60_000); });
    expect(result.current).toBe(frozen);
    expect(vi.getTimerCount()).toBe(0);
    act(() => { setHidden(false); });
    expect(formatCapsuleDuration(start, result.current)).toBe('1m 4s');
    // And it is counting again.
    act(() => { vi.advanceTimersByTime(1000); });
    expect(formatCapsuleDuration(start, result.current)).toBe('1m 5s');
  });

  it('removes its visibility listener when the step ends', () => {
    const { rerender } = renderHook(({ on }) => useLiveNow(on, 0), { initialProps: { on: true } });
    rerender({ on: false });
    act(() => { setHidden(true); setHidden(false); });
    expect(vi.getTimerCount()).toBe(0);
  });
});

describe('useHeldEnd', () => {
  beforeEach(() => __resetHeldEnds());

  it('running: the live end; stopped with no later end on record: the last one shown', () => {
    const { result, rerender } = renderHook(
      ({ running, live, rest }) => useHeldEnd('k1', running, live, rest),
      { initialProps: { running: true, live: 10_000, rest: 4000 as number | null } },
    );
    expect(result.current).toBe(10_000);
    rerender({ running: true, live: 129_000, rest: 4000 });
    expect(result.current).toBe(129_000);
    // The run ends with no closing event: the record still says 4 s.
    rerender({ running: false, live: 129_400, rest: 4000 });
    expect(result.current).toBe(129_000);
  });

  it('a later end on record wins', () => {
    const { result, rerender } = renderHook(
      ({ running, live, rest }) => useHeldEnd('k2', running, live, rest),
      { initialProps: { running: true, live: 10_000, rest: null as number | null } },
    );
    rerender({ running: false, live: 10_000, rest: 12_500 });
    expect(result.current).toBe(12_500);
  });

  it('never ran here: the record, untouched', () => {
    const { result } = renderHook(() => useHeldEnd('k3', false, 999_999, 7000));
    expect(result.current).toBe(7000);
    const none = renderHook(() => useHeldEnd('k4', false, 999_999, null));
    expect(none.result.current).toBeNull();
  });

  it('survives a remount (switching session and back)', () => {
    const first = renderHook(() => useHeldEnd('k5', true, 50_000, 1000));
    first.unmount();
    const again = renderHook(() => useHeldEnd('k5', false, 0, 1000));
    expect(again.result.current).toBe(50_000);
  });
});
