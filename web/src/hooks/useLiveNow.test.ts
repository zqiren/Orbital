import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { formatCapsuleDuration } from '../utils/toolBreakdown';
import { liveEnd, useLiveNow } from './useLiveNow';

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
