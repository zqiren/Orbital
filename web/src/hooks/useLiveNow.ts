import { useEffect, useState } from 'react';

/**
 * The current time, re-read once a second while `active` — the clock behind
 * a running step's timer. A live capsule's own `ended_at` only moves when an
 * agent event arrives, so a timer drawn from it stalls between events and
 * then jumps.
 *
 * Durations are rounded to whole seconds, so the displayed value changes
 * when `now - anchorMs` crosses a half second. Each tick is scheduled just
 * past the next such crossing (not on a free-running interval), so the
 * timer steps by exactly one and never skips a second.
 */
export function useLiveNow(active: boolean, anchorMs = 0): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    let timer: ReturnType<typeof setTimeout>;
    const tick = () => {
      const t = Date.now();
      setNow(t);
      const elapsed = t - anchorMs;
      // Under a second reads "<1s" and turns to "1s" at the full second;
      // from there the rounded value turns at each half second.
      const next = elapsed < 1000 ? 1000 : Math.floor((elapsed - 500) / 1000) * 1000 + 1500;
      timer = setTimeout(tick, Math.max(next - elapsed, 0) + 20);
    };
    timer = setTimeout(tick, 0);
    return () => clearTimeout(timer);
  }, [active, anchorMs]);
  return now;
}

/** A running timer's end: the clock, never behind the last event seen. */
export function liveEnd(now: number, lastEventMs: number | null): number {
  return Math.max(now, lastEventMs ?? 0);
}
