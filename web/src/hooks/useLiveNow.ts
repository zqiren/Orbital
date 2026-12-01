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
 *
 * In a hidden tab nothing is scheduled: the tick that finds the document
 * hidden is the last one, and the tab becoming visible reads the clock again
 * at once (the timer catches up in one step, then counts on).
 */
export function useLiveNow(active: boolean, anchorMs = 0): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const tick = () => {
      timer = undefined;
      if (document.hidden) return;
      const t = Date.now();
      setNow(t);
      const elapsed = t - anchorMs;
      // Under a second reads "<1s" and turns to "1s" at the full second;
      // from there the rounded value turns at each half second.
      const next = elapsed < 1000 ? 1000 : Math.floor((elapsed - 500) / 1000) * 1000 + 1500;
      timer = setTimeout(tick, Math.max(next - elapsed, 0) + 20);
    };
    const onVisibility = () => {
      if (document.hidden) return;
      if (timer !== undefined) clearTimeout(timer);
      tick();
    };
    timer = setTimeout(tick, 0);
    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      if (timer !== undefined) clearTimeout(timer);
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, [active, anchorMs]);
  return now;
}

/** A running timer's end: the clock, never behind the last event seen. */
export function liveEnd(now: number, lastEventMs: number | null): number {
  return Math.max(now, lastEventMs ?? 0);
}

/**
 * The last end each running timer showed, by timer key. Module-level so it
 * outlives the component: leaving the session and coming back must not move
 * a stopped timer either. Bounded; the oldest entries go first.
 */
const heldEnds = new Map<string, number>();
const HELD_ENDS_MAX = 400;

function holdEnd(key: string, endMs: number) {
  const prev = heldEnds.get(key);
  if (prev !== undefined && prev >= endMs) return;
  heldEnds.delete(key);
  heldEnds.set(key, endMs);
  if (heldEnds.size > HELD_ENDS_MAX) {
    const oldest = heldEnds.keys().next().value;
    if (oldest !== undefined) heldEnds.delete(oldest);
  }
}

/**
 * The end a timer draws its duration to. Running: `liveEndMs` (the clock).
 * Not running: the end on record (`restEndMs`), but never earlier than the
 * last end this timer showed while it ran. A run that ends with no closing
 * event (Stop, a crash, the status going idle) leaves the record at the last
 * event seen, and the timer would otherwise jump back to it.
 *
 * A timer that never ran live here returns `restEndMs` untouched.
 */
export function useHeldEnd(
  key: string,
  running: boolean,
  liveEndMs: number,
  restEndMs: number | null,
): number | null {
  useEffect(() => {
    if (running) holdEnd(key, liveEndMs);
  }, [key, running, liveEndMs]);
  if (running) return liveEndMs;
  const held = heldEnds.get(key);
  if (held === undefined) return restEndMs;
  return Math.max(held, restEndMs ?? 0);
}

/** Tests only. */
export function __resetHeldEnds() {
  heldEnds.clear();
}
