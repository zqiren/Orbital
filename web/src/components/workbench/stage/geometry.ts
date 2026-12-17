// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The stage's thread maths (2026-12-17, the approved prototype's
 * `drawPaths`). The layout itself is CSS (three equal thirds and the
 * `--st-*` / `--tile-*` variables in stage.css); this only turns the boxes
 * CSS produced into the threads drawn over them, so nothing here positions
 * an element.
 */

export interface Pt { x: number; y: number }

/** How far past the source tiles' inner edge a thread starts, and before the
 *  project tiles' inner edge it ends (the same gap on both sides). */
export const THREAD_INSET = 12;

/** A horizontal S-curve from one point to another. */
export function curve(x0: number, y0: number, x1: number, y1: number): string {
  const dx = (x1 - x0) * 0.58;
  const f = (n: number) => n.toFixed(1);
  return `M${f(x0)} ${f(y0)} C${f(x0 + dx)} ${f(y0)} ${f(x1 - dx)} ${f(y1)} ${f(x1)} ${f(y1)}`;
}

/**
 * Where a thread meets the router's rim: on the side it comes from, at an
 * angle towards its tile (clamped, so far tiles do not wrap round the top).
 */
export function rim(side: 'left' | 'right', y: number, c: Pt, r: number): Pt {
  const a = Math.max(-0.75, Math.min(0.75, (y - c.y) / 160));
  const x = side === 'left' ? c.x - r * Math.cos(a) : c.x + r * Math.cos(a);
  return { x, y: c.y + r * Math.sin(a) };
}

/** A thread's stroke: busier routes a little heavier (1 → 0.9px, 5+ → 2.18px). */
export function strokeFor(n: number): number {
  return Math.round((0.9 + Math.min(Math.max(n, 1) - 1, 4) * 0.32) * 100) / 100;
}

/** The left half of a route: source tile → router rim. */
export function leftPath(x: number, y: number, c: Pt, r: number): string {
  const e = rim('left', y, c, r);
  return curve(x, y, e.x, e.y);
}

/** The right half of a route: router rim → project tile. */
export function rightPath(x: number, y: number, c: Pt, r: number): string {
  const s = rim('right', y, c, r);
  return curve(s.x, s.y, x, y);
}
