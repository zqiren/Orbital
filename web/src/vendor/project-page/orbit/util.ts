// SPDX-License-Identifier: GPL-3.0-or-later
//
// The galaxy's small shared helpers (pure). `hash` and `clamp` are the
// Tree's own (canopy/scene.ts), so a path lands on the same numbers in both
// pictures.

export { clamp, hash } from '../canopy/scene.ts';
import { clamp } from '../canopy/scene.ts';

export type RGB = [number, number, number];
/** [x, y, w, h] */
export type Box = [number, number, number, number];

export const TAU = Math.PI * 2;
export const GOLD = Math.PI * (3 - Math.sqrt(5));
export const DAY = 864e5;

export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
/** smoothstep from a to b */
export const sstep = (a: number, b: number, x: number) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
export const rgba = (c: RGB, a: number) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
export const mixc = (a: RGB, b: RGB, t: number): RGB => [0, 1, 2].map((i) => Math.round(a[i] + (b[i] - a[i]) * t)) as RGB;
export const hitBox = (a: Box | number[], b: Box | number[]) => a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3];
export const rectDist = (b: Box | number[], x: number, y: number) => Math.hypot(x - clamp(x, b[0], b[0] + b[2]), y - clamp(y, b[1], b[1] + b[3]));
