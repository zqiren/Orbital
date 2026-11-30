// SPDX-License-Identifier: GPL-3.0-or-later
//
// The project's memory files as the roots of its tree. Pure: no DOM.
//
// Four roots from the foot of the trunk, below the ground, in a fixed order. Goals (one text, no entries) is the taproot,
// straight down and short. Now, Decisions and Lessons spread sideways a third of a turn apart, shallow and wide: each
// entry of the file is a fine rootlet off its root, so a file of 114 entries is a visibly fuller root than one of 5. A
// root forks like the crown's sprays do (forksOf, splitOrdered), in the order its entries were written: the oldest
// rootlets nearest the trunk, the newest furthest out. A rootlet's tip carries the agent that wrote the entry (or none)
// and whether it is new since the last visit.
//
// Sizes are shares of `scale` (the crown's reach): a sapling has small roots, a big tree wide ones.

import type { V } from './scene.ts';
import { forksOf, splitOrdered } from './layouts.ts';

type HashFn = (s: string) => number;
const TAU = Math.PI * 2;
const clamp01 = (x: number) => (x < 0.04 ? 0.04 : x > 1 ? 1 : x);

/** One memory file as the roots take it. */
export interface RootIn {
  key: string;
  /** entries; null for goals (one text): a plain taproot */
  count: number | null;
  /** its entries, in the file's order: the agent that wrote each (index in the tree's agents, -1: none or not drawn),
   *  when it was written (ms, NaN unknown), and whether it is new since the last visit */
  entries: Array<{ a: number; t: number; fresh: boolean }>;
}

/** The most rootlets one root draws: past this many entries the root only grows longer (and its count says the rest). */
export const ROOTLET_CAP = 160;
/** The order the roots stand in, round the foot. */
export const ROOT_ORDER = ['goals', 'state', 'decisions', 'lessons'];

/** How many rootlets a file's root carries: one per entry up to ROOTLET_CAP; none for goals (null count). */
export const rootletCount = (r: RootIn) => (r.count === null ? 0 : Math.min(ROOTLET_CAP, r.entries.length));

/** A stretch of root, or (tip >= 0) a rootlet. d0, d1: how far along its root it starts and ends, 0..1 (for growing in). */
export interface RootSeg {
  from: V; to: V; root: number;
  /** the entries it carries (a rootlet: 1; a bare root: 0) */
  w: number;
  d0: number; d1: number;
  /** a rootlet: the entry's agent (-1 none) and freshness */
  tip: boolean; a: number; fresh: boolean;
}
export interface RootEnd { key: string; root: number; count: number | null; at: V; tap: boolean }
export interface RootGeo { segs: RootSeg[]; ends: RootEnd[]; pts: number[] }

const add = (a: V, b: V): V => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a: V, s: number): V => [a[0] * s, a[1] * s, a[2] * s];
const norm = (a: V): V => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
/** turned round the upright by `ang` */
const rotY = (v: V, ang: number): V => { const c = Math.cos(ang), s = Math.sin(ang); return [v[0] * c - v[2] * s, v[1], v[0] * s + v[2] * c]; };
/** a direction with its fall held to `lo`..`hi` of its length (a root runs shallow) */
const fall = (v: V, y: number): V => { const h = Math.hypot(v[0], v[2]) || 1; return norm([v[0] / h, y, v[2] / h]); };

/** a lateral root's reach, as a share of `scale`, by its entries: a bare root a stub, a full one the whole of it */
export const reachOf = (n: number) => 0.32 + 0.68 * Math.min(1, Math.log(1 + n) / Math.log(1 + ROOTLET_CAP));

/**
 * Lays out the roots. Deterministic: a function of the project's key, the files and their entries only.
 * `scale`: how far the fullest root reaches (world units).
 */
export function layoutRoots(roots: RootIn[], o: { key: string; hash: HashFn; scale: number }): RootGeo {
  const segs: RootSeg[] = [], ends: RootEnd[] = [];
  const { hash, scale } = o, K = o.key + '|roots|';
  const ordered = ROOT_ORDER.map((k) => roots.findIndex((r) => r.key === k)).filter((i) => i >= 0);
  const lateral = ordered.filter((i) => roots[i].count !== null);
  const phase = hash(K + 'ph') * TAU;
  ordered.forEach((ri) => {
    const r = roots[ri], kk = K + r.key;
    if (r.count === null) {
      // the taproot: straight down, a little crooked, two short stretches
      const L = scale * 0.34, bend: V = [(hash(kk + 'x') - 0.5) * 0.25, -1, (hash(kk + 'z') - 0.5) * 0.25];
      const m = add([0, 0, 0], mul(norm(bend), L * 0.55)), e = add(m, mul(norm([-bend[0] * 0.6, -1, -bend[2] * 0.6]), L * 0.45));
      segs.push({ from: [0, 0, 0], to: m, root: ri, w: 30, d0: 0, d1: 0.55, tip: false, a: -1, fresh: false });
      segs.push({ from: m, to: e, root: ri, w: 12, d0: 0.55, d1: 1, tip: false, a: -1, fresh: false });
      ends.push({ key: r.key, root: ri, count: r.count, at: e, tap: true });
      return;
    }
    const li = lateral.indexOf(ri), nl = Math.max(1, lateral.length);
    const az = phase + li * TAU / nl + (hash(kk + 'az') - 0.5) * 0.35;
    // the oldest first (the file's order where a date is missing), at most ROOTLET_CAP: the newest kept
    const items = r.entries.map((e, i) => ({ ...e, i })).sort((x, y) => {
      const a = Number.isFinite(x.t) ? x.t : Infinity, b = Number.isFinite(y.t) ? y.t : Infinity;
      return a - b || x.i - y.i;
    }).slice(-ROOTLET_CAP);
    const n = items.length, reach = scale * reachOf(n);
    const dir0 = fall([Math.cos(az), 0, Math.sin(az)], -0.17);
    let far: V = dir0, farD = 0;
    // one stretch of root: its first entries as rootlets along it, the rest forking on from its end
    const grow = (run: typeof items, P: V, dir: V, len: number, depth: number, d0: number, k0: string) => {
      const last = run.length <= 7 || depth >= 3;
      const along = last ? run.length : Math.max(1, Math.round(run.length * 0.28));
      const L = last ? len : len * 0.55, E = add(P, mul(dir, L)), d1 = d0 + L / reach;
      segs.push({ from: P, to: E, root: ri, w: run.length, d0, d1, tip: false, a: -1, fresh: false });
      if (d1 > farD) { farD = d1; far = E; }
      const lw = scale * 0.085 * (depth ? 0.85 : 1);
      for (let j = 0; j < along; j++) {
        const it = run[j], hk = k0 + '|' + it.i, q = clamp01((j + 0.6 + 0.6 * (hash(hk + 'q') - 0.5)) / (along + 0.2)), Q = add(P, mul(dir, L * q));
        const side = (j + depth) % 2 ? 1 : -1;
        const ang = side * (0.75 + 0.55 * hash(hk + 'a'));
        const rd = fall(rotY(dir, ang), -0.18 - 0.3 * hash(hk + 'y'));
        const rl = lw * (0.6 + 0.8 * hash(hk + 'l')) * (1 - 0.35 * q * (last ? 1 : 0));
        const T = add(Q, mul(rd, rl)), dq = d0 + (d1 - d0) * q;
        segs.push({ from: Q, to: T, root: ri, w: 1, d0: dq, d1: dq + rl / reach, tip: true, a: it.a, fresh: it.fresh });
      }
      if (last) return;
      const rest = run.slice(along), k = Math.min(3, forksOf(rest.length, hash(k0 + 'k')));
      const sizes = splitOrdered(rest.map(() => 1), k);
      let i0 = 0;
      sizes.forEach((sz, i) => {
        const part = rest.slice(i0, i0 += sz), ck = k0 + '/' + i;
        // the heaviest goes on most nearly straight, the others turn off it, across the root's way more than down
        const t = k > 1 ? i / (k - 1) - 0.5 : 0;
        const turn = t * (0.9 + 0.4 * hash(ck + 't')) + (hash(ck + 'j') - 0.5) * 0.2;
        const d = fall(rotY(dir, turn), dir[1] / Math.hypot(dir[0], dir[2]) * 0.8 - 0.03);
        grow(part, E, d, len * (0.55 + 0.25 * Math.sqrt(part.length / rest.length)), depth + 1, d1, ck);
      });
    };
    if (n === 0) {
      const E = mul(dir0, reach);
      segs.push({ from: [0, 0, 0], to: E, root: ri, w: 0, d0: 0, d1: 1, tip: false, a: -1, fresh: false });
      far = E;
    } else grow(items, [0, 0, 0], dir0, reach * 0.62, 0, 0, kk);
    ends.push({ key: r.key, root: ri, count: r.count, at: far, tap: false });
  });
  // normalise each root's growth so its farthest point is 1
  const maxD = new Map<number, number>();
  for (const s of segs) maxD.set(s.root, Math.max(maxD.get(s.root) ?? 0, s.d1));
  for (const s of segs) { const m = maxD.get(s.root) || 1; s.d0 /= m; s.d1 /= m; }
  const pts: number[] = [];
  for (const s of segs) pts.push(s.to[0], s.to[1], s.to[2]);
  return { segs, ends, pts };
}
