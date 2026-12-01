// SPDX-License-Identifier: GPL-3.0-or-later
//
// What is under the pointer (pure: no DOM). Every point can be pointed at,
// within a forgiving 12 px (they are pin points): the nearest wins, a file a
// little ahead of its grains; names are drawn over the stars, so a name wins
// where it sits; a point dimmed by a choice can still be pointed at (that is
// how another folder is chosen), and with a folder chosen its own stars are a
// little ahead of everything else. The points are looked up in a grid of
// 12 px cells, rebuilt once after each frame that moved them.
//
// The prototype's hitStar and hoverOf, with the brute-force search replaced
// by the grid (the same answer).

import type { GCluster, GFile, GModel } from './galaxyData.ts';
import type { Layout } from './layout.ts';
import type { NameBox } from './names.ts';
import { K, type Points } from './points.ts';
import type { Strip } from './strip.ts';

export type Hit =
  | { kind: 'agent'; k: number }
  /** a memory file (its word in the bottom row, its point in the core) or one entry of it */
  | { kind: 'mem'; key: string; ent: number | null; pi?: number }
  /** a swarm: its name, its heart, or a star of it while another folder (or none) is chosen */
  | { kind: 'cluster'; c: GCluster; name?: boolean; via?: number }
  | { kind: 'star'; f: GFile; pi: number }
  | { kind: 'sess'; j: number; pi: number };

const HR = 12;
/** added to the squared distance, per kind (file, grain, mem, sess, memf): a file is a little ahead of its grains */
const BIAS = [-10, 6, 0, 4, -6];

export class PointGrid {
  private cell = HR; private gw = 0; private gh = 0;
  private start = new Int32Array(0); private items = new Int32Array(0);
  /** index the points (those visible enough to be pointed at) */
  build(Pt: Points, W: number, H: number) {
    const c = this.cell, gw = this.gw = Math.max(1, Math.ceil(W / c) + 1), gh = this.gh = Math.max(1, Math.ceil(H / c) + 1), n = gw * gh;
    const count = new Int32Array(n + 1), cellOf = new Int32Array(Pt.n);
    for (let i = 0; i < Pt.n; i++) {
      if (Pt.H[i] < 0.15) { cellOf[i] = -1; continue; }
      const x = Math.floor(Pt.X[i] / c), y = Math.floor(Pt.Y[i] / c);
      if (x < 0 || y < 0 || x >= gw || y >= gh) { cellOf[i] = -1; continue; }
      const k = y * gw + x; cellOf[i] = k; count[k + 1]++;
    }
    for (let k = 0; k < n; k++) count[k + 1] += count[k];
    const items = new Int32Array(count[n]), fill = count.slice(0, n);
    for (let i = 0; i < Pt.n; i++) if (cellOf[i] >= 0) items[fill[cellOf[i]]++] = i;
    this.start = count; this.items = items;
  }
  /** each point within the cells round (x, y) */
  near(x: number, y: number, fn: (i: number) => void) {
    const c = this.cell, cx = Math.floor(x / c), cy = Math.floor(y / c);
    for (let gy = cy - 1; gy <= cy + 1; gy++) {
      if (gy < 0 || gy >= this.gh) continue;
      for (let gx = cx - 1; gx <= cx + 1; gx++) {
        if (gx < 0 || gx >= this.gw) continue;
        const k = gy * this.gw + gx;
        for (let j = this.start[k]; j < this.start[k + 1]; j++) fn(this.items[j]);
      }
    }
  }
}

export interface HitScene { M: GModel; Pt: Points; L: Layout; strip: Strip | null; names: NameBox[]; chosen: GCluster | null; grid: PointGrid }

export function hitAt(x: number, y: number, s: HitScene): Hit | null {
  const { M, Pt, L } = s;
  for (const m of s.strip?.marks ?? []) if (Math.abs(x - m.x) < m.s / 2 + 4 && Math.abs(y - m.y) < m.s / 2 + 5) return { kind: 'agent', k: m.k };
  for (const w of s.strip?.words ?? []) if (x >= w.box[0] && x <= w.box[0] + w.box[2] && y >= w.box[1] && y <= w.box[1] + w.box[3]) return { kind: 'mem', key: w.m.key, ent: null };
  for (const n of s.names) if (x >= n.box[0] && x <= n.box[0] + n.box[2] && y >= n.box[1] && y <= n.box[1] + n.box[3]) return { kind: 'cluster', c: n.c, name: true };
  let best = -1, bd = Infinity; const ch = s.chosen;
  s.grid.near(x, y, (i) => {
    const dx = x - Pt.X[i], dy = y - Pt.Y[i], d2 = dx * dx + dy * dy; if (d2 > HR * HR) return;
    const kd = Pt.kind[i]; let d = d2 + BIAS[kd];
    if (ch) d += (kd === K.file || kd === K.grain) && M.files[Pt.own[i]].c === ch ? -40 : 30;
    if (d < bd || (d === bd && i < best)) { bd = d; best = i; }
  });
  if (best >= 0) {
    const kd = Pt.kind[best];
    if (kd === K.file || kd === K.grain) return { kind: 'star', f: M.files[Pt.own[best]], pi: best };
    if (kd === K.sess) return { kind: 'sess', j: Pt.own[best], pi: best };
    return { kind: 'mem', key: M.mem[Pt.own[best]].key, ent: kd === K.mem ? Pt.sub[best] : null, pi: best };
  }
  let bc: GCluster | null = null, bcd = Infinity;
  for (const c of M.clusters) {
    const d = Math.hypot(x - L.csx[c.ix], y - L.csy[c.ix]) / Math.max(10, L.chr[c.ix]);
    if (d < 1 && d < bcd) { bcd = d; bc = c; }
  }
  return bc ? { kind: 'cluster', c: bc } : null;
}

/** What a click would do is what the pointer says: a star in a folder that is not chosen stands for its folder (the first
 *  click chooses the folder); inside the chosen folder, or loose at the top of the project, it is its file. */
export function hoverOf(h: Hit | null, chosen: GCluster | null): Hit | null {
  if (!h || h.kind !== 'star') return h;
  const f = h.f;
  if (!f.c.field && chosen !== f.c) return { kind: 'cluster', c: f.c, via: f.i };
  return h;
}

/** the swarm a hit is about, if any */
export const clusterOf = (h: Hit | null): GCluster | null => (!h ? null : h.kind === 'cluster' ? h.c : h.kind === 'star' ? h.f.c : null);

export function sameHit(a: Hit | null, b: Hit | null): boolean {
  if (a === b) return true;
  if (!a || !b || a.kind !== b.kind) return false;
  switch (a.kind) {
    case 'agent': return a.k === (b as typeof a).k;
    case 'mem': return a.key === (b as typeof a).key && a.ent === (b as typeof a).ent && a.pi === (b as typeof a).pi;
    case 'cluster': return a.c === (b as typeof a).c && !!a.name === !!(b as typeof a).name;
    case 'star': return a.f === (b as typeof a).f;
    case 'sess': return a.j === (b as typeof a).j;
  }
}
