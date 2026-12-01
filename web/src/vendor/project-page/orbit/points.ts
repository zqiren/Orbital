// SPDX-License-Identifier: GPL-3.0-or-later
//
// The galaxy's points, as flat typed arrays (built when the data or the size
// changes, never per frame). One point per real thing, nothing decorative:
//
//   file   a file of the project (its star)
//   grain  one recorded agent edit of a file, a faint grain by it
//   mem    one memory entry, in the core
//   sess   one session, by the files it wrote (round the core if none)
//   memf   one memory file, the heart of its lobe of the core
//
// Each point carries its colour index (an agent's, then NA: neutral, NA+1:
// memory), the size and strength of its crisp core (cr, ca) and of its halo
// (hr, ha), and its own offset (ox, oy, oz) in the units its kind is laid out
// in. Ported from the prototype's buildPoints (all units on), numbers unchanged.

import type { GModel } from './galaxyData.ts';
import { TAU, clamp, hash } from './util.ts';

export const K = { file: 0, grain: 1, mem: 2, sess: 3, memf: 4 } as const;

export interface Points {
  n: number;
  kind: Uint8Array; col: Uint8Array; own: Int32Array; cl: Int16Array;
  cr: Float32Array; ca: Float32Array; hr: Float32Array; ha: Float32Array;
  ox: Float32Array; oy: Float32Array; oz: Float32Array; sub: Int32Array; mk: Int8Array;
  /** per frame: the core's size bucket, the place, the core's and the halo's alpha */
  bk: Uint8Array; X: Float32Array; Y: Float32Array; A: Float32Array; H: Float32Array;
  /** per frame: how crowded each point's halo and core are */
  D: Float32Array; Dc: Float32Array;
  /** the file point of each file */
  fileAt: Int32Array;
  count: { files: number; grains: number; mem: number; sess: number };
}

/** How many points a project has: files, memory files, edits, memory entries and sessions (what the size rule reads). */
export function pointCount(M: GModel): number {
  return M.files.length + M.mem.length + M.files.reduce((s, f) => s + f.tot, 0) + M.mem.reduce((s, m) => s + m.entries.length, 0) + M.sessions.length;
}

type Row = [number, number, number, number, number, number, number, number, number, number, number, number, number];

export function buildPoints(M: GModel): Points {
  const NA = M.agents.length, out: Row[] = [];
  const push = (kind: number, col: number, own: number, cl: number, cr: number, ca: number, hr: number, ha: number, ox: number, oy: number, mk = -1, sub = -1, oz = 0) =>
    out.push([kind, col, own, cl, cr, ca, hr, ha, ox, oy, mk, sub, oz]);
  M.sessions.forEach((s, j) => {
    const h = hash(s.id + '|s'), u = 0.03 + 0.93 * hash(s.id + '|su'), rho = Math.min(6, Math.sqrt(u / (1 - u)));
    push(K.sess, s.k >= 0 ? s.k : NA, j, -1, 0.48, 0.42, 0.8, 0.75, rho * Math.cos(h * TAU), rho * Math.sin(h * TAU), -1, j, rho * Math.sin(hash(s.id + '|sz') * TAU));
  });
  M.mem.forEach((m, mi) => m.entries.forEach((e, j) => {
    const n = m.entries.length, h = hash(m.key + j + '|m');
    const u = clamp((j + 0.5 + (hash(m.key + j + '|mu') - 0.5) * 0.8) / n, 0.02, 0.97), rho = Math.min(6, Math.sqrt(u / (1 - u)));
    push(K.mem, e.a >= 0 ? e.a : NA + 1, mi, -1, 0.5, e.fresh ? 0.72 : 0.5, 0.9, e.fresh ? 1.3 : 1, rho * Math.cos(h * TAU), rho * Math.sin(h * TAU), mi, j, rho * Math.sin(hash(m.key + j + '|mz') * TAU));
  }));
  for (const f of M.files) {
    if (!f.tot) continue;
    let j = 0;
    f.ed.forEach((e, k) => {
      for (let q = 0; q < e; q++, j++) {
        const h = hash(f.path + '|g' + j), u = 0.06 + 0.84 * hash(f.path + '|gu' + j), rr = Math.sqrt(u / (1 - u));
        push(K.grain, k, f.i, f.c.ix, 0.42, 0.34, 0.7, 0.7, rr * Math.cos(h * TAU), rr * Math.sin(h * TAU), -1, k);
      }
    });
  }
  for (const f of M.files) {
    const e = Math.min(f.tot, 60);
    push(K.file, f.stone ? NA : f.ag, f.i, f.c.ix, f.stone ? 0.6 : 0.72 + 0.26 * Math.sqrt(e), f.stone ? 0.62 : 0.96, f.stone ? 0.95 : 1 + 0.12 * Math.sqrt(e),
      (f.stone ? 1 : 1.3) * (f.fresh ? 1.15 : 1), 0, 0);
  }
  M.mem.forEach((_, mi) => push(K.memf, NA + 1, mi, -1, 1.45, 0.95, 1.6, 2, 0, 0, mi));
  const n = out.length;
  const R: Points = {
    n, kind: new Uint8Array(n), col: new Uint8Array(n), own: new Int32Array(n), cl: new Int16Array(n), cr: new Float32Array(n), ca: new Float32Array(n),
    hr: new Float32Array(n), ha: new Float32Array(n), ox: new Float32Array(n), oy: new Float32Array(n), oz: new Float32Array(n), sub: new Int32Array(n),
    mk: new Int8Array(n), bk: new Uint8Array(n), X: new Float32Array(n), Y: new Float32Array(n), A: new Float32Array(n), H: new Float32Array(n),
    D: new Float32Array(n), Dc: new Float32Array(n), fileAt: new Int32Array(M.files.length),
    count: { files: 0, grains: 0, mem: 0, sess: 0 },
  };
  out.forEach((p, i) => {
    R.kind[i] = p[0]; R.col[i] = p[1]; R.own[i] = p[2]; R.cl[i] = p[3]; R.cr[i] = p[4]; R.ca[i] = p[5]; R.hr[i] = p[6]; R.ha[i] = p[7];
    R.ox[i] = p[8]; R.oy[i] = p[9]; R.mk[i] = p[10]; R.sub[i] = p[11]; R.oz[i] = p[12];
    if (p[0] === K.file) R.fileAt[p[2]] = i;
  });
  R.count = {
    files: M.files.length + M.mem.length, grains: out.filter((p) => p[0] === K.grain).length,
    mem: out.filter((p) => p[0] === K.mem).length, sess: out.filter((p) => p[0] === K.sess).length,
  };
  return R;
}
