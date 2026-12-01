// SPDX-License-Identifier: GPL-3.0-or-later
//
// The galaxy's layout for one picture size (pure: no DOM). The main folders
// ride orbits round the core, nearer the core = written more recently
// (counted from the folder written last); the small folders are a belt past
// the last orbit; the files at the top of the project circle close in. The
// layout is built for the old edge-on angle (e0 = asin(0.2)) and drawn at the
// default view (DEF_VIEW: 30 degrees above the disc, turned 30, rolled 12).
//
// Then the size rule (scale.ts) opens the orbits and zooms a small project
// until the disc is as wide as the rule asks, and the fit gives the scale at
// every view: each point's place for every turn of the disc lies on one
// small ellipse (its distance from the axis and its height, measured once
// face on and once edge on); for a view each point gets the largest scale at
// which its whole ellipse stays in the picture and out of the figures'
// corner, and the view's scale is the 1st percentile of those (the smallest
// below 100 points). It holds whatever the slow turn at rest does. The
// default view may move the centre a little down and right where that makes
// the disc larger.
//
// Built as a generator (`layoutSteps`): the page runs it in slices between
// frames, so a large project's first build does not hold the page; tests run
// it to the end (`layoutNow`). Ported from the prototype (orbitsGeom,
// coreGeom, fitEllipse, orbitStarGeom, solveScale, measureEnv, fitAt,
// fitDefault, setupFit), numbers unchanged.

import type { GCluster, GFile, GModel } from './galaxyData.ts';
import { MEM_ORDER } from './galaxyData.ts';
import { buildPoints, pointCount, type Points } from './points.ts';
import { SC, sizeScale, type SizeScale } from './scale.ts';
import { DAY, TAU, clamp, hash, lerp } from './util.ts';
import { NO_FOCUS, offW, placePoints } from './view.ts';

/** the picture's bottom row (the memory words and the agents' marks) */
export const STRIP = 40;
/** the default view, degrees */
export const DEF_VIEW = { e: 30, yaw: 30, roll: 12 } as const;
const BAND_TILT = 0.2, BAND_REF = 1200, BAND_MIN = 0.16;
const FIT = { edge: 14, top: 10, bottom: 16, corner: 14, ns: 16, step: 1.5 * Math.PI / 180 };
const FIT_CS = Array.from({ length: FIT.ns }, (_, j) => [Math.cos(j / FIT.ns * TAU), Math.sin(j / FIT.ns * TAU)]);

export interface Body3 {
  c: GCluster; rx: number; a0: number; w: number; k: number; hz0: number; belt: boolean; bj: number;
  rf: number; hz: number;
  /** per frame */
  a: number; dep: number; A: number; x: number; y: number;
}
export interface Field3 { f: GFile; rx: number; a0: number; rf: number; a: number; h: number; h2: number }
export interface CorePart { key: string; r: number; ang: number; dx: number; dy: number }
export interface Reserve { w: number; h: number }

export interface Layout {
  W: number; H: number; Hs: number; rs: Reserve | null;
  cx: number; cy: number; R: number; sp: number;
  /** the star size factor, the cores' size and alpha by project size */
  Zk: number; star: number; bright: number;
  G: { parts: CorePart[]; ext: number; s: number };
  named: GCluster[];
  bodies3: Body3[]; field3: Field3[];
  core: { x: number; y: number; s: number; ext: number; ky: number };
  e0: number; eD: number; yawD: number; rollD: number; rigid: boolean; off: [number, number];
  sc: SizeScale & { m: number; zoom: number; f: number; ext0: number | null; ext: number | null; cap: string | null };
  f0: number; fk: number; f: number; zoom: number; Rext: number;
  setF: (f: number) => void;
  env: { n: number; rho: Float32Array; hz: Float32Array; out: Float32Array } | null;
  c0: number;
  fitC: Map<number, { es: number[]; sv: number[] }>;
  scaleAt: (e: number, roll: number) => number;
  /** per frame: the view's scale, sin/cos of its tilt, the turn, the centre, cos/sin of the roll */
  vs: number; sE: number; cE: number; Y: number; vcx: number; vcy: number; cR: number; sR: number;
  /** per frame: each file's place and alpha; each cluster's heart, its spread and its body */
  fx: Float32Array; fy: Float32Array; fa: Float32Array;
  csx: Float32Array; csy: Float32Array; chr: Float32Array; bodyOf: Array<Body3 | null>;
}

/* the memory files as the core: one lobe each (Goals, one text) */
function coreGeom(M: GModel, s: number, loose = 1) {
  const ang: Record<string, number> = { goals: -90, state: 0, decisions: 90, lessons: 180 };
  const parts: CorePart[] = M.mem.slice().sort((a, b) => MEM_ORDER.indexOf(a.key) - MEM_ORDER.indexOf(b.key)).map((m) => {
    const n = m.count === null ? 1 : Math.max(1, m.count), r = m.count === null ? 3.2 * s : (1.2 * Math.sqrt(n) + 1.8) * s * (1 + 0.15 * loose);
    return { key: m.key, r, ang: ang[m.key] * Math.PI / 180, dx: 0, dy: 0 };
  });
  let ext = 0;
  for (const p of parts) {
    const d = parts.length === 1 ? 0 : (p.r * 1.25 + 3.5 * s) * (1 - 0.22 * loose);
    p.dx = Math.cos(p.ang) * d; p.dy = Math.sin(p.ang) * d; ext = Math.max(ext, d + p.r);
  }
  return { parts, ext: Math.max(ext, 6 * s), s };
}

/* the largest ellipse (radii R, R*tilt) inside the stage less its margins and out of the figures' corner; its centre may move
   right and down from the middle, a little */
function fitEllipse(W: number, H: number, rs: Reserve | null, tilt: number, mx: number, my: number) {
  let best: { cx: number; cy: number; R: number; sc: number } | null = null;
  const clear = (cx: number, cy: number, rx: number, ry: number) => {
    if (!rs) return true; const X = rs.w + 10, Y = rs.h + 8;
    for (let i = 0; i < 96; i++) { const a = i / 96 * TAU, x = cx + (rx + mx * 0.6) * Math.cos(a), y = cy + (ry + my * 0.6) * Math.sin(a); if (x < X && y < Y) return false; }
    return true;
  };
  for (let i = 0; i <= 8; i++) for (let j = 0; j <= 10; j++) {
    const cx = W / 2 + W * 0.1 * i / 8, cy = H / 2 + H * 0.16 * j / 10;
    let R = Math.min(cx - mx, W - mx - cx, (cy - my) / tilt, (H - my - cy) / tilt); if (R <= 10) continue;
    let lo = 0, hi = R;
    if (!clear(cx, cy, hi, hi * tilt)) { for (let k = 0; k < 18; k++) { const m = (lo + hi) / 2; if (clear(cx, cy, m, m * tilt)) lo = m; else hi = m; } R = lo; }
    const sc = R - 0.25 * Math.hypot(cx - W / 2, cy - H / 2);
    if (!best || sc > best.sc) best = { cx, cy, R, sc };
  }
  return best ?? { cx: W / 2, cy: H / 2, R: Math.min(W, H) / 3 };
}

/* the orbits: the main folders nearer the core the more recently written, the belt past the last orbit, the loose files close in */
function orbitsGeom(M: GModel, W: number, H: number, rs: Reserve | null, tilt: number) {
  const narrow = W < 760;
  const named = M.clusters.filter((c) => c.big).slice(0, narrow ? 8 : 12), belt = M.clusters.filter((c) => !named.includes(c));
  const maxR = Math.max(1, ...named.map((c) => c.R)), sumA = M.all.reduce((s, c) => s + Math.PI * c.R * c.R, 0) || 1;
  const crMax = clamp(Math.min(W, H * 1.7) * 0.072, 26, 78);
  const sp = Math.min(Math.sqrt(0.15 * W * H / sumA), crMax / maxR, 12);
  const G = coreGeom(M, clamp(sp / 5, 0.85, 1.15), 1);
  const mcr = named.length ? maxR * sp : 8;
  const { cx, cy, R } = fitEllipse(W, H, rs, tilt, mcr * 0.55 + 16, mcr * 0.85 + 14);
  const R0 = G.ext + mcr * 0.9 + 14, R1 = Math.max(R0 + 20, R * (belt.length ? 0.8 : 0.94));
  const days = (c: GCluster) => (Number.isFinite(c.last) ? Math.max(0, (M.now - c.last) / DAY) : 1e4);
  const rec = named.slice().sort((a, b) => days(a) - days(b) || b.N - a.N), d0 = rec.length ? days(rec[0]) : 0;
  const D = Math.max(0, ...rec.map((c) => days(c) - d0)), lg = (d: number) => (D > 0 ? Math.pow(Math.log(1 + d) / Math.log(1 + D), 0.75) : 0);
  const gap = 14 / Math.max(1, R1 - R0);
  let pos: number[] = [];
  rec.forEach((c, i) => pos.push(i ? Math.max(lg(days(c) - d0), pos[i - 1] + gap) : lg(days(c) - d0)));
  const top = pos[pos.length - 1];
  if (top > 1) pos = pos.map((u) => pos[0] + (u - pos[0]) * (1 - pos[0]) / (top - pos[0] || 1));
  const bodies = rec.map((c, i) => {
    const rx = R0 + pos[i] * (R1 - R0);
    return { c, rx, ry: rx * tilt, a0: hash(M.key + c.key + ':a') * TAU, w: TAU / (300 * Math.pow(rx / R0, 1.2)), k: sp };
  });
  // where two would sit on each other (or on the core), one steps along its orbit
  const placed: Array<{ x: number; y: number; r: number }> = [];
  for (const b of bodies.slice().sort((x, y) => y.c.R - x.c.R)) {
    for (let k = 0; k < 40; k++) {
      const x = b.rx * Math.cos(b.a0), y = b.ry * Math.sin(b.a0), r = b.c.R * sp;
      if (k === 39 || (!placed.some((q) => Math.hypot(q.x - x, q.y - y) < q.r + r + 8) && Math.hypot(x, y) > G.ext + r + 6)) { placed.push({ x, y, r }); break; }
      b.a0 += 0.23;
    }
  }
  const B0 = named.length ? R * 0.88 : Math.max(G.ext + 40, R * 0.45), B1 = named.length ? R * 1.0 : R * 0.8;
  const beltB = belt.map((c) => {
    const h = hash(M.key + c.key + ':belt'), rx = B0 + (B1 - B0) * h;
    return { c, rx, dy: (hash(c.key + 'dy') - 0.5) * 16, a0: hash(M.key + c.key + ':a') * TAU, w: TAU / (1500 * rx / Math.max(1, B0)), k: sp * 0.92 };
  });
  const fieldIn = M.field ? M.field.files.map((f) => {
    const h = hash(f.path + ':f'), r0 = G.ext + 12, r1 = named.length ? Math.max(r0 + 14, R0 - mcr * 0.7) : Math.max(r0 + 30, R * 0.55), rx = r0 + (r1 - r0) * h;
    return { f, rx, a0: hash(f.path + ':a') * TAU };
  }) : [];
  return { cx, cy, R, sp, G, bodies, beltB, fieldIn, named };
}

/** The layout's steps; each `yield` is a place the page may draw a frame before going on. */
export function* layoutSteps(M: GModel, W: number, H: number, rs: Reserve | null, Pt?: Points): Generator<void, Layout> {
  const Hs = H - STRIP, g = orbitsGeom(M, W, Hs, rs, BAND_TILT), rad = Math.PI / 180;
  const e0 = Math.asin(BAND_TILT), sc0 = sizeScale(pointCount(M)), nf = M.files.length;
  const sumA = M.all.reduce((a, c) => a + Math.PI * c.R * c.R, 0) || 1;
  const spRef = Math.sqrt(0.15 * W * Hs / (sumA * Math.max(1, BAND_REF / Math.max(1, nf))));
  const fk = clamp(spRef / g.sp, BAND_MIN, 1), cE0 = Math.cos(e0), nC = M.all.length;
  const L: Layout = {
    W, H, Hs, rs, cx: g.cx, cy: g.cy, R: g.R, sp: g.sp, Zk: clamp(g.sp / 5, 0.85, 1.3), star: sc0.star, bright: sc0.bright, G: g.G, named: g.named,
    bodies3: [
      ...g.bodies.map((b): Body3 => ({ c: b.c, rx: b.rx, a0: b.a0, w: b.w, k: b.k * 1.3 * fk, hz0: 0, belt: false, bj: 0, rf: b.rx, hz: 0, a: b.a0, dep: 0, A: 1, x: 0, y: 0 })),
      ...g.beltB.map((b): Body3 => ({ c: b.c, rx: b.rx, a0: b.a0, w: b.w, k: b.k * 1.2 * fk, hz0: -b.dy / cE0, belt: true, bj: hash(b.c.key + ':bj'), rf: b.rx, hz: 0, a: b.a0, dep: 0, A: 1, x: 0, y: 0 })),
    ],
    field3: g.fieldIn.map((q) => ({ f: q.f, rx: q.rx, a0: q.a0, rf: q.rx, a: q.a0, h: hash(q.f.path + ':fc') - 0.5, h2: hash(q.f.path + ':fz') - 0.5 })),
    core: { x: g.cx, y: g.cy, s: g.G.s, ext: g.G.ext, ky: Math.max(0.55, BAND_TILT + 0.2) },
    e0, eD: DEF_VIEW.e * rad, yawD: DEF_VIEW.yaw * rad, rollD: DEF_VIEW.roll * rad, rigid: true, off: [0, 0],
    sc: { ...sc0, m: 1, zoom: 1, f: 0, ext0: null, ext: null, cap: null },
    f0: clamp(Math.sqrt(nf / BAND_REF), BAND_MIN, 1), fk, f: 0, zoom: 1, Rext: 0, setF: () => {},
    env: null, c0: 1, fitC: new Map(), scaleAt: () => L.zoom,
    vs: 1, sE: 0, cE: 1, Y: 0, vcx: g.cx, vcy: g.cy, cR: 1, sR: 0,
    fx: new Float32Array(nf), fy: new Float32Array(nf), fa: new Float32Array(nf),
    csx: new Float32Array(nC), csy: new Float32Array(nC), chr: new Float32Array(nC), bodyOf: new Array(nC).fill(null),
  };
  const ext = L.G.ext;
  L.setF = (f: number) => {
    L.f = f; const rf = (rx: number) => ext + (rx - ext) * f;
    for (const b of L.bodies3) { b.rf = rf(b.rx); b.hz = b.hz0 * f; }
    for (const q of L.field3) q.rf = rf(q.rx);
    L.Rext = Math.max(rf(L.R), ...L.bodies3.map((b) => b.rf + b.c.R * b.k)) + 10;
  };
  L.setF(L.f0);
  const pts = Pt ?? buildPoints(M);
  yield;
  yield* solveScale(L, M, pts);
  measureEnv(L, M, pts);
  yield;
  const fd = L.eD - L.e0 > 1e-3 ? fitDefault(L) : { ox: 0, oy: 0, s: 0 };
  L.off = [fd.ox, fd.oy];
  const z = L.zoom; L.c0 = z > 1.0005 ? 1 : Math.min(1, fitAt(L, L.e0, 0) / z);
  L.scaleAt = (e: number, roll: number) => {
    const T = fitTable(L, roll), es = T.es; let lo = 0, hi = es.length - 1; e = clamp(e, 0, Math.PI / 2);
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (es[m] <= e) lo = m; else hi = m; }
    const u = es[hi] > es[lo] ? (e - es[lo]) / (es[hi] - es[lo]) : 0, sf = T.sv[lo] + (T.sv[hi] - T.sv[lo]) * u, c = lerp(L.c0, 1, offW(L, e));
    return z * Math.min(1, sf / z / c);
  };
  // the default roll's table, a few tilts at a time
  const T = { es: [] as number[], sv: [] as number[] };
  const es: number[] = []; for (let x = 0; x <= Math.PI / 2 + 1e-9; x += FIT.step) es.push(x);
  es.push(L.e0, L.eD); es.sort((a, b) => a - b);
  for (let i = 0; i < es.length; i++) {
    const w = offW(L, es[i]); T.es.push(es[i]); T.sv.push(fitAt(L, es[i], L.rollD, L.off[0] * w, L.off[1] * w));
    if (i % 16 === 15) yield;
  }
  L.fitC.set(Math.round(L.rollD * 1e4), T);
  return L;
}

/** The whole layout at once (tests, and a small project). */
export function layoutNow(M: GModel, W: number, H: number, rs: Reserve | null, Pt?: Points): Layout {
  const it = layoutSteps(M, W, H, rs, Pt);
  for (;;) { const r = it.next(); if (r.done) return r.value; }
}

function fitTable(L: Layout, roll: number) {
  const key = Math.round(roll * 1e4); let T = L.fitC.get(key);
  if (!T) {
    const es: number[] = []; for (let x = 0; x <= Math.PI / 2 + 1e-9; x += FIT.step) es.push(x);
    es.push(L.e0, L.eD); es.sort((a, b) => a - b);
    T = { es, sv: es.map((x) => { const w = offW(L, x); return fitAt(L, x, roll, L.off[0] * w, L.off[1] * w); }) };
    if (L.fitC.size > 6) L.fitC.clear(); L.fitC.set(key, T);
  }
  return T;
}

/* how wide the disc is: half the width that holds 97% of its points (the layout's own angle, no turn, at the current zoom) */
function bandExtent(L: Layout, M: GModel, Pt: Points) {
  placePoints(L, M, Pt, { e: L.e0, yaw: 0, roll: 0 }, 0, NO_FOCUS, { still: true, measuring: true });
  const xs: number[] = [], ys: number[] = [];
  for (let i = 0; i < Pt.n; i++) { xs.push(Math.abs(Pt.X[i] - L.cx)); ys.push(Math.abs(Pt.Y[i] - L.cy)); }
  xs.sort((a, b) => a - b); ys.sort((a, b) => a - b);
  const at = (a: number[], f: number) => (a.length ? a[Math.floor((a.length - 1) * f)] : 0);
  return { x: Math.max(1, at(xs, 0.97)), xm: Math.max(1, at(xs, 1)), y: Math.max(1, at(ys, 0.97)), ym: Math.max(1, at(ys, 1)) };
}

/* the magnification the disc needs (m), split between opening the orbits (f, up to 1: what large projects get) and zooming
   the whole picture (zoom: what small projects get, so the core and the swarms spread too and their points separate) */
function* solveScale(L: Layout, M: GModel, Pt: Points): Generator<void, void> {
  const sc = L.sc, W = L.W; L.zoom = 1; L.setF(L.f0); sc.m = 1; sc.zoom = 1; sc.f = L.f0;
  if (sc.fix <= 0) { sc.ext0 = null; return; }
  const e0 = bandExtent(L, M, Pt); sc.ext0 = e0.x;
  const E = sc.share * W / 2, m = Math.pow(Math.max(1, E / e0.x), sc.fix); sc.m = m;
  if (m <= 1.0005) return;
  const wz = clamp((1 - sc.e) * SC.zoomW, 0, 1), Ef = e0.x * Math.pow(m, 1 - wz);
  let f = L.f0;
  if (Ef > e0.x * 1.002 && L.f0 < 1) {
    L.setF(1); const e1 = bandExtent(L, M, Pt).x;
    f = e1 > e0.x ? clamp(L.f0 + (1 - L.f0) * (Ef - e0.x) / (e1 - e0.x), L.f0, 1) : L.f0;
  }
  L.setF(f); const ef = bandExtent(L, M, Pt);
  // the zoom makes up the rest, in a few measured corrections; capped so the disc stays inside the picture (its outermost
  // point, and the fit at the default view)
  const target = e0.x * m;
  let z = Math.max(1, target / ef.x), ez = ef;
  for (let it = 0; it < 6; it++) {
    L.zoom = z; ez = bandExtent(L, M, Pt);
    measureEnv(L, M, Pt); const fd = fitDefault(L);
    const cand: Record<string, number> = { width: z * target / ez.x, edge: z * (W / 2 - 16) / ez.xm, fit: fd.s };
    let zn = Math.min(...Object.values(cand)); sc.cap = Object.keys(cand).find((k) => cand[k] === zn) ?? null;
    zn = Math.max(1, zn); const done = Math.abs(zn / z - 1) < 0.01; z = zn;
    yield;
    if (done) break;
  }
  L.zoom = z; ez = bandExtent(L, M, Pt); sc.zoom = z; sc.f = f; sc.ext = ez.x;
}

/* each point's distance from the axis and its height, measured face on and edge on, at the current zoom */
function measureEnv(L: Layout, M: GModel, Pt: Points) {
  const n = Pt.n, z = L.zoom, rho = new Float32Array(n), hz = new Float32Array(n);
  placePoints(L, M, Pt, { e: Math.PI / 2, yaw: 0, roll: 0 }, 0, NO_FOCUS, { still: true, measuring: true });
  for (let i = 0; i < n; i++) rho[i] = Math.hypot(Pt.X[i] - L.cx, Pt.Y[i] - L.cy) / z;
  placePoints(L, M, Pt, { e: 0, yaw: 0, roll: 0 }, 0, NO_FOCUS, { still: true, measuring: true });
  for (let i = 0; i < n; i++) hz[i] = (Pt.Y[i] - L.cy) / z;
  L.env = { n, rho, hz, out: new Float32Array(n) }; L.fitC = new Map();
}

/** The largest scale at which the view (tilt e, roll, the centre moved by ox, oy) keeps the points in the picture. */
export function fitAt(L: Layout, e: number, roll: number, ox = 0, oy = 0): number {
  const E = L.env; if (!E || !E.n) return Infinity;
  const W = L.W, Hs = L.Hs, rs = L.rs, cx = L.cx + ox, cy = L.cy + oy, sE = Math.sin(e), cE = Math.cos(e), cR = Math.cos(roll), sR = Math.sin(roll);
  const x0 = FIT.edge, x1 = W - FIT.edge, y0 = FIT.top, y1 = Hs - FIT.bottom, A = rs ? rs.w + FIT.corner : 0, B = rs ? rs.h + FIT.corner : 0, cor = !!rs && cx > A && cy > B;
  const out = E.out, rho = E.rho, hz = E.hz;
  for (let i = 0; i < E.n; i++) {
    const r = rho[i], h = hz[i] * cE; let m = Infinity;
    for (let j = 0; j < FIT.ns; j++) {
      const ux = r * FIT_CS[j][0], uy = r * FIT_CS[j][1] * sE + h, dx = ux * cR + uy * sR, dy = -ux * sR + uy * cR; let q: number;
      if (dx > 1e-6) { q = (x1 - cx) / dx; if (q < m) m = q; } else if (dx < -1e-6) { q = (cx - x0) / -dx; if (q < m) m = q; }
      if (dy > 1e-6) { q = (y1 - cy) / dy; if (q < m) m = q; } else if (dy < -1e-6) { q = (cy - y0) / -dy; if (q < m) m = q; }
      if (cor && dx < 0 && dy < 0) { q = Math.max((cx - A) / -dx, (cy - B) / -dy); if (q < m) m = q; }
    }
    out[i] = m;
  }
  const o = out.slice().sort();
  return Math.max(0.05, o[E.n >= 100 ? Math.floor(0.01 * E.n) : 0]);
}

/* the default view's best centre: the layout's centre, or moved a little down and right (away from the figures) where that
   lets the disc be larger; the smallest move within 1% of the best */
function fitDefault(L: Layout) {
  const W = L.W, Hs = L.Hs, res: Array<{ s: number; ox: number; oy: number }> = [];
  for (let i = 0; i <= 6; i++) for (let j = 0; j <= 6; j++) { const ox = W * 0.015 * i, oy = Hs * 0.025 * j; res.push({ s: fitAt(L, L.eD, L.rollD, ox, oy), ox, oy }); }
  const best = Math.max(...res.map((r) => r.s)), ok = res.filter((r) => r.s >= best * 0.99).sort((a, b) => Math.hypot(a.ox, a.oy) - Math.hypot(b.ox, b.oy));
  return ok[0];
}
