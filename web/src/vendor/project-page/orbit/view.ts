// SPDX-License-Identifier: GPL-3.0-or-later
//
// Where every point is for a view, and how bright (pure: no DOM). The disc
// lies flat; the view looks at it from `e` above its plane (0 edge on, PI/2
// face on), turned `yaw` about its axis and rolled `roll` in the screen plane
// (right end up). At rest the disc turns as one, once in 20 minutes (DRIFT,
// on the motion clock `t`, which stops under the pointer).
//
// Each swarm rides its orbit; its stars sit round its heart by their own
// offsets (a sub-clump of their folder mixed, for the outer ranks, with the
// swarm's long tail) and the outer ones are drawn along the orbit as a true
// arc (a tidal stream, the trailing arm longer) that widens the further it
// runs. Edit grains huddle by their file, sessions by the files they wrote
// (round the core if none), memory entries in the core's lobes. A point by
// the picture's edges or under the figures fades out there.
//
// Ported from the prototype's placePoints3 (Spread fixed at 100), numbers unchanged.

import type { GCluster, GModel } from './galaxyData.ts';
import type { Layout } from './layout.ts';
import { K, type Points } from './points.ts';
import { SC } from './scale.ts';
import { TAU, clamp, lerp, rectDist, sstep } from './util.ts';

export interface ViewAngles { e: number; yaw: number; roll: number }

/** What lights or dims the points. */
export interface Focus {
  /** the chosen swarm: the rest steps back */
  chosen: GCluster | null;
  /** the agent whose mark is kept on (its index), -1 none */
  keep: number;
  /** a swarm whose name is pointed at, and how far it has faded in (0..1) */
  lit: GCluster | null;
  litF: number;
  /** the memory file pointed at */
  hoverMem: string | null;
}

export const NO_FOCUS: Focus = { chosen: null, keep: -1, lit: null, litF: 0, hoverMem: null };

/** the slow turn at rest: once in 20 minutes (radians a second of the motion clock) */
export const DRIFT = TAU / 1200;
/** the belt of small folders sits further in towards the default view, each by its own amount, up to this share */
const BELT_IN = 0.26;

/* the along-orbit stretch as an angle: linear for most stars, easing off towards +-TH; the stars near that limit spread over
   a range of angles (each by its own hash) instead of piling onto one angle (a ruler-straight line) */
const TH = 2.5;
export function softAngle(raw: number, hj: number) {
  const x = raw / TH, ax = Math.abs(x), h = x / Math.cbrt(1 + ax * ax * ax), sat = sstep(0.5, 0.97, Math.abs(h));
  return TH * h + TH * 0.36 * (hj - 0.5) * sat;
}

/** how much the default view's centre move applies at a tilt (none at the layout's own angle e0) */
export const offW = (L: Layout, e: number) => (L.eD - L.e0 > 1e-3 ? sstep(L.e0, L.eD, e) : 0);

// Spread 100: the prototype's spread-dependent factors at Sp = 1
const SP = 1, KGROW = 0.45 + 1.1 * SP, ST = 2.2 * Math.pow(SP, 1.25), CS = 1 - 0.35 * SP, KN = 0.78 + 0.35 * SP, AC = 0.42 + 0.75 * SP;
const MIXK = 0.35 + 0.65 * sstep(0, 0.6, SP), HZ = 0.9, WID = 0.075 * SP, TRAIL = 1 + 0.35 * SP, BULGE = 0.7 + 1.3 * SP;
const D9 = 0.09;

/** How long the slow turn waits between two frames at rest (ms): as long as the outermost point takes to move about 0.6 px
 *  (sub-pixel on soft stars), at least a frame, at most a third of a second apart. `mv`: how much of the motion is on. */
export function restWait(L: Pick<Layout, 'vs' | 'Rext'>, mv: number): number {
  const speed = Math.max(1e-3, L.vs * L.Rext * DRIFT * Math.max(mv, 0.05));
  return clamp(0.6 / speed, 1 / 60, 0.33) * 1000;
}

/** What the slow turn at rest depends on: the window in front (bits.ts inFront, the tree's rule too), the pointer over the
 *  picture, a drag under way. */
export interface DriftSees { front: boolean; over: boolean; dragging: boolean }
/** The slow turn stands still under the pointer (so a point is easy to point at), while dragged, and with another window in
 *  front, exactly as the tree does there (the page sits open for hours behind other windows). */
export function driftPaused(s: DriftSees): boolean {
  return !s.front || s.over || s.dragging;
}
/** How much of the motion is on one frame (`dt` s) later: it eases toward 0 while paused and toward 1 while not (0.6 s), and
 *  is 0 once nearly there paused, so the loop stops. `dt` 0 (the first frame after standing): no change. */
export function driftOn(mv: number, paused: boolean, dt: number): number {
  const m = mv + ((paused ? 0 : 1) - mv) * (dt > 0 ? 1 - Math.exp(-dt / 0.6) : 0);
  return m < 0.002 && paused ? 0 : m;
}
/** Whether the loop waits for another rest frame: while some motion is on, or while it eases back in. Standing still (paused
 *  and eased out), or reduced motion: no frame and no timer, until an event wakes it. */
export function restDue(mv: number, paused: boolean, motion: boolean): boolean {
  return motion && (mv > 0 || !paused);
}

/** What the points are placed for: the view, the motion clock, the rise and what lights or dims them. Everything a frame
 *  draws of the points (their places, halos and cores) follows from this alone. */
export interface PlaceFor {
  e: number; yaw: number; roll: number; tm: number; lift: number; still: boolean; snap: boolean;
  chosen: GCluster | null; keep: number; lit: GCluster | null; litF: number; hoverMem: string | null;
}
/** What the points were last placed for, when (ms) and the rest wait in force then (restWait; Infinity standing still). */
export interface Placed extends PlaceFor { at: number; wait: number }

/** Whether a frame must place the points again (and splat their halos and draw their cores), or may show the last ones.
 *  Any change of the view, the rise or the focus: yes. The motion clock alone: only once the slow turn at rest would have
 *  drawn its next frame, so a frame drawn for something else (a strand fading in, a name sliding, the tooltip's ring)
 *  moves the disc exactly as often as the turn at rest does. The pointer moving over the picture changes none of it. */
export function placeDue(was: Placed | null, now: PlaceFor, at: number): boolean {
  if (!was || !sameBut(was, now)) return true;
  // the rest loop schedules its next frame wait - 16 ms on, then waits for a frame: anything from 25 ms early is that frame
  return now.tm !== was.tm && at - was.at >= was.wait - 25;
}

/** the same placing in all but the motion clock (a swarm lit at 0 is none lit: placePoints dims nothing for it) */
export function sameBut(a: PlaceFor, b: PlaceFor): boolean {
  return a.e === b.e && a.yaw === b.yaw && a.roll === b.roll && a.lift === b.lift && a.still === b.still && a.snap === b.snap
    && a.chosen === b.chosen && a.keep === b.keep && a.litF === b.litF && (a.litF === 0 || a.lit === b.lit) && a.hoverMem === b.hoverMem;
}

/** How many exact steps a lit fade is placed at: the frames between two steps mix them. */
export const LIT_STEPS = 4;
/** A swarm's name pointed at dims the rest of the picture over half a second (and back over 0.7 s): the only change of the
 *  points that runs over many frames with nothing else moving. Between two of its LIT_STEPS steps (0, 1/4, 1/2, 3/4, 1)
 *  a frame is those two steps placed exactly and mixed by how far it is between them (galaxy.ts), so a fade places the
 *  points four times, not every frame. Exact at every step; between them within a few levels of 255 where the points
 *  crowd (the crowding rule and the cores' clip at full strength are not linear), measured at most 13 on a handful of
 *  pixels at 5,000 files. Returns the two steps and the mix (0: the first, 1: the second); null: no fade under way. */
export function litEnds(p: PlaceFor): [PlaceFor, PlaceFor, number] | null {
  if (!p.lit || !(p.litF > 0 && p.litF < 1)) return null;
  const k = Math.min(LIT_STEPS - 1, Math.floor(p.litF * LIT_STEPS)), f0 = k / LIT_STEPS, f1 = (k + 1) / LIT_STEPS;
  return [{ ...p, lit: f0 ? p.lit : null, litF: f0 }, { ...p, litF: f1 }, (p.litF - f0) * LIT_STEPS];
}

/** How far the whole picture rises (px, 0 or more) so the chosen swarm stays in reach while something covers the foot of
 *  the stage (the artifact sheet the choice raises, `cover` px tall): enough to bring the swarm (its heart at `heartY`
 *  with nothing risen, `spread` its stars' mean distance) clear of the cover, and never so far that it leaves by the top.
 *  0 with nothing covering, or when the swarm is already clear. */
export function liftFor(heartY: number, spread: number, H: number, cover: number): number {
  if (!(cover > 0) || !(H > 0)) return 0;
  const r = Math.min(Math.max(spread, 6), 48) + 16;
  return Math.max(0, Math.min(heartY + r - (H - cover), heartY - r - 28));
}

/** Place every point for `v` at motion time `t`. `measuring`: the raw layout (no centre move, no drift), for the fit.
 *  `lift`: the whole picture that much higher (liftFor). */
export function placePoints(L: Layout, M: GModel, Pt: Points, v: ViewAngles, t: number, focus: Focus, opts: { still: boolean; measuring?: boolean; lift?: number }) {
  const W = L.W, Hs = L.Hs, rs = L.rs, still = opts.still || !!opts.measuring;
  const E = v.e, RL = v.roll, Y = v.yaw + (L.rigid && !still ? t * DRIFT : 0), sE = Math.sin(E), cE = Math.cos(E), cE0 = Math.cos(L.e0);
  const s = opts.measuring ? L.zoom : L.scaleAt(E, RL);
  const ow = opts.measuring ? 0 : offW(L, E), cx = L.cx + L.off[0] * ow, cy = L.cy + L.off[1] * ow - (opts.measuring ? 0 : opts.lift ?? 0), cR = Math.cos(RL), sR = Math.sin(RL);
  L.vs = s; L.sE = sE; L.cE = cE; L.Y = Y; L.vcx = cx; L.vcy = cy; L.cR = cR; L.sR = sR;
  const bw = offW(L, E);
  let MX = 0, MY = 0;
  const proj = RL === 0
    ? (rho: number, th: number, z: number) => { MX = cx + s * rho * Math.cos(th); MY = cy + s * (rho * Math.sin(th) * sE - z * cE); }
    : (rho: number, th: number, z: number) => { const dx = s * rho * Math.cos(th), dy = s * (rho * Math.sin(th) * sE - z * cE); MX = cx + dx * cR + dy * sR; MY = cy - dx * sR + dy * cR; };
  const fx = L.fx, fy = L.fy, fa = L.fa;
  for (const b of L.bodies3) {
    b.a = b.a0;
    const R = b.belt && bw > 0 ? b.rf * (1 - bw * BELT_IN * b.bj) : b.rf, dep = clamp(Math.sin(b.a + Y) * cE / cE0, -1, 1), k = b.k * (1 + 0.05 * dep);
    b.dep = dep; b.A = dep < 0 ? 0.8 + 0.2 * (1 + dep) : 1;
    proj(R, b.a + Y, b.hz); b.x = MX; b.y = MY;
    const c = b.c, Rc = Math.max(c.R, 1), rMin = R * 0.3; let sd = 0;
    for (const f of c.files) {
      const ak = 0.42 * Math.max(f.kr ?? 1, 0.8) * KGROW, m = f.mix * MIXK;
      const ax = (f.kx * KN + f.ex * ak) * (1 - m) + f.cx_ * AC * Rc * 0.5 * m, ay = (f.ky * KN + f.ey * ak) * (1 - m) + f.cy_ * AC * Rc * 0.5 * m;
      const az = (f.kz * KN + f.ez * ak) * (1 - m) + f.cz_ * AC * Rc * 0.5 * m, r = Math.min(3, Math.hypot(ax, ay) / Rc);
      // the tidal stream, in the disc: along the orbit as a true arc, widening (in radius and height) the further it runs
      const along = ax * (1 + ST * r * r) * (ax < 0 ? TRAIL : 1) * k, dth = softAngle(along / R, f.hj), ad = Math.abs(dth);
      let rho = R + ay * CS * k + (f.hr2 - 0.5) * ad * WID * R;
      if (rho < rMin) rho = rMin * Math.exp((rho - rMin) / rMin);
      const z = b.hz + az * CS * k * HZ + (f.hz2 - 0.5) * ad * WID * R * 0.35;
      proj(rho, b.a + Y + dth, z); fx[f.i] = MX; fy[f.i] = MY; fa[f.i] = b.A; sd += Math.hypot(MX - b.x, MY - b.y);
    }
    const ix = c.ix; L.csx[ix] = b.x; L.csy[ix] = b.y; L.chr[ix] = Math.max(6, 0.62 * sd / Math.max(1, c.files.length)); L.bodyOf[ix] = b;
  }
  for (const q of L.field3) {
    q.a = q.a0; const w = 2 * (4 + 22 * SP) * L.f;
    proj(q.rf + q.h * w, q.a + Y, q.h2 * w * 0.6); fx[q.f.i] = MX; fy[q.f.i] = MY; fa[q.f.i] = 1;
  }
  if (M.field) { L.csx[M.field.ix] = cx; L.csy[M.field.ix] = cy; L.chr[M.field.ix] = 0; }
  // the core: the memory files as lobes of one bulge (a flattened ball: in the disc and above it), turning with the disc
  const C = L.core, cr = Math.cos(Y), sr = Math.sin(Y), e6 = L.sc.e, lob = 0.62 * lerp(SC.lob0, 1, e6);
  C.x = cx; C.y = cy;
  const dim = focus.chosen ? 0.25 : 1, hovMem = focus.hoverMem, zk = L.Zk;
  const keep = (x: number, y: number) => {
    let a = sstep(-2, 26, Math.min(x, W - x, y, Hs - y));
    if (rs) a *= sstep(2, 30, rectDist([0, 0, rs.w, rs.h], x, y));
    return a;
  };
  const hk = C.ky * 0.86 * lerp(SC.round0, 1, e6), pk = 0.42;
  const bulgeAt = (ux: number, vy: number, vz: number) => {
    const px = ux, pz = vy * pk + vz * 0.85, h = -vy * hk;
    const X = px * cr - pz * sr, Zp = px * sr + pz * cr, dx = s * X, dy = s * (Zp * sE - h * cE); MX = C.x + dx * cR + dy * sR; MY = C.y - dx * sR + dy * cR;
  };
  const ch = focus.chosen, ka = focus.keep, lc = focus.lit, lf = lc ? focus.litF : 0;
  const parts = L.G.parts, memK = M.mem.map((m) => parts.find((q) => q.key === m.key) ?? parts[0]);
  const ct = SC.coreTail * (1 - e6), gs = (0.7 + 0.9 * SP) * zk * Math.sqrt(s), js = (5 + 9 * SP) * zk * Math.sqrt(s);
  const ring = C.ext * (0.55 + 0.9 * SP) * lerp(SC.ring0, 1, e6);
  for (let i = 0; i < Pt.n; i++) {
    const kd = Pt.kind[i]; let x: number, y: number, a = 1, h = 1;
    if (kd === K.file || kd === K.grain) {
      const f = M.files[Pt.own[i]]; x = fx[f.i]; y = fy[f.i]; a = fa[f.i]; h = a;
      if (kd === K.grain) { const g = (0.9 + 0.3 * Math.sqrt(Math.min(f.tot, 60))) * gs; x += Pt.ox[i] * g; y += Pt.oy[i] * g; }
      if (ch && f.c !== ch) a *= D9;
      else if (ka >= 0 && !(kd === K.file ? f.ed[ka] > 0 : Pt.sub[i] === ka)) a *= D9;
      else if (lf && f.c !== lc) a *= 1 - 0.6 * lf;
    } else if (kd === K.mem || kd === K.memf) {
      const p = memK[Pt.own[i]], ox = Pt.ox[i], oy = Pt.oy[i], ar = p.r * 0.62 * BULGE * (ct > 0 ? 1 / (1 + ct * Math.hypot(ox, oy)) : 1);
      bulgeAt(p.dx * lob + ox * ar, p.dy * lob + oy * ar, Pt.oz[i] * ar); x = MX; y = MY;
      a = dim * (hovMem ? (hovMem === p.key ? 1.5 : 0.45) : 1); h = 1;
      if (ka >= 0 && Pt.col[i] !== ka) a *= D9; else if (lf) a *= 1 - 0.6 * lf;
    } else {
      const ss = M.sessions[Pt.own[i]];
      if (ss.anchors.length) {
        let sx = 0, sy = 0; for (const [fi, w] of ss.anchors) { sx += fx[fi] * w; sy += fy[fi] * w; }
        x = sx + Pt.ox[i] * js * 0.6; y = sy + Pt.oy[i] * js * 0.6;
      } else {
        const ox = Pt.ox[i], oy = Pt.oy[i], ar = ring * (ct > 0 ? 1 / (1 + ct * Math.hypot(ox, oy)) : 1);
        bulgeAt(ox * ar, oy * ar, Pt.oz[i] * ar); x = MX; y = MY;
      }
      a = dim; h = 1; if (ka >= 0 && Pt.col[i] !== ka) a *= D9; else if (lf) a *= 1 - 0.6 * lf;
    }
    const kp = keep(x, y); Pt.X[i] = x; Pt.Y[i] = y; Pt.A[i] = a * kp; Pt.H[i] = h * kp;
  }
}
