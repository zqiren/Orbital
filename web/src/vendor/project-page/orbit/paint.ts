// SPDX-License-Identifier: GPL-3.0-or-later
//
// The galaxy's light: every point is a crisp small core with its own soft
// halo, and nothing else is painted (no fog, no texture). The halos add up,
// so where points crowd the picture glows and where they thin out it fades
// to the night (dark) or the paper (light); a crowding rule takes a little
// from each where many overlap, so a dense heart does not blow out.
//
// * The halos are soft, so they are drawn at a fraction of the resolution
//   into their own canvas under the cores (the page scales it up), splatted
//   in JS into a float buffer and put with one putImageData: the same pixels
//   in every engine (no canvas compositing mode is involved). In dark the
//   halos add their colours to the night. In light each pixel is the paper
//   tinted towards the weighted mean of the halo colours over it, by
//   1 - exp(-weight): a crowd deepens towards its own colour and never past
//   it (nothing goes grey or black); where different hues overlap the mean's
//   saturation is put back, keeping its hue and lightness.
// * The cores: one sprite per colour and size bucket, drawn at full
//   resolution on the canvas above. A file several agents wrote is a binary
//   (or triple) star, each body its agent's share of the edits.
//
// Colours: each agent's own from the Tree (canopy/agents.ts), for the theme;
// the neutral files, memory, the night and the names' halo are the page's
// galaxy tokens (--pp-g-*, project-page.css). An agent whose own light colour
// is ink (Codex's) keeps a tight, faint glow and smaller dots in light, so a
// dense knot of it is a cluster of ink points, not a smudge.
//
// Ported from the prototype (makeStarSprites, coreSprite, crowding,
// splatHalos, the cores of starDraw, drawBinary), numbers unchanged.

import { NEUTRAL, treeAgents } from '../canopy/agents.ts';
import type { GFile, GModel } from './galaxyData.ts';
import { K, type Points } from './points.ts';
import { TAU, clamp, hash, sstep, type RGB } from './util.ts';

/** core radii of the size buckets, device px */
const BR = [0.6, 0.75, 0.9, 1.1, 1.35, 1.65, 2, 2.45, 3, 3.7, 4.5, 5.5, 6.8];
/** light theme: cores a little larger, halos a little stronger, the crowding rule gentler; an ink agent's glow */
const LIGHT = { core: 1.3, coreA: 0.95, halo: 1.1, crowd: 0.42 };
const TIGHT = { a: 0.22, r: 0.5, core: 0.8 };
/** above this halo radius in layer pixels the halo layer's resolution is lowered instead (see haloQ) */
export const SPLAT_MAX = 8.5;
/** the fixed glow: the large-project value, per theme (the prototype's sliders are not shipped) */
export const GLOW = { dark: 25, light: 5 };

export interface Palette {
  dark: boolean;
  /** the picture's ground: the night (dark) or the paper (light) */
  bg: RGB;
  ink: string; ink2: string; muted: string; inkc: RGB; tile: string;
  /** the names' soft halo */
  nameHalo: RGB;
  /** per colour index (the agents, then NA: neutral files, NA+1: memory): the cores' colour, the halos' */
  cols: RGB[]; halo: RGB[];
  /** an agent's colour on this ground (its marks' strands, a mark with no image) */
  agent: RGB[];
  /** how strong an agent's strands are: fainter for an agent whose own colour is ink, and for one with no colour of its own */
  strand: number[];
}

const luminance = (c: RGB) => (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255;

/** A CSS colour as RGB, through a canvas (any syntax the engine reads). */
export function parseColour(g: CanvasRenderingContext2D, css: string, fallback: RGB): RGB {
  if (!css) return fallback;
  g.fillStyle = '#000'; g.fillStyle = css;
  const v = String(g.fillStyle);
  if (v[0] === '#' && v.length === 7) return [parseInt(v.slice(1, 3), 16), parseInt(v.slice(3, 5), 16), parseInt(v.slice(5, 7), 16)];
  const m = v.match(/[\d.]+/g);
  return m && m.length >= 3 ? [+m[0], +m[1], +m[2]] : fallback;
}

export function readPalette(root: Element, M: GModel, dark: boolean): Palette {
  const cs = getComputedStyle(root), v = (n: string) => cs.getPropertyValue(n).trim();
  const g = document.createElement('canvas').getContext('2d')!;
  const col = (n: string, fb: RGB) => parseColour(g, v(n), fb);
  const ags = treeAgents(M.slugs, () => undefined, () => {});
  const t = dark ? 1 : 0;
  const look = M.slugs.map((s) => ags.find((a) => a.slug === s));
  const agent = look.map((a) => (a?.col ?? NEUTRAL)[t] as RGB);
  const strand = look.map((a) => (!a || a.neutral ? 0.8 : luminance(a.col[0] as RGB) < 0.12 ? 0.7 : 1));
  const file = col('--pp-g-file', dark ? [176, 186, 208] : [126, 146, 182]);
  const mem = col('--pp-g-mem', dark ? [240, 228, 204] : [196, 136, 46]);
  const cols: RGB[] = [...agent, file, mem];
  const halo: RGB[] = dark ? cols.slice() : [...agent, col('--pp-g-file-halo', [104, 132, 192]), col('--pp-g-mem-halo', [226, 150, 34])];
  const ink = v('--pp-ink') || (dark ? '#EEF0F3' : '#0E1116');
  return {
    dark, bg: dark ? col('--pp-g-night', [10, 12, 18]) : col('--pp-paper', [255, 255, 255]),
    ink, ink2: v('--pp-ink-2') || (dark ? '#A9AEB8' : '#4E5563'), muted: v('--pp-muted') || (dark ? '#7D838E' : '#858B97'),
    inkc: parseColour(g, ink, dark ? [238, 240, 243] : [14, 17, 22]), tile: v('--pp-tile') || '#FFFFFF',
    nameHalo: dark ? col('--pp-g-name-halo', [5, 7, 12]) : col('--pp-paper', [255, 255, 255]),
    cols, halo, agent, strand,
  };
}

const bucketOf = (rd: number) => { let k = 0; while (k < BR.length - 1 && BR[k] < rd * 0.96) k++; return k; };
const canvasOf = (w: number, h: number) => { const cv = document.createElement('canvas'); cv.width = Math.max(1, Math.ceil(w)); cv.height = Math.max(1, Math.ceil(h)); return cv; };

/** a crisp core: a tight gaussian, with a hot white centre for the agents' larger stars in dark */
function coreSprite(col: RGB, b: number, hot: boolean) {
  const h = Math.ceil(2.6 * b + 1.5), n = 2 * h, cv = canvasOf(n, n), g = cv.getContext('2d')!, im = g.createImageData(n, n), d = im.data;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const r = Math.hypot(x + 0.5 - h, y + 0.5 - h), a = Math.exp(-((r / b) ** 2) * 1.05) - 0.012; if (a <= 0) continue;
    const w = hot ? 0.6 * Math.exp(-((r / (0.62 * b)) ** 2)) : 0, i = (y * n + x) * 4;
    d[i] = col[0] + (255 - col[0]) * w; d[i + 1] = col[1] + (252 - col[1]) * w; d[i + 2] = col[2] + (246 - col[2]) * w; d[i + 3] = 255 * Math.min(1, a * 1.06);
  }
  g.putImageData(im, 0, 0); return { cv, n };
}

/** the halo's profile, by the squared distance (in halo radii) */
const HLUT = (() => {
  const n = 1024, t = new Float32Array(n + 1);
  for (let i = 0; i <= n; i++) { const u = Math.sqrt(i / n), a = Math.pow(1 + (2.9 * u) ** 2, -2.1) * (1 - sstep(0.62, 1, u)); t[i] = a > 0.0005 ? Math.min(1, a) : 0; }
  return t;
})();

/** The glow the picture is drawn with, and the halo radius and strength it gives (css px). */
export function haloOf(dark: boolean, glowScale: number, Zk: number) {
  const gl = (dark ? GLOW.dark : GLOW.light) * glowScale / 100, p = Math.pow(gl, 0.6);
  return { gl, hR: (4 + 28 * p) * Zk, hA: (0.02 + 0.17 * p) * (dark ? 1 : LIGHT.halo) };
}

/** The halo layer's resolution (its pixels per css px): a quarter of the device's, at least 0.4, and low enough that a halo
 *  stays within SPLAT_MAX layer pixels (soft as they are, nothing is lost; the splat stays cheap at 3x). */
export const haloQ = (dpr: number, hR: number) => Math.min(Math.max(0.4, dpr / 4), SPLAT_MAX / Math.max(1e-6, hR));

export class Painter {
  P: Palette;
  dpr: number;
  private CS: Array<Array<{ cv: HTMLCanvasElement; n: number }>>;
  private HCH: number[];
  private HKA: number[]; private HKR: number[]; private HKC: number[];
  private GR: Float32Array | null = null; private GC: Float32Array | null = null;
  private SPL: { w: number; h: number; r: Float32Array; g: Float32Array; b: Float32Array; wt: Float32Array; ch: Float32Array; im: ImageData } | null = null;

  constructor(P: Palette, nAgents: number, dpr: number) {
    this.P = P; this.dpr = dpr;
    this.CS = P.cols.map((c, k) => BR.map((b) => coreSprite(c, b, P.dark && k < nAgents && b >= 1.3)));
    this.HCH = P.halo.map((c) => Math.max(...c) - Math.min(...c));
    const tight = (k: number) => !P.dark && k < nAgents && luminance(P.cols[k]) < 0.12;
    this.HKA = P.cols.map((_, k) => (tight(k) ? TIGHT.a : 1));
    this.HKR = P.cols.map((_, k) => (tight(k) ? TIGHT.r : 1));
    this.HKC = P.cols.map((_, k) => (tight(k) ? TIGHT.core : 1));
  }

  /** each point's core size bucket, for this project's star size */
  bucket(Pt: Points, Zk: number, star: number) {
    const lk = this.P.dark ? 1 : LIGHT.core;
    for (let i = 0; i < Pt.n; i++) Pt.bk[i] = bucketOf(Pt.cr[i] * Zk * star * this.dpr * lk * (this.HKC[Pt.col[i]] ?? 1));
  }

  /** how crowded each point's neighbourhood is: points per halo (a coarse grid), per core (a fine one) */
  crowding(Pt: Points, cell: number, W: number, H: number) {
    const gw = Math.ceil(W / cell) + 2, gh = Math.ceil(H / cell) + 2, fc = 3.2, cw = Math.ceil(W / fc) + 2, chh = Math.ceil(H / fc) + 2;
    if (!this.GR || this.GR.length < gw * gh) this.GR = new Float32Array(gw * gh); else this.GR.fill(0, 0, gw * gh);
    if (!this.GC || this.GC.length < cw * chh) this.GC = new Float32Array(cw * chh); else this.GC.fill(0, 0, cw * chh);
    const GR = this.GR, GC = this.GC, ex = this.P.dark ? 0.6 : LIGHT.crowd;
    const ix = (x: number, c: number, w: number) => clamp(Math.floor(x / c) + 1, 0, w - 1);
    for (let i = 0; i < Pt.n; i++) {
      if (Pt.A[i] < 0.02) continue;
      GR[ix(Pt.Y[i], cell, gh) * gw + ix(Pt.X[i], cell, gw)] += Pt.ha[i] * Pt.A[i];
      GC[ix(Pt.Y[i], fc, chh) * cw + ix(Pt.X[i], fc, cw)] += Pt.ca[i] * Pt.A[i];
    }
    for (let i = 0; i < Pt.n; i++) {
      const gx = ix(Pt.X[i], cell, gw), gy = ix(Pt.Y[i], cell, gh); let n = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const X = gx + dx, Y = gy + dy; if (X >= 0 && Y >= 0 && X < gw && Y < gh) n += GR[Y * gw + X] * (dx || dy ? 0.6 : 1);
      }
      Pt.D[i] = n;
      const c = GC[ix(Pt.Y[i], fc, chh) * cw + ix(Pt.X[i], fc, cw)]; Pt.Dc[i] = c > 1.6 ? Math.pow(1.6 / c, ex) : 1;
    }
  }

  /** the halos into the layer (w x h pixels at q per css px) */
  halos(g: CanvasRenderingContext2D, w: number, h: number, q: number, Pt: Points, hR: number, hA: number) {
    const n = w * h, P = this.P, dark = P.dark;
    if (!this.SPL || this.SPL.w !== w || this.SPL.h !== h) {
      this.SPL = { w, h, r: new Float32Array(n), g: new Float32Array(n), b: new Float32Array(n), wt: new Float32Array(n), ch: new Float32Array(n), im: g.createImageData(w, h) };
    }
    const S = this.SPL, R0 = S.r, G0 = S.g, B0 = S.b, WT = S.wt, CH = S.ch, bg = P.bg;
    if (dark) { R0.fill(bg[0]); G0.fill(bg[1]); B0.fill(bg[2]); } else { R0.fill(0); G0.fill(0); B0.fill(0); WT.fill(0); CH.fill(0); }
    const HCOL = P.halo, HKA = this.HKA, HKR = this.HKR, HCH = this.HCH;
    for (let i = 0; i < Pt.n; i++) {
      const cc = Pt.col[i];
      let a = Pt.A[i] * Pt.ha[i] * hA * HKA[cc]; if (a < 0.002) continue;
      // where many halos overlap each gives a little less, so a dense place glows without clipping to white
      const x = Pt.D[i] * a * 0.22; if (x > 0.05) a *= (1 - Math.exp(-x)) / x; if (a > 1) a = 1;
      const Rl = hR * Pt.hr[i] * q * HKR[cc], cx = Pt.X[i] * q, cy = Pt.Y[i] * q, inv = 1 / Rl, col = HCOL[cc];
      const x0 = Math.max(0, Math.floor(cx - Rl)), x1 = Math.min(w - 1, Math.ceil(cx + Rl)), y0 = Math.max(0, Math.floor(cy - Rl)), y1 = Math.min(h - 1, Math.ceil(cy + Rl));
      const cr = col[0], cg = col[1], cb = col[2], chh = HCH[cc];
      for (let y = y0; y <= y1; y++) {
        const dy = (y + 0.5 - cy) * inv, dy2 = dy * dy; if (dy2 >= 1) continue; let o = y * w + x0;
        for (let xx = x0; xx <= x1; xx++, o++) {
          const dx = (xx + 0.5 - cx) * inv, u2 = dx * dx + dy2; if (u2 >= 1) continue;
          const v = HLUT[(u2 * 1024) | 0] * a; if (v === 0) continue;
          R0[o] += cr * v; G0[o] += cg * v; B0[o] += cb * v; if (!dark) { WT[o] += v; CH[o] += chh * v; }
        }
      }
    }
    const d = S.im.data;
    if (dark) for (let o = 0, k = 0; o < n; o++, k += 4) { d[k] = R0[o]; d[k + 1] = G0[o]; d[k + 2] = B0[o]; d[k + 3] = 255; }
    else {
      const p0 = bg[0], p1 = bg[1], p2 = bg[2];
      for (let o = 0, k = 0; o < n; o++, k += 4) {
        const wt = WT[o];
        if (wt < 1e-5) { d[k] = p0; d[k + 1] = p1; d[k + 2] = p2; d[k + 3] = 255; continue; }
        const iw = 1 / wt; let r = R0[o] * iw, gg = G0[o] * iw, b = B0[o] * iw;
        const mx = r > gg ? (r > b ? r : b) : (gg > b ? gg : b), mn = r < gg ? (r < b ? r : b) : (gg < b ? gg : b), c = mx - mn, want = CH[o] * iw;
        if (c < want * 0.98) { const mean = (r + gg + b) / 3, kk = c > 1 ? Math.min(3, want / c) : 1; r = mean + (r - mean) * kk; gg = mean + (gg - mean) * kk; b = mean + (b - mean) * kk; }
        r = r < 0 ? 0 : r > 255 ? 255 : r; gg = gg < 0 ? 0 : gg > 255 ? 255 : gg; b = b < 0 ? 0 : b > 255 ? 255 : b;
        const al = 1 - Math.exp(-wt);
        d[k] = p0 + (r - p0) * al; d[k + 1] = p1 + (gg - p1) * al; d[k + 2] = p2 + (b - p2) * al; d[k + 3] = 255;
      }
    }
    g.putImageData(S.im, 0, 0);
  }

  /** the cores, crisp. `snap`: while dragging they land on whole device pixels (a plain copy of the sprite, cheaper). */
  cores(ctx: CanvasRenderingContext2D, Pt: Points, M: GModel, Zk: number, star: number, bright: number, t: number, still: boolean, snap: boolean) {
    const dpr = this.dpr, cs = (this.P.dark ? 1 : LIGHT.coreA) * bright, CS = this.CS;
    for (let i = 0; i < Pt.n; i++) {
      const a = Pt.A[i] * Pt.ca[i] * cs * Pt.Dc[i]; if (a < 0.01) continue;
      if (Pt.kind[i] === K.file) { const f = M.files[Pt.own[i]]; if (f.multi) { this.binary(ctx, f, Pt.X[i], Pt.Y[i], Pt.A[i], t, still, Zk, star); continue; } }
      const sp = CS[Pt.col[i]][Pt.bk[i]], s = sp.n / dpr; ctx.globalAlpha = a > 1 ? 1 : a;
      if (snap) ctx.drawImage(sp.cv, Math.round((Pt.X[i] - s / 2) * dpr) / dpr, Math.round((Pt.Y[i] - s / 2) * dpr) / dpr, s, s);
      else ctx.drawImage(sp.cv, Pt.X[i] - s / 2, Pt.Y[i] - s / 2, s, s);
    }
    ctx.globalAlpha = 1;
  }

  /* a file several agents wrote: one body per agent, sized by its share of the edits, slowly turning round each other */
  private binary(ctx: CanvasRenderingContext2D, f: GFile, x: number, y: number, A: number, t: number, still: boolean, Zk: number, star: number) {
    const parts: Array<[number, number]> = []; f.ed.forEach((e, k) => { if (e) parts.push([k, e]); });
    const r = (0.72 + 0.26 * Math.sqrt(Math.min(f.tot, 60))) * Zk * star, phi = hash(f.path) * TAU + (still ? 0 : t * 0.22), n = parts.length, dpr = this.dpr;
    parts.forEach(([k, e], j) => {
      const rr = r * clamp(Math.sqrt(e / f.tot) * 1.1, 0.55, 1), off = r * 1.1 + 0.6, a2 = phi + j / n * TAU;
      const sp = this.CS[k][bucketOf(rr * dpr)], s = sp.n / dpr; ctx.globalAlpha = Math.min(1, A * 0.96);
      ctx.drawImage(sp.cv, x + Math.cos(a2) * off - s / 2, y + Math.sin(a2) * off * 0.8 - s / 2, s, s);
    });
  }

  /** the hover ring's radius round a file's star */
  static fileRing(f: GFile, Zk: number, star: number) {
    return (f.stone ? 0.56 : 0.72 + 0.26 * Math.sqrt(Math.min(f.tot, 60))) * Zk * star * (f.multi ? 2.6 : 1.6) + 4.5;
  }
}
