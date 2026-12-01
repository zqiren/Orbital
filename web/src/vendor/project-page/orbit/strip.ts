// SPDX-License-Identifier: GPL-3.0-or-later
//
// The picture's bottom row and what reaches out of it: the memory words with
// their counts at the left, the agents' marks in one row under the core. No
// lines at rest: a swarm chosen or pointed at fades in its orbit and the
// strands from the marks to it (each as heavy as its agent's edits there); a
// mark pointed at or kept on, its strands to every swarm its agent wrote in.
// They fade in over half a second and out again.
//
// Ported from the prototype (stripLayout, drawStrip, drawMark, focusTarget,
// focusStep, pathOrbit, strand, drawFocus), numbers unchanged.

import type { AgentMark } from '../host.ts';
import type { GCluster, GMem, GModel } from './galaxyData.ts';
import { MEM_ORDER } from './galaxyData.ts';
import type { Body3, Layout } from './layout.ts';
import { STRIP } from './layout.ts';
import type { Palette } from './paint.ts';
import { TAU, clamp, rgba, type Box } from './util.ts';
import { FONT } from './names.ts';

export interface Word { m: GMem; t1: string; t2: string; w1: number; x: number; y: number; box: Box }
export interface Mark { k: number; x: number; y: number; s: number }
export interface Strip { words: Word[]; marks: Mark[]; y: number; avoid: Box[] }

export function stripLayout(ctx: CanvasRenderingContext2D, L: Layout, M: GModel, label: (m: GMem) => string, count: (n: number) => string): Strip {
  const W = L.W, H = L.H, y = H - STRIP / 2 - 1; ctx.font = `400 12px ${FONT}`;
  const words: Word[] = []; let x = 12;
  for (const m of M.mem.slice().sort((a, b) => MEM_ORDER.indexOf(a.key) - MEM_ORDER.indexOf(b.key))) {
    const t1 = label(m), t2 = m.count === null ? '' : count(m.count), w1 = ctx.measureText(t1).width, w = w1 + (t2 ? ctx.measureText(' ' + t2).width : 0);
    words.push({ m, t1, t2, w1, x, y, box: [x - 4, y - 10, w + 8, 20] }); x += w + 16;
  }
  const n = M.agents.length, gap = 30, tot = (n - 1) * gap, x0 = clamp(L.cx - tot / 2, x + 34, Math.max(x + 34, W - 160 - tot));
  const marks = M.agents.map((a, i) => ({ k: a.k, x: x0 + i * gap, y: y - 2, s: 17 }));
  return { words, marks, y, avoid: [[0, H - STRIP, W, STRIP]] };
}

/** The agents' marks as images, loaded once each; `onLoad` draws again. */
export class MarkImages {
  private imgs = new Map<string, HTMLImageElement>();
  private onLoad: () => void;
  constructor(onLoad: () => void) { this.onLoad = onLoad; }
  get(src: string | undefined) {
    if (!src) return null;
    let im = this.imgs.get(src);
    if (!im) { im = new Image(); im.decoding = 'async'; im.onload = () => this.onLoad(); im.src = src; this.imgs.set(src, im); }
    return im.complete && im.naturalWidth ? im : null;
  }
}

/** one agent's mark: its image (on a small tile in dark where the host says so), or a dot of its colour; under it, with more
 *  than two agents, a short bar of its colour */
export function drawMark(ctx: CanvasRenderingContext2D, mk: AgentMark, col: string, P: Palette, imgs: MarkImages, x: number, y: number, size: number, A: number, bar: boolean) {
  const bare = !mk.tile, tile = P.dark && !bare, im = imgs.get(mk.src);
  ctx.globalAlpha = A;
  if (tile) { ctx.fillStyle = P.tile; ctx.beginPath(); ctx.roundRect(x - size / 2, y - size / 2, size, size, size * 0.26); ctx.fill(); }
  const g = bare ? size : size * (tile ? 0.72 : 0.92);
  if (im) {
    if (bare) { ctx.save(); ctx.beginPath(); ctx.roundRect(x - g / 2, y - g / 2, g, g, g * 0.24); ctx.clip(); ctx.drawImage(im, x - g / 2, y - g / 2, g, g); ctx.restore(); }
    else ctx.drawImage(im, x - g / 2, y - g / 2, g, g);
  } else { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x, y, size * 0.3, 0, TAU); ctx.fill(); }
  if (bar) { ctx.fillStyle = col; ctx.fillRect(x - size * 0.32, y + size / 2 + 3, size * 0.64, 1.6); }
  ctx.globalAlpha = 1;
}

export interface StripState { hoverMem: string | null; hoverAgent: number; keep: number; dim: boolean; chosen: boolean }

export function drawStrip(ctx: CanvasRenderingContext2D, S: Strip, M: GModel, P: Palette, marks: (k: number) => AgentMark, imgs: MarkImages, st: StripState) {
  ctx.font = `400 12px ${FONT}`; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
  for (const w of S.words) {
    const on = st.hoverMem === w.m.key; ctx.globalAlpha = st.chosen || st.keep >= 0 ? 0.6 : 1;
    ctx.fillStyle = on ? P.ink : P.muted; ctx.fillText(w.t1, w.x, w.y);
    if (w.t2) { ctx.fillStyle = on ? P.ink : P.ink2; ctx.fillText(' ' + w.t2, w.x + w.w1, w.y); }
  }
  const ha = st.keep >= 0 ? st.keep : st.hoverAgent;
  for (const m of S.marks) {
    const a = M.agents[m.k];
    drawMark(ctx, marks(m.k), rgba(P.agent[m.k], 1), P, imgs, m.x, m.y, m.s,
      (ha >= 0 && ha !== m.k ? 0.55 : st.chosen ? 0.75 : 1) * (a.files || a.sessions ? 1 : 0.6), M.agents.length > 2);
  }
  if (st.keep >= 0) {
    const m = S.marks.find((q) => q.k === st.keep);
    if (m) { ctx.globalAlpha = 0.5; ctx.strokeStyle = P.ink2; ctx.lineWidth = 1; ctx.beginPath(); ctx.roundRect(m.x - m.s / 2 - 4, m.y - m.s / 2 - 4, m.s + 8, m.s + 12, 6); ctx.stroke(); }
  }
  ctx.globalAlpha = 1;
}

/** What the strands are for: a swarm (by key) or an agent ('agent:k'). */
export type FocusKey = string;
export const agentFocus = (k: number) => 'agent:' + k;

/** The strands' fades: each target fades in over half a second while it is the target, and out over 0.7 s. */
export class Fades {
  v = new Map<FocusKey, number>();
  private t = 0;
  /** advance to `now` towards `target`; true while one is still changing */
  step(target: FocusKey | null, now: number): boolean {
    if (!this.v.size) this.t = now;
    const dt = Math.min(0.1, (now - this.t) / 1000); this.t = now;
    if (target && !this.v.has(target)) this.v.set(target, 0);
    let busy = false;
    for (const [c, v] of [...this.v]) {
      const tg = c === target ? 1 : 0, nv = tg > v ? Math.min(1, v + dt / 0.5) : Math.max(0, v - dt / 0.7);
      if (nv !== tg) busy = true;
      if (!nv && !tg) this.v.delete(c); else this.v.set(c, nv);
    }
    return busy;
  }
  of(k: FocusKey) { return this.v.get(k) ?? 0; }
}

function pathOrbit(ctx: CanvasRenderingContext2D, L: Layout, b: Body3, f: number, P: Palette) {
  ctx.strokeStyle = rgba(P.inkc, 1); ctx.beginPath();
  for (let i = 0; i <= 160; i++) {
    const a = i / 160 * TAU, dx = L.vs * b.rf * Math.cos(a), dy = L.vs * (b.rf * Math.sin(a) * L.sE - b.hz * L.cE);
    const x = L.vcx + dx * L.cR + dy * L.sR, y = L.vcy - dx * L.sR + dy * L.cR; if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
  }
  ctx.globalAlpha = f * (P.dark ? 0.045 : 0.05); ctx.lineWidth = 5; ctx.stroke();
  ctx.globalAlpha = f * (P.dark ? 0.2 : 0.22); ctx.lineWidth = 0.8; ctx.stroke(); ctx.globalAlpha = 1;
}

function strand(ctx: CanvasRenderingContext2D, L: Layout, m: Mark, c: GCluster, f: number, wmax: number, P: Palette, light: number) {
  const e = c.ed[m.k]; if (!e) return;
  const b = Math.sqrt(e / wmax), sx = L.csx[c.ix], sy = L.csy[c.ix];
  ctx.globalAlpha = f * (0.22 + 0.4 * b) * light; ctx.lineWidth = 0.5 + 1.3 * b; ctx.strokeStyle = rgba(P.agent[m.k], 1);
  const qx = (m.x + sx) / 2 + (L.cx - (m.x + sx) / 2) * 0.3, qy = Math.min(m.y, sy) + (Math.max(m.y, sy) - Math.min(m.y, sy)) * 0.3;
  ctx.beginPath(); ctx.moveTo(m.x, m.y - m.s / 2 - 1); ctx.quadraticCurveTo(qx, qy, sx, sy); ctx.stroke();
}

/** the orbit and strands of what is in focus (under the cores). `light(k)`: an agent's strand strength. */
export function drawFocus(ctx: CanvasRenderingContext2D, L: Layout, M: GModel, S: Strip, fades: Fades, P: Palette, light: (k: number) => number) {
  let wmax = 1; for (const x of M.all) for (let k = 0; k < M.agents.length; k++) wmax = Math.max(wmax, x.ed[k]);
  const byKey = new Map(M.clusters.map((c) => [c.key, c]));
  for (const [o, f] of fades.v) {
    if (f <= 0.003) continue;
    if (o.startsWith('agent:')) {
      const k = +o.slice(6), m = S.marks.find((q) => q.k === k);
      if (m) for (const c of M.clusters) strand(ctx, L, m, c, f, wmax, P, light(k));
      continue;
    }
    const c = byKey.get(o); if (!c) continue;
    const b = L.bodyOf[c.ix]; if (b) pathOrbit(ctx, L, b, f, P);
    for (const m of S.marks) strand(ctx, L, m, c, f, wmax, P, light(m.k));
  }
  ctx.globalAlpha = 1;
}
