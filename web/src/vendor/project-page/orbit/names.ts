// SPDX-License-Identifier: GPL-3.0-or-later
//
// The main folders' names. Placed only on events (a new layout, the end of a
// drag or a glide, a choice) and every 1.5 s at rest, and carried with their
// swarm every frame, so they never jump about as the disc moves. A placement
// keeps a name where it is unless that spot went bad. Each name looks for a
// spot near its swarm's heart (below, above, beside, then further up or down)
// that is clear of the other names, the figures' corner, the switch and the
// bottom row, of the densest places (a density grid of the points
// themselves) and of the other swarms' hearts. A name set off from its swarm
// gets a short faint leader only where it would otherwise be ambiguous (another
// heart nearer it than its own); a leader through another name costs more, so
// a clean spot wins where there is one. A name with no good spot is not shown
// (it still shows on hover or when chosen). A short move slides; a long one
// fades out and back in at the new spot.
//
// Ported from the prototype (densityGrid, boxDensity, placeNames, starNames,
// nameSprite, drawName), numbers unchanged.

import type { GCluster, GModel } from './galaxyData.ts';
import type { Layout } from './layout.ts';
import type { Palette } from './paint.ts';
import type { Points } from './points.ts';
import { clamp, hitBox, rectDist, rgba, type Box } from './util.ts';

export const FONT = `Geist, -apple-system, 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif`;
const NAME_FONT = `500 12px ${FONT}`, NAME_H = 16, NAME_MAX_W = 190, NAME_MAX_COST = 9, LEAD_X = 2.5;

interface NameState { dx: number; dy: number; sx: number; sy: number; a: number; on: boolean; lead: boolean; pend: { dx: number; dy: number; lead: boolean } | null }
export interface NameBox { c: GCluster; box: Box }

export function clipText(ctx: CanvasRenderingContext2D, s: string, maxW: number) {
  if (ctx.measureText(s).width <= maxW) return s;
  const ch = [...s];
  while (ch.length > 1 && ctx.measureText(ch.join('') + '…').width > maxW) ch.pop();
  return ch.join('') + '…';
}

function densityGrid(Pt: Points, W: number, H: number, cell: number) {
  const gw = Math.ceil(W / cell) + 1, gh = Math.ceil(H / cell) + 1, g = new Float32Array(gw * gh), o = new Float32Array(gw * gh);
  for (let i = 0; i < Pt.n; i++) {
    const a = Pt.A[i]; if (a < 0.05) continue; const x = Math.floor(Pt.X[i] / cell), y = Math.floor(Pt.Y[i] / cell);
    if (x >= 0 && y >= 0 && x < gw && y < gh) g[y * gw + x] += a * Pt.ca[i];
  }
  for (let y = 0; y < gh; y++) for (let x = 0; x < gw; x++) {
    let n = 0, w = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const X = x + dx, Y = y + dy; if (X < 0 || Y < 0 || X >= gw || Y >= gh) continue; const k = dx || dy ? 0.5 : 1; n += g[Y * gw + X] * k; w += k;
    }
    o[y * gw + x] = n / w;
  }
  const nz: number[] = []; for (const v of o) if (v > 0) nz.push(v); nz.sort((a, b) => a - b);
  return { g: o, gw, gh, cell, ref: Math.max(0.3, nz[Math.floor(nz.length * 0.8)] ?? 1) };
}
function boxDensity(D: ReturnType<typeof densityGrid>, b: Box) {
  const x0 = Math.max(0, Math.floor(b[0] / D.cell)), x1 = Math.min(D.gw - 1, Math.floor((b[0] + b[2]) / D.cell));
  const y0 = Math.max(0, Math.floor(b[1] / D.cell)), y1 = Math.min(D.gh - 1, Math.floor((b[1] + b[3]) / D.cell));
  let sum = 0, mx = 0, n = 0;
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) { const v = D.g[y * D.gw + x] / D.ref; sum += Math.min(v, 3); mx = Math.max(mx, v); n++; }
  return n ? sum / n * 3 + Math.max(0, mx - 1) * 1.5 : 0;
}

export interface NameCtx { chosen: GCluster | null; hover: GCluster | null; keep: number; dragging: boolean; gliding: boolean }

export class Names {
  private nm = new Map<string, NameState>();
  private text = new Map<string, { text: string; tw: number }>();
  private sprites = new Map<string, { cv: HTMLCanvasElement; pad: number; w: number; h: number }>();
  private at = 0; private last = 0;
  dirty = true;
  /** the names as drawn this frame (a name is hit where it sits) */
  cands: NameBox[] = [];

  /** a new palette or density: the drawn names again */
  recolour() { this.sprites.clear(); }
  /** the fonts loaded (or the names changed): measure again, place again */
  refont() { this.text.clear(); this.sprites.clear(); this.dirty = true; }

  private textOf(ctx: CanvasRenderingContext2D, c: GCluster) {
    let t = this.text.get(c.key);
    if (!t) { ctx.font = NAME_FONT; const text = clipText(ctx, c.name ?? c.path, NAME_MAX_W); t = { text, tw: ctx.measureText(text).width }; this.text.set(c.key, t); }
    return t;
  }

  private place(ctx: CanvasRenderingContext2D, L: Layout, M: GModel, Pt: Points, avoid: Box[], force: boolean, x: NameCtx, now: number) {
    const W = L.W, D = densityGrid(Pt, W, L.Hs, 8), h = NAME_H, placed: Box[] = [];
    const want = L.named.slice().sort((a, b) => b.N - a.N);
    for (const c of [x.hover, x.chosen]) if (c && !c.field) { const i = want.indexOf(c); if (i >= 0) want.splice(i, 1); want.unshift(c); }
    const hearts: Array<[number, number, number, GCluster]> = L.bodies3.map((b) => [L.csx[b.c.ix], L.csy[b.c.ix], Math.min(26, Math.max(7, L.chr[b.c.ix] * 0.55)), b.c]);
    const C = L.core, coreR = C.ext * (L.vs ?? 1) * 1.15 + 6, coreBox: Box = [C.x - coreR * 1.25, C.y - coreR * 0.8, coreR * 2.5, coreR * 1.6];
    const sx = (c: GCluster) => L.csx[c.ix], sy = (c: GCluster) => L.csy[c.ix];
    const cost = (c: GCluster, box: Box) => {
      let k = boxDensity(D, box);
      for (const o of hearts) { if (o[3] === c) continue; const dd = rectDist(box, o[0], o[1]) - o[2]; if (dd < 0) k += 2 + Math.min(4, -dd / 4); }
      if (hitBox(box, coreBox)) k += 3;
      return k + 0.05 * rectDist(box, sx(c), sy(c));
    };
    const ambiguous = (c: GCluster, box: Box) => {
      const own = rectDist(box, sx(c), sy(c));
      for (const o of hearts) { if (o[3] === c) continue; if (rectDist(box, o[0], o[1]) < own - 2) return true; }
      return false;
    };
    const leadCrosses = (c: GCluster, box: Box) => {
      const px = clamp(sx(c), box[0] + 3, box[0] + box[2] - 3), py = clamp(sy(c), box[1] + 3, box[1] + box[3] - 3);
      for (const q of placed) for (let k = 1; k < 12; k++) {
        const u = k / 12, X = sx(c) + (px - sx(c)) * u, Y = sy(c) + (py - sy(c)) * u;
        if (X > q[0] - 2 && X < q[0] + q[2] + 2 && Y > q[1] - 2 && Y < q[1] + q[3] + 2) return true;
      }
      return false;
    };
    const free = (box: Box) => !(box[0] < 4 || box[1] < 2 || box[0] + box[2] > W - 4 || box[1] + box[3] > L.Hs - 2
      || avoid.some((q) => hitBox(q, box)) || placed.some((q) => hitBox(q, [box[0] - 6, box[1] - 4, box[2] + 12, box[3] + 8])));
    for (const c of want) {
      const w = this.textOf(ctx, c).tw, ax = sx(c), ay = sy(c), r0 = Math.min(10, Math.max(5, L.chr[c.ix] * 0.3)), opts: Array<[number, number, boolean]> = [];
      // beside its heart: below, above, right, left, at a small gap; then further up or down (with a leader)
      for (const g of [r0, r0 + 7, r0 + 15, r0 + 25, r0 + 36, r0 + 48]) for (const s of [-0.5, -0.15, -0.85]) {
        opts.push([ax + s * w, ay + g, g > r0 + 10]); opts.push([ax + s * w, ay - g - h, g > r0 + 10]);
      }
      for (const g of [r0 + 2, r0 + 14]) { opts.push([ax + g, ay - h / 2, g > r0 + 12]); opts.push([ax - g - w, ay - h / 2, g > r0 + 12]); }
      let best: { dx: number; dy: number; lead: boolean; box: Box } | null = null, bc = Infinity;
      for (const [bx, by, far] of opts) {
        const box: Box = [bx - 3, by - 1, w + 6, h + 2]; if (!free(box)) continue;
        const lead = far && ambiguous(c, box), k = cost(c, box) + (far ? 0.3 : 0) + (lead ? 1.6 + (leadCrosses(c, box) ? LEAD_X : 0) : 0);
        if (k < bc) { bc = k; best = { dx: bx - ax, dy: by - ay, lead, box }; }
      }
      // hysteresis: keep the current spot unless it went bad or a clearly better one is free
      const cur = this.nm.get(c.key);
      if (cur && cur.on) {
        const box: Box = [ax + cur.dx - 3, ay + cur.dy - 1, w + 6, h + 2];
        if (free(box)) {
          const far = Math.hypot(cur.dx + w / 2, cur.dy + h / 2) > r0 + 18, lead = far && ambiguous(c, box), k = cost(c, box) + (far ? 0.3 : 0) + (lead ? 1.6 : 0);
          if (!best || k <= bc + (force ? 0.35 : 3)) best = { dx: cur.dx, dy: cur.dy, lead, box };
        }
      }
      const must = c === x.chosen || c === x.hover;
      if (!best || (!must && bc > NAME_MAX_COST)) { if (cur) cur.on = false; continue; }
      placed.push(best.box);
      let n = cur;
      if (!n) { n = { dx: best.dx, dy: best.dy, sx: best.dx, sy: best.dy, a: 0, on: false, lead: best.lead, pend: null }; this.nm.set(c.key, n); }
      const far = n.on && n.a > 0.05 && Math.hypot(best.dx - n.dx, best.dy - n.dy) > 24;
      if (far) n.pend = { dx: best.dx, dy: best.dy, lead: best.lead }; else { n.pend = null; n.dx = best.dx; n.dy = best.dy; n.lead = best.lead; }
      n.on = true;
    }
    for (const c of M.clusters) { const n = this.nm.get(c.key); if (n && !want.includes(c)) n.on = false; }
    this.at = now; this.dirty = false;
  }

  /** Place (when due) and draw the names; true while one is still moving or fading. */
  draw(ctx: CanvasRenderingContext2D, L: Layout, M: GModel, Pt: Points, P: Palette, dpr: number, avoid: Box[], x: NameCtx): boolean {
    const now = performance.now();
    if (this.dirty || (!x.dragging && !x.gliding && now - this.at > 1500)) this.place(ctx, L, M, Pt, avoid, this.dirty, x, now);
    const dt = this.last ? Math.min(0.1, (now - this.last) / 1000) : 1; this.last = now;
    const ease = 1 - Math.exp(-dt / 0.12), fade = dt / 0.25, cands: NameBox[] = []; let moving = false;
    const list = L.named.slice(); for (const c of M.clusters) if (this.nm.has(c.key) && !list.includes(c)) list.push(c);
    for (const c of list) {
      const n = this.nm.get(c.key); if (!n) continue;
      if (n.pend && n.a <= 0.01) { n.dx = n.pend.dx; n.dy = n.pend.dy; n.lead = n.pend.lead; n.pend = null; n.sx = n.dx; n.sy = n.dy; }
      if (n.a === 0 && n.on) { n.sx = n.dx; n.sy = n.dy; }   // a name appearing appears in place, it does not slide in
      n.sx += (n.dx - n.sx) * ease; n.sy += (n.dy - n.sy) * ease; n.a = clamp(n.a + (n.on && !n.pend ? fade : -fade), 0, 1);
      if (n.pend || Math.abs(n.dx - n.sx) > 0.3 || Math.abs(n.dy - n.sy) > 0.3 || (n.a > 0 && n.a < 1)) moving = true;
      if (n.a <= 0.01) continue;
      const t = this.textOf(ctx, c), csx = L.csx[c.ix], csy = L.csy[c.ix];
      const bx = csx + n.sx, by = csy + n.sy, w = t.tw, hh = NAME_H, on = x.chosen === c || x.hover === c;
      const A = n.a * (x.chosen && x.chosen !== c ? 0.38 : 1) * (x.keep >= 0 && !c.ed[x.keep] ? 0.38 : 1);
      if (n.lead) {   // from just outside the heart to the nearest point of the name
        const px = clamp(csx, bx, bx + w), py = clamp(csy, by + 2, by + hh - 2), d = Math.hypot(px - csx, py - csy);
        if (d > 8) {
          const ux = (px - csx) / d, uy = (py - csy) / d; ctx.globalAlpha = A * (P.dark ? 0.32 : 0.36); ctx.strokeStyle = P.ink2; ctx.lineWidth = 0.6;
          ctx.beginPath(); ctx.moveTo(csx + ux * 4, csy + uy * 4); ctx.lineTo(px - ux * 2, py - uy * 2); ctx.stroke();
        }
      }
      const sp = this.sprite(t.text, on, P, dpr), X = Math.round((bx - sp.pad) * dpr) / dpr, Y = Math.round((by + hh / 2 + 0.5 - sp.pad - 8) * dpr) / dpr;
      ctx.globalAlpha = A; ctx.drawImage(sp.cv, X, Y, sp.w, sp.h);
      cands.push({ c, box: [bx - 3, by - 1, w + 6, hh + 2] });
    }
    ctx.globalAlpha = 1;
    this.cands = cands;
    return moving;
  }

  /* the name and its soft halo, one cached image (the blur is the costliest thing drawn while dragging) */
  private sprite(text: string, on: boolean, P: Palette, dpr: number) {
    const key = `${text}|${on}|${dpr}`; let sp = this.sprites.get(key); if (sp) return sp;
    const pad = 12, g0 = document.createElement('canvas').getContext('2d')!; g0.font = NAME_FONT; const w = Math.ceil(g0.measureText(text).width);
    const cv = document.createElement('canvas'); cv.width = Math.ceil((w + 2 * pad) * dpr); cv.height = Math.ceil((NAME_H + 2 * pad) * dpr);
    const g = cv.getContext('2d')!; g.scale(dpr, dpr);
    g.font = NAME_FONT; g.textBaseline = 'middle'; g.textAlign = 'left';
    const hc = P.nameHalo, x = pad, y = pad + 8;
    g.shadowColor = rgba(hc, 1); g.shadowBlur = 8; g.fillStyle = rgba(hc, P.dark ? 0.8 : 0.85); g.fillText(text, x, y); g.fillText(text, x, y); g.shadowBlur = 3; g.fillText(text, x, y);
    g.shadowBlur = 0; g.shadowColor = 'transparent'; g.fillStyle = on ? P.ink : P.ink2; g.fillText(text, x, y);
    sp = { cv, pad, w: w + 2 * pad, h: NAME_H + 2 * pad }; this.sprites.set(key, sp); return sp;
  }
}
