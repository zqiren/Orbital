// SPDX-License-Identifier: GPL-3.0-or-later
//
// A project's own Orbit: its main folders as spheres around the project (a
// quiet disc with the folder's mark), ported from the prototype
// (prototypes/dashboard/concepts/orbit-switch/index.html: layoutOrbit,
// drawHero, drawLabels, hitAt, buildPOrbit, PORB), drawn with the sphere
// the plugin's front page uses (./sphere.ts) so the two read as one family.
// A corner the page's figures cover is kept clear (`reserve`).
//
// * the spheres: the main folders the Tree names (its rule: a folder that
//   only holds another is passed through, a very large one opened into its
//   parts; named when it holds at least 1.5% of the files), the largest
//   first, at most twelve (seven when narrow); the smaller folders and the
//   files loose at the top are the dust;
// * size: the writes the agents made to its files (a folder has no token
//   figure; edits are what the data has), against the project's largest
//   folder; bands: each agent's share of them; the pale layer: the writes
//   of the last 7 days;
// * nearer the centre: written more recently, counted from the folder
//   written last, so a project quiet for a while still fills its orbits;
// * a sphere's place on its orbit is a hash of its path, the same on every
//   visit.
//
// A click chooses the folder (or the loose file) under it; the centre or
// empty space chooses nothing. What is chosen stays lit, the rest steps back.

import { hashStr, mulberry32, paintSphere, prepare, readColours, shellOf, type Colours } from './sphere.ts';
import type { OrbitItem } from './items.ts';

interface Body {
  p: OrbitItem; rx: number; ry: number; r: number; rin: number; a0: number; w: number;
  la: number; side: string | null; text: string | null; tw: number;
  x: number; y: number; depth: number; box: number[] | null;
}
interface Dust { p: OrbitItem; rx: number; ry: number; dy: number; a0: number; w: number; r: number; x: number; y: number }
export const CENTRE = { centre: true } as const;
type Hit = Body | Dust | typeof CENTRE;
const isDust = (h: Hit | null): h is Dust => !!h && 'dy' in h;
const isBody = (h: Hit | null): h is Body => !!h && 'rin' in h;

const hitBox = (a: number[], b: number[]) => a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3];
function clipText(ctx: CanvasRenderingContext2D, s: string, maxW: number) {
  if (ctx.measureText(s).width <= maxW) return s;
  const ch = [...s]; while (ch.length > 1 && ctx.measureText(ch.join('') + '…').width > maxW) ch.pop();
  return ch.join('') + '…';
}
/* a project's centre, one level down: a quiet disc with the folder's mark, flat and uncoloured as "you" is on the front page */
let FOLDER_PATH: Path2D | null = null;
function paintFolderCentre(ctx: CanvasRenderingContext2D, x: number, y: number, r: number, C: Colours, o: { alpha?: number; hover?: boolean } = {}) {
  FOLDER_PATH ??= new Path2D('M3.5 7A1.5 1.5 0 0 1 5 5.5h3.6l2 2H19A1.5 1.5 0 0 1 20.5 9v8.5A1.5 1.5 0 0 1 19 19H5a1.5 1.5 0 0 1-1.5-1.5z');
  ctx.save(); ctx.globalAlpha = o.alpha == null ? 1 : o.alpha;
  ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fillStyle = C.paper; ctx.fill();
  ctx.lineWidth = Math.max(1, r * 0.05); ctx.strokeStyle = o.hover ? C.ink2 : C.you; ctx.stroke();
  const k = r * 0.034; ctx.translate(x - 12 * k, y - 12.4 * k); ctx.scale(k, k);
  ctx.strokeStyle = o.hover ? C.ink : C.ink2; ctx.lineWidth = Math.max(1.25, r * 0.075) / k; ctx.lineJoin = 'round'; ctx.stroke(FOLDER_PATH);
  ctx.restore();
}

export interface ProjectOrbitOptions {
  root: Element;
  stage: HTMLElement;
  canvas: HTMLCanvasElement;
  tip: HTMLElement;
  motion: boolean;
  /** the project's key: what places each sphere on its orbit */
  key: string;
  tipHtml: (p: OrbitItem | null) => string;
  onChoose: (p: OrbitItem | null) => void;
  /** a corner kept clear (the page's figures, top left), in the stage's pixels */
  reserve?: () => { left: number; top: number };
}

export class ProjectOrbit {
  o: ProjectOrbitOptions;
  agents: string[] = [];
  items: OrbitItem[] = [];
  chosen: Set<OrbitItem> | null = null;
  W = 0; H = 0; L = 0; He = 0; cx = 0; cy = 0; tilt = 0.44; rMax = 30; rc = 17; narrow = false;
  /** the figures' corner [w, h] to keep the system out of (a wide stage), or null */
  corner: [number, number] | null = null;
  bodies: Body[] = []; dust: Dust[] = []; order: Body[] = [];
  t = 0; hover: Hit | null = null; inside = false; visible = true;
  C: Colours | null = null; ctx: CanvasRenderingContext2D | null = null;
  avoid: number[][] = [];
  now = Date.now();
  private raf = 0; private lastT = 0; private lastDraw = 0; private disposed = false;
  private cleanup: Array<() => void> = [];

  constructor(o: ProjectOrbitOptions) {
    this.o = o;
    const { canvas, stage } = o;
    const on = <K extends keyof HTMLElementEventMap>(el: HTMLElement | Document, ev: K, fn: (e: HTMLElementEventMap[K]) => void) => {
      el.addEventListener(ev, fn as EventListener); this.cleanup.push(() => el.removeEventListener(ev, fn as EventListener));
    };
    on(canvas, 'pointermove', (e) => this.hoverAt(e.clientX, e.clientY));
    on(canvas, 'pointerdown', (e) => this.hoverAt(e.clientX, e.clientY));
    on(canvas, 'pointerleave', (e) => { if (e.pointerType === 'mouse') this.hoverOut(); });
    on(canvas, 'click', (e) => {
      const r = canvas.getBoundingClientRect(), t = this.hitAt(e.clientX - r.left, e.clientY - r.top);
      this.hoverOut();
      // empty space, or the project itself: nothing chosen
      this.o.onChoose(!t || !('p' in t) ? null : t.p);
    });
    /* the system stands still while the pointer is over it */
    on(stage, 'pointerenter', (e) => { if (e.pointerType === 'mouse') this.inside = true; });
    on(stage, 'pointerleave', () => { this.inside = false; });
    on(document, 'pointerdown', (e) => { if (e.target !== canvas && this.hover) this.hoverOut(); });
    const vis = () => { if (!document.hidden) this.run(); };
    document.addEventListener('visibilitychange', vis); this.cleanup.push(() => document.removeEventListener('visibilitychange', vis));
    const io = new IntersectionObserver((es) => { this.visible = es[es.length - 1].isIntersecting; if (this.visible) this.run(); });
    io.observe(stage); this.cleanup.push(() => io.disconnect());
    let rz: ReturnType<typeof setTimeout> | undefined;
    const ro = new ResizeObserver(() => { clearTimeout(rz); rz = setTimeout(() => { this.build(); this.draw(); }, 60); });
    ro.observe(stage); this.cleanup.push(() => { ro.disconnect(); clearTimeout(rz); });
    Object.assign(canvas, { __orbit: () => ({
      bodies: this.bodies.map((b) => ({ path: b.p.cpath, name: b.p.name, x: b.x, y: b.y, r: b.r, file: b.p.file })),
      centre: [this.cx, this.cy], chosen: this.chosen ? [...this.chosen].map((p) => p.cpath) : [],
    }) });
  }

  dispose() { this.disposed = true; cancelAnimationFrame(this.raf); this.raf = 0; this.cleanup.forEach((f) => f()); }

  /** `now`: the server's clock */
  setData(items: OrbitItem[], agents: string[], now: number) { this.items = items; this.agents = agents; this.now = now; this.build(); }
  setChosen(c: Set<OrbitItem> | null) { this.chosen = c && c.size ? c : null; this.draw(); }
  recolour() { this.C = readColours(this.o.root, this.agents); this.draw(); }

  private angleOf(p: OrbitItem) { return mulberry32(hashStr(this.o.key + ':' + p.cpath + ':angle'))() * Math.PI * 2; }

  build() {
    const { stage, canvas } = this.o;
    const W = stage.clientWidth, H = stage.clientHeight; if (!W || !H) return;
    // the app: a wide stage centres the system in all of it, kept out of the figures' corner (layout); a tall one under them
    const rs = this.o.reserve?.() ?? { left: 0, top: 0 };
    const wide = W / H >= 1.15;
    const L = 0, We = W;
    const T = wide ? 0 : Math.max(0, Math.min(rs.top, H * 0.45)), He = H - T;
    this.corner = wide && rs.left > 0 && rs.top > 0 ? [rs.left, rs.top] : null;
    const narrow = We < 600, rMax = Math.max(17, Math.min(42, We * (narrow ? 0.058 : 0.046), He * 0.09));
    Object.assign(this, { W, H, L, He, narrow, rMax, rc: rMax * 0.56, cx: L + We / 2, cy: T + He / 2, C: readColours(this.o.root, this.agents), ctx: prepare(canvas, W, H) });
    this.avoid = [[W - 64, 0, 64, 32]];   // where the Orbit | Tree icons sit over the picture: no name goes there
    if (rs.left > 0 && rs.top > 0) this.avoid.push([0, 0, rs.left, rs.top]);   // the figures
    /* the main folders the tree names, in its order, at most twelve (seven when narrow); the rest is dust */
    const pick = this.items.filter((b) => !b.file && b.big && b.tokT > 0).slice(0, narrow ? 7 : 12);
    const maxT = Math.max(1, ...pick.map((b) => b.tokT));
    const now = this.now;
    const days = (b: OrbitItem) => (Number.isFinite(b.t) ? Math.max(0, (now - b.t) / 864e5) : 1e4);
    /* nearer the centre, written more recently: counted from the folder written last */
    const d0 = Math.min(...pick.map(days));
    this.layout(pick, this.items.filter((b) => !pick.includes(b) && b.tokT > 0), (b) => Math.max(0, days(b) - d0), maxT);
  }

  /* the bodies, nearer the centre the more recently touched; the rest, a belt of dust past the last orbit */
  private layout(pick: OrbitItem[], rest: OrbitItem[], daysOf: (b: OrbitItem) => number, maxT: number) {
    const { narrow, rMax } = this, W = this.W - this.L, H = this.He;
    // the half height it may take around its centre
    const tiltOf = (e: number, cy = this.cy) => Math.max(0.36, Math.min(narrow ? 0.72 : 0.52, (Math.min(cy - (this.H - H), this.H - cy) - rMax - 14) / e));
    let edge = W / 2 - (narrow ? rMax * 0.6 + 4 : rMax + 14);
    // (the app) the outer ring and the spheres on it stay out of the figures' corner: the system first sits lower (toward
    // the middle of what is under the figures), and shrinks only if that is not enough
    const corner = this.corner;
    if (corner) {
      const top = this.H - H + 4, foot = this.H - 4;
      const clear = (e: number, cy: number) => {
        const t = tiltOf(e, cy), r1 = e * (narrow ? 0.74 : 0.84), rx = Math.max(e + 6, r1 + rMax + 4), ry = Math.max(e * t + 10, r1 * t + rMax + 4);
        if (cy - ry < top || cy + ry > foot) return false;   // and inside the stage
        for (let i = 0; i < 120; i++) {
          const a = i / 120 * Math.PI * 2;
          if (this.cx + rx * Math.cos(a) < corner[0] && cy + ry * Math.sin(a) < corner[1]) return false;
        }
        return true;
      };
      // the highest centre (from the middle down to the middle of what is under the figures) where a size fits, or null
      const cy0 = this.cy, cy1 = Math.max(cy0, (corner[1] + this.H) / 2);
      const at = (e: number) => { for (let k = 0; k <= 24; k++) { const cy = cy0 + (cy1 - cy0) * k / 24; if (clear(e, cy)) return cy; } return null; };
      let cy = at(edge);
      if (cy === null) {
        let lo = edge * 0.25, hi = edge;
        for (let k = 0; k < 18; k++) { const m = (lo + hi) / 2; if (at(m) !== null) lo = m; else hi = m; }
        edge = lo; cy = at(edge) ?? cy0;
      }
      this.cy = cy;
    }
    const tilt = this.tilt = tiltOf(edge);
    const R0 = this.rc + rMax * 1.8, R1 = edge * (narrow ? 0.74 : 0.84);
    const rec = pick.slice().sort((a, b) => daysOf(a) - daysOf(b) || b.tokT - a.tokT);
    const D = Math.max(0, ...rec.map(daysOf)), lg = (d: number) => (D > 0 ? Math.pow(Math.log(1 + d) / Math.log(1 + D), 0.75) : 0), gap = (narrow ? 9 : 13) / (R1 - R0);
    let pos: number[] = []; rec.forEach((p, i) => pos.push(i ? Math.max(lg(daysOf(p)), pos[i - 1] + gap) : lg(daysOf(p))));
    const top = pos[pos.length - 1]; if (top > 1) pos = pos.map((u) => pos[0] + (u - pos[0]) * (1 - pos[0]) / (top - pos[0] || 1));
    this.bodies = rec.map((p, i) => {
      const rx = R0 + pos[i] * (R1 - R0), [r, rin] = shellOf({ key: p.key, name: p.name, tok: p.tok, tokT: p.tokT, tokNewT: p.tokNewT, days: null }, rMax, maxT);
      return { p, rx, ry: rx * tilt, r, rin, a0: this.angleOf(p), w: Math.PI * 2 / (300 * Math.pow(rx / R0, 1.2)), la: 0, side: null, text: null, tw: 0, x: 0, y: 0, depth: 0, box: null };
    });
    /* the angle is the body's own (a hash of its path); only where two would sit on each other does one step along its orbit */
    const placed: Array<{ x: number; y: number; r: number }> = [];
    for (const b of this.bodies.slice().sort((x, y) => y.r - x.r)) {
      for (let k = 0; k < 40; k++) {
        const x = b.rx * Math.cos(b.a0), y = b.ry * Math.sin(b.a0);
        if (k === 39 || (!placed.some((q) => Math.hypot(q.x - x, q.y - y) < q.r + b.r + 10) && Math.hypot(x, y) > this.rc + b.r + 6)) { placed.push({ x, y, r: b.r }); break; }
        b.a0 += 0.23;
      }
    }
    /* the long tail: a belt of dust past the last orbit */
    const mr = Math.max(1, ...rest.map((p) => p.tokT)), B0 = edge * 0.9, B1 = edge * 1.0;
    this.dust = rest.map((p) => {
      const h = mulberry32(hashStr(this.o.key + ':' + p.cpath + ':dust')), rx = B0 + (B1 - B0) * h();
      return { p, rx, ry: rx * tilt, dy: (h() - 0.5) * (narrow ? 8 : 14), a0: this.angleOf(p), w: Math.PI * 2 / (1500 * rx / B0),
        r: (0.9 + 1.4 * Math.sqrt(p.tokT / mr)) * (narrow ? 0.9 : 1), x: 0, y: 0 };
    });
  }

  /* what is lit: the body under the pointer; else what is chosen, with a speck of dust under the pointer.
     dim: whether everything else steps back (a body pointed at, or anything chosen; a speck alone only lights itself) */
  private litOf(): { set: Set<Body | Dust> | null; dim: boolean } {
    const hov = this.hover, ch = this.chosen ? [...this.bodies, ...this.dust].filter((b) => this.chosen!.has(b.p)) : [];
    if (isBody(hov)) return { set: new Set([hov]), dim: true };
    if (ch.length) return { set: new Set(isDust(hov) ? [...ch, hov] : ch), dim: true };
    return isDust(hov) ? { set: new Set([hov]), dim: false } : { set: null, dim: false };
  }

  draw() {
    const { ctx, W, H, cx, cy, C } = this; if (!ctx || !C || this.disposed) return;
    const t = this.t, hov = this.hover, L = this.litOf(), lit = L.set, onBody = L.dim;
    ctx.clearRect(0, 0, W, H);
    for (const b of this.bodies) { const a = b.a0 + b.w * t; b.x = cx + b.rx * Math.cos(a); b.y = cy + b.ry * Math.sin(a); b.depth = Math.sin(a); }
    // the dust
    ctx.fillStyle = C.dust;
    for (const d of this.dust) {
      const a = d.a0 + d.w * t; d.x = cx + d.rx * Math.cos(a); d.y = cy + d.ry * Math.sin(a) + d.dy;
      const on = !!lit && lit.has(d);
      ctx.globalAlpha = lit && !on ? 0.55 : 1;
      ctx.beginPath(); ctx.arc(d.x, d.y, on ? d.r + 1.6 : d.r, 0, Math.PI * 2); ctx.fill();
    }
    ctx.globalAlpha = 1;
    const orbit = (b: Body, front: boolean) => {
      ctx.strokeStyle = lit && lit.has(b) ? C.orbitHi : C.orbit; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.ellipse(cx, cy, b.rx, b.ry, 0, front ? 0 : Math.PI, front ? Math.PI : Math.PI * 2); ctx.stroke();
    };
    const body = (b: Body) => paintSphere(ctx, b.x, b.y, b.r, b.rin, b.p.tok, this.agents, C, { alpha: onBody && !lit!.has(b) ? 0.42 : 1 });
    const back = this.bodies.filter((b) => b.depth < 0).sort((a, b) => a.depth - b.depth), front = this.bodies.filter((b) => b.depth >= 0).sort((a, b) => a.depth - b.depth);
    this.bodies.forEach((b) => orbit(b, false)); back.forEach(body);
    paintFolderCentre(ctx, cx, cy, this.rc, C, { alpha: onBody ? 0.5 : 1, hover: hov === CENTRE });
    this.bodies.forEach((b) => orbit(b, true)); front.forEach(body);
    this.order = back.concat(front);
    this.drawLabels();
  }

  /* names beside the larger spheres, never over another name or a sphere; a name with nowhere to go waits for hover */
  private drawLabels() {
    const { ctx, C, narrow } = this; if (!ctx || !C) return;
    const L = this.litOf(), lit = L.set;
    const fs = narrow ? 11 : 12, h = fs + 4, maxW = narrow ? 104 : 168, K = narrow ? 5 : 8;
    ctx.font = `500 ${fs}px Geist, -apple-system, 'PingFang SC', system-ui, sans-serif`; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
    const elig = this.bodies.slice().sort((a, b) => b.r - a.r).slice(0, K), boxes = this.avoid.slice();
    /* a chosen body is named too, whatever its size */
    for (const b of this.bodies) if (lit && lit.has(b) && !elig.includes(b)) elig.unshift(b);
    const others: Array<[Body | null, number, number, number]> = [...this.bodies.map((b): [Body | null, number, number, number] => [b, b.x, b.y, b.r]), [null, this.cx, this.cy, this.rc]];
    const gapTo = (x: number, y: number, r: number, bx: number[]) => Math.hypot(x - Math.max(bx[0], Math.min(x, bx[0] + bx[2])), y - Math.max(bx[1], Math.min(y, bx[1] + bx[3]))) - r;
    for (const b of this.bodies) if (!elig.includes(b)) b.box = null;
    for (const b of elig) {
      if (!b.text) { b.text = clipText(ctx, b.p.name, maxW); b.tw = ctx.measureText(b.text).width; }
      const w = b.tw, gp = 7, d = b.r * 0.72;
      const at: Record<string, [number, number]> = {
        r: [b.x + b.r + gp, b.y - h / 2], l: [b.x - b.r - gp - w, b.y - h / 2], t: [b.x - w / 2, b.y - b.r - 4 - h], b: [b.x - w / 2, b.y + b.r + 4],
        tr: [b.x + d + 3, b.y - d - h + 1], br: [b.x + d + 3, b.y + d - 1], tl: [b.x - d - 3 - w, b.y - d - h + 1], bl: [b.x - d - 3 - w, b.y + d - 1],
      };
      let got: [string, number[], number[]] | null = null;
      for (const s of [b.side, 'r', 'l', 'tr', 'br', 'tl', 'bl', 't', 'b']) {
        if (!s) continue;
        const box = [at[s][0], at[s][1], w, h], pad = [box[0] - 4, box[1] - 2, w + 8, h + 4];
        if (pad[0] < 2 || pad[1] < 2 || pad[0] + pad[2] > this.W - 2 || pad[1] + pad[3] > this.H - 2) continue;
        if (boxes.some((q) => hitBox(q, pad))) continue;
        /* attached: clearly nearer its own sphere than any other sphere or the centre, and over no speck of dust */
        const own = Math.max(0, gapTo(b.x, b.y, b.r, box));
        if (others.some(([q, x, y, r]) => q !== b && gapTo(x, y, r, box) < Math.max(own + (narrow ? 10 : 14), own * 2.2))) continue;
        if (this.dust.some((q) => q.x > pad[0] - 3 && q.x < pad[0] + pad[2] + 3 && q.y > pad[1] - 3 && q.y < pad[1] + pad[3] + 3)) continue;
        got = [s, box, pad]; break;
      }
      if (!got) { b.box = null; b.la = 0; continue; }
      if (got[0] !== b.side) b.la = 0;
      b.side = got[0]; b.box = got[1]; boxes.push(got[2]);
      b.la = this.o.motion ? Math.min(1, b.la + 0.08) : 1;
      const on = !!lit && lit.has(b), a = b.la * (L.dim && !on ? 0.45 : 1);
      // a quiet patch of the page under the name, so no orbit line runs through the letters
      ctx.globalAlpha = a * 0.92; ctx.fillStyle = C.paper; ctx.beginPath(); ctx.roundRect(got[2][0], got[2][1], got[2][2], got[2][3], 5); ctx.fill();
      ctx.globalAlpha = a; ctx.fillStyle = on ? C.ink : C.ink2; ctx.fillText(b.text, b.box[0], b.box[1] + h / 2 + 0.5);
    }
    ctx.globalAlpha = 1;
  }

  hitAt(x: number, y: number): Hit | null {
    const o = this.order, near = (b: Body) => Math.hypot(x - b.x, y - b.y) < Math.max(b.r + 3, 8);
    for (let i = o.length - 1; i >= 0; i--) if (o[i].depth >= 0 && near(o[i])) return o[i];
    if (Math.hypot(x - this.cx, y - this.cy) < this.rc + 3) return CENTRE;
    for (let i = o.length - 1; i >= 0; i--) if (near(o[i])) return o[i];
    for (const b of o) if (b.box && b.la > 0.5 && x >= b.box[0] - 2 && x <= b.box[0] + b.box[2] + 2 && y >= b.box[1] && y <= b.box[1] + b.box[3]) return b;
    let best: Dust | null = null, bd = 7;
    for (const d of this.dust) { const e = Math.hypot(x - d.x, y - d.y); if (e < bd) { bd = e; best = d; } }
    return best;
  }

  hoverAt(clientX: number, clientY: number) {
    const rect = this.o.canvas.getBoundingClientRect(), x = clientX - rect.left, y = clientY - rect.top;
    const t = this.hitAt(x, y);
    if (t !== this.hover) { this.hover = t; this.o.canvas.dataset.hit = String(!!t); this.draw(); }
    const tip = this.o.tip;
    if (!t) { tip.dataset.show = 'false'; return; }
    tip.innerHTML = this.o.tipHtml('p' in t ? t.p : null); tip.dataset.show = 'true';
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    let tx = x + 16, ty = y + 16;
    if (tx + tw > rect.width) tx = x - tw - 16;
    if (ty + th > rect.height) ty = y - th - 16;
    tip.style.transform = `translate(${Math.max(0, tx)}px, ${Math.max(0, ty)}px)`;
  }
  hoverOut() { this.hover = null; this.o.tip.dataset.show = 'false'; this.o.canvas.dataset.hit = 'false'; this.draw(); }

  /* motion: slow, stopped while the pointer is over the system, off for reduced motion */
  private tick = (now: number) => {
    this.raf = 0;
    if (this.disposed || document.hidden || !this.visible) { this.lastT = 0; return; }
    const dt = this.lastT ? Math.min(0.1, (now - this.lastT) / 1000) : 0; this.lastT = now;
    if (!this.inside) this.t += dt;
    if (now - this.lastDraw > 30) { this.lastDraw = now; this.draw(); }
    this.raf = requestAnimationFrame(this.tick);
  };
  run() { if (this.o.motion && !this.raf && !this.disposed) { this.lastT = 0; this.raf = requestAnimationFrame(this.tick); } }
}
