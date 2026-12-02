// SPDX-License-Identifier: GPL-3.0-or-later
//
// The galaxy on the page: its two canvases (the halos under, the cores, names
// and bottom row over), the pointer, the keys and the frame loop.
//
// * Drag: vertical tilts between edge on and face on, horizontal turns it
//   about its axis; a press that moves under 4 px is a click; no tooltip
//   while dragging, no fling (the view follows the pointer with a short ease
//   and stops when it stops). Touch: a horizontal drag turns, a vertical
//   swipe scrolls the page (touch-action: pan-y). Double-click on empty sky,
//   or Esc with nothing chosen, glides back to the default view.
// * Power: the page can sit open for hours. Frames are drawn only while the
//   document is shown, the picture is on screen and nothing the host shows
//   covers it; at full rate only while dragging, gliding or fading; at rest
//   only as often as the slow turn moves a point a visible amount; not at all
//   when nothing moves (the pointer over it, reduced motion).
// * A layout is built in slices between frames (layout.ts), so a large
//   project's first build does not hold the page; a new size or new data is
//   drawn once its layout is ready, the old one staying until then (no
//   flicker, no stretch). New data keeps the view, the motion clock, the
//   chosen folder and the kept agent.

import type { AgentMark } from '../host.ts';
import type { ProjectPageData } from '../data.ts';
import { escapeIsFree } from '../bits.ts';
import type { T } from '../strings.ts';
import { act, escape, type Open } from './choice.ts';
import { galaxyData, type GCluster, type GModel } from './galaxyData.ts';
import { PointGrid, clusterOf, hitAt, hoverOf, sameHit, type Hit } from './hit.ts';
import { layoutSteps, type Layout, type Reserve } from './layout.ts';
import { Names } from './names.ts';
import { Painter, haloOf, haloQ, readPalette, type Palette } from './paint.ts';
import { buildPoints, type Points } from './points.ts';
import { Fades, MarkImages, agentFocus, drawFocus, drawStrip, stripLayout, type Strip } from './strip.ts';
import { galaxyLabel, memLabel, tipHtml } from './tip.ts';
import { TAU, clamp } from './util.ts';
import { DRIFT, liftFor, placePoints, type Focus, type ViewAngles } from './view.ts';
import { fmtN } from '../model.ts';

export interface GalaxyHost {
  /** where the page's variables are read (.cx) */
  root: Element;
  stage: HTMLElement;
  halo: HTMLCanvasElement;
  canvas: HTMLCanvasElement;
  tip: HTMLElement;
  /** false with prefers-reduced-motion: the disc stands still */
  motion: boolean;
  reserve: () => { left: number; top: number };
  covered: () => boolean;
  /** how much of the stage's foot something covers now (px): the artifact sheet a chosen folder raises; absent: nothing */
  cover?: () => number;
  mark: (slug: string) => AgentMark;
  name: (slug: string) => string;
  canOpenSession: () => boolean;
  onChoose: (c: GCluster | null) => void;
  onOpen: (o: Open) => void;
}

const VIEW_E_MAX = Math.PI / 2;
/** a layout being built: for new data its facts and points are made in its first steps */
interface Job { it: Generator<void, Layout>; M: GModel | null; Pt: Points | null; W: number; H: number; dpr: number; key: string }
const now = () => performance.now();
/** the next slice of a layout waits this long, at most this long a slice */
const SLICE_MS = 10;

export class Galaxy {
  private h: GalaxyHost;
  private dark = false;
  private t: T;
  M: GModel | null = null; Pt: Points | null = null; L: Layout | null = null;
  private P: Palette | null = null; private painter: Painter | null = null;
  private names = new Names(); private fades = new Fades(); private grid = new PointGrid(); private gridDirty = true;
  private strip: Strip | null = null; private imgs: MarkImages;
  private ctx: CanvasRenderingContext2D | null = null; private hctx: CanvasRenderingContext2D | null = null;
  private W = 0; private H = 0; private dpr = 1; private q = 0.5;
  view: ViewAngles = { e: 0, yaw: 0, roll: 0 }; private target: ViewAngles = { e: 0, yaw: 0, roll: 0 };
  private viewed = false; private glide = false;
  /** the picture risen by this much (px), so the chosen swarm stays above the sheet its choice raised (view.ts liftFor) */
  private lift = 0;
  /** the motion clock (s) and how much of the motion is on (0 under the pointer) */
  private tm = 0; private mv = 1; private inside = false;
  private drag: { x: number; y: number; e0: number; y0: number; moved: boolean; id: number; touch: boolean } | null = null;
  private dragged = false;
  chosen: GCluster | null = null; keep = -1; private keepSlug: string | null = null;
  private hover: Hit | null = null; private tipHold = false; private lit: GCluster | null = null;
  private chosenPath: string | null = null;
  // the loop
  private raf = 0; private timer: ReturnType<typeof setTimeout> | undefined; private last = 0; private visible = true; private disposed = false;
  // building
  private job: Job | null = null;
  private layoutKey = '';
  private jobTimer: ReturnType<typeof setTimeout> | undefined;
  private data: { d: ProjectPageData; agents: string[] } | null = null;
  private cleanup: Array<() => void> = [];
  /** build time of the last layout (ms, wall clock from start to ready, and the work in it) */
  buildMs = { wall: 0, work: 0 };

  constructor(h: GalaxyHost, t: T, dark: boolean) {
    this.h = h; this.t = t; this.dark = dark;
    this.imgs = new MarkImages(() => this.wake());
    const { canvas, stage } = h;
    const on = <E extends Event>(el: EventTarget, ev: string, fn: (e: E) => void, opt?: AddEventListenerOptions) => {
      el.addEventListener(ev, fn as EventListener, opt); this.cleanup.push(() => el.removeEventListener(ev, fn as EventListener, opt));
    };
    on<PointerEvent>(canvas, 'pointerdown', (e) => {
      this.dragged = false; if (e.button > 0 || !this.L) return;
      this.drag = { x: e.clientX, y: e.clientY, e0: this.target.e, y0: this.target.yaw, moved: false, id: e.pointerId, touch: e.pointerType === 'touch' };
    });
    on<PointerEvent>(canvas, 'pointermove', (e) => {
      const d = this.drag;
      if (d) {
        const dx = e.clientX - d.x, dy = e.clientY - d.y;
        if (!d.moved && Math.hypot(dx, dy) > 4) {
          d.moved = true; this.glide = false; try { canvas.setPointerCapture(d.id); } catch { /* gone */ }
          this.hoverOut(); canvas.dataset.dragging = 'true';
        }
        if (d.moved) { this.target.yaw = d.y0 - dx * 0.006; if (!d.touch) this.target.e = clamp(d.e0 + dy * 0.005, 0, VIEW_E_MAX); this.wake(); return; }
      }
      this.hoverAt(e.clientX, e.clientY);
    });
    const end = () => {
      const d = this.drag; if (!d) return; this.drag = null; canvas.dataset.dragging = 'false';
      if (d.moved) { this.dragged = true; this.names.dirty = true; this.wake(); }
    };
    on(canvas, 'pointerup', end); on(canvas, 'pointercancel', end);
    on(canvas, 'pointerleave', () => { if (!this.drag) this.hoverOut(); });
    on<MouseEvent>(canvas, 'click', (e) => {
      if (this.dragged) { this.dragged = false; return; }
      const r = canvas.getBoundingClientRect(), h0 = this.hitAt(e.clientX - r.left, e.clientY - r.top);
      this.click(h0);
      this.hoverAt(e.clientX, e.clientY); this.tipHold = true; this.h.tip.dataset.show = 'false';
    });
    on<MouseEvent>(canvas, 'dblclick', (e) => {
      e.preventDefault(); const r = canvas.getBoundingClientRect();
      if (!this.hitAt(e.clientX - r.left, e.clientY - r.top)) this.home();
    });
    on(stage, 'pointerenter', () => { this.inside = true; this.wake(); });
    on(stage, 'pointerleave', () => { this.inside = false; this.wake(); });
    on<KeyboardEvent>(document, 'keydown', (e) => {
      if (!escapeIsFree(e) || this.h.covered() || !this.L) return;
      const r = escape({ chosen: this.chosen, keep: this.keep }, this.atHome());
      if (!r) return;
      e.preventDefault();
      if (r.home) this.home();
      else this.apply(r.next.chosen, r.next.keep);
    });
    on(document, 'visibilitychange', () => { if (!document.hidden) { this.last = 0; this.wake(); } });
    if (typeof IntersectionObserver !== 'undefined') {
      const io = new IntersectionObserver((es) => { this.visible = es[es.length - 1].isIntersecting; if (this.visible) { this.last = 0; this.wake(); } });
      io.observe(stage); this.cleanup.push(() => io.disconnect());
    }
    if (typeof ResizeObserver !== 'undefined') {
      let rz: ReturnType<typeof setTimeout> | undefined;
      const ro = new ResizeObserver(() => {
        clearTimeout(rz);
        rz = setTimeout(() => {
          const dpr = Math.min(3, devicePixelRatio || 1);
          if (stage.clientWidth !== this.W || stage.clientHeight !== this.H || dpr !== this.dpr || !this.L) this.relayout();
        }, 60);
      });
      ro.observe(stage); this.cleanup.push(() => { ro.disconnect(); clearTimeout(rz); });
    }
    canvas.dataset.drag = 'true';
    Object.assign(canvas, { __galaxy: () => this.review() });
  }

  dispose() {
    this.disposed = true; cancelAnimationFrame(this.raf); clearTimeout(this.timer); clearTimeout(this.jobTimer); this.job = null;
    this.cleanup.forEach((f) => f());
  }

  /* ------------------------------------------------------------------ inputs */

  setData(d: ProjectPageData, agents: string[]) {
    if (this.data && this.data.d === d && this.data.agents.join(',') === agents.join(',')) return;
    this.data = { d, agents }; this.relayout(true);
  }
  /** the page's fonts have loaded: measure the names again */
  refont() { this.names.refont(); this.wake(); }
  setWords(t: T) { this.t = t; this.h.canvas.setAttribute('aria-label', this.M ? galaxyLabel(this.M, t) : ''); this.wake(); }
  /** the folder the page has chosen (null: none) */
  setChosen(path: string | null) {
    this.chosenPath = path;
    const c = path === null || !this.M ? null : this.M.clusters.find((x) => x.path === path) ?? null;
    if (c !== this.chosen) { this.chosen = c; if (c) this.keep = -1; this.names.dirty = true; this.wake(); }
  }
  setDark(dark: boolean) { if (dark === this.dark && this.P) return; this.dark = dark; this.recolour(); }
  /** the size or the figures' corner changed (or new data): a new layout, drawn when ready */
  relayout(fresh = false) {
    if (!this.data || this.disposed) return;
    const W = this.h.stage.clientWidth, H = this.h.stage.clientHeight;
    if (!W || !H) return;
    const dpr = Math.min(3, devicePixelRatio || 1), rs = this.reserveBox(W, H);
    // the same size and corner as what is drawn or being laid out: nothing to do
    const key = `${W}x${H}x${dpr}x${rs ? Math.round(rs.w) + ',' + Math.round(rs.h) : '-'}`;
    if (!fresh && !(this.job && !this.job.M) && key === (this.job ? this.job.key : this.L ? this.layoutKey : '')) return;
    // new data: a new model; a new size: the model being laid out, else the one drawn
    if (this.job && !this.job.M) fresh = true;   // new data not yet made into facts: make them for this size
    let M: GModel | null = null, Pt: Points | null = null;
    if (!fresh && this.job && this.job.M) { M = this.job.M; Pt = this.job.Pt; }
    else if (!fresh && this.M && this.Pt) { M = this.M; Pt = this.Pt; }
    const data = this.data;
    clearTimeout(this.jobTimer);
    const job: Job = { it: null as unknown as Generator<void, Layout>, M, Pt, W, H, dpr, key };
    // new data: the facts and the points first, each a step of its own, then the layout
    job.it = (function* (): Generator<void, Layout> {
      if (!job.M) { job.M = galaxyData(data.d, data.agents); yield; job.Pt = buildPoints(job.M); yield; }
      return yield* layoutSteps(job.M!, W, H, rs, job.Pt!);
    })();
    this.job = job;
    const t0 = now(); let work = 0;
    const slice = () => {
      if (this.job !== job || this.disposed) return;
      const s = now();
      for (;;) {
        const r = job.it.next();
        if (r.done) { work += now() - s; this.buildMs = { wall: now() - t0, work }; this.job = null; this.commit(job, r.value); return; }
        if (now() - s > SLICE_MS) break;
      }
      work += now() - s;
      this.jobTimer = setTimeout(slice, 0);
    };
    slice();
  }

  /* the figures' corner, kept clear: what the block covers, and no smaller than 480 x 180 at 1440 wide */
  private reserveBox(W: number, H: number): Reserve | null {
    const r = this.h.reserve();
    if (!(r.left > 0 && r.top > 0)) return null;
    // reserve() pads the figures' box by 28 / 22 px; the galaxy's corner pads it by 12
    return { w: Math.max(r.left - 16, Math.min(480, W * 0.42)), h: Math.max(r.top - 10, Math.min(180, H * 0.3)) };
  }

  private commit(job: Job, L: Layout) {
    const first = !this.L, newData = job.M !== this.M;
    this.layoutKey = job.key;
    const keepSlug = this.keep >= 0 && this.M ? this.M.slugs[this.keep] : this.keepSlug;
    this.M = job.M!; this.Pt = job.Pt!; this.L = L; this.W = job.W; this.H = job.H; this.dpr = job.dpr;
    if (!this.viewed) { this.view = { e: L.eD, yaw: L.yawD, roll: L.rollD }; this.target = { ...this.view }; this.viewed = true; }
    if (newData) {
      this.keep = keepSlug ? this.M.slugs.indexOf(keepSlug) : -1; this.keepSlug = null;
      this.chosen = null; this.setChosen(this.chosenPath);
      this.hover = null; this.lit = null; this.h.tip.dataset.show = 'false'; this.names.refont();
      this.h.canvas.setAttribute('aria-label', galaxyLabel(this.M, this.t));
    }
    this.names.dirty = true;
    const { canvas } = this.h;
    canvas.width = Math.round(this.W * this.dpr); canvas.height = Math.round(this.H * this.dpr);
    canvas.style.width = this.W + 'px'; canvas.style.height = this.H + 'px';
    this.ctx = canvas.getContext('2d');
    this.recolour(false);
    if (first) this.last = 0;
    this.draw();
    this.schedule(false);
  }

  /** read the page's colours again (the theme changed) and draw */
  recolour(draw = true) {
    if (!this.M || !this.L) return;
    this.P = readPalette(this.h.root, this.M, this.dark);
    this.painter = new Painter(this.P, this.M.agents.length, this.dpr);
    this.painter.bucket(this.Pt!, this.L.Zk, this.L.star);
    this.names.recolour();
    const { hR } = haloOf(this.dark, this.L.sc.glow, this.L.Zk), q = haloQ(this.dpr, hR), halo = this.h.halo;
    const w = Math.max(1, Math.ceil(this.W * q)), hh = Math.max(1, Math.ceil(this.H * q));
    if (halo.width !== w || halo.height !== hh || this.q !== q) { halo.width = w; halo.height = hh; }
    halo.style.width = this.W + 'px'; halo.style.height = this.H + 'px';
    this.q = q; this.hctx = halo.getContext('2d');
    if (draw) { this.draw(); this.schedule(false); }
  }

  /* ------------------------------------------------------------------ choosing */

  private apply(chosen: GCluster | null, keep: number) {
    const was = this.chosen;
    this.keep = keep; this.lit = null;
    if (chosen !== was) { this.chosen = chosen; this.chosenPath = chosen ? chosen.path : null; this.h.onChoose(chosen); }
    this.names.dirty = true; this.wake();
  }
  private click(h: Hit | null) {
    if (!this.M) return;
    const r = act(h, { chosen: this.chosen, keep: this.keep }, this.M, this.h.canOpenSession());
    this.apply(r.next.chosen, r.next.keep);
    if (r.open) this.h.onOpen(r.open);
  }
  private atHome() {
    const L = this.L; if (!L) return true;
    const dyaw = Math.atan2(Math.sin(this.target.yaw - L.yawD), Math.cos(this.target.yaw - L.yawD));
    return Math.abs(this.target.e - L.eD) < 1e-3 && Math.abs(dyaw) < 1e-3 && Math.abs(this.target.roll - L.rollD) < 1e-3;
  }
  /** glide back to the default view (the short way round) */
  home() {
    const L = this.L; if (!L) return;
    this.view.yaw = L.yawD + Math.atan2(Math.sin(this.view.yaw - L.yawD), Math.cos(this.view.yaw - L.yawD));
    this.target = { e: L.eD, yaw: L.yawD, roll: L.rollD }; this.glide = true; this.wake();
  }

  /* ------------------------------------------------------------------ pointing */

  private hitAt(x: number, y: number): Hit | null {
    if (!this.M || !this.Pt || !this.L) return null;
    if (this.gridDirty) { this.grid.build(this.Pt, this.W, this.H); this.gridDirty = false; }
    return hitAt(x, y, { M: this.M, Pt: this.Pt, L: this.L, strip: this.strip, names: this.names.cands, chosen: this.chosen, grid: this.grid });
  }
  private hoverAt(cx: number, cy: number) {
    const canvas = this.h.canvas, tip = this.h.tip, r = canvas.getBoundingClientRect(), x = cx - r.left, y = cy - r.top;
    const h = hoverOf(this.hitAt(x, y), this.chosen);
    if (h && h.kind === 'cluster' && h.name) this.lit = h.c;
    if (!sameHit(h, this.hover)) { this.hover = h; this.tipHold = false; canvas.dataset.hit = String(!!h); this.wake(); }
    if (!h || this.tipHold || !this.M) { tip.dataset.show = 'false'; return; }
    tip.innerHTML = tipHtml(h, this.M, { t: this.t, mark: this.h.mark, name: this.h.name }); tip.dataset.show = 'true';
    const tw = tip.offsetWidth, th = tip.offsetHeight; let tx = x + 16, ty = y + 16;
    if (tx + tw > r.width) tx = x - tw - 16;
    // above the pointer where it would run off the stage's foot, or under the sheet a chosen folder raised
    if (ty + th > r.height - (this.chosen && this.h.cover ? this.h.cover() : 0)) ty = y - th - 16;
    tip.style.transform = `translate(${Math.max(0, tx)}px, ${Math.max(0, ty)}px)`;
  }
  private hoverOut() {
    if (this.hover) { this.hover = null; this.wake(); }
    this.h.tip.dataset.show = 'false'; this.h.canvas.dataset.hit = 'false';
  }

  /* ------------------------------------------------------------------ the frame */

  /** ask for a frame now */
  wake() { this.schedule(true); }

  private schedule(now_: boolean) {
    if (this.disposed || this.raf) return;
    if (now_) { clearTimeout(this.timer); this.timer = undefined; }
    if (this.timer !== undefined) return;
    this.raf = requestAnimationFrame(this.tick);
  }

  private tick = (ts: number) => {
    this.raf = 0;
    if (this.disposed || !this.L) return;
    if (document.hidden || !this.visible) { this.last = 0; return; }   // visibilitychange / the observer wake it again
    if (this.h.covered()) { this.last = 0; this.timer = setTimeout(() => { this.timer = undefined; this.wake(); }, 1000); return; }
    const dt = this.last ? Math.min(0.5, (ts - this.last) / 1000) : 0; this.last = ts;
    const pause = this.inside || !!(this.drag && this.drag.moved);
    if (this.h.motion) {
      this.mv += ((pause ? 0 : 1) - this.mv) * (dt ? 1 - Math.exp(-dt / 0.6) : 0); if (this.mv < 0.002 && pause) this.mv = 0;
      this.tm += dt * this.mv;
    }
    const busy = this.draw(dt);
    // next: full rate while something moves by itself; at rest, as often as the slow turn needs; nothing when all is still
    if (busy || this.drag?.moved || this.glide) { this.raf = requestAnimationFrame(this.tick); return; }
    const easing = this.h.motion && (pause ? this.mv > 0 : this.mv < 0.999);
    if (this.h.motion && (this.mv > 0 || easing)) {
      const L = this.L, speed = Math.max(1e-3, L.vs * L.Rext * DRIFT * Math.max(this.mv, 0.05));
      // the outermost point moves at most about 0.6 px a frame (sub-pixel on soft stars), at most a third of a second apart
      const wait = clamp(0.6 / speed, 1 / 60, 0.33) * 1000;
      this.timer = setTimeout(() => { this.timer = undefined; this.raf = requestAnimationFrame(this.tick); }, Math.max(0, wait - 16));
    }
  };

  private stepView(dt: number) {
    const v = this.view, g = this.target, tau = this.glide ? 0.28 : 0.07, kk = dt ? 1 - Math.exp(-dt / tau) : 1;
    v.e += (g.e - v.e) * kk; v.yaw += (g.yaw - v.yaw) * kk; v.roll += (g.roll - v.roll) * kk;
    const busy = Math.abs(g.e - v.e) > 1e-4 || Math.abs(g.yaw - v.yaw) > 1e-4 || Math.abs(g.roll - v.roll) > 1e-4;
    if (!busy) { v.e = g.e; v.yaw = g.yaw; v.roll = g.roll; if (this.glide) { this.glide = false; this.names.dirty = true; } }
    return busy;
  }

  /* The rise: towards what keeps the chosen swarm clear of the sheet, eased like a glide; back down when the choice or
     the sheet goes. Read from the last frame's place of the swarm, less the rise it was drawn with. */
  private stepLift(dt: number): boolean {
    const L = this.L!, c = this.chosen, cover = c && !c.field && this.h.cover ? this.h.cover() : 0;
    const want = c && cover > 0 ? liftFor(L.csy[c.ix] + this.lift, L.chr[c.ix], this.H, cover) : 0;
    const d = want - this.lift;
    if (Math.abs(d) < 0.5) { this.lift = want; return false; }
    this.lift += d * (dt ? 1 - Math.exp(-dt / 0.2) : 0); this.names.dirty = true;
    return true;
  }

  /** Draw one frame; true while something is still moving (the view easing, a fade, a name sliding). */
  draw(dt = 0): boolean {
    const { M, Pt, L, P, painter, ctx, hctx } = this;
    if (!M || !Pt || !L || !P || !painter || !ctx || !hctx || this.disposed) return false;
    const tnow = now(), W = this.W, H = this.H, dpr = this.dpr, still = !this.h.motion;
    const busyView = this.stepView(dt);
    const busyLift = this.stepLift(dt);
    const hc = clusterOf(this.hover);
    const target = this.chosen ? this.chosen.key : this.keep >= 0 ? agentFocus(this.keep)
      : this.hover?.kind === 'agent' ? agentFocus(this.hover.k) : hc && !hc.field ? hc.key : null;
    const busyFade = this.fades.step(target, tnow);
    if (this.lit && !this.fades.v.has(this.lit.key)) this.lit = null;
    const focus: Focus = { chosen: this.chosen, keep: this.keep, lit: this.lit, litF: this.lit ? this.fades.of(this.lit.key) : 0, hoverMem: this.hover?.kind === 'mem' ? this.hover.key : null };
    placePoints(L, M, Pt, this.view, this.tm, focus, { still, lift: this.lift });
    this.gridDirty = true;
    // 1. the halos, into the layer under the cores
    const { hR, hA } = haloOf(P.dark, L.sc.glow, L.Zk);
    painter.crowding(Pt, Math.max(5, hR * 0.55), W, H);
    painter.halos(hctx, this.h.halo.width, this.h.halo.height, this.q, Pt, hR, hA);
    // 2. the strands under the cores, the cores
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.globalCompositeOperation = 'source-over'; ctx.globalAlpha = 1; ctx.clearRect(0, 0, W, H);
    const t = this.t;
    this.strip = stripLayout(ctx, L, M, (m) => memLabel(m.key, t), fmtN);
    drawFocus(ctx, L, M, this.strip, this.fades, P, (k) => P.strand[k] ?? 1);
    painter.cores(ctx, Pt, M, L.Zk, L.star, L.bright, this.tm, still, !!this.drag?.moved);
    // 3. the names, the bottom row, the pointed-at ring
    const avoid: Array<[number, number, number, number]> = [[W - 84, 0, 84, 38], ...(L.rs ? [[0, 0, L.rs.w, L.rs.h] as [number, number, number, number]] : []), ...this.strip.avoid];
    const moving = this.names.draw(ctx, L, M, Pt, P, dpr, avoid, { chosen: this.chosen, hover: hc, keep: this.keep, dragging: !!this.drag?.moved, gliding: this.glide });
    drawStrip(ctx, this.strip, M, P, (k) => this.h.mark(M.slugs[k]), this.imgs,
      { hoverMem: focus.hoverMem, hoverAgent: this.hover?.kind === 'agent' ? this.hover.k : -1, keep: this.keep, dim: !!this.chosen, chosen: !!this.chosen });
    this.ring(ctx);
    return busyView || busyLift || busyFade || moving;
  }

  private ring(ctx: CanvasRenderingContext2D) {
    const h = this.hover, Pt = this.Pt!, L = this.L!, P = this.P!;
    if (!h) return;
    ctx.globalAlpha = 0.8; ctx.strokeStyle = P.ink; ctx.lineWidth = 1;
    if (h.kind === 'star') {
      ctx.globalAlpha = 0.9; ctx.beginPath(); ctx.arc(L.fx[h.f.i], L.fy[h.f.i], Painter.fileRing(h.f, L.Zk, L.star), 0, TAU); ctx.stroke();
    } else if ((h.kind === 'mem' || h.kind === 'sess') && h.pi !== undefined) {
      ctx.beginPath(); ctx.arc(Pt.X[h.pi], Pt.Y[h.pi], 4.5, 0, TAU); ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  /* ------------------------------------------------------------------ review (README: Review hooks) */

  private review() {
    const M = this.M, L = this.L, Pt = this.Pt;
    if (!M || !L || !Pt) return null;
    const pick = (kind: number) => { for (let i = 0; i < Pt.n; i++) if (Pt.kind[i] === kind && Pt.A[i] > 0.5) return [Pt.X[i], Pt.Y[i]]; return null; };
    return {
      n: Pt.n, files: M.files.length, build: this.buildMs, zoom: L.zoom, scale: L.vs, view: { ...this.view }, chosen: this.chosen?.path ?? null, keep: this.keep, lift: this.lift,
      names: this.names.cands.map((x) => ({ name: x.c.name, box: x.box })),
      marks: this.strip?.marks.map((m) => ({ slug: M.slugs[m.k], x: m.x, y: m.y })) ?? [],
      words: this.strip?.words.map((w) => ({ key: w.m.key, box: w.box })) ?? [],
      clusters: M.clusters.map((c) => ({ path: c.path, name: c.name, x: L.csx[c.ix], y: L.csy[c.ix], n: c.N })),
      file: (path: string) => { const f = M.files.find((x) => x.path === path); return f ? [L.fx[f.i], L.fy[f.i]] : null; },
      point: (kind: 'file' | 'grain' | 'mem' | 'sess' | 'memf') => pick({ file: 0, grain: 1, mem: 2, sess: 3, memf: 4 }[kind]),
      session: (listed = true) => { for (let i = 0; i < Pt.n; i++) if (Pt.kind[i] === 3 && Pt.A[i] > 0.5 && M.sessions[Pt.own[i]].listed === listed) return { x: Pt.X[i], y: Pt.Y[i], id: M.sessions[Pt.own[i]].id }; return null; },
      hit: (x: number, y: number) => { const h = hoverOf(this.hitAt(x, y), this.chosen); return h && { kind: h.kind, path: h.kind === 'star' ? h.f.path : h.kind === 'cluster' ? h.c.path : null }; },
      setView: (e: number, yaw: number) => { const r = Math.PI / 180; this.view = { e: e * r, yaw: yaw * r, roll: this.view.roll }; this.target = { ...this.view }; this.names.dirty = true; this.draw(); },
      bench: (n = 60) => { const ts: number[] = []; for (let k = 0; k < n; k++) { this.tm += 1 / 60; const t0 = now(); this.draw(); ts.push(now() - t0); } ts.sort((a, b) => a - b); return { p50: ts[n >> 1], p95: ts[Math.floor(n * 0.95)], max: ts[n - 1] }; },
    };
  }
}
