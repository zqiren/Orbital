// SPDX-License-Identifier: GPL-3.0-or-later
//
// The Tree on a page: the canvas, its loop, the pointer and the levels,
// ported from the prototype embedded in a host page
// (prototypes/dashboard/concepts/graph-canopy/index.html, "the page",
// "loop", "moving between levels", "a file, opened", "interaction",
// "embedded"). Two scenes:
//
// * the forest (the front page): every project a tree; the tree under the
//   pointer steps forward with its agents' links and its story; a click goes
//   straight into the project (`onEnter`);
// * one project (a project's tabs): its tree; a folder clicked opens it (the
//   camera turns to face its files and moves in), its files then carry
//   pointers; a file clicked is chosen and opens a small card with Open. What
//   is chosen is the page's, in the address (`onChoose`, `go`).
//
// Drag turns it, a pinch (or ⌘/ctrl and the wheel) zooms, a double click
// sets the zoom back; left alone it turns slowly, 24 frames a second, and
// holds still inside a folder. The slow turn goes on only while the window
// is in front and the pointer is not over the picture: under the pointer it
// slows to a stop (half a second) and picks up again when the pointer
// leaves; another window in front or the page hidden, it stands still with
// no frame or timer running (bits.ts turnWanted). Reduced motion: no
// turning and no moves.
//
// Live (`setLive`): while the first read runs the forest is the part read so
// far; with each answer the folders and files new to it grow in (a branch
// reaching out, a leaf opening) and the camera eases to the forest's new
// size instead of jumping; once the read is over it settles and stops.

import { PITCH_PROJECT, clamp, facing, folderUnits, smooth, sum, snapshot, buildScene, type CNode, type Scene, type TreeIn } from './scene.ts';
import { SLOT_ANG, type TreeAgent } from './agents.ts';
import { TURN_FPS, turnDrawn, turnPhase, turnSpeed, turnWanted } from '../bits.ts';
import { FONT, PAL, drawGlyph, fmtN, homeBox, label, render, roundRect, type Box, type Buf, type Cam, type CamSpec, type Fit, type Frame, type ViewState, type Words } from './render.ts';

/** how long a new folder or file takes to grow in, ms */
const GROW_MS = 900;
/** the app's growth when the picture opens (`intro`): the first file starts after INTRO_WAIT, the last INTRO_MS later */
const INTRO_WAIT = 160, INTRO_MS = 1300;
/** with roots, they grow in first (ROOT_MS), and the crown waits ROOT_LEAD longer */
const ROOT_MS = 1000, ROOT_LEAD = 520;
const segDist = (px: number, py: number, x0: number, y0: number, x1: number, y1: number) => {
  const dx = x1 - x0, dy = y1 - y0, L = dx * dx + dy * dy, t = L ? clamp(((px - x0) * dx + (py - y0) * dy) / L, 0, 1) : 0;
  return Math.hypot(px - x0 - dx * t, py - y0 - dy * t);
};

export type Level = { kind: 'all' } | { kind: 'tree' } | { kind: 'folder'; path: string; file?: string | null };

/** What the page says about a file, for its card and the phone's list. */
export interface FileInfo {
  name: string;
  ed: Record<string, number>;
  /** The sessions that wrote it, newest first: [agent, title, when, times]. */
  rows: Array<[string, string, string, number]>;
}

/** What the export's numbers are, for where you are. */
export interface Counts {
  /** sessions per agent (in the tree's agent order) */
  conv: number[];
  files: number;
  learn: number | null;
  since: number;
  folder: boolean;
}

export interface CanopyOptions {
  root: HTMLElement;
  canvas: HTMLCanvasElement;
  tip: HTMLElement;
  pin: HTMLElement | null;
  list: HTMLElement | null;
  kind: 'all' | 'project';
  agents: TreeAgent[];
  words: Words;
  motion: boolean;
  /** the forest: a tree clicked (its project's id) */
  onEnter?: (id: string) => void;
  /** a project: what is chosen now, by the user (null: nothing, the project's top) */
  onChoose?: (c: { kind: 'folder' | 'file'; path: string } | null) => void;
  onOpenFile?: (path: string) => void;
  /** an agent's mark pointed at: its tooltip */
  markTip: (a: number, lv: Level, folder: CNode | null) => string;
  fileInfo?: (path: string) => FileInfo | null;
  markHtml: (slug: string) => string;
  openLabel: string;
  counts?: (lv: Level, folder: CNode | null) => Counts;
  /** the export's words */
  posterWords?: { sessions: string; files: string; learnings: string; since: (t: number) => string };
  /** (the app) the tree grows in once when it first draws: each file's place in the project's story, 0..1
   *  (its folders reach out just before their first file). Off for reduced motion. */
  intro?: (path: string) => number;
  /** (a host) a top-left corner of the box it sets something over (the app: its figures). A wide box frames the
   *  picture in the whole box, centred and standing on its foot, no bigger than keeps the tree out of the corner
   *  through a whole turn, the agents' marks around it and out of the corner too; a tall box frames it below `top`. */
  reserve?: () => { left: number; top: number };
  /** (a host) one project's home elevation, radians (default: the scene's, 0.2) */
  pitch?: number;
  /** (a host) how far a small project grows toward filling the box: 0 a smaller plant (default), 1 filled */
  fill?: number;
  /** (a host) the theme is dark (default: `data-theme="dark"` on the document element) */
  dark?: () => boolean;
  /** (a host) how wide its controls at the picture's top right are (no name is set under them; default 66) */
  topRight?: number;
  /** (a host) the saved image's brand, top left: its icon's address and its name (default: none) */
  brand?: { icon: string; name: string };
  /** a root clicked: its memory file's key */
  onOpenRoot?: (key: string) => void;
}

const DUR = { into: 900, out: 800 };
const SPIN_SPEED = 2 * Math.PI / 150;
const easeIO = (p: number) => (p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2);
const inBox = (b: number[], x: number, y: number) => x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3];
const esc = (s: string) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]!));
const ICON_OPEN = '<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><path d="M6 3.5h6.5V10"/><path d="M12.5 3.5 4 12"/></svg>';
const parentOf = (s: string) => (s.includes('/') ? s.slice(0, s.lastIndexOf('/')) : '');

type Stage = { to: CamSpecLv; face?: string; pitch?: number; dur: number };
type CamSpecLv = { kind: 'home' } | { kind: 'folder'; path: string };

export class Canopy {
  o: CanopyOptions;
  SC: Scene | null = null;
  input: TreeIn[] = [];
  LV: Level;
  view: ViewState = { yaw: 0.5, pitch: 0.6, zoom: 1, panX: 0, panY: 0 };
  W = 0; H = 0; DPR = 1;
  hover = -1; hoverTree = -1; hoverUnit: CNode | null = null; hoverFile = -1; selPath: string | null = null;
  /** the root under the pointer (memory-file index), and when the roots began growing in */
  hoverRoot = -1; private rootBorn = -Infinity;
  CAM: { a: CamSpecLv | null; b: CamSpecLv; m: number; t0: number; dur: number; st?: Stage; yaw?: [number, number]; pitch?: [number, number] } = { a: null, b: { kind: 'home' }, m: 1, t0: 0, dur: 0 };
  QUEUE: Stage[] = [];
  CALL = new Map<number, { y: number; s: number }>();
  CARD: { i: number; w: number; h: number; hy: number } | null = null;
  BUF: Buf | null = null;
  labelHits: Array<{ box: number[]; tree: number }> = [];
  ease = 1;
  lastFrameMs = 0; draws = 0; frames: number[] = []; firstDraw = 0; buildMs = 0;
  private raf = 0; private timer: ReturnType<typeof setTimeout> | 0 = 0; private lastT = 0;
  private spinV: number; private lastInteract = -1e9;
  private drag: { x: number; y: number; t: number; vy: number; vp: number; moved: number } | null = null;
  private pinch: { d: number; zoom: number } | null = null;
  private inertia: { vy: number; vp: number } | null = null;
  private zoomAnim: { t0: number; dur?: number; from: ViewState; to: Partial<ViewState> } | null = null;
  private pointers = new Map<number, { x: number; y: number }>();
  private visible = true;
  /** the pointer is over the picture; whether the device's pointer hovers at all (a touch screen: never over it) */
  private inside = false; private canHover = true;
  /** the window's focus as its focus and blur events last said (with document.hasFocus(), see focused()) */
  private winFocus = true;
  /** the slow turn's phase (bits.ts turnPhase): 0 standing still, 1 turning */
  private turnP: number;
  private disposed = false;
  /** the first read is under way (the front page's forest grows with it) */
  live = false;
  private settling = false;
  private bornAt = new Map<string, number>();
  private bornF = new Float64Array(0); private bornL = new Float64Array(0);
  private growF = new Float32Array(0); private growL = new Float32Array(0);
  private growing = false; private camS: Cam | null = null; private camMoving = false; private camDt = 0;
  private cleanup: Array<() => void> = [];
  private hostNav = false;

  constructor(o: CanopyOptions) {
    this.o = o;
    this.LV = o.kind === 'all' ? { kind: 'all' } : { kind: 'tree' };
    this.spinV = o.motion ? 1 : 0;
    this.winFocus = typeof document.hasFocus !== 'function' || document.hasFocus();
    this.turnP = o.motion && this.winFocus ? 1 : 0;
    const { canvas, root } = o;
    const on = <K extends keyof HTMLElementEventMap>(el: HTMLElement | Document | Window, ev: K, fn: (e: HTMLElementEventMap[K]) => void, opt?: AddEventListenerOptions) => {
      el.addEventListener(ev, fn as EventListener, opt); this.cleanup.push(() => el.removeEventListener(ev, fn as EventListener, opt));
    };
    on(canvas, 'pointerdown', (e) => {
      try { canvas.setPointerCapture(e.pointerId); } catch { /* gone */ }
      this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      this.lastInteract = performance.now(); this.inertia = null;
      if (this.pointers.size === 1) this.drag = { x: e.clientX, y: e.clientY, t: performance.now(), vy: 0, vp: 0, moved: 0 };
      else if (this.pointers.size === 2) { const [a, b] = [...this.pointers.values()]; this.pinch = { d: Math.hypot(a.x - b.x, a.y - b.y), zoom: this.view.zoom }; this.drag = null; }
      if (e.pointerType !== 'mouse') this.setHover(-1);
      this.kick();
    });
    on(canvas, 'pointermove', (e) => {
      const [mx, my] = this.local(e.clientX, e.clientY);
      if (!this.pointers.has(e.pointerId)) { if (e.pointerType === 'mouse') this.setHover(this.LV.kind === 'all' ? this.hitTest(mx, my) : -2, mx, my); return; }
      this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY }); this.lastInteract = performance.now();
      if (this.pinch && this.pointers.size >= 2) { const [a, b] = [...this.pointers.values()]; this.view.zoom = clamp(this.pinch.zoom * Math.hypot(a.x - b.x, a.y - b.y) / this.pinch.d, 0.5, 8); this.kick(); return; }
      const drag = this.drag; if (!drag) return;
      const now = performance.now(), dx = e.clientX - drag.x, dy = e.clientY - drag.y, dt = Math.max(1, now - drag.t) / 1000;
      drag.moved += Math.abs(dx) + Math.abs(dy);
      if (drag.moved > 3) { canvas.classList.add('dragging'); this.setHover(-1); }
      if (!this.CAM.dur) {
        this.view.yaw += dx * 0.0062; this.view.pitch = clamp(this.view.pitch + dy * 0.004, -0.1, 1.3);
        drag.vy = drag.vy * 0.6 + (dx * 0.0062 / dt) * 0.4; drag.vp = drag.vp * 0.6 + (dy * 0.004 / dt) * 0.4;
      }
      drag.x = e.clientX; drag.y = e.clientY; drag.t = now; this.kick();
    });
    const end = (e: PointerEvent) => {
      this.pointers.delete(e.pointerId); this.lastInteract = performance.now();
      if (this.pointers.size < 2) this.pinch = null;
      const drag = this.drag;
      const click = this.pointers.size === 0 && drag && drag.moved <= 3 && e.type === 'pointerup';
      if (this.pointers.size === 0 && drag) {
        if (performance.now() - drag.t < 80 && drag.moved > 3) this.inertia = { vy: clamp(drag.vy, -4, 4), vp: clamp(drag.vp, -2, 2) };
        this.drag = null;
      }
      canvas.classList.remove('dragging');
      if (click) { const [mx, my] = this.local(e.clientX, e.clientY); this.clickAt(mx, my); }
      this.kick();
    };
    on(canvas, 'pointerup', end); on(canvas, 'pointercancel', end);
    on(canvas, 'pointerleave', () => { if (!this.pointers.size) this.setHover(-1); });
    on(canvas, 'wheel', (e) => {
      if (!e.ctrlKey && !e.metaKey) return;   // the wheel scrolls the page; a pinch (or ⌘/ctrl + wheel) zooms
      e.preventDefault(); if (this.CAM.dur) return;
      this.lastInteract = performance.now(); this.zoomAnim = null;
      const [mx, my] = this.local(e.clientX, e.clientY);
      const fr = this.liveFrame(); const z0 = this.view.zoom, z1 = clamp(z0 * Math.exp(-e.deltaY * 0.0016), 0.5, 8), f = z1 / z0;
      const ax = this.BUF ? this.BUF.zx : this.W / 2, ay = this.BUF ? this.BUF.zy : this.H / 2;
      const px = ax + this.view.panX * fr.u, py = ay + this.view.panY * fr.u;
      this.view.panX = (mx - (mx - px) * f - ax) / fr.u; this.view.panY = (my - (my - py) * f - ay) / fr.u;
      if (z1 <= 1.001) { this.view.panX *= 0.85; this.view.panY *= 0.85; }
      this.view.zoom = z1; this.setHover(-1); this.kick();
    }, { passive: false });
    on(canvas, 'dblclick', () => { this.zoomAnim = { t0: performance.now(), from: { ...this.view }, to: { zoom: 1, panX: 0, panY: 0 } }; this.kick(); });
    on(root, 'click', (e) => {
      const t = e.target as Element;
      const op = t.closest?.('[data-cnp-open]') as HTMLElement | null;
      if (op) { this.o.onOpenFile?.(op.dataset.cnpOpen!); return; }
      const row = t.closest?.('.cnp-row') as HTMLElement | null;
      if (!row) return;
      if (row.dataset.unit != null && this.LV.kind !== 'all') this.nav({ kind: 'folder', path: row.dataset.unit }, true);
      else if (row.dataset.file) this.setSel(row.dataset.file === this.selPath ? null : row.dataset.file, true);
    });
    // the slow turn at rest (bits.ts turnWanted): the pointer over the picture slows it to a stop (the running loop sees it
    // on its next frame); the pointer leaving, or the window getting the focus back, starts the loop again. Hidden, it
    // stops at once and picks up again from standing when shown.
    this.canHover = typeof matchMedia === 'undefined' || matchMedia('(hover: hover)').matches;
    const enter = () => { this.inside = true; };
    on(root, 'pointerenter', enter); on(root, 'pointermove', enter);
    on(root, 'pointerleave', () => { this.inside = false; if (this.turnWantedNow()) this.kick(); });
    on(window, 'focus', () => { this.winFocus = true; if (this.turnWantedNow()) this.kick(); });
    on(window, 'blur', () => { this.winFocus = false; });
    const vis = () => { if (document.hidden) { this.stop(); this.turnP = 0; } else this.kick(); };
    document.addEventListener('visibilitychange', vis); this.cleanup.push(() => document.removeEventListener('visibilitychange', vis));
    const io = new IntersectionObserver((es) => { this.visible = es[es.length - 1].isIntersecting; if (this.visible) this.kick(); else { this.stop(); this.turnP = 0; } });
    io.observe(root); this.cleanup.push(() => io.disconnect());
    const ro = new ResizeObserver(() => this.resize());
    ro.observe(root); this.cleanup.push(() => ro.disconnect());
    // the hooks the walks use (tools: .scratch/pictures-tools), as the prototype's window.canopy
    Object.assign(canvas, { __canopy: this.hooks() });
  }

  dispose() { this.disposed = true; this.stop(); this.cleanup.forEach((f) => f()); }
  private stop() { cancelAnimationFrame(this.raf); this.raf = 0; if (this.timer) clearTimeout(this.timer); this.timer = 0; }

  /** The data: the forest's projects, or the one project. Nothing already drawn moves: positions are the paths'. */
  setData(input: TreeIn[]) {
    this.input = input;
    const first = !this.SC, b0 = performance.now();
    this.SC = buildScene(input, this.o.kind, this.o.agents.length);
    this.buildMs = performance.now() - b0;
    this.BUF = null; this.CALL.clear();
    if (first) { this.view.yaw = this.SC.yaw0; this.view.pitch = this.homePitch(); }
    if (this.LV.kind === 'folder' && !this.SC.byPath.has(this.LV.path)) this.LV = { kind: 'tree' };
    this.markBorn(first);
    this.hover = -1; this.hoverTree = -1; this.hoverUnit = null; this.hoverFile = -1; this.hoverRoot = -1;
    this.fillCard(); this.renderList(); this.kick();
  }

  setAgents(agents: TreeAgent[]) { this.o.agents = agents; if (this.input.length) this.setData(this.input); }

  /** While the first read runs (see the top); off: settle into place, then stop. */
  setLive(on: boolean) {
    if (on === this.live) return;
    this.live = on; if (on) this.settling = true;
    this.kick();
  }

  /* when each folder and file first appeared: what is there when the picture opens is grown (or, with `intro`, grows
     in once in the order the project wrote it); what comes while live grows in */
  private markBorn(first: boolean) {
    const SC = this.SC!, t0 = performance.now(); const born = this.live ? t0 : -Infinity;
    const intro = first && this.o.motion && this.o.intro ? this.o.intro : null;
    // the roots grow in first, then the crown
    const lead = intro && SC.R ? ROOT_LEAD : 0;
    if (intro && SC.R) this.rootBorn = t0;
    const keyOf = (proj: number, kind: string, path: string) => `${SC.trees[proj]?.p.key ?? ''}\u0000${kind}${path}`;
    this.bornF = new Float64Array(SC.nF); this.bornL = new Float64Array(SC.nL);
    this.growF = new Float32Array(SC.nF); this.growL = new Float32Array(SC.nL);
    for (let i = 0; i < SC.nL; i++) {
      const f = SC.L.file[i], k = keyOf(f.proj, 'f:', f.path);
      let b = this.bornAt.get(k);
      if (b == null) { b = intro ? t0 + INTRO_WAIT + lead + clamp(intro(f.path), 0, 1) * INTRO_MS : born; this.bornAt.set(k, b); }
      this.bornL[i] = b;
    }
    for (let i = 0; i < SC.nF; i++) {
      const n = SC.F.node[i], k = keyOf(n.proj, 'd:', n.path);
      let b = this.bornAt.get(k);
      if (b == null) {
        b = born;
        if (intro) {
          // a folder reaches out a little before its first file opens; the trunk is there from the start
          let m = Infinity; for (let j = n.l0; j < n.l1; j++) m = Math.min(m, this.bornL[j]);
          b = n.depth === 0 || !Number.isFinite(m) ? t0 - GROW_MS : Math.max(t0 - GROW_MS, m - GROW_MS * 0.45);
        }
        this.bornAt.set(k, b);
      }
      this.bornF[i] = b;
    }
  }
  private growNow(now: number) {
    let any = false;
    const g = (born: number) => { if (born === -Infinity) return 1; const x = smooth((now - born) / GROW_MS); if (x < 1) any = true; return x; };
    for (let i = 0; i < this.bornF.length; i++) this.growF[i] = g(this.bornF[i]);
    for (let i = 0; i < this.bornL.length; i++) this.growL[i] = g(this.bornL[i]);
    if (this.rootBorn > -Infinity && now - this.rootBorn < ROOT_MS) any = true;
    this.growing = any;
    return any ? { folder: this.growF, file: this.growL } : null;
  }
  /* the forest's camera while live: eased toward the one that frames what is there now */
  private easeCam = (c: Cam): Cam => {
    if (!this.live && !this.settling) { this.camS = null; this.camMoving = false; return c; }
    const s = this.camS;
    if (!s) { this.camS = { ...c }; return c; }
    const k = 1 - Math.exp(-this.camDt * 3.2);
    s.k += (c.k - s.k) * k; s.sx += (c.sx - s.sx) * k; s.sy += (c.sy - s.sy) * k; s.ty += (c.ty - s.ty) * k;
    const near = Math.abs(c.k - s.k) <= c.k * 2e-4 && Math.abs(c.sx - s.sx) < 0.1 && Math.abs(c.sy - s.sy) < 0.1 && Math.abs(c.ty - s.ty) < 1e-4;
    this.camMoving = !near;
    if (near && !this.live) { this.settling = false; this.camS = null; return c; }
    return { ...c, k: s.k, sx: s.sx, sy: s.sy, ty: s.ty, bc: [c.bc[0], s.ty, c.bc[2]] };
  };

  private homePitch() { return this.o.kind === 'project' && this.o.pitch != null ? this.o.pitch : this.SC?.pitch ?? PITCH_PROJECT; }
  private local(cx: number, cy: number): [number, number] { const r = this.o.canvas.getBoundingClientRect(); return [cx - r.left, cy - r.top]; }

  resize() {
    const { root, canvas } = this.o;
    const W = root.clientWidth, H = root.clientHeight; if (!W || !H) return;
    this.DPR = Math.min(2, window.devicePixelRatio || 1);
    this.W = W; this.H = H;
    canvas.width = Math.round(W * this.DPR); canvas.height = Math.round(H * this.DPR);
    this.CALL.clear(); this.renderList(); this.fillCard(); this.draw(); this.kick();
  }

  /* ---------------------------------------------------------------- the frame (embedded: the picture takes the box) */
  liveFrame(): Frame {
    const { W, H } = this, AG = this.o.agents;
    const rs = this.o.reserve?.() ?? null;
    const u = clamp(Math.min(W, H) / 820, 0.62, 1.25);
    const wide = W / H >= 1.15, narrow = W < 641;
    // (a host) the corner it covers: a tall box is framed under it, a wide one keeps it clear (below)
    const T = rs && !wide ? clamp(rs.top, 0, H * 0.4) : 0;
    const corner: [number, number] | null = rs && rs.left > 0 && rs.top > 0 ? [rs.left, rs.top] : null;
    const top = (narrow ? 4 : 8) + T, bottom = narrow ? 16 : rs && wide ? 16 : 26;
    let fit: Frame['fit'], anchors: Array<[number, number]>;
    if (wide && rs) {
      // the whole box, centred, the tree standing on its foot; the marks around where it turns
      // as wide as leaves room for the agents' marks either side; kept a leaf's width clear of the corner
      const fitH = H - top - bottom, clear: [number, number] | undefined = corner ? [corner[0] + 12 * u, corner[1] + 12 * u] : undefined;
      const f: Fit = { cx: W / 2, cy: top + fitH / 2, fitW: Math.max(W * 0.78, W - 2 * 92 * u), fitH, clear, fill: this.o.fill };
      fit = { all: f, project: f };
      anchors = this.marksAround(this.SC ? homeBox(this.SC, this.view, { fit }) : [W / 2, top, W / 2, H - bottom], corner, u, top, bottom);
    } else if (wide) {
      const cx = W / 2, cy = top + (H - top - bottom * 0.55) / 2, fitH = H - top - bottom * 0.9;
      const fw = (s: number) => Math.min(W * s, (H - top - 40) * 1.35);
      fit = { all: { cx, cy, fitW: fw(0.72), fitH }, project: { cx, cy, fitW: fw(0.58), fitH } };
      const off = Math.min(W * 0.4, fit.all.fitW / 2 + 110 * u), acy = cy + 10 * u, ry = acy - top - 34 * u;
      anchors = AG.map((ag) => { const t = SLOT_ANG[ag.slot] * Math.PI / 180; return [cx + Math.cos(t) * off, acy - Math.sin(t) * ry]; });
    } else {
      // tall: the marks above, the tree under them
      const factsTop = H - 6;
      const fitW = W * 0.88, fitH = factsTop - top - 96 * u - 26;
      const cx = W / 2, cy = top + 96 * u + fitH / 2;
      fit = { all: { cx, cy, fitW, fitH }, project: { cx, cy, fitW, fitH } };
      anchors = AG.map((ag) => [W * (0.2 + 0.6 * (180 - SLOT_ANG[ag.slot]) / 180), top + 34 * u]);
    }
    // an open folder sits in the middle with room either side for its pointers; on a phone, above the list that holds them
    let focus: Frame['focus'], cb: Frame['cb'] = null;
    if (narrow) { const listTop = H * 0.56; focus = { cx: W / 2, cy: top + (listTop - top) / 2, r: Math.min(W * 0.4, (listTop - top) / 2 * 0.84) }; }
    else {
      // centred in the box; with a host's corner (wide) the cluster sits a little lower, or a little smaller, so none of it is
      // under the corner, and the left column of names starts below it
      const t0 = top + 22, b0 = H - bottom - 8, colW = clamp(W * 0.19, 170, 250);
      const cx = W / 2; let r = Math.max(80, Math.min((b0 - t0) / 2 * 0.9, (W - 2 * (colW + 34 * u)) / 2)), cy = (t0 + b0) / 2;
      if (corner && wide) {
        const pad = 10 * u, out = (y: number, rr: number) => Math.hypot(Math.max(0, cx - corner[0] - pad), Math.max(0, y - corner[1] - pad)) >= rr;
        for (let k = 0; k < 40 && !out(cy, r); k++) { if (cy + r < b0 - 1) cy = Math.min(b0 - r, cy + 4 * u); else r = Math.max(60, r * 0.97); }
      }
      focus = { cx, cy, r };
      cb = { top: t0, bottom: b0, left: 30, right: W - 30, corner: corner && wide ? corner : undefined };   // clear of the box's soft edge
    }
    const avoid: Frame['avoid'] = this.LV.kind === 'all' ? [] : [[W - (this.o.topRight ?? 66), 0, W, 56]];   // the host's controls (the switch, Save image)
    if (corner) avoid.push([0, 0, corner[0], corner[1]]);   // the host's corner: no name under it
    return { W, H, u, fit, anchors, focus, cb, narrow, row: !wide, avoid };
  }
  /* (a host's corner) the agents' marks on an arch around where the tree turns, inside the box and out of the corner */
  private marksAround(box: Box, corner: [number, number] | null, u: number, top: number, bottom: number): Array<[number, number]> {
    const { W, H } = this, [x0, y0, x1, y1] = box, cx = (x0 + x1) / 2;
    const off = Math.min(W / 2 - 34 * u, (x1 - x0) / 2 + 72 * u), acy = (y0 + y1) / 2 + 10 * u, ry = Math.max(0, acy - Math.max(top + 30 * u, y0 - 6 * u));
    const pad = 26 * u;
    return this.o.agents.map((ag) => {
      const t = SLOT_ANG[ag.slot] * Math.PI / 180;
      let x = cx + Math.cos(t) * off, y = clamp(acy - Math.sin(t) * ry, top + 24 * u, H - bottom - 34 * u);
      if (corner && x < corner[0] + pad && y < corner[1] + pad) {
        const dx = corner[0] + pad - x, dy = corner[1] + pad - y;
        if (dx < dy) x += dx; else y += dy;
      }
      return [x, y];
    });
  }

  /* ---------------------------------------------------------------- drawing */
  private specNow(s: CamSpecLv | null): CamSpec | null {
    if (!s) return null;
    if (s.kind === 'home' || !this.SC) return { kind: 'home' };
    const n = this.SC.byPath.get(s.path); return n ? { kind: 'folder', node: n } : { kind: 'home' };
  }
  curNode(): CNode | null { return this.LV.kind === 'folder' && this.SC ? this.SC.byPath.get(this.LV.path) ?? null : null; }
  private selIdx() { return this.selPath && this.SC ? this.SC.fileIx.get(this.selPath) ?? -1 : -1; }
  dark() { return this.o.dark ? this.o.dark() : document.documentElement.dataset.theme === 'dark'; }

  draw() {
    const SC = this.SC, ctx = this.o.canvas.getContext('2d');
    if (!SC || !ctx || !this.W || this.disposed) return;
    this.draws++;
    const t0 = performance.now();
    if (!this.firstDraw) this.firstDraw = t0;
    ctx.setTransform(this.DPR, 0, 0, this.DPR, 0, 0);
    ctx.clearRect(0, 0, this.W, this.H);
    const fr = this.liveFrame();
    const settledAt = !this.CAM.dur && this.LV.kind === 'folder';
    const si = this.selIdx(), all = this.LV.kind === 'all';
    const B = render(ctx, SC, this.view, fr, { dark: this.dark(), AG: this.o.agents, words: this.o.words, hover: this.hover, counts: null, names: true, title: false,
      camA: this.specNow(this.CAM.a), camB: this.specNow(this.CAM.b), m: this.CAM.m,
      // a click goes straight in: the tree under the pointer steps forward first
      focus: all ? this.hoverTree : -1, selected: all ? this.hoverTree : -1,
      hoverUnit: this.hoverUnit, hoverFile: this.hoverFile, selFile: si,
      card: settledAt && !fr.narrow && si >= 0 && this.CARD ? this.CARD : null, state: this.CALL, ease: this.ease,
      grow: this.growNow(t0), homeCam: this.o.kind === 'all' ? this.easeCam : undefined,
      hoverRoot: this.LV.kind === 'tree' ? this.hoverRoot : -1, rootGrow: this.rootBorn === -Infinity ? 1 : smooth((t0 - this.rootBorn) / ROOT_MS) });
    this.BUF = B;
    this.labelHits = B.labels;
    this.placeCard(B.cardSlot);
    this.lastFrameMs = performance.now() - t0;
  }

  /* ---------------------------------------------------------------- loop: full rate while something moves, slow while drifting */
  kick() {
    if (this.disposed || document.hidden || !this.visible) return;
    if (this.timer) clearTimeout(this.timer); this.timer = 0;
    if (!this.raf) { this.lastT = performance.now(); this.raf = requestAnimationFrame(this.tick); }
  }
  private tick = (now: number) => {
    this.raf = 0;
    if (this.disposed) return;
    const dt = Math.min(0.12, (now - this.lastT) / 1000); this.lastT = now; this.camDt = dt;
    this.frames.push(now); if (this.frames.length > 600) this.frames.shift();
    this.ease = 1 - Math.exp(-dt * 11);
    const idle = now - this.lastInteract, view = this.view;
    // drifting turns the picture slowly; an open folder holds still (dragging still turns it)
    const still = this.LV.kind === 'folder' || !!this.CAM.dur;
    // the turn at rest slows to a stop under the pointer and with the window behind another (bits.ts turnWanted)
    const wanted = this.turnWantedNow();
    if (this.o.motion) this.turnP = turnPhase(this.turnP, wanted, dt);
    if (this.o.motion && !this.drag && !this.pinch) {
      const target = idle > 2600 && !still ? SPIN_SPEED : 0;
      this.spinV += (target / SPIN_SPEED - this.spinV) * Math.min(1, dt * (still ? 6 : 1.2)); view.yaw += this.spinV * SPIN_SPEED * dt * turnSpeed(this.turnP);
    }
    const inr = this.inertia;
    if (inr && !this.drag) {
      view.yaw += inr.vy * dt; view.pitch = clamp(view.pitch + inr.vp * dt, -0.1, 1.3); inr.vy *= Math.pow(0.04, dt); inr.vp *= Math.pow(0.04, dt);
      if (Math.abs(inr.vy) + Math.abs(inr.vp) < 0.01) this.inertia = null;
    }
    const za = this.zoomAnim;
    if (za) {
      const f = Math.min(1, (now - za.t0) / (za.dur || 420)), e = smooth(f);
      for (const key of ['zoom', 'panX', 'panY'] as const) view[key] = za.from[key] + ((za.to[key] ?? 0) - za.from[key]) * e;
      if (f >= 1) this.zoomAnim = null;
    }
    if (this.CAM.dur) this.stepCam(now);
    this.draw();
    if (document.hidden || !this.visible) return;
    const busy = this.drag || this.pinch || this.inertia || this.zoomAnim || this.CAM.dur || this.BUF?.moving || this.growing || this.camMoving || this.live;
    // at rest only the slow turn moves, at TURN_FPS; standing still (under the pointer, another window in front) nothing
    // is scheduled at all until an event starts the loop again
    const drifting = this.o.motion && !(this.LV.kind === 'folder' && this.spinV < 0.002) && turnDrawn(this.turnP, wanted);
    if (busy) this.raf = requestAnimationFrame(this.tick);
    else if (drifting) this.timer = setTimeout(() => { this.timer = 0; this.raf = requestAnimationFrame(this.tick); }, 1000 / TURN_FPS - 4);
  };
  /** the window has the focus: its last focus or blur event, or document.hasFocus() (either is enough, so a focus that
   *  moved into a frame of the page, or an event the page missed, does not stop the tree) */
  private focused() { return this.winFocus || typeof document.hasFocus !== 'function' || document.hasFocus(); }
  private turnWantedNow() {
    return turnWanted({ focused: this.focused(), shown: !document.hidden && this.visible, over: this.inside, canHover: this.canHover });
  }

  /* ---------------------------------------------------------------- moving between levels (one project) */
  private stagesTo(tg: Level): Stage[] {
    const st: Stage[] = [];
    if (tg.kind === 'folder') st.push({ to: { kind: 'folder', path: tg.path }, face: tg.path, dur: DUR.into });
    else if (this.LV.kind === 'folder') st.push({ to: { kind: 'home' }, pitch: this.o.pitch ?? PITCH_PROJECT, dur: DUR.out });
    return st;
  }
  private startStage(st: Stage, now: number) {
    const SC = this.SC!;
    let to: [number, number] | null = null;
    if (st.face != null) { const n = SC.byPath.get(st.face); if (n) to = facing(SC, n); }
    const v = this.view, yawTo = to ? v.yaw + Math.atan2(Math.sin(to[0] - v.yaw), Math.cos(to[0] - v.yaw)) : v.yaw;
    this.CAM = { a: this.CAM.b, b: st.to, m: 0, t0: now, dur: this.o.motion ? st.dur : 1, st, yaw: [v.yaw, yawTo], pitch: [v.pitch, to ? to[1] : st.pitch ?? v.pitch] };
    if (v.zoom !== 1 || v.panX || v.panY) this.zoomAnim = { t0: now, dur: st.dur * 0.8, from: { ...v }, to: { zoom: 1, panX: 0, panY: 0 } };
    this.inertia = null;
  }
  private stepCam(now: number) {
    const C = this.CAM, p = clamp((now - C.t0) / C.dur, 0, 1), e = easeIO(p);
    C.m = e;
    this.view.yaw = C.yaw![0] + (C.yaw![1] - C.yaw![0]) * e; this.view.pitch = C.pitch![0] + (C.pitch![1] - C.pitch![0]) * e;
    if (p < 1) return;
    this.CAM = { a: null, b: C.b, m: 1, t0: 0, dur: 0 };
    if (this.QUEUE.length) this.startStage(this.QUEUE.shift()!, now);
    else this.arrived();
  }
  private arrived() { this.renderList(); this.fillCard(); this.kick(); }
  private same(a: Level, b: Level) { return a.kind === b.kind && (a.kind !== 'folder' || (b.kind === 'folder' && a.path === b.path)); }

  /** go somewhere in the project; `user`: the user did it (the page is told) */
  nav(tg: Level, user: boolean) {
    if (!this.SC || this.o.kind !== 'project') return;
    if (this.same(tg, this.LV)) {
      const f = tg.kind === 'folder' ? tg.file || null : null;
      if (f !== this.selPath) this.setSel(f, user); return;
    }
    if (this.CAM.dur || this.QUEUE.length) this.jumpTo(this.LV);   // something was still moving: finish it at once
    const stages = this.stagesTo(tg);
    this.LV = { ...tg }; this.selPath = tg.kind === 'folder' ? tg.file || null : null; this.CARD = null;
    if (this.o.pin) this.o.pin.dataset.show = 'false';
    this.CALL.clear(); this.renderList(); this.setHover(-1);
    this.lastInteract = performance.now();
    if (!this.o.motion) { this.jumpTo(this.LV); this.report(user); return; }
    this.QUEUE = stages; if (this.QUEUE.length) this.startStage(this.QUEUE.shift()!, performance.now()); else this.arrived();
    this.kick(); this.report(user);
  }
  /** be there, with no move: on load, and when a move is interrupted */
  jumpTo(lv: Level) {
    this.QUEUE = []; this.LV = { ...lv };
    const SC = this.SC;
    this.CAM = { a: null, b: lv.kind === 'folder' ? { kind: 'folder', path: lv.path } : { kind: 'home' }, m: 1, t0: 0, dur: 0 };
    if (SC && lv.kind === 'folder') { const n = SC.byPath.get(lv.path); if (n) { const f = facing(SC, n); this.view.yaw = f[0]; this.view.pitch = f[1]; } }
    else if (SC) this.view.pitch = this.homePitch();
    this.selPath = lv.kind === 'folder' ? lv.file || null : null;
    this.CALL.clear(); this.renderList(); this.fillCard(); this.kick();
  }
  private upOf(lv: Level): Level | null {
    if (lv.kind !== 'folder' || !this.SC) return null;   // in a project's page, the project is as far up as it goes
    let n = this.SC.byPath.get(lv.path)?.parent;
    while (n && n.depth > 0 && n.files.length === 0 && n.kids.length === 1) n = n.parent;   // a folder that only holds the one we came from is not a stop
    return !n || n.depth === 0 ? { kind: 'tree' } : { kind: 'folder', path: n.path };
  }
  /** a level up, as Escape: the chosen file first, then the folder; false when there is nothing to go up from */
  up(): boolean {
    if (this.CAM.dur) return true;
    if (this.selPath) { this.setSel(null, true); return true; }
    const u = this.upOf(this.LV); if (!u) return false;
    this.nav(u, true); return true;
  }
  /** what is chosen now, for the page */
  private chosen(): { kind: 'folder' | 'file'; path: string } | null {
    if (this.LV.kind !== 'folder') return null;
    return this.selPath ? { kind: 'file', path: this.selPath } : { kind: 'folder', path: this.LV.path };
  }
  private report(user: boolean) { if (user && !this.hostNav) this.o.onChoose?.(this.chosen()); }

  /** the page asks to go somewhere (the address): the folder or file if this tree has it, else the nearest folder it has */
  go(c: { kind: 'folder' | 'file'; path: string } | null, jump: boolean) {
    const SC = this.SC; if (!SC || this.o.kind !== 'project') return;
    let file = c && c.kind === 'file' && SC.fileIx.has(c.path) ? c.path : null;
    let path = !c ? '' : c.kind === 'file' ? parentOf(c.path) : c.path;
    while (path && !SC.byPath.has(path)) path = parentOf(path);
    if (file && parentOf(file) !== path) file = null;
    const want = c && c.kind === 'folder' ? c.path : null;
    if (path && !file) { let n = SC.byPath.get(path)!; while (n.files.length === 0 && n.kids.length === 1) n = n.kids[0]; path = n.path; }   // a folder that only holds another opens the one it holds
    const lv: Level = path ? { kind: 'folder', path, file } : { kind: 'tree' };
    this.hostNav = true;
    try { if (jump) this.jumpTo(lv); else this.nav(lv, false); } finally { this.hostNav = false; }
    // gone deeper than the page asked (a folder that only holds another): the page follows
    if (want != null && path !== want && (want === '' || path.startsWith(want + '/'))) this.o.onChoose?.({ kind: 'folder', path });
  }

  /* ---------------------------------------------------------------- a file, chosen */
  private byHtml(ed: Record<string, number>, max = 4) {
    const AG = this.o.agents;
    let who = AG.map((a) => a.slug).filter((a) => ed[a]); let more: string[] = [];
    if (who.length > max) { const top = new Set([...who].sort((x, y) => ed[y] - ed[x]).slice(0, max - 1)); more = who.filter((a) => !top.has(a)); who = who.filter((a) => top.has(a)); }
    return `<span class="by">${who.map((a) => `<span>${this.o.markHtml(a)}${fmtN(ed[a])}</span>`).join('')}${more.length ? `<span class="more">+${more.length}</span>` : ''}</span>`;
  }
  private openHtml(path: string) { return `<button type="button" class="cnp-open" data-cnp-open="${esc(path)}">${esc(this.o.openLabel)}${ICON_OPEN}</button>`; }
  private rowsHtml(info: FileInfo, path: string) {
    const shown = info.rows.slice(0, 6);
    return shown.map(([a, title, when, n]) => `<div class="cv">${this.o.markHtml(a)}<span class="t">${esc(title)}</span><span class="d">${esc(when)}</span><span class="x">${n}×</span></div>`).join('') +
      (info.rows.length > shown.length ? `<div class="cv"><span></span><span class="t mut">+${info.rows.length - shown.length}</span></div>` : '') + this.openHtml(path);
  }
  fillCard() {
    const pin = this.o.pin; if (!pin) return;
    const i = this.selIdx();
    if (i < 0 || this.LV.kind !== 'folder' || this.W < 641 || !this.SC) { this.CARD = null; pin.dataset.show = 'false'; return; }
    const f = this.SC.L.file[i], info = this.o.fileInfo?.(f.path);
    const name = f.path.slice(f.path.lastIndexOf('/') + 1);
    // the page's list beside the picture tells the sessions: the card keeps the name, the marks and Open
    pin.innerHTML = `<div class="pin-h"><span class="nm">${esc(name)}</span>${this.byHtml(info?.ed ?? {})}</div><div class="pin-c">${this.openHtml(f.path)}</div>`;
    this.CARD = { i, w: pin.offsetWidth, h: pin.offsetHeight, hy: 18 };
  }
  private placeCard(slot: Buf['cardSlot']) {
    const pin = this.o.pin; if (!pin) return;
    const CARD = this.CARD;
    if (!slot || !CARD || this.CAM.dur) { if (pin.dataset.show !== 'false') pin.dataset.show = 'false'; return; }
    const x = slot.side ? slot.x - 12 : slot.x + 12 - CARD.w;
    if (pin.dataset.side !== String(slot.side)) pin.dataset.side = String(slot.side);
    pin.style.transform = `translate(${Math.round(clamp(x, 28, this.W - CARD.w - 28))}px, ${Math.round(slot.y)}px)`;
    if (pin.dataset.show !== 'true') pin.dataset.show = 'true';
  }
  setSel(path: string | null, user: boolean) {
    if (this.LV.kind !== 'folder') path = null;
    this.selPath = path; if (this.LV.kind === 'folder') this.LV = { ...this.LV, file: path };
    this.fillCard(); this.renderList(); this.kick(); this.report(user);
  }

  /* on a phone: the open folder's subfolders and files as a list under the picture */
  private ringSvg(ed: number[]) {
    const tot = sum(ed), r = 5, C = 2 * Math.PI * r, P = PAL(this.dark(), this.o.agents); let off = 0, s = '';
    ed.forEach((e, g) => {
      if (!e) return; const len = e / tot * C;
      s += `<circle r="${r}" cx="7" cy="7" fill="none" style="stroke:rgb(${P.gcol[g].join(',')})" stroke-width="2" stroke-dasharray="${len.toFixed(2)} ${(C - len).toFixed(2)}" stroke-dashoffset="${(-off).toFixed(2)}" transform="rotate(-90 7 7)"/>`; off += len;
    });
    return `<svg class="ring" width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">${s}</svg>`;
  }
  renderList() {
    const list = this.o.list; if (!list) return;
    const show = this.W > 0 && this.W < 641 && this.LV.kind === 'folder';
    list.dataset.show = String(show);
    if (!show || !this.SC) { list.innerHTML = ''; return; }
    const n = this.curNode(); if (!n) return;
    const edMap = (ed: number[]) => Object.fromEntries(this.o.agents.map((a, i) => [a.slug, ed[i]]));
    let h = '';
    for (const un of folderUnits(n)) h += `<button type="button" class="cnp-row" data-unit="${esc(un.node.path)}">${this.ringSvg(un.node.ed)}<span class="nm">${esc(un.name)}</span>${this.byHtml(edMap(un.node.ed))}</button>`;
    const own = n.files.slice().sort((a, b) => sum(b.ed) - sum(a.ed) || (a.path < b.path ? -1 : 1));
    for (const f of own) {
      const sel = f.path === this.selPath;
      h += `<button type="button" class="cnp-row" data-file="${esc(f.path)}" aria-expanded="${sel}"><span class="nm">${esc(f.path.slice(f.path.lastIndexOf('/') + 1))}</span>${this.byHtml(edMap(f.ed))}</button>`;
      if (sel) { const info = this.o.fileInfo?.(f.path); h += `<div class="cnp-more">${info ? this.rowsHtml(info, f.path) : this.openHtml(f.path)}</div>`; }
    }
    list.innerHTML = h;
    const open = list.querySelector('[aria-expanded="true"]'); if (open) open.scrollIntoView({ block: 'nearest' });
  }

  /* ---------------------------------------------------------------- interaction */
  hitTest(mx: number, my: number, l0 = 0, l1 = this.SC?.nL ?? 0) {
    const B = this.BUF; if (!B || B.sc !== this.SC) return -1;
    let best = -1, bd = 13 * 13;
    for (let i = l0; i < l1; i++) {
      if (!B.vis[i]) continue; const dx = B.lx[i] - mx, dy = B.ly[i] - my; const d = dx * dx + dy * dy - B.lz[i] * 20 - B.lr[i] * B.lr[i];
      if (d < bd) { bd = d; best = i; }
    }
    return best;
  }
  /* the folder node under the pointer, in a range of folders: its ring, with a little room around it */
  private nodeAt(mx: number, my: number, f0 = 0, f1 = this.SC?.nF ?? 0, skip = -1) {
    const B = this.BUF, SC = this.SC; if (!B || !SC || B.sc !== SC) return -1;
    let best = -1, bd = Infinity;
    for (let i = f0; i < f1; i++) {
      if (i === skip || SC.F.par[i] < 0) continue;
      const r = Math.max(B.frr[i], 2) + 7, d = (B.fsx[i] - mx) ** 2 + (B.fsy[i] - my) ** 2;
      if (d < r * r && d - r * r < bd) { bd = d - r * r; best = i; }
    }
    return best;
  }
  /* in the forest, what tree is under the pointer: a name, or the tree of the nearest leaf */
  private treeAt(mx: number, my: number, leaf: number) {
    if (this.LV.kind !== 'all' || !this.SC) return -1;
    for (const h of this.labelHits) if (inBox(h.box, mx, my)) return h.tree;
    return leaf >= 0 ? this.SC.L.proj[leaf] : -1;
  }
  /* what is under the pointer, at this level: a folder (a unit), a file, or nothing */
  private pick(mx: number, my: number): { type: 'none' } | { type: 'unit'; node: CNode } | { type: 'file'; i: number } | { type: 'leaf'; i: number }
    | { type: 'root'; root: number; key: string } {
    const B = this.BUF, SC = this.SC;
    if (this.CAM.dur || !B || !SC || B.sc !== SC) return { type: 'none' };
    // one project: a folder's name or its node; a leaf stands for the folder whose seed head it is in
    if (this.LV.kind === 'tree') {
      // a root: its name, or near one of its stretches (not at the trunk's foot, where they all meet)
      for (const h of B.rootHits) if (inBox(h.box, mx, my)) return { type: 'root', root: h.root, key: h.key };
      if (SC.R) {
        const fx = B.rootSegs.length ? B.rootSegs[0].x0 : 0, fy = B.rootSegs.length ? B.rootSegs[0].y0 : 0;
        let best = -1, bd = 6 * Math.max(1, this.liveFrame().u);
        for (const s of B.rootSegs) {
          const d = segDist(mx, my, s.x0, s.y0, s.x1, s.y1);
          if (d < bd && Math.hypot(mx - fx, my - fy) > 10) { bd = d; best = s.root; }
        }
        if (best >= 0) { const e = SC.R.ends.find((x) => x.root === best); if (e) return { type: 'root', root: best, key: e.key }; }
      }
      for (const h of B.leafHits) if (inBox(h.box, mx, my)) return { type: 'leaf', i: h.i };   // a small project's file name
      for (const h of B.unitHits) if (inBox(h.box, mx, my)) return { type: 'unit', node: h.node };
      const ni = this.nodeAt(mx, my); if (ni >= 0) return { type: 'unit', node: SC.F.node[ni] };
      const i = this.hitTest(mx, my); if (i < 0) return { type: 'none' };
      const k = SC.F.node[SC.L.par[i]];
      return k.depth > 0 ? { type: 'unit', node: k } : { type: 'none' };
    }
    // an open folder: a pointer, a subfolder's name or node, its own files; a leaf further out stands for its own folder
    const n = this.curNode(); if (!n) return { type: 'none' };
    for (const h of B.callHits) if (inBox(h.box, mx, my)) return { type: 'file', i: h.i };
    for (const h of B.subHits) if (inBox(h.box, mx, my)) return { type: 'unit', node: h.node };
    const ni = this.nodeAt(mx, my, n.f0, n.f1, n.idx); if (ni >= 0) return { type: 'unit', node: SC.F.node[ni] };
    const i = this.hitTest(mx, my, n.l0, n.l1); if (i < 0) return { type: 'none' };
    if (i < n.o1) return { type: 'file', i };
    return { type: 'unit', node: SC.F.node[SC.L.par[i]] };
  }
  /* an agent's mark under the pointer */
  private markAt(mx?: number, my?: number) {
    const B = this.BUF;
    if (mx === undefined || my === undefined || !B || !B.marks || this.CAM.dur) return -1;
    for (const m of B.marks) if (m.al > 0.3 && Math.abs(mx - m.x) < m.r + 4 && my > m.y - m.r - 4 && my < m.y + m.r + 18) return m.a;
    return -1;
  }
  private showTip(html: string | null, mx = 0, my = 0) {
    const tip = this.o.tip;
    if (!html) { tip.dataset.show = 'false'; return; }
    tip.innerHTML = html; tip.dataset.show = 'true';
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    let x = mx + 14, y = my + 14;
    if (x + tw > this.W - 10) x = mx - tw - 14; if (y + th > this.H - 10) y = my - th - 14;
    tip.style.transform = `translate(${Math.max(8, x)}px, ${Math.max(8, y)}px)`;
  }
  setHover(i: number, mx?: number, my?: number) {
    const ma = this.drag ? -1 : this.markAt(mx, my);
    if (ma >= 0) {
      if (this.hover !== -1 || this.hoverTree !== -1 || this.hoverUnit || this.hoverFile !== -1) { this.hover = -1; this.hoverTree = -1; this.hoverUnit = null; this.hoverFile = -1; this.kick(); }
      this.showTip(this.o.markTip(ma, this.LV, this.curNode()), mx, my); this.o.canvas.style.cursor = 'default'; return;
    }
    let h = -1, ht = -1, hu: CNode | null = null, hf = -1, hr = -1;
    if ((i !== -1 || mx !== undefined) && mx !== undefined && my !== undefined) {
      if (this.LV.kind === 'all') {
        ht = this.treeAt(mx, my, i); h = i;
        const onName = ht >= 0 && this.labelHits.some((b) => b.tree === ht && inBox(b.box, mx, my));
        if (onName) h = -1;
      } else {
        const p = this.pick(mx, my);
        if (this.LV.kind === 'tree') { if (p.type === 'unit') hu = p.node; else if (p.type === 'leaf') h = p.i; else if (p.type === 'root') hr = p.root; }
        else if (p.type === 'file') hf = p.i; else if (p.type === 'unit') hu = p.node;
      }
    }
    if (h !== this.hover || ht !== this.hoverTree || hu !== this.hoverUnit || hf !== this.hoverFile || hr !== this.hoverRoot) {
      this.hover = h; this.hoverTree = ht; this.hoverUnit = hu; this.hoverFile = hf; this.hoverRoot = hr; this.kick();
    }
    this.showTip(null);   // the tree is what you point at: its name and story say it; no file names over it
    this.o.canvas.style.cursor = this.drag && this.drag.moved > 3 ? '' : ht >= 0 || hu || hf >= 0 || hr >= 0 || (h >= 0 && this.LV.kind === 'tree') ? 'pointer' : '';
  }
  /* a click: into a tree, into a folder, onto a file; on nothing, one level up */
  clickAt(mx: number, my: number) {
    if (this.CAM.dur || !this.SC) return;
    { const ma = this.markAt(mx, my); if (ma >= 0) { this.showTip(this.o.markTip(ma, this.LV, this.curNode()), mx, my); return; } }   // a mark is not a way out: on a phone, a tap names it
    if (this.LV.kind === 'all') {
      const t = this.treeAt(mx, my, this.hitTest(mx, my));
      if (t >= 0) this.o.onEnter?.(this.SC.trees[t].p.id);   // the page opens the project
      return;
    }
    const p = this.pick(mx, my);
    if (this.LV.kind === 'tree') {
      if (p.type === 'unit') this.nav({ kind: 'folder', path: p.node.path }, true);
      else if (p.type === 'leaf') this.o.onOpenFile?.(this.SC.L.file[p.i].path);   // a small project's file name opens it
      else if (p.type === 'root') this.o.onOpenRoot?.(p.key);   // a root opens its memory file
      return;
    }
    if (p.type === 'file') { const path = this.SC.L.file[p.i].path; this.setSel(path === this.selPath ? null : path, true); return; }
    if (p.type === 'unit') { this.nav({ kind: 'folder', path: p.node.path }, true); return; }
    if (this.selPath) { this.setSel(null, true); return; }
    const u = this.upOf(this.LV); if (u) this.nav(u, true);
  }
  /** the review hook ?hover=: a project's name (the forest) or a folder's path (a project) */
  hoverName(name: string) {
    const SC = this.SC; if (!SC) return;
    if (this.LV.kind === 'all') this.hoverTree = SC.trees.findIndex((t) => t.p.name === name);
    else this.hoverUnit = SC.byPath.get(name) ?? null;
    this.draw();
  }

  /* ---------------------------------------------------------------- the share image
     File names never appear in an exported image. At a folder the pointers stay, with the agents' marks and counts only;
     project and folder names follow the Names switch. */
  poster(fmt: 'wide' | 'square', names: boolean, scale = 1, record?: string[]): HTMLCanvasElement {
    const SC = this.SC!, AG = this.o.agents, NA = AG.length;
    const PW = (fmt === 'square' ? 1080 : 1600) * scale, PH = (fmt === 'square' ? 1080 : 900) * scale;
    const cv = document.createElement('canvas'); cv.width = PW; cv.height = PH;
    const c = cv.getContext('2d')!;
    if (record) {   // for the walks: every text set, to prove no file name is among them
      const ft = c.fillText.bind(c), st = c.strokeText.bind(c);
      c.fillText = (s: string, x: number, y: number) => { record.push(String(s)); ft(s, x, y); };
      c.strokeText = (s: string, x: number, y: number) => { record.push(String(s)); st(s, x, y); };
    }
    const dark = this.dark(), P = PAL(dark, AG);
    const u = (fmt === 'square' ? 1.12 : 1.1) * scale;
    const cur = this.curNode();
    const cnt = this.o.counts?.(this.LV, cur) ?? { conv: AG.map(() => 0), files: SC.nL, learn: null, since: NaN, folder: false };
    const m = 56 * scale, ic = 30 * scale;
    const arch = (cx: number, cy: number, rx: number, ry: number) => AG.map((ag): [number, number] => { const t = SLOT_ANG[ag.slot] * Math.PI / 180; return [cx + Math.cos(t) * rx, cy - Math.sin(t) * ry]; });
    let fr: Frame;
    if (fmt === 'square') {
      const cx = PW / 2, cy = PH * 0.46, f = { cx, cy, fitW: PW * 0.66, fitH: PH * 0.6 };
      fr = { W: PW, H: PH, u, fit: { all: f, project: f }, anchors: arch(cx, PH * 0.47, PW * 0.4, PH * 0.47 - PH * 0.12),
        focus: { cx, cy: PH * 0.44, r: PW * 0.2 }, cb: { top: PH * 0.11, bottom: PH * 0.72, left: m, right: PW - m }, avoid: [] };
    } else {
      const cx = PW * 0.57, cy = PH * 0.5;
      fr = { W: PW, H: PH, u, fit: { all: { cx, cy, fitW: PW * 0.58, fitH: PH * 0.8 }, project: { cx, cy, fitW: PW * 0.5, fitH: PH * 0.8 } },
        anchors: arch(cx, PH * 0.5, PW * 0.33, PH * 0.5 - PH * 0.125),
        focus: { cx: PW * 0.55, cy: PH * 0.45, r: PH * 0.29 }, cb: { top: PH * 0.1, bottom: PH * 0.76, left: m + 140 * scale, right: PW - m }, avoid: [] };
    }
    fr.avoid = [[0, 0, m + 150 * scale, m + ic + 12 * scale], [0, PH - m - 140 * scale, m + 380 * scale, PH]];   // the brand and the numbers
    const lu = this.liveFrame().u;
    const v = { ...this.view, panX: this.view.panX * (u / lu), panY: this.view.panY * (u / lu) };
    const spec = this.specNow(this.CAM.b) ?? { kind: 'home' as const };
    const B = render(c, SC, v, fr, { dark, AG, words: this.o.words, bg: true, buf: 'poster', names, counts: cnt.conv, export: true, camB: spec, m: 1 });
    // at a folder, its name under the cluster, like the title of a plate
    if (spec.kind === 'folder' && names && B.box) {
      const n = spec.node, bx = (B.box[0] + B.box[2]) / 2, by = B.box[3] + 30 * u;
      c.textBaseline = 'middle'; c.font = FONT(500, 19 * u);
      label(c, n.name, bx, by, P, P.text, 1, u, 'center');
      c.font = FONT(400, 13 * u);
      label(c, [SC.trees[0].p.name, ...n.path.split('/').slice(0, -1)].join('  ›  '), bx, by + 22 * u, P, P.muted, 1, u, 'center');
    }
    // brand
    const brand = this.o.brand;
    if (brand) {
      const icon = brandIcon(brand.icon);
      if (icon.complete && icon.naturalWidth) { c.save(); roundRect(c, m, m, ic, ic, ic * 0.27); c.fillStyle = '#fff'; c.fill(); c.clip(); c.drawImage(icon, m, m, ic, ic); c.restore(); }
      c.textBaseline = 'middle'; c.textAlign = 'left';
      c.font = FONT(600, 19 * scale); c.fillStyle = P.text; c.fillText(brand.name, m + ic + 10 * scale, m + ic / 2 + 0.5 * scale);
    }
    c.textAlign = 'left';
    // numbers, bottom left
    const W = this.o.posterWords!, bx = m, by = PH - m;
    c.textBaseline = 'alphabetic';
    let x = bx; c.font = FONT(400, 17 * scale);
    const pair = (n: string, l: string) => { c.fillStyle = P.text; c.fillText(n, x, by); x += c.measureText(n).width + 6 * scale; c.fillStyle = P.text2; c.fillText(l, x, by); x += c.measureText(l).width + 24 * scale; };
    if (cnt.folder) {
      pair(fmtN(cnt.files), W.files);
      for (let a = 0; a < NA; a++) if (cnt.conv[a]) { drawGlyph(c, AG[a], x + 8 * scale, by - 6 * scale, 16 * scale, P); x += 22 * scale; c.fillStyle = P.text; c.fillText(fmtN(cnt.conv[a]), x, by); x += c.measureText(fmtN(cnt.conv[a])).width + 22 * scale; }
    } else {
      pair(fmtN(cnt.files), W.files);
      if (cnt.learn != null) pair(fmtN(cnt.learn), W.learnings);
    }
    c.font = FONT(400, 68 * scale); c.fillStyle = P.text;
    if ('letterSpacing' in c) (c as { letterSpacing: string }).letterSpacing = `${-2.6 * scale}px`;
    const big = fmtN(sum(cnt.conv)); c.fillText(big, bx - 3 * scale, by - 40 * scale); const bw = c.measureText(big).width;
    if ('letterSpacing' in c) (c as { letterSpacing: string }).letterSpacing = '0px';
    c.font = FONT(400, 17 * scale); c.fillStyle = P.text2; c.fillText(W.sessions, bx + bw + 8 * scale, by - 40 * scale);
    c.font = FONT(400, 14 * scale); c.fillStyle = P.muted;
    if (Number.isFinite(cnt.since)) c.fillText(W.since(cnt.since), bx, by - 40 * scale - 76 * scale);
    return cv;
  }

  /* ---------------------------------------------------------------- hooks for the walks and the stability check */
  private hooks() {
    const self = this;
    return {
      info: () => ({ draws: self.draws, level: { ...self.LV }, moving: !!self.CAM.dur, files: self.SC?.nL ?? 0, folders: self.SC?.nF ?? 0,
        trees: self.SC?.trees.length ?? 0, frameMs: self.lastFrameMs, firstDraw: self.firstDraw, buildMs: self.buildMs, chosen: self.chosen(),
        fps: (() => { const f = self.frames; if (f.length < 2) return 0; return (f.length - 1) / ((f[f.length - 1] - f[0]) / 1000); })(),
        // the slow turn: its phase (0 standing, 1 turning), whether it is wanted now, and what the loop has scheduled
        turn: self.turnP, turnWanted: self.turnWantedNow(), loop: self.raf ? 'frame' : self.timer ? 'timer' : 'none' }),
      fpsSince: (t: number) => { const f = self.frames.filter((x) => x >= t); return f.length < 2 ? 0 : (f.length - 1) / ((f[f.length - 1] - f[0]) / 1000); },
      bench: (n = 30) => { const t0 = performance.now(); for (let i = 0; i < n; i++) { self.view.yaw += 0.01; self.draw(); } return (performance.now() - t0) / n; },
      snapshot: () => (self.SC ? snapshot(self.SC) : {}),
      /** the layout with one more invented file: a new scene, built from the same data and the one file */
      snapshotWith: (path: string, key?: string) => {
        const input = self.input.map((t) => ((key ? t.key === key : t === self.input[0])
          ? { ...t, files: [...t.files, { path, ed: self.o.agents.map((_, a) => (a ? 0 : 2)), fresh: true }] } : t));
        return snapshot(buildScene(input, self.o.kind, self.o.agents.length));
      },
      trees: () => (self.SC ? self.SC.trees.map((t) => { const i = t.root.idx, B = self.BUF!; return { id: t.p.id, name: t.p.name, x: B.fsx[i], y: B.fsy[i], fx: B.f0x[i], fy: B.f0y[i], files: t.root.leaves }; }) : []),
      nodes: () => (self.SC && self.BUF ? self.SC.F.node.map((n, i) => ({ path: n.path, depth: n.depth, x: Math.round(self.BUF!.fsx[i]), y: Math.round(self.BUF!.fsy[i]), r: +self.BUF!.frr[i].toFixed(1), files: n.files.length, leaves: n.leaves })).filter((n) => n.r > 0) : []),
      leafNames: () => (self.BUF ? self.BUF.leafHits.map((h) => ({ path: self.SC!.L.file[h.i].path, box: h.box.map(Math.round) })) : []),
      units: () => (self.BUF ? self.BUF.unitHits.map((h) => ({ path: h.node.path, box: h.box.map(Math.round) })) : []),
      pointers: () => (self.BUF ? self.BUF.callHits.map((h) => ({ path: self.SC!.L.file[h.i].path, box: h.box.map(Math.round) })) : []),
      subs: () => (self.BUF ? self.BUF.subHits.map((h) => ({ path: h.node.path, box: h.box.map(Math.round) })) : []),
      labels: () => self.labelHits.map((h) => ({ tree: self.SC!.trees[h.tree].p.name, box: h.box.map(Math.round) })),
      marks: () => (self.BUF?.marks ?? []).map((m) => ({ id: self.o.agents[m.a].slug, x: +m.x.toFixed(1), y: +m.y.toFixed(1) })),
      find: (path: string) => { const i = self.SC?.fileIx.get(path); return i == null || !self.BUF ? null : [self.BUF.lx[i], self.BUF.ly[i]]; },
      /** where a folder's node is now (a project) */
      node: (path: string) => { const n = self.SC?.byPath.get(path); return !n || !self.BUF ? null : [self.BUF.fsx[n.idx], self.BUF.fsy[n.idx]]; },
      posterTexts: (fmt: 'wide' | 'square' = 'wide', names = true) => { const rec: string[] = []; self.poster(fmt, names, 1, rec); self.draw(); return rec; },
      fileNames: () => (self.SC ? self.SC.L.file.map((f) => f.path.slice(f.path.lastIndexOf('/') + 1)) : []),
      hover: (name: string) => self.hoverName(name),
      /** the roots' labels on screen; and point at one (by its memory file's key; '' none) */
      roots: () => (self.BUF ? self.BUF.rootHits.map((h) => ({ key: h.key, box: h.box.map(Math.round) })) : []),
      hoverRoot: (key: string) => { self.hoverRoot = self.SC?.R?.ends.find((e) => e.key === key)?.root ?? -1; self.draw(); },
      /** where the drawn tree reaches now, in the canvas's pixels (leaves and folder nodes), and the canvas's size, and the host's
       *  corner: the review's framing check over a turn */
      extent: () => {
        const B = self.BUF, SC = self.SC; if (!B || !SC) return null;
        let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity, inCorner = 0;
        const rs = self.o.reserve?.() ?? null;
        const at = (x: number, y: number, r: number) => {
          x0 = Math.min(x0, x - r); y0 = Math.min(y0, y - r); x1 = Math.max(x1, x + r); y1 = Math.max(y1, y + r);
          if (rs && x - r < rs.left && y - r < rs.top) inCorner++;
        };
        for (let i = 0; i < SC.nL; i++) if (B.vis[i]) at(B.lx[i], B.ly[i], B.lr[i]);
        for (let i = 0; i < SC.nF; i++) at(B.fsx[i], B.fsy[i], B.frr[i]);
        return { box: [x0, y0, x1, y1].map(Math.round), W: self.W, H: self.H, corner: rs, inCorner };
      },
      /** the camera's turn (radians), and set it (the review shots' points of a turn) */
      yaw: (v?: number) => { if (v != null) { self.view.yaw = v; self.draw(); } return self.view.yaw; },
    };
  }
}

const ICONS = new Map<string, HTMLImageElement>();
function brandIcon(src: string) { let i = ICONS.get(src); if (!i) { i = new Image(); i.src = src; ICONS.set(src, i); } return i; }
export const preloadBrand = (src: string) => brandIcon(src);
