// SPDX-License-Identifier: GPL-3.0-or-later
//
// The Tree's drawing, ported from the prototype
// (prototypes/dashboard/concepts/graph-canopy/index.html, "rendering" and
// "names"), its rules unchanged, settled (the prototype embedded opens with
// the replay done; real data has no replay):
//
// * branches and twigs far to near in three depth bands, each band a little
//   fainter the farther it is;
// * a file is a dot in its agent's colour, or a ring split between the
//   agents that edited it; new since the last visit, a fine bud ring;
// * a folder is a node: a disc of the page and a ring split between the
//   agents by their share of the edits under it, a hub where branches meet;
// * the agents' links: one from each agent's mark to each main folder it
//   worked in, as heavy as its edits there;
// * names set quietly, like the labels on a botanical plate, never
//   overlapping; an open folder's most edited files carry pointers in two
//   columns, sorted so the leaders do not cross. In an exported image there
//   are no file names: the marks and counts stay.

import { SLOT_ANG, type TreeAgent } from './agents.ts';
import { clamp, folderUnits, labelledOf, nodeWorld, nodeR, smooth, treeUnits, type CNode, type Scene, type Tree } from './scene.ts';

type RGB = [number, number, number];
export type Box = [number, number, number, number];

export interface Pal {
  bg: string; bgc: RGB; branch: RGB; branchA: number; twigA: number; band: number[]; ring: number; fresh: RGB; freshA: number;
  sel: number; step: number; lit: number; text: string; text2: string; muted: string; tile: string | null; halo: string;
  gcol: RGB[]; gleafA: number[]; agent: RGB[]; link: number[];
  /** a file no agent is recorded writing: a quiet stone leaf */
  ground: RGB; groundA: number;
}

export function PAL(dark: boolean, AG: TreeAgent[]): Pal {
  const P = dark ? {
    bg: '#16181C', bgc: [22, 24, 28] as RGB, branch: [214, 210, 200] as RGB, branchA: .42, twigA: .17, band: [0.36, 0.66, 1],
    ring: 1.15, fresh: [255, 244, 232] as RGB, freshA: .62, sel: .7, step: .9, lit: .5,
    text: '#E8EAED', text2: '#B4B8BF', muted: '#7F848D', tile: '#FFFFFF', halo: '#16181C',
    ground: [138, 150, 128] as RGB, groundA: .62,
  } : {
    bg: '#FFFFFF', bgc: [255, 255, 255] as RGB, branch: [20, 20, 24] as RGB, branchA: .62, twigA: .2, band: [0.5, 0.76, 1],
    ring: 1.3, fresh: [20, 20, 24] as RGB, freshA: .5, sel: .72, step: .9, lit: .55,
    text: '#111114', text2: '#4A4A52', muted: '#8A8A94', tile: null, halo: '#FFFFFF',
    ground: [146, 158, 136] as RGB, groundA: .78,
  };
  const t = dark ? 1 : 0;
  const gcol = AG.map((a) => a.col[t]);
  const gleafA = AG.map((a) => (!dark ? 1 : a.leafDark));
  const link = AG.map((a) => a.link[t]);
  return { ...P, gcol, gleafA, agent: gcol, link };
}
export const rgba = (c: RGB, a: number) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
export const FONT = (w: number, px: number) => `${w} ${px}px Geist, 'PingFang SC', 'Microsoft YaHei', sans-serif`;
/** a leaf of the folder's own (no agent) against an agent's of the same edits: a little smaller */
const GROUND_K = 0.88;
const WB = [0.45, 0.65, 0.9, 1.25, 1.7, 2.3, 3.1, 4.2];
const RB = [0.8, 1.1, 1.5, 2.0, 2.6, 3.4];
const LB = [0.4, 0.6, 0.85, 1.2, 1.65, 2.25, 3.0];
/** (one project) the spray twigs' widths, hairline to fine */
const TWB = [0.4, 0.52, 0.68, 0.88, 1.12];
/** (one project) a leaf's half length and half width, as shares of the dot it stands for */
const LEAF_HL = 2.05, LEAF_HW = 0.82;
/** (one project) how much larger a small project's leaves may be (from 60 files down, by the fourth root of the count) */
const LEAF_SMALL = 1.45;
/** (one project) how strong a spray's twigs and stalks are, as a share of the branches' ink */
const SPRAY_A = 0.5;
const TAU = 6.2832;

export interface Fit {
  cx: number; cy: number; fitW: number; fitH: number; sink?: boolean;
  /** (a host) a top-left corner [w, h] of the canvas the host covers (its figures): the scene stands on the box's foot
   *  and is drawn no bigger than keeps every point out of the corner through a whole turn */
  clear?: [number, number];
  /** (a host) how far a small project grows toward filling the box: 0 the smaller plant (default), 1 filled */
  fill?: number;
}
export interface Frame {
  W: number; H: number; u: number; fit: { all: Fit; project: Fit }; anchors: Array<[number, number]>;
  focus: { cx: number; cy: number; r: number };
  /** an open folder's room for its pointers; `corner`: a host's top-left corner [w, h] no pointer may sit in */
  cb: { top: number; bottom: number; left: number; right: number; corner?: [number, number] } | null;
  narrow?: boolean; row?: boolean; avoid: Box[];
}
export interface ViewState { yaw: number; pitch: number; zoom: number; panX: number; panY: number }
export type CamSpec = { kind: 'home' } | { kind: 'tree'; ti: number } | { kind: 'folder'; node: CNode };
export interface Cam {
  tx: number; ty: number; tz: number; sx: number; sy: number; ax: number; ay: number; k: number; D: number; R: number;
  bc: [number, number, number]; leaf: number; wK: number; wMax: number; folder: number;
}

/** The words the picture sets. */
export interface Words {
  files: (n: number) => string;
  /** A tree's one line in the forest: when it began, its files, what is new. */
  story: (t: Tree) => string;
  /** a root's label: the memory file's name and its count ('' for none) */
  root?: (key: string, count: number | null) => [string, string];
}

export interface Hit { box: Box }
export interface Buf {
  sc: Scene;
  f0x: Float32Array; f0y: Float32Array; f0z: Float32Array; fqx: Float32Array; fqy: Float32Array; f1x: Float32Array; f1y: Float32Array;
  fw: Uint8Array; fb: Uint8Array; fsx: Float32Array; fsy: Float32Array; fz: Float32Array; frr: Float32Array; frb: Uint8Array;
  lw: Float32Array[];
  lx: Float32Array; ly: Float32Array; lr: Float32Array; lz: Float32Array; lb: Uint8Array; lmask: Uint32Array; led: Float32Array[];
  fge: Float32Array[]; ftot: Float32Array; lsx: Float32Array; lsy: Float32Array; vis: Uint8Array;
  /** the folder nodes as projected before growing in, at the projection's precision (a stalk or twig starts from there) */
  fnx: Float64Array; fny: Float64Array;
  /** (one project) the spray twigs on screen, each one's depth band and width band */
  tx0: Float32Array; ty0: Float32Array; tx1: Float32Array; ty1: Float32Array; tb: Uint8Array; tw: Uint8Array;
  /** (one project) where each file's stalk ends on screen (its leaf's base), and its leaf: the way it points, half its
   *  length and half its width (B.lx, B.ly are then the leaf's middle) */
  lax: Float32Array; lay: Float32Array; lux: Float32Array; luy: Float32Array; lhl: Float32Array; lhw: Float32Array;
  P3: [number, number, number];
  labels: Array<{ box: Box; tree: number }>; unitHits: Array<{ node: CNode; box: Box }>; callHits: Array<{ i: number; box: Box }>;
  subHits: Array<{ node: CNode; box: Box }>;
  /** a small project's file names beside their leaves (a click opens the file) */
  leafHits: Array<{ i: number; box: Box }>;
  marks: Array<{ a: number; x: number; y: number; r: number; al: number }>;
  /** the roots' labels on screen, and every root stretch (not rootlets) for pointing at a root */
  rootHits: Array<{ root: number; key: string; box: Box }>;
  rootSegs: Array<{ root: number; x0: number; y0: number; x1: number; y1: number }>;
  cardSlot: { x: number; y: number; side: number } | null; moving: boolean; box: Box | null;
  proj: (x: number, y: number, z: number) => [number, number, number];
  k: number; cx: number; cy: number; zx: number; zy: number; folder: number;
}

const BUFS = new WeakMap<Scene, Record<string, Buf>>();
function bufs(sc: Scene, key: string): Buf {
  const have = BUFS.get(sc) ?? {}; BUFS.set(sc, have);
  if (have[key]) return have[key];
  const nF = sc.nF, nL = sc.nL, nA = sc.nA;
  const nT = sc.T?.n ?? 0, f = () => new Float32Array(nF), l = () => new Float32Array(nL), t = () => new Float32Array(nT);
  return (have[key] = {
    sc, f0x: f(), f0y: f(), f0z: f(), fqx: f(), fqy: f(), f1x: f(), f1y: f(), fw: new Uint8Array(nF), fb: new Uint8Array(nF),
    fsx: f(), fsy: f(), fz: f(), frr: f(), frb: new Uint8Array(nF), lw: Array.from({ length: nA }, f),
    lx: l(), ly: l(), lr: l(), lz: l(), lb: new Uint8Array(nL), lmask: new Uint32Array(nL), led: Array.from({ length: nA }, l),
    fge: Array.from({ length: nA }, f), ftot: f(), lsx: l(), lsy: l(), vis: new Uint8Array(nL), fnx: new Float64Array(nF), fny: new Float64Array(nF),
    tx0: t(), ty0: t(), tx1: t(), ty1: t(), tb: new Uint8Array(nT), tw: new Uint8Array(nT), lax: l(), lay: l(), lux: l(), luy: l(), lhl: l(), lhw: l(),
    P3: [0, 0, 0], labels: [], unitHits: [], callHits: [], subHits: [], leafHits: [], marks: [], rootHits: [], rootSegs: [], cardSlot: null, moving: false, box: null,
    proj: () => [0, 0, 0], k: 1, cx: 0, cy: 0, zx: 0, zy: 0, folder: 0,
  });
}

/* Measure how big the finished scene really projects, over a full turn, so framing is tight but does not pulse as it spins. */
/** the young plant a bare stem is framed as: its crown's reach and height (world units) */
const BARE = { r: 0.55, h: 1.25 };
function calib(sc: Scene, pitch: number, fit: Fit) {
  // with a clear corner: how far it is from the box's middle and foot
  const cdx = fit.clear ? Math.round(fit.cx - fit.clear[0]) : 0, cdy = fit.clear ? Math.round(fit.cy + fit.fitH / 2 - fit.clear[1]) : 0;
  const key = pitch.toFixed(2) + '|' + (fit.fitW / fit.fitH).toFixed(2) + (fit.clear ? `|${cdx}|${cdy}` : '');
  sc.cal = sc.cal || {};
  if (sc.cal[key]) return sc.cal[key];
  const { rh, top } = sc.fin;
  const cP = Math.cos(pitch), sP = Math.sin(pitch);
  const ty = top * 0.5 * (sc.scope === 'all' ? 0.6 : 1), R = Math.hypot(rh, top * 0.5), D = R * 4.2;
  let mx = 0, y0 = Infinity, y1 = -Infinity;
  const pts: number[] = [], seen: number[] = [];
  const step = Math.max(1, Math.floor(sc.nL / 3000));
  for (let i = 0; i < sc.nL; i += step) pts.push(sc.L.x[i], sc.L.y[i], sc.L.z[i]);
  for (let i = 0; i < sc.nF; i++) pts.push(sc.F.bx[i], sc.F.by[i], sc.F.bz[i]);
  if (sc.R) for (const q of sc.R.pts) pts.push(q);   // the roots are framed with the crown
  // a bare stem (no file yet) is framed as the young plant it will grow into (a small crown's height and reach), so it stands
  // as a sapling in the lower part of the picture, never blown up to fill it
  if (sc.scope === 'project' && !sc.nL) for (let a = 0; a < 8; a++) pts.push(Math.cos(a * TAU / 8) * BARE.r, BARE.h, Math.sin(a * TAU / 8) * BARE.r);
  for (let a = 0; a < 12; a++) {
    const yaw = a / 12 * Math.PI * 2, cY = Math.cos(yaw), sY = Math.sin(yaw);
    for (let j = 0; j < pts.length; j += 3) {
      const x = pts[j], dy = pts[j + 1] - ty, z = pts[j + 2];
      const x1 = x * cY + z * sY, z1 = -x * sY + z * cY, y2 = dy * cP - z1 * sP, z2 = dy * sP + z1 * cP, s = D / (D - z2);
      mx = Math.max(mx, Math.abs(x1 * s)); y0 = Math.min(y0, -y2 * s); y1 = Math.max(y1, -y2 * s);
      if (fit.clear && x1 < 0) seen.push(x1 * s, -y2 * s);
    }
  }
  if (!Number.isFinite(y0)) { y0 = -1; y1 = 1; mx = 1; }
  // the clear corner: standing on the foot, a point left of the middle is at (cx + px k, foot - (y1 - py) k); it is in the corner
  // once k passes both cdx / -px and cdy / (y1 - py), so the largest k that keeps them all out is the least of those pairs' larger
  let kc = Infinity;
  for (let j = 0; j < seen.length; j += 2) {
    const px = seen[j], up = y1 - seen[j + 1];
    kc = Math.min(kc, Math.max(cdx / -px, up > 1e-6 ? cdy / up : Infinity));
  }
  const halfW = rh * 1.04, halfH = (top * 0.5) * cP + rh * sP;
  const kH = Math.min(fit.fitW / 2 / halfW, fit.fitH / 2 / halfH);
  const kM = Math.min(fit.fitW / 2 / Math.max(mx, 1e-3), fit.fitH / Math.max(y1 - y0, 1e-3));
  return (sc.cal[key] = { corr: kM / kH, midY: (y0 + y1) / 2, y0, y1, mx, kc: Math.max(0, kc) });
}

/* Cameras. A camera looks at a point of the world (t), puts it at a point of the screen (s), at a scale (k), with a perspective (D).
   Home frames a whole scene; 'folder' looks straight at a folder's files. Moving between levels blends two cameras, so it is one move. */
function homeCam(sc: Scene, view: ViewState, frame: Frame): Cam {
  const fit = frame.fit[sc.scope];
  const { rh, top } = sc.fin;
  const cP = Math.cos(view.pitch), sP = Math.sin(view.pitch), all = sc.scope === 'all';
  const ty = top * 0.5 * (all ? 0.6 : 1), R = Math.hypot(rh, top * 0.5);
  // a small project is not blown up to fill the page: it stands as a smaller plant, drawn a little bolder so it is never a bare stick
  const fl0 = all ? 1 : Math.max(1, 2.7 / Math.max(rh, 0.1)), fl = Math.pow(fl0, 1 - clamp(fit.fill ?? 0, 0, 1));
  const kH = Math.min(fit.fitW / 2 / (rh * 1.04), fit.fitH / 2 / (top * 0.5 * cP + rh * sP)) / fl;
  const cal = calib(sc, view.pitch, fit);
  const k = fit.clear ? Math.min(kH * cal.corr, cal.kc) : kH * cal.corr;
  // (fill) grown past the smaller plant's size, its leaves and branches grow a little with it
  const grown = Math.max(1, k / (kH * cal.corr * fl / fl0));
  const bold = all ? 1 : clamp(Math.pow(500 / Math.max(sc.nL, 1), 0.28), 1, 1.6) * Math.min(1.4, Math.pow(grown, 0.5));
  // a tall frame is filled by width: let the tree stand on the bottom of its box rather than float in the middle
  const sink = fit.sink ? Math.max(0, fit.fitH / 2 - (cal.y1 - cal.y0) / 2 * k) : 0;
  // with a clear corner it stands on the box's foot; one that does not fill the height (a small, flat crown) is lifted toward
  // the middle by part of what is left over, as far as the corner still stays clear through a whole turn
  let ay = fit.clear ? fit.cy + fit.fitH / 2 - (cal.y1 - cal.midY) * k : fit.cy + sink;
  if (fit.clear) {
    const slack = fit.fitH - (cal.y1 - cal.y0) * k;
    for (let lift = slack * 0.42, n = 0; lift > 4 && n < 5; lift *= 0.5, n++) {
      if (calib(sc, view.pitch, { ...fit, cy: fit.cy - lift }).kc >= k) { ay -= lift; break; }
    }
  }
  return { tx: 0, ty, tz: 0, sx: fit.cx, sy: ay - cal.midY * k, ax: fit.cx, ay, k, D: R * 4.2, R,
    bc: [0, ty, 0], leaf: all ? 0.55 : 1.15 * bold, wK: all ? 0.16 : 0.2 * bold, wMax: all ? 3.2 : 4.6, folder: 0 };
}
/** Where the whole scene is drawn on its way round (the home camera, before zoom and pan): [left, top, right, bottom]. */
export function homeBox(sc: Scene, view: ViewState, frame: Pick<Frame, 'fit'>): Box {
  const c = homeCam(sc, view, frame as Frame), cal = calib(sc, view.pitch, frame.fit[sc.scope]);
  return [c.sx - cal.mx * c.k, c.sy + cal.y0 * c.k, c.sx + cal.mx * c.k, c.sy + cal.y1 * c.k];
}
function folderCam(sc: Scene, n: CNode, frame: Frame, home: Cam): Cam {
  const w = nodeWorld(sc, n), fo = frame.focus;
  const k = Math.min(fo.r / w.r, home.k * 9), zf = k / home.k;
  return { tx: w.c[0], ty: w.c[1], tz: w.c[2], sx: fo.cx, sy: fo.cy, ax: fo.cx, ay: fo.cy, k, D: home.D, R: home.R, bc: home.bc,
    leaf: home.leaf * clamp(Math.pow(zf, 0.35), 1, 1.9), wK: home.wK * Math.pow(zf, 0.45), wMax: home.wMax * 1.5, folder: 1 };
}
function mixCam(A: Cam, B: Cam, m: number): Cam {
  const L = (x: number, y: number) => x + (y - x) * m, G = (x: number, y: number) => Math.exp(L(Math.log(x), Math.log(y)));
  return { tx: L(A.tx, B.tx), ty: L(A.ty, B.ty), tz: L(A.tz, B.tz), sx: L(A.sx, B.sx), sy: L(A.sy, B.sy), ax: L(A.ax, B.ax), ay: L(A.ay, B.ay),
    k: G(A.k, B.k), D: L(A.D, B.D), R: L(A.R, B.R), bc: [L(A.bc[0], B.bc[0]), L(A.bc[1], B.bc[1]), L(A.bc[2], B.bc[2])],
    leaf: G(A.leaf, B.leaf), wK: G(A.wK, B.wK), wMax: L(A.wMax, B.wMax), folder: L(A.folder, B.folder) };
}

export interface RenderOpts {
  dark: boolean; AG: TreeAgent[]; words: Words;
  bg?: boolean; buf?: string;
  hover?: number; focus?: number; selected?: number; names?: boolean; title?: boolean; counts?: number[] | null; export?: boolean;
  camA?: CamSpec | null; camB?: CamSpec | null; m?: number; hits?: Set<number> | null;
  hoverUnit?: CNode | null; hoverFile?: number; selFile?: number; card?: { i: number; w: number; h: number; hy: number } | null;
  state?: Map<number, { y: number; s: number }> | null; ease?: number; labelsA?: number; marks?: boolean;
  /** the whole picture's camera, as the view eases it (the forest growing while the first read runs) */
  homeCam?: (c: Cam) => Cam;
  /** how far each folder and file has grown in, 0..1 (by scene index): a branch reaching out, a leaf opening */
  grow?: { folder: Float32Array; file: Float32Array } | null;
  /** the root under the pointer (by memory-file index), and how far the roots have grown in, 0..1 */
  hoverRoot?: number; rootGrow?: number;
}

interface Paint { ctx: CanvasRenderingContext2D; sc: Scene; B: Buf; P: Pal; u: number; zoomS: number; dark: boolean; anchors: Array<[number, number]>; row: boolean; AG: TreeAgent[] }
type Range = { f0: number; f1: number; l0: number; l1: number };

export function render(ctx: CanvasRenderingContext2D, sc: Scene, view: ViewState, frame: Frame, opts: RenderOpts): Buf {
  const AG = opts.AG, NA = AG.length;
  const P = PAL(opts.dark, AG);
  const B = bufs(sc, opts.buf ?? 'page');
  const { F, L, nF, nL } = sc;
  const u = frame.u;
  const home = opts.homeCam ? opts.homeCam(homeCam(sc, view, frame)) : homeCam(sc, view, frame);
  const grow = opts.grow && opts.grow.folder.length === nF && opts.grow.file.length === nL ? opts.grow : null;
  const res = (s: CamSpec | null | undefined): Cam => (!s || s.kind === 'home' ? home : s.kind === 'folder' ? folderCam(sc, s.node, frame, home) : home);
  const m = opts.m ?? 1, sA = opts.camA, sB = opts.camB;
  const C = m >= 1 || !sA ? { ...res(sB) } : m <= 0 ? { ...res(sA) } : mixCam(res(sA), res(sB), m);
  const Z = view.zoom;
  B.zx = C.ax; B.zy = C.ay;
  C.k *= Z; C.sx = C.ax + Z * (C.sx - C.ax) + view.panX * u; C.sy = C.ay + Z * (C.sy - C.ay) + view.panY * u;
  const pitch = view.pitch, cP = Math.cos(pitch), sP = Math.sin(pitch), cY = Math.cos(view.yaw), sY = Math.sin(view.yaw);
  // depth is measured from the tree's middle, whatever the camera looks at, so near and far stay put while it moves
  const vx = C.tx - C.bc[0], vy = C.ty - C.bc[1], vz = C.tz - C.bc[2];
  const zOff = vy * sP + (-vx * sY + vz * cY) * cP;
  let PX = 0, PY = 0, PS = 1, PZ = 0;
  const proj = (x: number, y: number, z: number) => {
    const dx = x - C.tx, dy = y - C.ty, dz = z - C.tz, x1 = dx * cY + dz * sY, z1 = -dx * sY + dz * cY;
    const y2 = dy * cP - z1 * sP, z2 = dy * sP + z1 * cP;
    const s = C.D / Math.max(C.D * 0.2, C.D - z2);
    PX = C.sx + x1 * s * C.k; PY = C.sy - y2 * s * C.k; PS = s; PZ = (z2 + zOff) / C.R;
  };
  B.proj = (x, y, z) => { proj(x, y, z); B.P3[0] = PX; B.P3[1] = PY; B.P3[2] = PZ; return B.P3; };
  /* the projection as a function returning [x, y, depth, scale] (the roots) */
  const proj3: Proj3 = (x, y, z) => { proj(x, y, z); return [PX, PY, PZ, PS]; };
  B.k = C.k; B.cx = C.sx; B.cy = C.sy; B.folder = C.folder;
  const bandOf = (z: number) => (z < -0.28 ? 0 : z < 0.3 ? 1 : 2);

  const fc = F.leaves;
  const wK = C.wK * Math.pow(Z, 0.6), wMax = C.wMax;
  // a node's ring: as big as what is under it, never so big it hides its own seed head
  const openIx = new Set([sA, sB].filter((s): s is { kind: 'folder'; node: CNode } => !!s && s.kind === 'folder').map((s) => s.node.idx));
  const ringMax = (9.5 + C.folder * 7) * u, ringK = C.k * Math.pow(home.k * Z / C.k, C.folder) * (1 + C.folder * 1.7);   // inside a folder the rings grow a little, not with the zoom
  for (let i = 0; i < nF; i++) {
    B.frr[i] = 0;
    proj(F.bx[i], F.by[i], F.bz[i]); B.f0x[i] = PX; B.f0y[i] = PY; B.f0z[i] = PZ;
    proj(F.qx[i], F.qy[i], F.qz[i]); B.fqx[i] = PX; B.fqy[i] = PY;
    proj(F.x[i], F.y[i], F.z[i]); B.f1x[i] = PX; B.f1y[i] = PY; B.fsx[i] = PX; B.fsy[i] = PY; B.fz[i] = PZ; B.fnx[i] = PX; B.fny[i] = PY;
    const gF = grow ? grow.folder[i] : 1;
    if (gF < 1) {
      // a new branch reaches out from where it starts
      B.fqx[i] = B.f0x[i] + (B.fqx[i] - B.f0x[i]) * gF; B.fqy[i] = B.f0y[i] + (B.fqy[i] - B.f0y[i]) * gF;
      B.f1x[i] = B.f0x[i] + (PX - B.f0x[i]) * gF; B.f1y[i] = B.f0y[i] + (PY - B.f0y[i]) * gF; B.fsx[i] = B.f1x[i]; B.fsy[i] = B.f1y[i];
    }
    B.fb[i] = bandOf(PZ);
    // a bare stem (no file yet) is drawn as a young plant's, not a hairline
    const w = clamp(wK * Math.sqrt(Math.max(fc[i], !nL && !F.depth[i] ? 80 : 0.5)), 0.4, wMax) * u * Math.sqrt(PS);
    let b = 0; while (b < WB.length - 1 && WB[b + 1] * u <= w) b++;
    B.fw[i] = b;
    if (fc[i] > 0) {
      let r = Math.min(ringMax, nodeR(fc[i]) * ringK * PS);
      if (F.depth[i] <= 1 && sc.scope === 'all') r = Math.max(r, 1.7 * u);   // in the forest a tree's main folders still show
      if (openIx.has(i)) r = Math.max(r, 7.5 * u * C.folder);                 // the open folder's node is the heart of the picture
      r *= gF;
      if (r >= 1.05 * u) { B.frr[i] = r; const rw = clamp(r * 0.36, 1.1 * u, 3.4 * u); let rb = 0; while (rb < RB.length - 1 && RB[rb + 1] * u <= rw) rb++; B.frb[i] = rb; }
    }
  }
  // files ((one project) a leaf on its own twig; (the forest) a dot)
  const leafy = !!L.dx;
  // (one project) a small project's leaves a little larger, up to LEAF_SMALL, so a few files are leaves on a plant, not specks
  const leafK = C.leaf * u * Math.sqrt(Z) * (leafy ? clamp(Math.pow(60 / Math.max(nL, 1), 0.25), 1, LEAF_SMALL) : 1);
  const lsx = L.sx, lsy = L.sy, lsz = L.sz, ldx = L.dx, ldy = L.dy, ldz = L.dz;
  for (let a = 0; a < NA; a++) B.lw[a].fill(0);
  for (let i = 0; i < nL; i++) {
    let mask = 0, tot = 0;
    for (let a = 0; a < NA; a++) {
      const e = L.ed[a][i] > 0 ? Math.max(L.ed[a][i], 1) : 0;
      B.led[a][i] = e; tot += e;
      if (e) { mask |= 1 << a; B.lw[a][L.tgt[i]] += e; }
    }
    B.lmask[i] = mask;
    proj(L.x[i], L.y[i], L.z[i]);
    const par = L.par[i], x0 = PX, y0 = PY, s0 = PS;
    B.lx[i] = PX; B.ly[i] = PY; B.lz[i] = PZ; B.lb[i] = bandOf(PZ);
    B.lr[i] = (1.25 + 0.6 * Math.sqrt(tot)) * leafK * Math.min(1.3, PS);
    B.lsx[i] = B.fsx[par]; B.lsy[i] = B.fsy[par];
    if (leafy) {
      // (one project) the stalk starts at its spray's fork: that point's offset from the node, as the node has grown
      proj(lsx![i], lsy![i], lsz![i]);
      const gF = grow ? grow.folder[par] : 1;
      B.lsx[i] = B.fsx[par] + (PX - B.fnx[par]) * gF; B.lsy[i] = B.fsy[par] + (PY - B.fny[par]) * gF;
      PX = x0; PY = y0;
    }
    const gL = grow ? grow.file[i] : 1;
    if (gL < 1) {
      // a new file: its twig grows from the folder, its leaf opens at the end
      B.lx[i] = B.lsx[i] + (PX - B.lsx[i]) * gL; B.ly[i] = B.lsy[i] + (PY - B.lsy[i]) * gL; B.lr[i] *= gL;
    }
    B.vis[i] = 1;
    if (leafy) {
      // (one project) the stalk ends here, and the leaf lies on along the stalk's way, as it turns with the tree: its length
      // foreshortened as it points toward or away from you, its width as wide whichever way (a leaf has a face)
      B.lax[i] = B.lx[i]; B.lay[i] = B.ly[i];
      const dl = 0.05;
      proj(L.x[i] + ldx![i] * dl, L.y[i] + ldy![i] * dl, L.z[i] + ldz![i] * dl);
      let vx = PX - x0, vy = PY - y0; const v = Math.hypot(vx, vy), fore = clamp(v / Math.max(dl * C.k * s0, 1e-6), 0, 1);
      if (v < 1e-6) { vx = 0; vy = -1; } else { vx /= v; vy /= v; }
      // opening: it lengthens as it grows and unrolls to its width last
      const r = B.lr[i], hl = r * LEAF_HL * (0.42 + 0.58 * fore), hw = r * LEAF_HW * (gL < 1 ? gL : 1);
      B.lux[i] = vx; B.luy[i] = vy; B.lhl[i] = hl; B.lhw[i] = hw;
      B.lx[i] = B.lax[i] + vx * hl; B.ly[i] = B.lay[i] + vy * hl;
      B.lr[i] = Math.max(hl * 0.85, hw);
    }
  }
  // (one project) the sprays' twigs: both ends as offsets from their folder's node, as the node has grown; tapering by what
  // each carries
  const T = sc.T;
  if (T) for (let j = 0; j < T.n; j++) {
    const fo = T.fol[j], gF = grow ? grow.folder[fo] : 1;
    const nx = B.fnx[fo], ny = B.fny[fo];
    proj(T.x0[j], T.y0[j], T.z0[j]); B.tx0[j] = B.fsx[fo] + (PX - nx) * gF; B.ty0[j] = B.fsy[fo] + (PY - ny) * gF;
    proj(T.x1[j], T.y1[j], T.z1[j]); B.tx1[j] = B.fsx[fo] + (PX - nx) * gF; B.ty1[j] = B.fsy[fo] + (PY - ny) * gF; B.tb[j] = bandOf(PZ);
    const w = clamp(0.3 + 0.2 * Math.sqrt(T.lv[j]), TWB[0], TWB[TWB.length - 1]) * Math.sqrt(PS) * Math.min(1.5, Math.pow(Z, 0.35));
    let b = 0; while (b < TWB.length - 1 && TWB[b + 1] <= w) b++;
    B.tw[j] = b;
  }
  // each node's edits by agent, for its ring
  for (let i = 0; i < nF; i++) {
    if (!B.frr[i]) continue; let t = 0;
    for (let a = 0; a < NA; a++) { const e = F.sub[a][i]; B.fge[a][i] = e; t += e; }
    B.ftot[i] = t;
  }

  if (opts.bg) { ctx.fillStyle = P.bg; ctx.fillRect(0, 0, frame.W, frame.H); }
  ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  const all: Range = { f0: 0, f1: nF, l0: 0, l1: nL };
  const anchors = frame.anchors;
  const paint: Paint = { ctx, sc, B, P, u, zoomS: Math.sqrt(Z * Math.max(1, C.leaf)), dark: opts.dark, anchors, row: !!frame.row, AG };
  const veil = (a: number) => { ctx.fillStyle = rgba(P.bgc, a); ctx.fillRect(0, 0, frame.W, frame.H); };
  const thrA = 1 - C.folder;   // the agents' links belong to the whole picture; inside a folder the pointers say who did what
  if (anchors.length && thrA > 0.01) paintLinks(paint, all, 1, thrA);
  if (sc.R) paintRoots(paint, proj3, opts.rootGrow ?? 1, -1);
  paintTree(paint, all);
  const isF = (s: CamSpec | null | undefined): s is { kind: 'folder'; node: CNode } => s?.kind === 'folder';
  const lead = (mm: number, early: boolean) => (early ? 1 - Math.pow(1 - mm, 3) : mm * mm * mm);
  if (sc.scope === 'all') {
    if (opts.hits) {
      // a search: the trees it found stay, with their links; the rest steps back
      veil(P.sel);
      for (const ti of opts.hits) { const t = sc.trees[ti]; if (!t) continue; if (anchors.length) paintLinks(paint, t, 1.8, 1); paintTree(paint, t); }
    }
    // a tree pointed at: everything else steps back, and its links show which agents tended it
    const ti = opts.selected ?? -1;
    if (ti >= 0 && sc.trees[ti]) { veil(P.sel); const t = sc.trees[ti]; if (anchors.length) paintLinks(paint, t, 2.6, 1); paintTree(paint, t); }
  } else {
    // an open folder (two, while moving between them): the rest of the tree steps back
    const fv = (s: CamSpec | null | undefined) => (isF(s) ? 1 : 0);
    const a = (sA ? fv(sA) + (fv(sB) - fv(sA)) * lead(m, fv(sB) > fv(sA)) : fv(sB)) * P.step;
    if (a > 0.003) {
      veil(a);
      if (isF(sA) && m < 1) { ctx.globalAlpha = 1 - m; paintTree(paint, sA.node); }
      if (isF(sB) && m > 0) { ctx.globalAlpha = sA && isF(sA) ? m : 1; paintTree(paint, sB.node); }
      ctx.globalAlpha = 1;
    }
    // a root under the pointer: it alone at full strength over a veil
    if (sc.R && (opts.hoverRoot ?? -1) >= 0) { veil(P.lit * 0.7); paintRoots(paint, proj3, opts.rootGrow ?? 1, opts.hoverRoot!); }
    // a folder under the pointer: its subtree lit, with the agents' links into it; the rest a little back
    if (opts.hoverUnit) {
      veil(P.lit * (C.folder > 0.5 ? 0.6 : 1));
      if (anchors.length && thrA > 0.01) paintFolderLinks(paint, opts.hoverUnit, thrA);
      paintTree(paint, opts.hoverUnit);
    }
  }

  // hover: the file's way back down the tree to the ground
  const hov = opts.hover ?? -1;
  if (hov >= 0 && B.vis[hov]) {
    ctx.strokeStyle = rgba(P.branch, 0.9); ctx.lineWidth = 1.3 * u;
    const sp = sc.T?.par;
    ctx.beginPath(); ctx.moveTo(B.lsx[hov], B.lsy[hov]); ctx.lineTo(sp ? B.lax[hov] : B.lx[hov], sp ? B.lay[hov] : B.ly[hov]);
    // (one project) the spray's twigs back to the node
    if (sp) for (let t = L.tp![hov]; t >= 0; t = sp[t]) { ctx.moveTo(B.tx1[t], B.ty1[t]); ctx.lineTo(B.tx0[t], B.ty0[t]); }
    let p = L.par[hov]; while (p >= 0) { ctx.moveTo(B.f1x[p], B.f1y[p]); ctx.quadraticCurveTo(B.fqx[p], B.fqy[p], B.f0x[p], B.f0y[p]); p = F.par[p]; }
    ctx.stroke();
    ctx.beginPath(); ctx.arc(B.lx[hov], B.ly[hov], B.lr[hov] * 1.25 + 3.5 * u, 0, TAU); ctx.strokeStyle = rgba(P.branch, 0.85); ctx.lineWidth = 1 * u; ctx.stroke();
  }

  // the agents: a mark at the end of their links
  B.marks = [];
  if (anchors.length && opts.marks !== false && thrA > 0.01) {
    for (let a = 0; a < NA; a++) {
      ctx.globalAlpha = thrA;
      drawMark(ctx, AG[a], anchors[a][0], anchors[a][1], 22 * u, P, opts.counts ? opts.counts[a] : null, u, NA, a);
      B.marks.push({ a, x: anchors[a][0], y: anchors[a][1], r: 15 * u, al: thrA });
    }
    ctx.globalAlpha = 1;
  }

  // names, units and pointers
  B.labels = []; B.unitHits = []; B.callHits = []; B.subHits = []; B.leafHits = []; B.rootHits = []; B.cardSlot = null; B.moving = false; B.box = null;
  const lo: LabelOpts = { focus: opts.focus ?? -1, selected: opts.selected ?? -1, avoid: frame.avoid || [], big: !!opts.export, W: frame.W, H: frame.H,
    names: !!opts.names, hoverUnit: opts.hoverUnit || null, hits: opts.hits || null, title: opts.title !== false, alpha: 1, words: opts.words, AG,
    hoverLeaf: opts.hover ?? -1 };
  if (sc.scope === 'all') {
    if (opts.names) B.labels = drawForestLabels(ctx, sc, B, P, u, lo);
  } else {
    lo.alpha = clamp(1 - C.folder * 1.8, 0, 1) * (opts.labelsA ?? 1);
    if (lo.alpha > 0.01) B.unitHits = drawTreeLabels(ctx, sc, B, P, u, lo);
    if (sc.R && opts.words.root && lo.alpha > 0.01 && (opts.names !== false)) {
      B.rootHits = drawRootLabels(ctx, sc, P, u, { ...lo, avoid: [...lo.avoid, ...B.unitHits.map((h) => h.box), ...B.leafHits.map((h) => h.box)] },
        opts.hoverRoot ?? -1, opts.rootGrow ?? 1, proj3);
    }
    const layers: Array<[CNode, number]> = [];
    if (isF(sA) && m < 1) layers.push([sA.node, 1 - m]);
    if (isF(sB) && m > 0) layers.push([sB.node, sA ? m : 1]);
    for (const [n, a] of layers) {
      const cur = isF(sB) && n === sB.node;
      drawFolderOverlay(ctx, sc, B, P, u, n, smooth((a - 0.6) / 0.4), { ...lo, fileNames: !opts.export, cb: frame.cb, narrow: !!frame.narrow,
        hoverFile: cur ? opts.hoverFile ?? -1 : -1, selFile: cur ? opts.selFile ?? -1 : -1, card: cur ? opts.card ?? null : null,
        state: cur ? opts.state ?? null : null, ease: opts.ease ?? 1, hoverUnit: cur ? opts.hoverUnit ?? null : null }, cur ? B : null);
    }
  }
  return B;
}

/* ------------------------------------------------------------------ the roots */

type Proj3 = (x: number, y: number, z: number) => [number, number, number, number];
/** earth: a warm grey, quieter than the crown's wood */
const EARTH = { light: [128, 112, 96] as RGB, dark: [168, 156, 140] as RGB };
/* The roots, under the crown: thinner and fainter than its branches, the farther the fainter; a rootlet tinted at its tip by the
   agent that wrote its entry; one new since the last visit drawn in the fresh ink. `only` >= 0: that root alone, at full strength. */
function paintRoots(S: Paint, pr: Proj3, g: number, only: number) {
  const { ctx, B, P, u, sc, dark } = S, R = sc.R!;
  const ink = dark ? EARTH.dark : EARTH.light, hot = only >= 0, base = hot ? 0.95 : dark ? 0.5 : 0.55;
  if (!hot) B.rootSegs = [];
  const k = Math.sqrt(Math.max(0.5, B.k / 120));
  const tipsBy = new Map<number, Path2D>(); const fresh = new Path2D(); let anyFresh = false;
  for (const s of R.segs) {
    if (hot && s.root !== only) continue;
    const f = s.d1 > s.d0 ? clamp((g * 1.02 - s.d0) / (s.d1 - s.d0), 0, 1) : (g >= s.d0 ? 1 : 0);
    if (f <= 0) continue;
    const [x0, y0, z0] = pr(s.from[0], s.from[1], s.from[2]);
    const [x1r, y1r] = pr(s.to[0], s.to[1], s.to[2]);
    const x1 = x0 + (x1r - x0) * f, y1 = y0 + (y1r - y0) * f;
    const A = hot ? 1 : z0 < -0.28 ? 0.55 : z0 < 0.3 ? 0.8 : 1;
    if (!s.tip) {
      if (!hot) B.rootSegs.push({ root: s.root, x0, y0, x1, y1 });
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
      ctx.lineWidth = clamp(0.35 + 0.2 * Math.sqrt(s.w), 0.45, 2.4) * u * k;
      ctx.strokeStyle = rgba(hot ? P.branch : ink, base * A * (hot ? 0.75 : 0.9)); ctx.stroke();
      continue;
    }
    // a rootlet: hairline; its last part in its agent's colour, faint
    const mx = x0 + (x1 - x0) * 0.55, my = y0 + (y1 - y0) * 0.55;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(s.a >= 0 ? mx : x1, s.a >= 0 ? my : y1);
    ctx.lineWidth = 0.5 * u * k; ctx.strokeStyle = rgba(hot ? P.branch : ink, base * A * (hot ? 0.6 : 0.7)); ctx.stroke();
    if (s.a >= 0) { let p = tipsBy.get(s.a); if (!p) tipsBy.set(s.a, p = new Path2D()); p.moveTo(mx, my); p.lineTo(x1, y1); }
    if (s.fresh) { fresh.moveTo(x0, y0); fresh.lineTo(x1, y1); anyFresh = true; }
  }
  for (const [a, p] of tipsBy) { ctx.lineWidth = 0.9 * u * k; ctx.strokeStyle = rgba(P.gcol[a] ?? ink, hot ? 0.85 : 0.5); ctx.stroke(p); }
  // new since the last visit: drawn in the fresh ink, a little stronger, as a new leaf's fine outline is
  if (anyFresh) { ctx.lineWidth = 0.6 * u * k; ctx.strokeStyle = rgba(P.fresh, P.freshA * (hot ? 0.9 : 0.6)); ctx.stroke(fresh); }
}
/* each root's name and count at its end, on its outer side; the taproot's under it. Never over another name: a label that would
   be is moved a line up or down. */
/** The foot of the picture on the page: the canvas fades out over its last 18 px (project-page.css, `.cnp-c`'s mask), so
 *  a root's name keeps its whole box above that. */
export const ROOT_FOOT = 20;

/** Where a root's name goes (the y of its middle): the first of its spots, nearest first, whose box is clear of the names
 *  already placed AND above `floor` (the picture's foot). With none clear, the lowest spot above the foot, lifted a line
 *  at a time until it is clear (at most six lines: then it stays there). Never under the foot: a name pushed up after
 *  it was tested used to land on its neighbour, and one left at the foot faded with the picture. */
export function rootLabelY(ay: number, fs: number, boxAt: (y: number) => Box, placed: Box[], floor: number): number {
  const fits = (y: number) => boxAt(y)[3] <= floor;
  const tries = [0, 1.25, -1.25, 2.5, -2.5, 3.75, -3.75].map((q) => ay + q * fs);
  const clear = tries.find((y) => fits(y) && !hits(boxAt(y), placed));
  if (clear !== undefined) return clear;
  let y = fits(ay) ? ay : ay - (boxAt(ay)[3] - floor);
  for (let k = 0; k < 6 && hits(boxAt(y), placed); k++) y -= 1.25 * fs;
  return y;
}

function drawRootLabels(ctx: CanvasRenderingContext2D, sc: Scene, P: Pal, uu: number, o: LabelOpts, hover: number, g: number, pr: Proj3) {
  const u = Math.max(uu, 0.9), R = sc.R!, out: Array<{ root: number; key: string; box: Box }> = [], placed = o.avoid.slice();
  if (g < 0.6) return out;
  const al = o.alpha * smooth((g - 0.6) / 0.4);
  const fs = 12 * u, [fx, fy] = pr(0, 0, 0);
  // the nearest first, so a far one gives way
  const ends = R.ends.map((e, i) => { const [x, y, z] = pr(e.at[0], e.at[1], e.at[2]); return { e, i, x, y, z }; }).sort((a, b) => b.z - a.z);
  for (const { e, x, y, z } of ends) {
    const root = e.root;
    const [name, n] = o.words.root!(e.key, e.count);
    const hov = root === hover;
    ctx.font = FONT(hov ? 500 : 400, fs); const nw = ctx.measureText(name).width;
    ctx.font = FONT(400, fs); const cw = n ? ctx.measureText(n).width + 4 * u : 0;
    const tw = nw + cw;
    let dx = x - fx, dy = y - fy; const d = Math.hypot(dx, dy) || 1; dx /= d; dy /= d;
    // beside its end on its outer side (the taproot: under it); a root seen end on, under its end
    // (a root seen end on starts its name clear of the trunk)
    const side = e.tap ? 0 : x >= fx ? 1 : -1;
    const ax = side === 0 ? x : side > 0 ? Math.max(x, fx + 6 * u) + 7 * u : Math.min(x, fx - 6 * u) - 7 * u;
    const ay = side === 0 ? y + 11 * u : y + Math.max(0, dy) * 4 * u;
    const box0 = (yy: number): Box => {
      const x0 = side === 0 ? ax - tw / 2 : side > 0 ? ax : ax - tw;
      return [x0 - 3 * u, yy - fs * 0.72, x0 + tw + 3 * u, yy + fs * 0.72];
    };
    // on the page the picture's foot fades out (ROOT_FOOT); a saved image has no fade and keeps its own edge
    const yy = rootLabelY(ay, fs, box0, placed, o.H - (o.big ? 2 : ROOT_FOOT));
    const box = box0(yy); placed.push(box);
    const x0 = box[0] + 3 * u;
    ctx.textBaseline = 'middle'; ctx.font = FONT(hov ? 500 : 400, fs);
    label(ctx, name, x0, yy, P, hov ? P.text : z < -0.2 ? P.muted : P.text2, al, u, 'left');
    if (n) { ctx.font = FONT(400, fs); label(ctx, n, x0 + nw + 4 * u, yy, P, P.muted, al, u, 'left'); }
    out.push({ root, key: e.key, box });
  }
  return out;
}

function threadPath(ctx: CanvasRenderingContext2D, ax: number, ay: number, lx: number, ly: number, u: number, clear = 0) {
  const dx = lx - ax, dy = ly - ay, dist = Math.hypot(dx, dy) || 1, ux = dx / dist, uy = dy / dist;
  // a mark on the arch has its count under it: its links leave from beside or below the count, never through it
  let t = 16 * u;
  if (clear && uy > 0) t = Math.max(t, Math.min(Math.abs(ux) > 1e-3 ? 15 * u / Math.abs(ux) : Infinity, clear * u / uy));
  const sx = ax + ux * t, sy = ay + uy * t;
  ctx.moveTo(sx, sy); ctx.quadraticCurveTo((sx + lx) / 2, (sy + ly) / 2 + Math.abs(dx) * 0.14, lx, ly);
}
/* in a row above the picture, every mark's links go down */
const markClear = (slot: number, row: boolean, nA: number) => (row || SLOT_ANG[slot] % 180 ? (nA > 2 ? 36 : 31) : 0);
/* The agents' links: one from each agent to each folder it worked in, as heavy as its edits there. In one project a link lands on
   the main folder that holds the files; in the forest, on each tree's main folders. Deeper folders' links are fainter. */
function paintLinks(S: Paint, rg: Range, boost: number, mult = 1) {
  const { ctx, B, P, u, anchors, sc, AG } = S;
  const F = sc.F, nF = sc.nF, forest = sc.scope === 'all', NA = AG.length;
  const buckets = new Map<number, number[]>();
  let wmax = 1; for (let a = 0; a < NA; a++) for (let i = 0; i < nF; i++) if (B.lw[a][i] > wmax) wmax = B.lw[a][i];   // the heaviest link sets the scale
  for (let a = 0; a < NA; a++) {
    const [ax, ay] = anchors[a], col = P.agent[a], clr = markClear(AG[a].slot, S.row, NA), thin = AG[a].neutral ? 2 : LB.length - 1;
    buckets.clear();
    for (let i = rg.f0; i < rg.f1; i++) {
      const w = B.lw[a][i]; if (!w) continue;
      const f = Math.sqrt(w / wmax);
      const b = Math.min(thin, Math.floor(f * LB.length * (forest ? 0.75 : 1)));
      const dc = forest ? 0 : Math.min(3, Math.max(0, F.depth[i] - 1));
      const k = b * 4 + dc; let l = buckets.get(k); if (!l) buckets.set(k, l = []); l.push(i);
    }
    for (const [k, list] of buckets) {
      const b = k >> 2, dc = k & 3;
      ctx.beginPath();
      for (const i of list) threadPath(ctx, ax, ay, B.fsx[i], B.fsy[i], u, clr);
      const al = P.link[a] * (0.28 + 0.72 * b / (LB.length - 1)) * [1, 0.88, 0.76, 0.66][dc] * (forest ? 0.5 : 1);
      ctx.lineWidth = LB[b] * u * (forest ? 0.8 : 1); ctx.strokeStyle = rgba(col, Math.min(0.85, al * boost) * mult); ctx.stroke();
    }
  }
}
/* a folder under the pointer: one link from each agent that worked in it, as heavy as its edits under it */
function paintFolderLinks(S: Paint, n: CNode, mult: number) {
  const { ctx, B, P, u, anchors, sc, AG } = S, i = n.idx, ed = sc.F.sub, NA = AG.length;
  const ri = sc.trees[n.proj].root.idx; let top = 1; for (let a = 0; a < NA; a++) top = Math.max(top, ed[a][ri]);
  for (let a = 0; a < NA; a++) {
    const w = ed[a][i]; if (!w) continue;
    const f = Math.sqrt(w / top);
    ctx.beginPath(); threadPath(ctx, anchors[a][0], anchors[a][1], B.fsx[i], B.fsy[i], u, markClear(AG[a].slot, S.row, NA));
    ctx.lineWidth = (0.8 + 3.2 * f) * u; ctx.strokeStyle = rgba(P.agent[a], Math.min(0.85, 0.45 + 0.5 * f) * mult); ctx.stroke();
  }
}
/* folder nodes in a range and band: a disc of the background, and a ring split between the agents by their share of the edits under it */
function paintNodes(S: Paint, rg: Range, band: number, A: number) {
  const { ctx, B, P, u } = S, NA = S.AG.length;
  ctx.beginPath(); let any = false;
  for (let i = rg.f0; i < rg.f1; i++) {
    const r = B.frr[i]; if (!r || B.fb[i] !== band) continue;
    const rr = r + RB[B.frb[i]] * u * 0.5 + 0.6 * u; ctx.moveTo(B.fsx[i] + rr, B.fsy[i]); ctx.arc(B.fsx[i], B.fsy[i], rr, 0, TAU); any = true;
  }
  if (!any) return;
  ctx.fillStyle = rgba(P.bgc, 1); ctx.fill();
  ctx.lineCap = 'butt';
  // split by agent, in slot order, a fine gap between the parts
  const paths: Path2D[] = [];
  for (let g = 0; g < NA; g++) {
    paths.length = 0; const ge = B.fge[g];
    for (let i = rg.f0; i < rg.f1; i++) {
      const r = B.frr[i]; if (!r || B.fb[i] !== band) continue;
      const tot = B.ftot[i], mine = ge[i]; if (!tot || !mine) continue;
      let before = 0; for (let h = 0; h < g; h++) before += B.fge[h][i];
      const sw = mine / tot * TAU, gp = mine < tot ? Math.min(0.5, sw * 0.4, 1.6 * u / r) : 0;
      const a0 = -Math.PI / 2 + before / tot * TAU + gp / 2, a1 = a0 + sw - gp;
      const path = paths[B.frb[i]] || (paths[B.frb[i]] = new Path2D());
      path.moveTo(B.fsx[i] + r * Math.cos(a0), B.fsy[i] + r * Math.sin(a0)); path.arc(B.fsx[i], B.fsy[i], r, a0, a1);
    }
    for (let rb = 0; rb < RB.length; rb++) if (paths[rb]) { ctx.lineWidth = RB[rb] * u; ctx.strokeStyle = rgba(P.gcol[g], A); ctx.stroke(paths[rb]); }
  }
  ctx.lineCap = 'round';
  // the hub: where the branches meet, so a node never reads as a file
  ctx.beginPath();
  for (let i = rg.f0; i < rg.f1; i++) {
    const r = B.frr[i]; if (!r || B.fb[i] !== band) continue;
    const pr = Math.max(0.9 * u, r * 0.26); ctx.moveTo(B.fsx[i] + pr, B.fsy[i]); ctx.arc(B.fsx[i], B.fsy[i], pr, 0, TAU);
  }
  ctx.fillStyle = rgba(P.branch, 0.9 * A); ctx.fill();
}
/* leaves (`ix`: their indices, in order, all shown): one agent = a dot in its colour; several = a ring split between them */
function paintLeaves(S: Paint, ix: Int32Array, A: number, k = 1) {
  if (S.sc.L.dx) return paintLeafShapes(S, ix, A, k);
  const { ctx, B, P, u, zoomS } = S, NG = S.AG.length;
  {
    // the folder's own files (no agent): quiet, under the agents' work
    ctx.beginPath(); let any = false;
    for (let j = 0; j < ix.length; j++) {
      const i = ix[j];
      if (B.lmask[i] !== 0) continue;
      const r = B.lr[i] * k * GROUND_K; ctx.moveTo(B.lx[i] + r, B.ly[i]); ctx.arc(B.lx[i], B.ly[i], r, 0, TAU); any = true;
    }
    if (any) { ctx.fillStyle = rgba(P.ground, P.groundA * A); ctx.fill(); }
  }
  for (let g = 0; g < NG; g++) {
    ctx.beginPath(); let any = false;
    for (let j = 0; j < ix.length; j++) {
      const i = ix[j];
      if (B.lmask[i] !== (1 << g)) continue;
      const r = B.lr[i] * k; ctx.moveTo(B.lx[i] + r, B.ly[i]); ctx.arc(B.lx[i], B.ly[i], r, 0, TAU); any = true;
    }
    if (any) { ctx.fillStyle = rgba(P.gcol[g], P.gleafA[g] * A); ctx.fill(); }
  }
  ctx.beginPath(); let anyS = false;
  for (let j = 0; j < ix.length; j++) {
      const i = ix[j];
    const m = B.lmask[i]; if (!(m & (m - 1))) continue;
    const r = B.lr[i] * k * 1.25 + 0.6 * u; ctx.moveTo(B.lx[i] + r, B.ly[i]); ctx.arc(B.lx[i], B.ly[i], r, 0, TAU); anyS = true;
  }
  if (!anyS) return;
  ctx.fillStyle = P.bg; ctx.fill();
  for (let g = 0; g < NG; g++) {
    ctx.beginPath();
    for (let j = 0; j < ix.length; j++) {
      const i = ix[j];
      const m = B.lmask[i]; if (!(m & (m - 1)) || !((m >> g) & 1)) continue;
      let tot = 0, before = 0; for (let h = 0; h < NG; h++) if ((m >> h) & 1) { if (h < g) before += B.led[h][i]; tot += B.led[h][i]; }
      const a0 = -Math.PI / 2 + before / tot * TAU, a1 = a0 + B.led[g][i] / tot * TAU;
      const r = B.lr[i] * k * 1.25; ctx.moveTo(B.lx[i] + r * Math.cos(a0), B.ly[i] + r * Math.sin(a0)); ctx.arc(B.lx[i], B.ly[i], r, a0, a1);
    }
    ctx.lineWidth = P.ring * u * Math.min(1.4, zoomS); ctx.strokeStyle = rgba(P.gcol[g], A); ctx.stroke();
  }
}
/* (one project) a leaf: ovate, widest a little below its middle, pointed at the tip, lying from its stalk's end along the
   stalk's way; drawn about its middle (B.lx, B.ly), scaled by k and grown by `pad` px all round */
function leafPath(p: CanvasRenderingContext2D | Path2D, B: Buf, i: number, k: number, pad = 0) {
  const ux = B.lux[i], uy = B.luy[i], nx = -uy, ny = ux, cx = B.lx[i], cy = B.ly[i];
  const hl = B.lhl[i] * k + pad, w = (B.lhw[i] * k + pad) * 1.16;
  const X = (x: number, y: number) => cx + ux * x * hl + nx * y * w, Y = (x: number, y: number) => cy + uy * x * hl + ny * y * w;
  p.moveTo(X(-1, 0), Y(-1, 0));
  p.bezierCurveTo(X(-0.62, 1.2), Y(-0.62, 1.2), X(0.38, 1.02), Y(0.38, 1.02), X(1, 0), Y(1, 0));
  p.bezierCurveTo(X(0.38, -1.02), Y(0.38, -1.02), X(-0.62, -1.2), Y(-0.62, -1.2), X(-1, 0), Y(-1, 0));
}
/* the same outline as points, base round by one side to the tip and back by the other (for splitting it between agents) */
const LEAF_T = [0, 0.2, 0.4, 0.6, 0.8, 1];
function leafOutline(B: Buf, i: number, k: number, out: number[]) {
  out.length = 0;
  const ux = B.lux[i], uy = B.luy[i], nx = -uy, ny = ux, cx = B.lx[i], cy = B.ly[i], hl = B.lhl[i] * k, w = B.lhw[i] * k * 1.16;
  for (const side of [1, -1]) for (const t0 of LEAF_T) {
    const t = side > 0 ? t0 : 1 - t0, m = 1 - t;
    if (side < 0 && t0 === 0) continue;
    const x = m * m * m * -1 + 3 * m * m * t * -0.62 + 3 * m * t * t * 0.38 + t * t * t;
    const y = (3 * m * m * t * 1.2 + 3 * m * t * t * 1.02) * side;
    out.push(cx + ux * x * hl + nx * y * w, cy + uy * x * hl + ny * y * w);
  }
}
/* (one project) leaves (`ix`, as paintLeaves): one agent's file a leaf in its colour, with a hint of a midrib; a file
   several agents edited a leaf of the page with its edge split between them by their edits (as a dot's ring is) */
function paintLeafShapes(S: Paint, ix: Int32Array, A: number, k: number) {
  const { ctx, B, P, u, zoomS } = S, NG = S.AG.length;
  {
    // the folder's own files (no agent): a smaller stone leaf with no midrib, drawn under the agents' work
    const path = new Path2D(); let any = false;
    for (let j = 0; j < ix.length; j++) {
      const i = ix[j];
      if (B.lmask[i] !== 0) continue;
      leafPath(path, B, i, k * GROUND_K); any = true;
    }
    if (any) { ctx.fillStyle = rgba(P.ground, P.groundA * A); ctx.fill(path); }
  }
  const rib = new Path2D(); let anyRib = false;
  for (let g = 0; g < NG; g++) {
    const path = new Path2D(); let any = false;
    for (let j = 0; j < ix.length; j++) {
      const i = ix[j];
      if (B.lmask[i] !== (1 << g)) continue;
      leafPath(path, B, i, k); any = true;
      if (B.lhl[i] * k > 3.2 * u && B.lhw[i] > 1.1 * u) {
        const hl = B.lhl[i] * k; rib.moveTo(B.lx[i] - B.lux[i] * hl * 0.9, B.ly[i] - B.luy[i] * hl * 0.9); rib.lineTo(B.lx[i] + B.lux[i] * hl * 0.55, B.ly[i] + B.luy[i] * hl * 0.55); anyRib = true;
      }
    }
    if (any) { ctx.fillStyle = rgba(P.gcol[g], P.gleafA[g] * A); ctx.fill(path); }
  }
  if (anyRib) { ctx.lineWidth = 0.5 * u; ctx.strokeStyle = rgba(P.bgc, 0.42 * A); ctx.stroke(rib); }
  const several = new Path2D(); let anyS = false;
  for (let j = 0; j < ix.length; j++) {
      const i = ix[j];
    const m = B.lmask[i]; if (!(m & (m - 1))) continue;
    leafPath(several, B, i, k * 1.08, 0.5 * u); anyS = true;
  }
  if (!anyS) return;
  ctx.fillStyle = P.bg; ctx.fill(several);
  const pts: number[] = [];
  const parts = Array.from({ length: NG }, () => new Path2D());
  for (let j = 0; j < ix.length; j++) {
      const i = ix[j];
    const m = B.lmask[i]; if (!(m & (m - 1))) continue;
    leafOutline(B, i, k * 1.08, pts);
    const np = pts.length / 2, cum = [0];
    for (let q = 1; q < np; q++) cum.push(cum[q - 1] + Math.hypot(pts[2 * q] - pts[2 * q - 2], pts[2 * q + 1] - pts[2 * q - 1]));
    const len = cum[np - 1] || 1;
    let tot = 0; for (let h = 0; h < NG; h++) if ((m >> h) & 1) tot += B.led[h][i];
    let acc = 0;
    for (let g = 0; g < NG; g++) {
      if (!((m >> g) & 1)) continue;
      const a0 = acc / tot * len, a1 = (acc + B.led[g][i]) / tot * len; acc += B.led[g][i];
      const path = parts[g]; let on = false;
      for (let q = 1; q < np; q++) {
        const s0 = cum[q - 1], s1 = cum[q]; if (s1 < a0 || s0 > a1) continue;
        const f0 = s1 > s0 ? clamp((a0 - s0) / (s1 - s0), 0, 1) : 0, f1 = s1 > s0 ? clamp((a1 - s0) / (s1 - s0), 0, 1) : 1;
        const x0 = pts[2 * q - 2], y0 = pts[2 * q - 1], x1 = pts[2 * q], y1 = pts[2 * q + 1];
        if (!on) { path.moveTo(x0 + (x1 - x0) * f0, y0 + (y1 - y0) * f0); on = true; }
        path.lineTo(x0 + (x1 - x0) * f1, y0 + (y1 - y0) * f1);
      }
    }
  }
  ctx.lineWidth = P.ring * u * Math.min(1.4, zoomS);
  for (let g = 0; g < NG; g++) { ctx.strokeStyle = rgba(P.gcol[g], A); ctx.stroke(parts[g]); }
}
/* index lists reused from frame to frame (one per use, grown as needed), so a frame allocates none */
const IX: Int32Array[] = [new Int32Array(0), new Int32Array(0), new Int32Array(0), new Int32Array(0)];
const ints = (k: number, n: number, zero = false) => {
  if (IX[k].length < n) IX[k] = new Int32Array(Math.max(n, IX[k].length * 2));
  const a = IX[k].subarray(0, n); if (zero) a.fill(0); return a;
};
/* branches, twigs and leaves of a range, far to near; then what is new since the last visit, a little fresher */
function paintTree(S: Paint, rg: Range) {
  const { ctx, B, P, u, sc } = S;
  // (one project) a spray: every file's stalk from its fork to its leaf's base, and the twigs
  const T = sc.T, spray = !!T;
  // the range's shown leaves by depth band, each in order: one pass, then each band's work only on its own
  const nb = [0, 0, 0, 0], bix = ints(0, Math.max(0, rg.l1 - rg.l0));
  for (let i = rg.l0; i < rg.l1; i++) if (B.vis[i]) nb[B.lb[i] + 1]++;
  nb[2] += nb[1]; nb[3] += nb[2];
  { const at = nb.slice(); for (let i = rg.l0; i < rg.l1; i++) if (B.vis[i]) bix[at[B.lb[i]]++] = i; }
  // (one project) the range's twigs by depth band and width, each in order, the same way
  const NT = 3 * TWB.length, tb = ints(1, NT + 1, true), tix = ints(2, T ? T.n : 0);
  if (T) {
    for (let j = 0; j < T.n; j++) { const fo = T.fol[j]; if (fo >= rg.f0 && fo < rg.f1) tb[B.tb[j] * TWB.length + B.tw[j] + 1]++; }
    for (let q = 0; q < NT; q++) tb[q + 1] += tb[q];
    const at = tb.slice(); for (let j = 0; j < T.n; j++) { const fo = T.fol[j]; if (fo >= rg.f0 && fo < rg.f1) tix[at[B.tb[j] * TWB.length + B.tw[j]]++] = j; }
  }
  for (let band = 0; band < 3; band++) {
    const A = P.band[band], ix = bix.subarray(nb[band], nb[band + 1]);
    ctx.beginPath(); ctx.lineWidth = spray ? TWB[0] * u : 0.55 * u;
    for (let j = 0; j < ix.length; j++) {
      const i = ix[j];
      ctx.moveTo(B.lsx[i], B.lsy[i]); if (spray) ctx.lineTo(B.lax[i], B.lay[i]); else ctx.lineTo(B.lx[i], B.ly[i]);
    }
    ctx.strokeStyle = rgba(P.branch, spray ? P.branchA * A * SPRAY_A : P.twigA * A); ctx.stroke();
    for (let b = 0; b < WB.length; b++) {
      ctx.beginPath(); let any = false;
      for (let i = rg.f0; i < rg.f1; i++) {
        if (B.fb[i] !== band || B.fw[i] !== b) continue;
        ctx.moveTo(B.f0x[i], B.f0y[i]); ctx.quadraticCurveTo(B.fqx[i], B.fqy[i], B.f1x[i], B.f1y[i]); any = true;
      }
      if (any) { ctx.lineWidth = WB[b] * u; ctx.strokeStyle = rgba(P.branch, P.branchA * A * (0.75 + b * 0.04)); ctx.stroke(); }
    }
    // the sprays' twigs, tapering from the limb to the stalks
    if (T) for (let b = 0; b < TWB.length; b++) {
      ctx.beginPath(); let any = false;
      for (let q = tb[band * TWB.length + b], q1 = tb[band * TWB.length + b + 1]; q < q1; q++) {
        const j = tix[q]; ctx.moveTo(B.tx0[j], B.ty0[j]); ctx.lineTo(B.tx1[j], B.ty1[j]); any = true;
      }
      if (any) { ctx.lineWidth = TWB[b] * u; ctx.strokeStyle = rgba(P.branch, P.branchA * A * (SPRAY_A + 0.06 * b)); ctx.stroke(); }
    }
    paintLeaves(S, ix, A);
    paintNodes(S, rg, band, 0.55 + 0.45 * A);   // nodes carry the facts: they step back less with depth
  }
  // new since the last visit: drawn at full strength whatever the depth, with a fine bud ring around it ((one project) a
  // fine outline round the leaf)
  const fresh = sc.L.fresh, leafy = !!sc.L.dx;
  ctx.beginPath(); let any = false;
  for (let i = rg.l0; i < rg.l1; i++) {
    if (!B.vis[i] || !fresh[i]) continue;
    if (leafy) { leafPath(ctx, B, i, 1.1, 1.1 * u); any = true; continue; }
    const r = B.lr[i] * 1.25 + 2.6 * u; ctx.moveTo(B.lx[i] + r, B.ly[i]); ctx.arc(B.lx[i], B.ly[i], r, 0, TAU); any = true;
  }
  if (any) {
    ctx.lineWidth = (leafy ? 0.6 : 0.75) * u; ctx.strokeStyle = rgba(P.fresh, P.freshA * (leafy ? 0.75 : 1)); ctx.stroke();
    let n = 0; const fix = ints(3, rg.l1 - rg.l0); for (let i = rg.l0; i < rg.l1; i++) if (B.vis[i] && fresh[i] === 1) fix[n++] = i;
    paintLeaves(S, fix.subarray(0, n), 1, 1.1);
  }
}

/* digits in fixed cells, so a number does not jitter */
function tabText(ctx: CanvasRenderingContext2D, s: string, x: number, y: number, align = 'left') {
  const dw = Math.max(...[...'0123456789'].map((d) => ctx.measureText(d).width));
  const cw = (ch: string) => (ch >= '0' && ch <= '9' ? dw : ctx.measureText(ch).width);
  let w = 0; for (const ch of s) w += cw(ch);
  let px = align === 'center' ? x - w / 2 : align === 'right' ? x - w : x;
  const ta = ctx.textAlign; ctx.textAlign = 'center';
  for (const ch of s) { const c = cw(ch); ctx.fillText(ch, px + c / 2, y); px += c; }
  ctx.textAlign = ta; return w;
}
export function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}
export function drawGlyph(ctx: CanvasRenderingContext2D, ag: TreeAgent, x: number, y: number, size: number, P: Pal) {
  ctx.save();
  if (P.tile) { ctx.fillStyle = P.tile; roundRect(ctx, x - size / 2, y - size / 2, size, size, size * 0.26); ctx.fill(); }
  const g = size * (P.tile ? 0.74 : 0.9);
  if (ag.path) {
    ctx.translate(x - g / 2, y - g / 2); ctx.scale(g / 24, g / 24);
    ctx.fillStyle = P.tile ? ag.glyph : ag.ink; ctx.fill(ag.path, 'evenodd');
  } else if (ag.img && ag.img.complete && ag.img.naturalWidth) {
    ctx.drawImage(ag.img, x - g / 2, y - g / 2, g, g);
  } else if (ag.mono) {
    // the pages' tile for an agent with no mark: its two letters, quiet
    if (!P.tile) { ctx.fillStyle = rgba(ag.col[0], .16); roundRect(ctx, x - size / 2, y - size / 2, size, size, size * 0.26); ctx.fill(); }
    ctx.fillStyle = P.tile ? '#4A4A52' : P.text2; ctx.font = FONT(600, size * 0.4); ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(ag.mono, x, y + size * 0.03);
  } else {
    ctx.fillStyle = rgba(ag.col[P.tile ? 1 : 0], 1); ctx.beginPath(); ctx.arc(x, y, g * 0.32, 0, TAU); ctx.fill();
  }
  ctx.restore();
}
/* an agent's mark at the end of its links; with more than two agents each stands on a short stroke of the colour its links are drawn in */
function drawMark(ctx: CanvasRenderingContext2D, ag: TreeAgent, x: number, y: number, size: number, P: Pal, count: number | null, u: number, nA: number, a: number) {
  if (!P.tile) { ctx.fillStyle = P.bg; ctx.beginPath(); ctx.arc(x, y, size * 0.62, 0, TAU); ctx.fill(); }
  drawGlyph(ctx, ag, x, y, size, P);
  const tu = Math.max(u, 0.9), sw = nA > 2;
  if (sw) { const w = 12 * tu, h = 2 * tu; ctx.fillStyle = rgba(P.agent[a], 1); roundRect(ctx, x - w / 2, y + size / 2 + 4 * tu, w, h, h / 2); ctx.fill(); }
  if (count != null) {
    ctx.font = FONT(400, 13 * tu); ctx.textBaseline = 'top';
    ctx.fillStyle = P.text; tabText(ctx, fmtN(count), x, y + size / 2 + (sw ? 11 : 6) * tu, 'center');
  }
}

/* ------------------------------------------------------------------ names */

export const fmtN = (n: number) => Math.round(n).toLocaleString('en-US');
export function fitText(ctx: CanvasRenderingContext2D, s: string, maxW: number) {
  if (ctx.measureText(s).width <= maxW) return s;
  const ch = [...s]; let lo = 1, hi = ch.length - 1;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (ctx.measureText(ch.slice(0, m).join('') + '…').width <= maxW) lo = m; else hi = m - 1; }
  return ch.slice(0, lo).join('').replace(/[\s\-_.]+$/, '') + '…';
}
const hits = (b: Box, list: Box[]) => list.some((p) => !(b[2] < p[0] || b[0] > p[2] || b[3] < p[1] || b[1] > p[3]));
export function label(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, P: Pal, color: string, alpha: number, u: number, align: CanvasTextAlign = 'center') {
  ctx.globalAlpha = alpha; ctx.textAlign = align;
  ctx.lineWidth = 4 * u; ctx.strokeStyle = P.halo; ctx.strokeText(text, x, y);
  ctx.fillStyle = color; ctx.fillText(text, x, y); ctx.globalAlpha = 1;
}
/* one quiet line: files, then each agent's edits by its mark. Baseline 'middle' at y. Returns its width. */
function statLine(ctx: CanvasRenderingContext2D, x: number, y: number, align: string, files: number | null, ed: number[], P: Pal, u: number,
  alpha: number, fs: number, o: { words: Words; AG: TreeAgent[] }, measureOnly = false) {
  ctx.font = FONT(400, fs); ctx.textBaseline = 'middle';
  const gs = fs * 1.05, gap = 11 * u, parts: Array<{ a?: number; t: string }> = [];
  if (files != null) parts.push({ t: o.words.files(files) });
  for (let a = 0; a < o.AG.length; a++) if (ed[a]) parts.push({ a, t: fmtN(ed[a]) });
  const w = parts.reduce((s, p) => s + ctx.measureText(p.t).width + (p.a != null ? gs + 4 * u : 0), 0) + gap * (parts.length - 1);
  if (measureOnly) return w;
  let px = align === 'left' ? x : align === 'right' ? x - w : x - w / 2;
  for (const p of parts) {
    if (p.a != null) { ctx.globalAlpha = alpha; drawGlyph(ctx, o.AG[p.a], px + gs / 2, y, gs, P); ctx.globalAlpha = 1; px += gs + 4 * u; }
    label(ctx, p.t, px, y, P, P.muted, alpha, u, 'left'); px += ctx.measureText(p.t).width + gap;
  }
  return w;
}

interface LabelOpts {
  focus: number; selected: number; avoid: Box[]; big: boolean; W: number; H: number; names: boolean; hoverUnit: CNode | null;
  hits: Set<number> | null; title: boolean; alpha: number; words: Words; AG: TreeAgent[];
  /** the file under the pointer (a small project's named leaf) */
  hoverLeaf?: number;
}

/* Names are part of the picture, set quietly like the labels on a botanical plate.
   The forest: each tree's name at its foot. The largest and the busiest since the last visit always show;
   the rest as room allows, never overlapping. */
function drawForestLabels(ctx: CanvasRenderingContext2D, sc: Scene, B: Buf, P: Pal, uu: number, o: LabelOpts) {
  const u = Math.max(uu, 0.9);   // type never shrinks below a readable size on a phone
  const F = sc.F, placed = o.avoid.slice(), out: Array<{ box: Box; tree: number }> = [];
  ctx.textBaseline = 'top'; ctx.lineJoin = 'round';
  const trees = sc.trees, N = trees.length;
  const size = trees.map((t) => F.leaves[t.root.idx]);
  const bySize = [...trees.keys()].filter((i) => size[i] > 0).sort((a, b) => size[b] - size[a]);
  const byFresh = [...trees.keys()].filter((i) => trees[i].root.fresh).sort((a, b) => (trees[b].root.fresh ?? 0) - (trees[a].root.fresh ?? 0));
  const tier = new Array<number>(N).fill(2);
  bySize.slice(0, o.big ? 10 : 8).forEach((i) => { tier[i] = 1; }); byFresh.slice(0, 3).forEach((i) => { tier[i] = 1; });
  if (o.hits) trees.forEach((_, i) => { tier[i] = o.hits!.has(i) ? 1 : 3; });   // searching: only what was found is named
  for (const i of [o.focus, o.selected]) if (i >= 0) tier[i] = 0;
  const order = [...trees.keys()].sort((a, b) => tier[a] - tier[b] || size[b] - size[a]);
  // a name must not sit on the crown of a tree standing in front of its own
  const discs = trees.map((t) => { const i = t.root.idx; return [B.fsx[i], B.fsy[i], (t.root.R ?? 0.4) * B.k * 0.98, B.f0z[i]]; });
  const hidden = (b: Box, ti: number) => discs.some((d, j) => j !== ti && d[3] > discs[ti][3] &&
    Math.hypot(clamp(d[0], b[0], b[2]) - d[0], clamp(d[1], b[1], b[3]) - d[1]) < d[2]);
  let quiet = 0; const QUIET = o.big ? 14 : 9;
  for (const ti of order) {
    const t = trees[ti], ri = t.root.idx, tr = tier[ti];
    if (tr === 3 || (tr === 2 && quiet >= QUIET)) break;
    const fs = (tr === 0 ? 13 : tr === 1 ? 12 : 11) * u;
    ctx.font = FONT(tr === 2 ? 400 : 500, fs);
    const text = fitText(ctx, t.p.name, (tr === 2 ? 104 : 150) * u), w = ctx.measureText(text).width;
    let story: string | null = null, sw = 0;
    const tended = t.root.tended ?? [];
    if (tr === 0) { ctx.font = FONT(400, 11.5 * u); story = o.words.story(t); sw = ctx.measureText(story).width + (tended.filter(Boolean).length * 17 + 6) * u; ctx.font = FONT(500, fs); }
    const z = B.f0z[ri];
    // at the foot; if that is taken, above the crown
    const foot: [number, number] = [B.f0x[ri], B.f0y[ri] + 5 * u];
    const crown = B.proj(F.lx[ri], F.ly[ri], F.lz[ri]); const above: [number, number] = [crown[0], crown[1] - fs * 1.3];
    let at: [number, number] | null = null, box: Box | null = null;
    for (const [x, y] of tr <= 1 ? [foot, above] : [foot]) {
      const pad = tr === 2 ? 9 * u : 5 * u, half = Math.max(w, sw) / 2 + pad, h = fs * 1.2 + (story ? 17 * u : 0);
      const b: Box = [x - half, y - 2 * u, x + half, y + h];
      if (b[2] < 0 || b[0] > o.W || b[3] < 0 || b[1] > o.H) continue;
      if (!hits(b, placed) && (tr === 0 || !hidden(b, ti))) { at = [x, y]; box = b; break; }
    }
    if (!at && tr === 1) {   // the largest and the busiest always show: at the foot if nothing else is there
      const b: Box = [foot[0] - w / 2 - 5 * u, foot[1] - 2 * u, foot[0] + w / 2 + 5 * u, foot[1] + fs * 1.2];
      if (!hits(b, placed)) { at = foot; box = b; }
    }
    if (!at) { if (tr > 0) continue; at = foot; box = [foot[0] - w / 2, foot[1], foot[0] + w / 2, foot[1] + fs * 1.2]; }
    placed.push(box!); out.push({ box: box!, tree: ti }); if (tr === 2) quiet++;
    const color = tr === 0 ? P.text : tr === 1 ? P.text2 : P.muted;
    const depthA = (tr === 0 ? 1 : z < -0.3 ? 0.62 : z < 0.1 ? 0.82 : 1) * (o.selected >= 0 && ti !== o.selected ? 0.45 : 1);
    ctx.textBaseline = 'top';
    label(ctx, text, at[0], at[1], P, color, depthA * o.alpha, u);
    if (story) {
      ctx.font = FONT(400, 11.5 * u);
      const y = at[1] + fs * 1.25, x0 = at[0] - sw / 2;
      label(ctx, story, x0, y, P, P.muted, o.alpha, u, 'left');
      let mx = x0 + ctx.measureText(story).width + 12 * u;
      ctx.globalAlpha = o.alpha;
      for (let a = 0; a < o.AG.length; a++) if (tended[a]) { drawGlyph(ctx, o.AG[a], mx + 6 * u, y + 6.5 * u, 13 * u, P); mx += 17 * u; }
      ctx.globalAlpha = 1;
    }
  }
  return out;
}

/* One project: the name is the title at the foot (not when the page already names it), and its main folders are units named at their
   florets, each with a ring that says which agent did most of it. A folder under the pointer gets one quiet line: its files, and each
   agent's edits. */
function drawTreeLabels(ctx: CanvasRenderingContext2D, sc: Scene, B: Buf, P: Pal, uu: number, o: LabelOpts) {
  const u = Math.max(uu, 0.9), placed = o.avoid.slice(), out: Array<{ node: CNode; box: Box }> = [];
  ctx.lineJoin = 'round';
  const t = sc.trees[0]; if (!t) return out;
  const ri = t.root.idx;
  if (o.names && o.title) {
    const fs = (o.big ? 22 : 19) * u;
    ctx.font = FONT(500, fs); if ('letterSpacing' in ctx) (ctx as { letterSpacing: string }).letterSpacing = `${-0.012 * fs}px`;
    ctx.textBaseline = 'top';
    const name = fitText(ctx, t.p.name, 300 * u), w = ctx.measureText(name).width;
    const x = B.f0x[ri], y = B.f0y[ri] + 14 * u;
    label(ctx, name, x, y, P, P.text, o.alpha, u);
    if ('letterSpacing' in ctx) (ctx as { letterSpacing: string }).letterSpacing = '0px';
    placed.push([x - w / 2 - 6 * u, y - 4 * u, x + w / 2 + 6 * u, y + fs * 1.2]);
  }
  if (!o.names) return out;
  const fs = (o.big ? 12.5 : 12) * u;
  const units = treeUnits(sc).slice();
  // the folder under the pointer is named too, whichever it is
  if (o.hoverUnit && !units.some((un) => un.node === o.hoverUnit)) units.unshift({ node: o.hoverUnit, name: o.hoverUnit.name, big: true });
  let n = 0; let story: { x: number; y: number; align: string; k: CNode; al: number; box: Box } | null = null;
  const items: Array<{ k: CNode; x: number; y: number; tx: number; z: number; right: boolean; text: string; al: number; hov: boolean; box: Box }> = [];
  for (const un of units) {
    const k = un.node, hov = o.hoverUnit === k;
    if (!hov && (!un.big || n >= 12)) continue;
    const x = B.fsx[k.idx], z = B.fz[k.idx], r = Math.max(B.frr[k.idx], 2 * u) + RB[B.frb[k.idx]] * u * 0.5;
    const y = B.fsy[k.idx];
    if (z < -0.45 && !hov) continue;
    ctx.font = FONT(hov ? 500 : 400, fs);
    const text = fitText(ctx, un.name, 140 * u), tw = ctx.measureText(text).width;
    // the name beside its node, on the outer side
    const right = x >= B.cx, tx = right ? x + r + 6 * u : x - r - 6 * u;
    const at = (d: number): Box => (right ? [x - r - 2 * u, y + d - fs * 0.7, tx + tw + 4 * u, y + d + fs * 0.7] : [tx - tw - 4 * u, y + d - fs * 0.7, x + r + 2 * u, y + d + fs * 0.7]);
    if (!hov && ((Math.min(tx, tx - tw) < 6 && !right) || (right && tx + tw > o.W - 6))) continue;   // a name that would run off the edge waits for the tree to turn
    let d = [0, -0.9, 0.9].map((q) => q * fs).find((dd) => !hits(at(dd), placed));
    if (d === undefined) { if (!hov) continue; d = 0; }
    const box = at(d); placed.push(box); if (!hov) n++;
    const al = o.alpha * (o.hoverUnit && !hov ? 0.55 : 1);
    items.push({ k, x, y: y + d, tx, z, right, text, al, hov, box });
    if (hov) {
      const sy = y + d + fs * 1.35, sw = statLine(ctx, 0, 0, 'left', k.leaves, k.ed, P, u, 0, fs * 0.92, o, true);
      story = { x: tx, y: sy, align: right ? 'left' : 'right', k, al, box: right ? [tx - 2 * u, sy - fs * 0.7, tx + sw + 4 * u, sy + fs * 0.7] : [tx - sw - 4 * u, sy - fs * 0.7, tx + 2 * u, sy + fs * 0.7] };
    }
  }
  // the folder under the pointer: one quiet line under its name; a name it would cover gives way
  for (const it of items) {
    if (story && !it.hov && hits(it.box, [story.box])) continue;
    const { k, tx, y, z, right, text, al, hov } = it;
    ctx.textBaseline = 'middle'; ctx.font = FONT(hov ? 500 : 400, fs);
    label(ctx, text, tx, y, P, hov ? P.text : z < -0.1 ? P.muted : P.text2, al, u, right ? 'left' : 'right');
    out.push({ node: k, box: it.box });
  }
  const st = story as { x: number; y: number; align: string; k: CNode; al: number; box: Box } | null;
  if (st) statLine(ctx, st.x, st.y, st.align, st.k.leaves, st.k.ed, P, u, st.al, fs * 0.92, o);
  if (!o.big && sc.nL <= NAMED_LEAVES) B.leafHits = drawLeafNames(ctx, sc, B, P, u, o, [...placed, ...items.map((it) => it.box), ...(st ? [st.box] : [])]);
  return out;
}

/** A project this small has its file names beside their leaves, so the picture reads on its own (each name opens its file).
 *  Past this many files the names would crowd the crown: its folders are named instead, and a folder opened names its files. */
export const NAMED_LEAVES = 12;

/* each file's name beside its leaf, on the outer side, a little above or below when that is taken; one that finds no room
   (or would run off the edge) waits for the tree to turn */
function drawLeafNames(ctx: CanvasRenderingContext2D, sc: Scene, B: Buf, P: Pal, u: number, o: LabelOpts, taken: Box[]) {
  const out: Array<{ i: number; box: Box }> = [], placed = taken.slice(), fs = 11.5 * u;
  const order = [...Array(sc.nL).keys()].filter((i) => B.vis[i] && B.lr[i] > 0.5).sort((a, b) => B.lz[b] - B.lz[a]);   // nearest first
  ctx.textBaseline = 'middle';
  for (const i of order) {
    const f = sc.L.file[i], hov = o.hoverLeaf === i;
    ctx.font = FONT(hov ? 500 : 400, fs);
    const text = fitText(ctx, f.path.slice(f.path.lastIndexOf('/') + 1), 150 * u), tw = ctx.measureText(text).width;
    const x = B.lx[i], y = B.ly[i], r = B.lr[i] * 1.2 + 4 * u, right = x >= B.cx, tx = right ? x + r : x - r;
    const at = (d: number): Box => (right ? [tx - 2 * u, y + d - fs * 0.65, tx + tw + 4 * u, y + d + fs * 0.65] : [tx - tw - 4 * u, y + d - fs * 0.65, tx + 2 * u, y + d + fs * 0.65]);
    if ((right && tx + tw > o.W - 8) || (!right && tx - tw < 8)) continue;
    const d = [0, -1, 1].map((q) => q * fs).find((dd) => !hits(at(dd), placed));
    if (d === undefined && !hov) continue;
    const box = at(d ?? 0); placed.push(box);
    const al = o.alpha * (hov ? 1 : B.lz[i] < -0.3 ? 0.62 : 0.88) * (o.hoverUnit ? 0.55 : 1);
    label(ctx, text, tx, y + (d ?? 0), P, hov ? P.text : P.text2, al, u, right ? 'left' : 'right');
    out.push({ i, box });
  }
  return out;
}

const crosses = (ax: number, ay: number, bx: number, by: number, cx: number, cy: number, dx: number, dy: number) => {
  const o = (px: number, py: number, qx: number, qy: number, rx: number, ry: number) => Math.sign((qx - px) * (ry - py) - (qy - py) * (rx - px));
  return o(ax, ay, bx, by, cx, cy) * o(ax, ay, bx, by, dx, dy) < 0 && o(cx, cy, dx, dy, ax, ay) * o(cx, cy, dx, dy, bx, by) < 0;
};
interface OverlayOpts extends LabelOpts {
  fileNames: boolean; cb: Frame['cb']; narrow: boolean; hoverFile: number; selFile: number;
  card: { i: number; w: number; h: number; hy: number } | null; state: Map<number, { y: number; s: number }> | null; ease: number;
}
/* An open folder, set like a plate: its subfolders named at their own clusters, each with its ring; its most edited files carry pointers,
   a fine leader from the dot to a label in a column either side, sorted so the leaders do not cross, the labels never overlapping.
   A label is the file's name, then each agent's mark with its edits. In an exported image there are no file names: the marks and counts stay. */
function drawFolderOverlay(ctx: CanvasRenderingContext2D, sc: Scene, B: Buf, P: Pal, uu: number, n: CNode, A: number, o: OverlayOpts, out: Buf | null) {
  const u = Math.max(uu, 0.9), AG = o.AG, NA = AG.length;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, any = 0;
  for (let i = n.l0; i < n.l1; i++) {
    if (!B.vis[i]) continue; any++; const r = B.lr[i] * 1.3;
    if (B.lx[i] - r < x0) x0 = B.lx[i] - r; if (B.lx[i] + r > x1) x1 = B.lx[i] + r; if (B.ly[i] - r < y0) y0 = B.ly[i] - r; if (B.ly[i] + r > y1) y1 = B.ly[i] + r;
  }
  if (!any || A <= 0.01) return;
  const cx = (x0 + x1) / 2;
  const o2 = out ?? ({ callHits: [], subHits: [], cardSlot: null, moving: false, box: null } as unknown as Buf);
  o2.box = [x0, y0, x1, y1];
  ctx.lineJoin = 'round'; ctx.textBaseline = 'middle';
  const fs = (o.big ? 13 : 12) * u, gs = fs * 0.98;
  const placed: Box[] = o.avoid.slice();   // the host's controls and corner
  const edOf = (i: number) => AG.map((_, a) => Math.round(B.led[a][i]));
  const marksW = (ed: number[], more = 0) => {
    ctx.font = FONT(400, fs * 0.95); let w = 0; for (let a = 0; a < NA; a++) if (ed[a]) w += gs + 3 * u + ctx.measureText(fmtN(ed[a])).width + 9 * u;
    if (more) w += ctx.measureText('+' + more).width + 9 * u; return Math.max(0, w - 9 * u);
  };
  const drawMarks = (ed: number[], x: number, y: number, al: number, more = 0) => {
    ctx.font = FONT(400, fs * 0.95);
    for (let a = 0; a < NA; a++) {
      if (!ed[a]) continue; ctx.globalAlpha = al; drawGlyph(ctx, AG[a], x + gs / 2, y, gs, P); ctx.globalAlpha = 1; x += gs + 3 * u;
      label(ctx, fmtN(ed[a]), x, y, P, P.muted, al, u, 'left'); x += ctx.measureText(fmtN(ed[a])).width + 9 * u;
    }
    if (more) label(ctx, '+' + more, x, y, P, P.muted, al, u, 'left');
  };
  // where room is short (a phone): past four agents, the three that did most and +n
  const trimEd = (ed: number[], max: number): [number[], number] => {
    const who = ed.map((e, a) => [e, a]).filter((x) => x[0]); if (who.length <= max) return [ed, 0];
    const keep = new Set(who.sort((x, y) => y[0] - x[0] || x[1] - y[1]).slice(0, max - 1).map((x) => x[1])); return [ed.map((e, a) => (keep.has(a) ? e : 0)), who.length - keep.size];
  };
  const isOwn = (i: number) => i >= n.l0 && i < n.o1 && !!B.vis[i];
  const ringAt = (i: number, a: number) => { ctx.beginPath(); ctx.arc(B.lx[i], B.ly[i], B.lr[i] * 1.25 + 3.5 * u, 0, TAU); ctx.strokeStyle = rgba(P.branch, 0.85 * a); ctx.lineWidth = 1 * u; ctx.stroke(); };

  // pointers: in two columns either side of the cluster
  const selI = isOwn(o.selFile) ? o.selFile : -1, hovI = isOwn(o.hoverFile) ? o.hoverFile : -1;
  let ids: number[] = [];
  if (!o.narrow && o.cb) {
    const cb = o.cb;
    const rowH = Math.round(fs * 1.8), cap = Math.max(1, Math.floor((cb.bottom - cb.top) / rowH));
    const cardRows = o.card && selI >= 0 ? Math.ceil(o.card.h / rowH) : 0;
    ids = labelledOf(sc, n).filter((i) => B.vis[i]).slice(0, Math.max(0, Math.min(12, cap * 2 - cardRows)));
    if (selI >= 0 && !ids.includes(selI)) ids.push(selI);
    type Item = { i: number; x: number; y: number; name: string; ed: number[]; w: number; h: number; card: boolean; ty: number };
    const items: Item[] = ids.map((i) => {
      const card = !!(o.card && i === selI), f = sc.L.file[i];
      ctx.font = FONT(i === selI || i === hovI ? 500 : 400, fs);
      const name = o.fileNames ? fitText(ctx, f.path.slice(f.path.lastIndexOf('/') + 1), 170 * u) : '';
      const ed = edOf(i), nw = name ? ctx.measureText(name).width + 10 * u : 0;
      return { i, x: B.lx[i], y: B.ly[i], name, ed, w: card ? o.card!.w : nw + marksW(ed), h: card ? o.card!.h + 8 * u : rowH, card, ty: 0 };
    });
    const sides: Item[][] = [[], []];
    for (const it of items) sides[it.x < cx ? 0 : 1].push(it);
    const move = (from: number, to: number) => { sides[from].sort((p, q) => (from === 0 ? q.x - p.x : p.x - q.x)); sides[to].push(sides[from].shift()!); };
    while (sides[0].length > sides[1].length + 2) move(0, 1);
    while (sides[1].length > sides[0].length + 2) move(1, 0);
    const gap = 34 * u;
    const wMax = (s: number) => Math.max(0, ...sides[s].map((it) => it.w));
    const colX = [Math.max(x0 - gap, cb.left + wMax(0)), Math.min(x1 + gap, cb.right - wMax(1))];
    for (let s = 0; s < 2; s++) {
      const list = sides[s]; if (!list.length) continue;
      const col = colX[s], dir = s ? 1 : -1, kx = col - dir * 14 * u;
      const anchorY = (it: Item) => (it.card ? o.card!.hy : it.h / 2);
      list.sort((p, q) => p.y - q.y);
      // each label as near its dot's height as it can be; none overlapping; inside the room the page leaves (on the left, below a
      // host's corner when the column would run under it)
      let y = cb.top;
      if (!s && cb.corner && col - wMax(0) - 6 * u < cb.corner[0]) y = Math.max(y, cb.corner[1] + 4 * u);
      for (const it of list) { it.ty = Math.max(it.y - anchorY(it), y); y = it.ty + it.h; }
      if (y > cb.bottom) { let lim = cb.bottom; for (let j = list.length - 1; j >= 0; j--) { list[j].ty = Math.min(list[j].ty, lim - list[j].h); lim = list[j].ty; } }
      // leaders should not cross: swap neighbours whose leaders do
      for (let pass = 0; pass < 4; pass++) for (let j = 0; j + 1 < list.length; j++) {
        const p = list[j], q = list[j + 1]; if (p.h !== q.h) continue;
        if (crosses(p.x, p.y, kx, p.ty + anchorY(p), q.x, q.y, kx, q.ty + anchorY(q))) { const t = p.ty; p.ty = q.ty; q.ty = t; list[j] = q; list[j + 1] = p; }
      }
      for (const it of list) {
        // settle gently into place rather than jump
        let ty = it.ty; const prev = o.state && o.state.get(it.i);
        if (prev && prev.s === s && o.ease < 1) { ty = prev.y + (it.ty - prev.y) * o.ease; if (Math.abs(ty - it.ty) > 0.4) o2.moving = true; }
        if (o.state) o.state.set(it.i, { y: ty, s });
        const i = it.i, sel = i === selI, hv = i === hovI, yc = ty + anchorY(it);
        const dx = kx - it.x, dy = yc - it.y, d = Math.hypot(dx, dy) || 1, st = B.lr[i] * 1.3 + 2 * u;
        ctx.beginPath(); ctx.moveTo(it.x + dx / d * st, it.y + dy / d * st); ctx.lineTo(kx, yc); ctx.lineTo(col - dir * 4 * u, yc);
        ctx.strokeStyle = rgba(P.branch, (sel || hv ? 0.85 : 0.36) * A); ctx.lineWidth = (sel || hv ? 1 : 0.7) * u; ctx.stroke();
        if (it.card) { o2.cardSlot = { x: col, y: ty, side: s }; continue; }
        let tx = s ? col : col - it.w;
        if (it.name) { ctx.font = FONT(sel || hv ? 500 : 400, fs); label(ctx, it.name, tx, yc, P, sel || hv ? P.text : P.text2, A, u, 'left'); tx += ctx.measureText(it.name).width + 10 * u; }
        drawMarks(it.ed, tx, yc, A);
        o2.callHits.push({ i, box: s ? [col - 6 * u, ty, col + it.w + 6 * u, ty + it.h] : [col - it.w - 6 * u, ty, col + 6 * u, ty + it.h] });
      }
    }
  }
  // subfolders: named beside their own nodes, on the side away from this folder's node, giving way to the pointers and to an opened file
  for (const h of o2.callHits) placed.push(h.box);
  if (o2.cardSlot && o.card) { const cs = o2.cardSlot, x = cs.side ? cs.x - 12 * u : cs.x + 12 * u - o.card.w; placed.push([x, cs.y, x + o.card.w, cs.y + o.card.h]); }
  const ncx = B.fsx[n.idx];
  const subs = o.names ? folderUnits(n).slice() : [];
  if (o.names && o.hoverUnit && o.hoverUnit !== n && !subs.some((un) => un.node === o.hoverUnit)) subs.unshift({ node: o.hoverUnit, name: o.hoverUnit.name });
  for (const un of subs) {
    const s = un.node;
    const x = B.fsx[s.idx], y = B.fsy[s.idx], r = Math.max(B.frr[s.idx], 2 * u) + RB[B.frb[s.idx]] * u * 0.5;
    const hov = o.hoverUnit === s, right = x - ncx > -2 * u;
    ctx.font = FONT(hov ? 500 : 400, fs);
    const text = fitText(ctx, un.name, 150 * u), tw = ctx.measureText(text).width;
    const tx = right ? x + r + 6 * u : x - r - 6 * u;
    const box: Box = right ? [x - r - 2 * u, y - fs * 0.7, tx + tw + 4 * u, y + fs * 0.7] : [tx - tw - 4 * u, y - fs * 0.7, x + r + 2 * u, y + fs * 0.7];
    if (!hov && hits(box, placed)) continue;
    placed.push(box);
    const al = A * (o.hoverUnit && !hov ? 0.6 : 1);
    label(ctx, text, tx, y, P, hov ? P.text : P.text2, al, u, right ? 'left' : 'right');
    o2.subHits.push({ node: s, box });
    if (hov) statLine(ctx, tx, y + fs * 1.35, right ? 'left' : 'right', s.leaves, s.ed, P, u, al, fs * 0.92, o);
  }

  // a file under the pointer without a label of its own (or the chosen one, on a phone): a short pointer beside it
  const cy = (y0 + y1) / 2;
  const temp: number[] = [];
  if (hovI >= 0 && !ids.includes(hovI)) temp.push(hovI);
  if (o.narrow && selI >= 0 && selI !== hovI) temp.push(selI);
  for (const i of temp) {
    let dx = B.lx[i] - cx, dy = B.ly[i] - cy, d = Math.hypot(dx, dy); if (d < 2) { dx = 1; dy = 0; d = 1; }
    const right = dx >= 0, lx = B.lx[i] + dx / d * 22 * u, ly = B.ly[i] + dy / d * 22 * u, st = B.lr[i] * 1.3 + 2 * u;
    ctx.beginPath(); ctx.moveTo(B.lx[i] + dx / d * st, B.ly[i] + dy / d * st); ctx.lineTo(lx, ly); ctx.lineTo(lx + (right ? 6 : -6) * u, ly);
    ctx.strokeStyle = rgba(P.branch, 0.85 * A); ctx.lineWidth = 1 * u; ctx.stroke();
    const f = sc.L.file[i], [ed, more] = o.narrow ? trimEd(edOf(i), 4) : [edOf(i), 0];
    ctx.font = FONT(500, fs);
    const name = o.fileNames ? fitText(ctx, f.path.slice(f.path.lastIndexOf('/') + 1), 170 * u) : '';
    const w = (name ? ctx.measureText(name).width + 10 * u : 0) + marksW(ed, more);
    let tx = right ? lx + 10 * u : lx - 10 * u - w;
    tx = clamp(tx, 8, (o.W || 1e4) - w - 8);
    if (name) { ctx.font = FONT(500, fs); label(ctx, name, tx, ly, P, P.text, A, u, 'left'); tx += ctx.measureText(name).width + 10 * u; }
    drawMarks(ed, tx, ly, A, more);
  }
  for (const i of [selI, hovI]) if (i >= 0) ringAt(i, A);
}
