// SPDX-License-Identifier: GPL-3.0-or-later
//
// The Tree's model and layout. The tree is the project's directory tree. The
// stem is the project; every folder is a node at the end of a branch from its
// parent's node.
//
// One project on its page is a balanced crown (layouts.ts): the heavy limbs
// over the trunk, every file a leaf at the end of its own twig.
//
// The forest (every project, `all`) keeps the prototype's rules
// (prototypes/dashboard/concepts/graph-canopy/index.html, "layout: a stable 3D
// tree per project" and "scene"): every position is a pure function of a
// path: a node lies in a direction hashed from its own path, inside the reach
// of its parent's branch, at a length set by its depth; a file lies at a point
// hashed from its own path on its folder's seed head. Nothing depends on how
// many siblings or files there are, so adding a file, a folder or a project
// never moves anything already there. Only a seed head grows with its own
// files, in steps of 8%, so a new file almost never changes it either. The
// forest plants the projects in the order they began, each on the next spot of
// a sunflower spiral.
//
// Real data has no replay (the prototype embedded opens settled), so the
// weeks are gone: everything is drawn grown.

import { layoutCrown, type Twig } from './layouts.ts';
import { layoutRoots, type RootGeo, type RootIn } from './roots.ts';

export type V = [number, number, number];

/** A file as the tree takes it. */
export interface FileIn {
  /** Relative to the project's folder, `/`-separated. */
  path: string;
  /** Edits per agent, in the tree's agent order. */
  ed: number[];
  /** Made since the last visit. */
  fresh: boolean;
  /** When it was first written (ms; absent or NaN: unknown): the order of a folder's twigs. */
  t?: number;
}

/** A project as the tree takes it. */
export interface TreeIn {
  /** The setup's id. */
  id: string;
  /** The folder's identity: what every position is hashed from, so a rename moves nothing. */
  key: string;
  name: string;
  /** When it began (ms), for the forest's order; NaN when unknown. */
  born: number;
  files: FileIn[];
  /** the memory files, drawn as the tree's roots; absent or empty: no roots */
  roots?: RootIn[];
}

export interface CFile extends FileIn {
  pos: V;
  /** (one project) where its stalk starts, the twig of its folder's spray it ends (-1: none, the stalk starts at the
   *  node), and which way the stalk points (its leaf lies along it) */
  stalk?: V; tp?: number; dir?: V;
  folder: CNode;
  proj: number;
}

export interface CNode {
  name: string;
  path: string;
  kids: CNode[];
  files: CFile[];
  leaves: number;
  depth: number;
  parent?: CNode;
  pos: V; base: V; ctrl: V; axis: V;
  head: number;
  /** (one project) which way its own files' spray faces, turned as a counterweight to its subfolders */
  face?: V;
  idx: number; proj: number;
  f0: number; f1: number; l0: number; l1: number; o1: number;
  /** Edits per agent under it. */
  ed: number[];
  /** root only */
  R?: number; top?: number; lab?: V; fresh?: number; tended?: number[];
  units?: Unit[];
  world?: { sc: Scene; c: V; r: number; dir: V };
  labelled?: { sc: Scene; list: number[] };
  uix?: { sc: Scene; map: Array<CNode | null> };
}

export interface Unit { node: CNode; name: string; big?: boolean }

export interface Tree { p: TreeIn; root: CNode; gx: number; gz: number; f0: number; f1: number; l0: number; l1: number }

export interface Scene {
  scope: 'all' | 'project';
  trees: Tree[];
  nA: number;
  F: {
    x: Float32Array; y: Float32Array; z: Float32Array; bx: Float32Array; by: Float32Array; bz: Float32Array;
    qx: Float32Array; qy: Float32Array; qz: Float32Array; par: Int32Array; leaves: Float32Array; proj: Int32Array;
    depth: Int32Array; lx: Float32Array; ly: Float32Array; lz: Float32Array; sub: Float32Array[]; node: CNode[];
  };
  L: {
    x: Float32Array; y: Float32Array; z: Float32Array; par: Int32Array; ed: Float32Array[]; proj: Int32Array;
    fresh: Uint8Array; tgt: Int32Array; file: CFile[];
    /** (one project) where each stalk starts, the way it points (its leaf lies along it), and the spray twig it ends (-1: none) */
    sx?: Float32Array; sy?: Float32Array; sz?: Float32Array; dx?: Float32Array; dy?: Float32Array; dz?: Float32Array; tp?: Int32Array;
  };
  /** (one project) the sprays' twigs: from, to, the folder, what each carries, the twig it grows from (-1: the folder's node) */
  T?: { x0: Float32Array; y0: Float32Array; z0: Float32Array; x1: Float32Array; y1: Float32Array; z1: Float32Array; fol: Int32Array;
    lv: Float32Array; par: Int32Array; n: number };
  nF: number; nL: number;
  /** how far the whole scene reaches (framing only) */
  fin: { rh: number; top: number };
  pitch: number; yaw0: number;
  treeIx: Map<string, number>;
  byPath: Map<string, CNode>;
  fileIx: Map<string, number>;
  units?: Unit[];
  uix?: { sc: Scene; map: Array<CNode | null> };
  cal?: Record<string, { corr: number; midY: number; y0: number; y1: number; mx: number; kc: number }>;
  /** (one project) the memory files as roots */
  R?: RootGeo;
}

/* ------------------------------------------------------------------ seeded helpers (lifted) */

export function hash(s: string) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
  h ^= h >>> 13; h = Math.imul(h, 0x5bd1e995); h ^= h >>> 15; return (h >>> 0) / 4294967296;
}
export const clamp = (x: number, a: number, b: number) => (x < a ? a : x > b ? b : x);
export const smooth = (x: number) => { x = clamp(x, 0, 1); return x * x * (3 - 2 * x); };
export const sum = (a: ArrayLike<number>) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; };
const GOLDEN = Math.PI * (3 - Math.sqrt(5));

const V3 = {
  add: (a: V, b: V): V => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  mul: (a: V, s: number): V => [a[0] * s, a[1] * s, a[2] * s],
  norm: (a: V): V => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; },
  cross: (a: V, b: V): V => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
};
function cone(d: V, polar: number, az: number): V {
  const ref: V = Math.abs(d[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const u = V3.norm(V3.cross(d, ref)), v = V3.cross(d, u);
  const s = Math.sin(polar), c = Math.cos(polar);
  return V3.norm([d[0] * c + (u[0] * Math.cos(az) + v[0] * Math.sin(az)) * s, d[1] * c + (u[1] * Math.cos(az) + v[1] * Math.sin(az)) * s,
    d[2] * c + (u[2] * Math.cos(az) + v[2] * Math.sin(az)) * s]);
}

/* ------------------------------------------------------------------ one tree */

const zero = (n: number) => new Array<number>(n).fill(0);
const ZV: V = [0, 0, 0];

function node(name: string, path: string, depth: number, nA: number, parent?: CNode): CNode {
  return { name, path, kids: [], files: [], leaves: 0, depth, parent, pos: ZV, base: ZV, ctrl: ZV, axis: ZV, head: 0,
    idx: 0, proj: 0, f0: 0, f1: 0, l0: 0, l1: 0, o1: 0, ed: zero(nA) };
}

function buildTree(p: TreeIn, nA: number): CNode {
  const root = node(p.name, '', 0, nA);
  const map = new Map<string, CNode>([['', root]]);
  // by path, so the order things are drawn in is the same on every visit, whatever order the data came in
  const files = p.files.slice().sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  for (const f of files) {
    const parts = f.path.split('/'); let n = root, acc = '';
    for (let i = 0; i < parts.length - 1; i++) {
      acc = acc ? acc + '/' + parts[i] : parts[i];
      let k = map.get(acc);
      if (!k) { k = node(parts[i], acc, n.depth + 1, nA, n); map.set(acc, k); n.kids.push(k); }
      n = k;
    }
    n.files.push({ ...f, pos: ZV, folder: n, proj: 0 });
  }
  const agg = (n: CNode) => { n.leaves = n.files.length; for (const k of n.kids) { agg(k); n.leaves += k.leaves; } };
  agg(root);
  // the tree's story: what each agent tended, what is new since the last visit
  let fresh = 0; const tended = zero(nA);
  const walk = (n: CNode) => { for (const f of n.files) { if (f.fresh) fresh++; for (let a = 0; a < nA; a++) if (f.ed[a]) tended[a]++; } n.kids.forEach(walk); };
  walk(root);
  root.fresh = fresh; root.tended = tended;
  return root;
}

const STEM = 1.5, LEN0 = 1.5, LENK = 0.7, REACH1 = 1.02, REACHN = 0.8, LIFT = 0.24, HEAD_A = 2.3, RSTEP = 0.08;
const branchLen = (d: number) => LEN0 * Math.pow(LENK, d - 1);
const headR = (n: number) => { const r = 0.05 * Math.pow(Math.max(1, n), 0.5) + 0.06; return Math.exp(Math.ceil(Math.log(r) / RSTEP - 1e-9) * RSTEP); };
/** a folder's ring, by how much is under it (world units) */
export const nodeR = (n: number) => 0.011 + 0.0034 * Math.sqrt(clamp(n, 1, 700));
const UP: V = [0, 1, 0];
function capDir(axis: V, alpha: number, h1: number, h2: number) { const c = 1 - h1 * (1 - Math.cos(alpha)); return cone(axis, Math.acos(clamp(c, -1, 1)), h2 * Math.PI * 2); }

/** One project on its own page: a small one stands on a shorter trunk with its first branches rising more steeply (a young
 *  plant, not a stick with a few leaves spread flat on top), growing to the full trunk and spread by about fifty files.
 *  The forest keeps every tree's own full shape. */
export const stemShare = (leaves: number) => (leaves ? clamp(0.4 + leaves / 80, 0.4, 1) : 0.3);   // no file yet: a bare stem, shorter still

/* one of the forest's trees: every position hashed from its path (see the top) */
function layoutTree(root: CNode, ox: number, oz: number, treeKey: string) {
  const key = treeKey + '|';
  const stem = STEM * (0.9 + 0.2 * hash(key + 'stem'));
  const sway = (hash(key + 'sway') - 0.5) * 0.45;
  root.base = [ox, 0, oz]; root.pos = [ox, stem, oz]; root.ctrl = [ox + sway, stem * 0.55, oz - sway * 0.5]; root.axis = UP;
  const place = (n: CNode) => {
    for (const k of n.kids) {
      const kk = key + k.path;
      const dir = capDir(n.axis, k.depth === 1 ? REACH1 : REACHN, 0.1 + 0.9 * hash(kk + '|r'), hash(kk + '|a'));
      const len = branchLen(k.depth) * (0.86 + 0.28 * hash(kk + '|l'));
      k.base = n.pos; k.pos = V3.add(n.pos, V3.mul(dir, len));
      // the branch leaves along its parent's way, then bends to its own
      k.ctrl = V3.add(n.pos, V3.mul(V3.norm(V3.add(V3.mul(n.axis, 1.1), dir)), len * 0.52));
      k.axis = V3.norm(V3.add(dir, [0, LIFT, 0]));   // and its own branches lean a little toward the light
      place(k);
    }
    n.head = n.files.length ? headR(n.files.length) : 0;
    for (const f of n.files) {
      const kf = key + f.path;
      const d = capDir(n.axis, HEAD_A, hash(kf + '|r'), hash(kf + '|a'));
      f.pos = V3.add(n.pos, V3.mul(d, n.head * (0.78 + 0.22 * hash(kf + '|h')))); f.folder = n;
    }
  };
  place(root);
  reachOf(root, ox, oz);
}

/* one project on its page: the balanced crown (layouts.ts) */
function layoutProject(root: CNode, treeKey: string): Twig[] {
  const twigs = layoutCrown(root, { key: treeKey, ox: 0, oz: 0, hash, stemK: stemShare(root.leaves), STEM, REACH1, REACHN, LIFT });
  reachOf(root, 0, 0);
  return twigs;
}

function reachOf(root: CNode, ox: number, oz: number) {
  // for drawing only (framing, names), never for placing: how far the tree reaches, and where its name may go above it
  let R = 0.4, top = root.pos[1];
  const reach = (n: CNode) => {
    for (const f of n.files) { R = Math.max(R, Math.hypot(f.pos[0] - ox, f.pos[2] - oz)); top = Math.max(top, f.pos[1]); }
    R = Math.max(R, Math.hypot(n.pos[0] - ox, n.pos[2] - oz)); top = Math.max(top, n.pos[1]); n.kids.forEach(reach);
  };
  reach(root);
  root.R = R; root.top = top; root.lab = [ox, top + 0.15, oz];
}

/* ------------------------------------------------------------------ a scene: one project, or the forest */

const PITCH = { all: 0.6, project: 0.2 };
export const PITCH_PROJECT = PITCH.project;
/** the forest's spacing: how far apart the spots of its spiral are */
const FOREST_C = 2.75;

/** The forest's order: when each project began, then its folder. A project that begins later takes the next spot, so it never moves a tree already there. */
export const forestOrder = (a: TreeIn, b: TreeIn) => {
  const x = Number.isFinite(a.born) ? a.born : Infinity, y = Number.isFinite(b.born) ? b.born : Infinity;
  return x - y || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0);
};

/**
 * Build a scene. The forest (`all`) takes every project, those with no files too: each keeps its spot on the
 * spiral (so one that gets its first file later does not push the trees after it along), and only trees with
 * files are drawn.
 */
export function buildScene(input: TreeIn[], kind: 'all' | 'project', nA: number): Scene {
  let trees: Tree[];
  if (kind === 'all') {
    const all = input.slice().sort(forestOrder).map((p, j) => {
      const rad = FOREST_C * Math.sqrt(j + 0.35), ang = j * GOLDEN + 0.6, key = p.key + '|plot';
      const jr = FOREST_C * 0.22 * hash(key + 'r'), ja = hash(key + 'a') * Math.PI * 2;
      return { p, gx: Math.cos(ang) * rad + Math.cos(ja) * jr, gz: Math.sin(ang) * rad + Math.sin(ja) * jr };
    });
    trees = all.filter((t) => t.p.files.length).map((t) => ({ ...t, root: buildTree(t.p, nA), f0: 0, f1: 0, l0: 0, l1: 0 }));
  } else {
    trees = input.slice(0, 1).map((p) => ({ p, gx: 0, gz: 0, root: buildTree(p, nA), f0: 0, f1: 0, l0: 0, l1: 0 }));
  }
  let twigs: Twig[] | null = null;
  if (kind === 'project') trees.forEach((t) => { twigs = layoutProject(t.root, t.p.key); });
  else trees.forEach((t) => layoutTree(t.root, t.gx, t.gz, t.p.key));

  const folders: CNode[] = [], files: CFile[] = [];
  trees.forEach((t, pi) => {
    t.f0 = folders.length;
    const walk = (n: CNode) => { n.idx = folders.length; n.proj = pi; folders.push(n); n.kids.forEach(walk); };
    walk(t.root); t.f1 = folders.length;
  });
  trees.forEach((t) => {
    t.l0 = files.length;
    for (let i = t.f0; i < t.f1; i++) for (const f of folders[i].files) { f.proj = folders[i].proj; files.push(f); }
    t.l1 = files.length;
  });
  const nF = folders.length, nL = files.length;
  // every folder knows its whole subtree as two ranges (folders, files), and its own files as the start of the file range
  const fileStart = new Int32Array(nF + 1);
  { let acc = 0; for (let i = 0; i < nF; i++) { fileStart[i] = acc; acc += folders[i].files.length; } fileStart[nF] = acc; }
  const span = (n: CNode): number => { let e = n.idx + 1; for (const k of n.kids) e = span(k); n.f0 = n.idx; n.f1 = e; return e; };
  trees.forEach((t) => span(t.root));
  folders.forEach((n) => { n.l0 = fileStart[n.f0]; n.l1 = fileStart[n.f1]; n.o1 = n.l0 + n.files.length; n.ed = zero(nA); });
  for (const f of files) for (let n: CNode | undefined = f.folder; n; n = n.parent) for (let a = 0; a < nA; a++) n.ed[a] += f.ed[a];

  const f32 = () => new Float32Array(nF), l32 = () => new Float32Array(nL);
  const F: Scene['F'] = { x: f32(), y: f32(), z: f32(), bx: f32(), by: f32(), bz: f32(), qx: f32(), qy: f32(), qz: f32(),
    par: new Int32Array(nF), leaves: f32(), proj: new Int32Array(nF), depth: new Int32Array(nF), lx: f32(), ly: f32(), lz: f32(),
    sub: Array.from({ length: nA }, f32), node: folders };
  folders.forEach((n, i) => {
    F.x[i] = n.pos[0]; F.y[i] = n.pos[1]; F.z[i] = n.pos[2]; F.bx[i] = n.base[0]; F.by[i] = n.base[1]; F.bz[i] = n.base[2];
    F.qx[i] = n.ctrl[0]; F.qy[i] = n.ctrl[1]; F.qz[i] = n.ctrl[2]; F.par[i] = n.parent ? n.parent.idx : -1;
    F.leaves[i] = n.leaves; F.proj[i] = n.proj; F.depth[i] = n.depth; const lab = n.lab || n.pos; F.lx[i] = lab[0]; F.ly[i] = lab[1]; F.lz[i] = lab[2];
    for (let a = 0; a < nA; a++) F.sub[a][i] = n.ed[a];
  });
  const L: Scene['L'] = { x: l32(), y: l32(), z: l32(), par: new Int32Array(nL), ed: Array.from({ length: nA }, l32),
    proj: new Int32Array(nL), fresh: new Uint8Array(nL), tgt: new Int32Array(nL), file: files };
  files.forEach((f, i) => {
    L.x[i] = f.pos[0]; L.y[i] = f.pos[1]; L.z[i] = f.pos[2]; L.par[i] = f.folder.idx; L.proj[i] = f.proj; L.fresh[i] = f.fresh ? 1 : 0;
    for (let a = 0; a < nA; a++) L.ed[a][i] = f.ed[a];
    // where the agents' links land: in the forest, the tree's main folder the file is in (in one project, see below)
    let t = f.folder; if (kind === 'all') while (t.depth > 1 && t.parent) t = t.parent;
    L.tgt[i] = t.idx;
  });
  let T: Scene['T'];
  if (twigs) {
    const tw: Twig[] = twigs;
    L.sx = l32(); L.sy = l32(); L.sz = l32(); L.dx = l32(); L.dy = l32(); L.dz = l32(); L.tp = new Int32Array(nL);
    files.forEach((f, i) => {
      const s = f.stalk ?? f.folder.pos, d = f.dir ?? UP;
      L.sx![i] = s[0]; L.sy![i] = s[1]; L.sz![i] = s[2]; L.dx![i] = d[0]; L.dy![i] = d[1]; L.dz![i] = d[2]; L.tp![i] = f.tp ?? -1;
    });
    const nT = tw.length, t32 = () => new Float32Array(nT);
    T = { x0: t32(), y0: t32(), z0: t32(), x1: t32(), y1: t32(), z1: t32(), fol: new Int32Array(nT), lv: t32(), par: new Int32Array(nT), n: nT };
    tw.forEach((w, i) => {
      T!.x0[i] = w.from[0]; T!.y0[i] = w.from[1]; T!.z0[i] = w.from[2]; T!.x1[i] = w.to[0]; T!.y1[i] = w.to[1]; T!.z1[i] = w.to[2];
      T!.fol[i] = w.folder.idx; T!.lv[i] = w.leaves; T!.par[i] = w.par;
    });
  }
  // framing: how wide and tall the scene is
  let rh = 0, top = 0;
  for (let i = 0; i < nF; i++) { rh = Math.max(rh, Math.hypot(F.x[i], F.z[i])); top = Math.max(top, F.y[i]); }
  for (let i = 0; i < nL; i++) { rh = Math.max(rh, Math.hypot(L.x[i], L.z[i])); top = Math.max(top, L.y[i]); }
  const sc: Scene = { scope: kind, trees, nA, F, L, nF, nL, fin: { rh: rh || 0.4, top: top || 1 }, pitch: PITCH[kind],
    yaw0: kind === 'all' ? 0.5 : 0.6, treeIx: new Map(trees.map((t, i) => [t.p.key, i])),
    byPath: new Map(), fileIx: new Map(), T };
  if (kind === 'project') {
    sc.byPath = new Map(folders.map((n) => [n.path, n])); sc.fileIx = new Map(files.map((f, i) => [f.path, i]));
    // the roots: as wide as a share of the crown's reach, so a sapling has small ones
    const rin = trees[0]?.p.roots;
    if (rin?.length) sc.R = layoutRoots(rin, { key: trees[0].p.key, hash, scale: rootScale(sc.fin.rh, sc.fin.top) });
    // in one project the links land on its main folders, the ones the tree names; a folder inside one counts toward it
    const un = unitIndex(sc, sc, treeUnits(sc));
    for (let i = 0; i < nL; i++) { const u = un[L.par[i]]; if (u) L.tgt[i] = u.idx; }
  }
  return sc;
}

/** how far the fullest root reaches, by the crown's reach and height: shallow beside it, never its match */
export const rootScale = (rh: number, top: number) => clamp(0.36 * Math.min(rh, top * 0.75), 0.3, 1.4);

/* The units a level is made of. A project's tree: its main folders, as named on the plate (a folder that only holds another is passed
   through; a very large one is opened into its parts). An open folder: its subfolders, a folder holding only one other passed through. */
export function treeUnits(sc: Scene): Unit[] {
  if (sc.units) return sc.units;
  const t = sc.trees[0], total = sc.nL, out: Unit[] = [];
  if (!t) return (sc.units = out);
  const visit = (n: CNode, pre: string, viaThrough: boolean) => {
    for (const k of n.kids) {
      const big = k.kids.filter((c) => c.leaves >= total * 0.015);
      const through = k.files.length < 2 && k.kids.length > 0 && Math.max(...k.kids.map((c) => c.leaves)) > k.leaves * 0.6;
      if (through) visit(k, '', true);
      else if (!pre && k.leaves > total * 0.12 && big.length >= 2) visit(k, viaThrough ? '' : k.name + '/', false);
      else out.push({ node: k, name: pre + k.name, big: k.leaves >= total * 0.015 });
    }
  };
  visit(t.root, '', false);
  out.sort((a, b) => b.node.leaves - a.node.leaves || (a.node.path < b.node.path ? -1 : 1));
  return (sc.units = out);
}
export function folderUnits(n: CNode): Unit[] {
  if (n.units) return n.units;
  const out: Unit[] = [];
  for (const k of n.kids) { let c = k, name = k.name; while (c.files.length === 0 && c.kids.length === 1) { c = c.kids[0]; name += '/' + c.name; } out.push({ node: c, name }); }
  out.sort((a, b) => b.node.leaves - a.node.leaves || (a.node.path < b.node.path ? -1 : 1));
  return (n.units = out);
}
/** for a level, which unit each folder belongs to (by folder index); null where a folder is in none */
export function unitIndex(sc: Scene, holder: { uix?: { sc: Scene; map: Array<CNode | null> } }, units: Unit[]) {
  if (holder.uix && holder.uix.sc === sc) return holder.uix.map;
  const map = new Array<CNode | null>(sc.nF).fill(null);
  for (const un of units) for (let f = un.node.f0; f < un.node.f1; f++) map[f] = un.node;
  holder.uix = { sc, map }; return map;
}
/** the dozen files that carry a pointer: the most edited, a file both agents edited counting a little more */
export function labelledOf(sc: Scene, n: CNode) {
  if (n.labelled && n.labelled.sc === sc) return n.labelled.list;
  const L = sc.L, ids: number[] = [];
  for (let i = n.l0; i < n.o1; i++) ids.push(i);
  const score = (i: number) => { let t = 0, k = 0; for (let a = 0; a < sc.nA; a++) if (L.ed[a][i]) { t += L.ed[a][i]; k++; } return t * (k > 1 ? 1.35 : 1) + hash(L.file[i].path) * 0.01; };
  ids.sort((a, b) => score(b) - score(a));
  n.labelled = { sc, list: ids.slice(0, 12) }; return n.labelled.list;
}
/* a folder in the world: where to look (its node, drawn a little toward what grows from it), how far its subtree spreads
   from there, and which way it faces (out along its branch) */
export function nodeWorld(sc: Scene, n: CNode) {
  if (n.world && n.world.sc === sc) return n.world;
  const L = sc.L, F = sc.F; let x = 0, y = 0, z = 0, c = 0;
  for (let i = n.l0; i < n.l1; i++) { x += L.x[i]; y += L.y[i]; z += L.z[i]; c++; }
  for (let i = n.f0 + 1; i < n.f1; i++) { x += F.x[i]; y += F.y[i]; z += F.z[i]; c++; }
  if (c) { x /= c; y /= c; z /= c; } else [x, y, z] = n.pos;
  const P = n.pos, cen: V = [P[0] + (x - P[0]) * 0.3, P[1] + (y - P[1]) * 0.3, P[2] + (z - P[2]) * 0.3];
  let r = (n.head || 0) * 1.05;
  for (let i = n.l0; i < n.l1; i++) r = Math.max(r, Math.hypot(L.x[i] - cen[0], L.y[i] - cen[1], L.z[i] - cen[2]));
  for (let i = n.f0 + 1; i < n.f1; i++) r = Math.max(r, Math.hypot(F.x[i] - cen[0], F.y[i] - cen[1], F.z[i] - cen[2]));
  const C = sc.trees[n.proj].root.base;
  const dir = n.depth ? V3.norm([P[0] - C[0], (P[1] - C[1]) * 0.5, P[2] - C[2]]) : UP;
  return (n.world = { sc, c: cen, r: Math.max(r, 0.25), dir });
}
/** which way to look to see a folder's files face on: [yaw, pitch] */
export function facing(sc: Scene, n: CNode): [number, number] {
  const d = nodeWorld(sc, n).dir;
  return [Math.atan2(-d[0], d[2]), clamp(Math.atan2(d[1], Math.hypot(d[0], d[2])), 0.08, 1.1)];
}

/** The turn at which the fewest leaves hide behind others, seen from `pitch` above: where a tree that stands still is
 *  looked at from. The one that puts leaves in the most cells of a fine grid, of 24 round the tree; `yaw0` when none
 *  shows more (a few files). */
export function fullestYaw(sc: Scene, pitch: number): number {
  const { L, nL } = sc, cP = Math.cos(pitch), sP = Math.sin(pitch), q = Math.max(sc.fin.rh, 1e-3) / 75;
  let best = sc.yaw0, most = -1;
  for (let a = 0; a < 24; a++) {
    const yaw = sc.yaw0 + a / 24 * Math.PI * 2, c = Math.cos(yaw), s = Math.sin(yaw), cells = new Set<string>();
    for (let i = 0; i < nL; i++) {
      const x = L.x[i] * c + L.z[i] * s, z = -L.x[i] * s + L.z[i] * c;
      cells.add(`${Math.round(x / q)},${Math.round((L.y[i] * cP - z * sP) / q)}`);
    }
    if (cells.size > most) { most = cells.size; best = yaw; }
  }
  return best;
}

/** Every node and file of a scene, by project and path: the layout, to compare before and after the data grows. */
export function snapshot(sc: Scene): Record<string, number[]> {
  const out: Record<string, number[]> = {};
  sc.F.node.forEach((n, i) => { out['N ' + sc.trees[n.proj].p.key + ':' + n.path] = [sc.F.x[i], sc.F.y[i], sc.F.z[i]]; });
  sc.L.file.forEach((f, i) => { out['F ' + sc.trees[sc.L.proj[i]].p.key + ':' + f.path] = [sc.L.x[i], sc.L.y[i], sc.L.z[i]]; });
  return out;
}
