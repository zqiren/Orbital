// SPDX-License-Identifier: GPL-3.0-or-later
//
// One project's tree on its page: a balanced crown, every file a leaf on its own twig.
//
// The skeleton is the project's folders. At every fork the heaviest child (the one with the most files under it) stands
// nearest its parent's way and the lighter ones lean further out the lighter they are (tiltOf: smooth, no threshold). Each
// is then turned round the fork to where it best evens the sideways pull of those placed before it (balanceTurns), and the
// folder's own files turn away from what still pulls to one side, so the crown's weight sits over the trunk from every
// side. One that stands up is a short step on its parent's way, so the heavy limbs do not stack into a pole.
//
// How much of that centring a tree gets grows with its size (centring): a project of a dozen files or fewer keeps the open
// shape of a young plant (its forks open by about the same lean whatever the weights, its wood shorter, its upright steps
// shorter still), and the centring eases in until, at two hundred files, it is whole. It is a smooth function of the file
// count, so the tree's shape never jumps as it grows by one file. Siblings of about one weight also spread round their fork
// rather than pair off on two sides of it.
//
// Where a folder's files go, its limb carries on into a spray (placeSpray) that forks 2 to 4 ways, in the order the files
// were first written, until each file ends a twig of its own: the oldest runs short and wide near the node, the newest
// furthest out. 1 to 3 files are that many stalks at the node. A spray fills the round room a folder's files are given (a
// disc at a fixed spacing per file, on a shallow dome); a big folder's files are split, in the order written, into
// several such rooms on short twigs round its node.
//
// Given up: "nothing already there ever moves". A new folder or a growing one can turn its siblings, and a new file can move
// a run's boundary and so turn a twig. None of it is animated.

import type { CFile, CNode, V } from './scene.ts';

type HashFn = (s: string) => number;
const TAU = Math.PI * 2;
const GOLDEN = Math.PI * (3 - Math.sqrt(5));

/* ------------------------------------------------------------------ vectors */

const add = (a: V, b: V): V => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a: V, s: number): V => [a[0] * s, a[1] * s, a[2] * s];
const norm = (a: V): V => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const cross = (a: V, b: V): V => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
/** a frame around d: two unit vectors perpendicular to it (the same reference as scene.ts `cone`) */
function frame(d: V): [V, V] {
  const ref: V = Math.abs(d[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const u = norm(cross(d, ref)), v = cross(d, u);
  return [u, v];
}
function coneV(d: V, polar: number, az: number): V {
  const [u, v] = frame(d), s = Math.sin(polar), c = Math.cos(polar);
  return norm([d[0] * c + (u[0] * Math.cos(az) + v[0] * Math.sin(az)) * s, d[1] * c + (u[1] * Math.cos(az) + v[1] * Math.sin(az)) * s,
    d[2] * c + (u[2] * Math.cos(az) + v[2] * Math.sin(az)) * s]);
}
const UP: V = [0, 1, 0];

/* ------------------------------------------------------------------ a folder's room */

/** the files' spacing in a folder's room (world units): one spacing for every folder */
export const SPACING = 0.13;
/** a disc of n points at spacing s (a sunflower's) reaches C·s·√(n−½) */
const SUN_C = 0.66;
const sunR = (n: number, s: number) => SUN_C * s * Math.sqrt(Math.max(n, 1) - 0.5);
/** the dome a room lies on: its rim a little back from its middle */
const DOME = 1.4;
export const ROOM_MAX = 40, ROOM_CHUNK = 26;
/** a folder's files in rooms: one up to ROOM_MAX, else consecutive chunks of ROOM_CHUNK (in the order written) */
export function rooms(n: number): number[] {
  if (n <= ROOM_MAX) return [n];
  const out: number[] = [];
  for (let left = n; left > 0; left -= ROOM_CHUNK) out.push(Math.min(ROOM_CHUNK, left));
  // a last room of a few would be a speck beside the others: it joins the one before
  if (out.length > 1 && out[out.length - 1] < 8) { const x = out.pop()!; out[out.length - 1] += x; }
  return out;
}

/* ------------------------------------------------------------------ the layout */

export interface CrownParams {
  key: string; ox: number; oz: number; hash: HashFn;
  /** the trunk's share of its full height (scene.ts `stemShare`: a small project stands on a shorter one) */
  stemK: number;
  STEM: number; REACH1: number; REACHN: number; LIFT: number;
}
/** a twig of a folder's spray: what it carries and the twig it grows from (-1: the folder's node) */
export interface Twig { from: V; to: V; folder: CNode; leaves: number; par: number }

const LENK_A = 0.82;
/** a branch's length: decaying gently with depth, from three quarters of it for one file to a quarter more for a hundred and
 *  fifty, so a deep folder with much in it still reaches out and a small project is not a stick */
const lenOf = (k: CNode) => 1.5 * Math.pow(LENK_A, k.depth - 1) * (0.75 + 0.5 * Math.min(1, Math.log(1 + k.leaves) / Math.log(150)));

/** Lays out one project's tree (every folder's node, every file's leaf) and returns its sprays' twigs. */
export function layoutCrown(root: CNode, p: CrownParams): Twig[] {
  const { key, ox, oz, stemK, hash } = p;
  const K = key + '|';
  const twigs: Twig[] = [];
  // how far what grows from a folder reaches (for the room its siblings must leave it), bottom-up, roughly
  const ext = new Map<CNode, number>();
  const roomExt = (n: CNode) => {
    if (!n.files.length) return 0;
    const ch = rooms(n.files.length), r = sunR(ch[0], SPACING);
    return ch.length > 1 ? r * 2.4 : r;
  };
  const extOf = (n: CNode): number => {
    let e = roomExt(n);
    for (const k of n.kids) e = Math.max(e, lenOf(k) * 0.8 + extOf(k) * 0.85);
    ext.set(n, e); return e;
  };
  extOf(root);

  const stem = p.STEM * stemK * (0.9 + 0.2 * hash(K + 'stem'));
  const sway = (hash(K + 'sway') - 0.5) * 0.45;
  root.base = [ox, 0, oz]; root.pos = [ox, stem, oz]; root.ctrl = [ox + sway, stem * 0.55, oz - sway * 0.5]; root.axis = UP;

  const c = centring(root.leaves);
  const place = (n: CNode) => { placeKids(n, p, c, ext, place); placeSpray(n, p, twigs); };
  place(root);
  return twigs;
}

/* ------------------------------------------------------------------ the weight in the middle */

/** how far a child leans off its parent's way, as a share of the fork's reach, by its share of what grows from the fork:
 *  everything (an only child) hardly leans, nothing leans the full reach; smooth in between, no threshold */
export const tiltOf = (share: number) => 0.12 + 0.95 * Math.pow(1 - Math.min(1, Math.max(0, share)), 3);
/** How much of the centring a project of n files gets: none for a handful, all of it past a couple of hundred, smooth (in
 *  the log of the count) in between, so one more file never makes a jump. */
export const CENTRE_FROM = 12, CENTRE_FULL = 200;
const smooth01 = (x: number) => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); };
export function centring(n: number): number {
  return smooth01((Math.log(Math.max(n, 1)) - Math.log(CENTRE_FROM)) / (Math.log(CENTRE_FULL) - Math.log(CENTRE_FROM)));
}
/** What a small tree (no centring) has instead, each eased to the big tree's by `centring`: every child leans about the same,
 *  a share OPEN of its fork's reach (the heavier a little less), so a fork opens like a young plant's; one that stands up is
 *  a shorter step (STEP: the least share of its length it keeps; a big tree's 0.4), and so is a folder that only holds
 *  another (THRU; a big tree's 0.3); and all its wood is a share WOOD of a big tree's, so its leaves are nearer its forks. */
const OPEN = 0.7, STEP = [0.25, 0.4], THRU = [0.15, 0.3], WOOD = 0.7;
const ease = (ab: number[], c: number) => ab[0] + (ab[1] - ab[0]) * c;
/** the least a heavy child is stood up to in a small fork (radians, fading to none by 30 files): a small tree is a plant, not a pole */
const MIN_LEAN = 0.65;
/** the hash's part in a lean and a length: small, so the balance survives it */
const JIT = 0.07;

/** around a fork, the turn of each child (heaviest first) where it best evens the sideways pull of those placed before it,
 *  never closer than `gap` to one already there, and the further from them the better: a child crowding a sibling within
 *  an even share of the circle pays for it in proportion to its own pull (SPREAD), so siblings of about one weight spread
 *  round the fork instead of pairing off on two sides of it (which, seen side on, read as two lobes). Each child's pull is
 *  a number (its weight times how far out it reaches, pointing the way it turns) or a function giving its pull, across the
 *  parent's way, at a turn. Returns the turns. */
export const SPREAD = 0.5;
export function balanceTurns(pulls: Array<number | ((az: number) => [number, number])>, phase: number, gap: number): number[] {
  const at = (i: number, a: number): [number, number] => { const q = pulls[i]; return typeof q === 'number' ? [q * Math.cos(a), q * Math.sin(a)] : q(a); };
  const az = new Array<number>(pulls.length).fill(phase);
  const share = TAU / Math.max(pulls.length, 1);
  let Rx = 0, Ry = 0; const placed: number[] = [];
  pulls.forEach((_, i) => {
    let best = phase, bs = Infinity, bp: [number, number] = [0, 0];
    for (let c = 0; c < 72; c++) {
      const a = phase + c * TAU / 72, q = at(i, a), m = Math.hypot(q[0], q[1]);
      const near = placed.length ? Math.min(...placed.map((j) => Math.abs(Math.atan2(Math.sin(a - az[j]), Math.cos(a - az[j]))))) : Math.PI;
      const sc = Math.hypot(Rx + q[0], Ry + q[1]) + (near < gap ? 1e3 * (gap - near) * (1 + m) : 0)
        + SPREAD * m * Math.max(0, 1 - near / share) - 1e-9 * near;
      if (sc < bs) { bs = sc; best = a; bp = q; }
    }
    az[i] = best; placed.push(i); Rx += bp[0]; Ry += bp[1];
  });
  return az;
}

/** The damped weight of a subtree: what a share of the circle round a fork goes by. */
const weightOf = (leaves: number) => Math.sqrt(Math.max(1, leaves));

/* a folder's subfolders round its node */
function placeKids(n: CNode, p: CrownParams, c: number, ext: Map<CNode, number>, place: (n: CNode) => void) {
  const K = p.key + '|' + n.path + '|c', hash = p.hash;
  // heaviest first (then by path, so the order does not depend on the data's)
  const kids = n.kids.slice().sort((a, b) => b.leaves - a.leaves || (a.path < b.path ? -1 : 1));
  n.face = undefined;
  if (!kids.length) return;
  const tot = kids.reduce((s, k) => s + k.leaves, 0) + n.files.length;
  // a folder that only holds another carries its limb on (the project's own folder holding only one: the trunk carries on)
  const passThrough = kids.length === 1 && n.files.length === 0;
  const up = Math.max(0, n.axis[1]), A = n.axis;
  const reach = n.depth === 0 ? p.REACH1 * (0.62 + 0.38 * p.stemK) * 1.15 : p.REACHN + (p.REACH1 * 1.3 - p.REACHN) * up * up;
  // no bough hangs below level, whichever way it turns: the cone round the parent's way stops short of it
  const cap = Math.max(0.2, Math.acos(-0.08) - Math.acos(Math.min(1, Math.max(-1, A[1]))));
  const polar: number[] = [], len: number[] = [], base: number[] = [];
  kids.forEach((k, i) => {
    const kk = K + '|' + k.path, share = k.leaves / tot;
    // by its share, and a little more for each heavier sibling before it, so a fork of many alike is a dome, not an umbrella
    const rank = kids.length > 1 ? i / (kids.length - 1) : 1;
    // (a small tree: about the same lean whatever the weight, a young plant's open fork; centring eases it to the rule above)
    const tilt = c * tiltOf(share) * (0.7 + 0.3 * rank) + (1 - c) * OPEN * (1 - 0.3 * share);
    let a = passThrough ? 0.12 + 0.2 * hash(kk + '|r') : reach * tilt * (1 - JIT + 2 * JIT * hash(kk + '|r'));
    // a fork of a handful leans at least a little whatever the shares, so a tiny tree is a plant and not a pole
    if (!passThrough) a = Math.max(a, 0.9 * Math.max(0, 1 - tot / 12));
    a = Math.min(a, cap);
    // never leaning less than a heavier sibling: the heaviest is always the most upright
    if (i > 0) a = Math.max(a, polar[i - 1]);
    polar.push(a);
    base.push(lenOf(k) * (1 - JIT + 2 * JIT * hash(kk + '|l')));
  });
  // as long as what grows from it, but one that stands up is a short step on its parent's way, so the heavy ones do not
  // stack into one tall pole; and long enough that what grows from it has room beside its siblings (its share of the
  // circle by the root of its weight)
  const wq = kids.map((k) => weightOf(k.leaves)), WQ = wq.reduce((x, y) => x + y, 0);
  const lenAt = (i: number) => {
    const s0 = ease(STEP, c);
    let L = base[i] * (passThrough ? ease(THRU, c) : s0 + (1 - s0) * Math.min(1, polar[i] / 0.6)) * ease([WOOD, 1], c);
    // (not for one that stands up: that is a leader's short step, and lengthening it is what builds a pole; eased in from a
    // lean of 0.4 to 0.6, so a limb leaning a little more as its project grows does not jump to twice its length)
    const room = kids.length > 1 ? smooth01((polar[i] - 0.4) / 0.2) : 0;
    if (room > 0) {
      const need = (ext.get(kids[i]) ?? 0) * 1.2 + 0.08, arc = Math.max(1e-3, Math.sin(Math.max(polar[i], 0.25)) * Math.min(TAU * wq[i] / WQ, Math.PI));
      L += (Math.max(L, Math.min(L * 1.9, need / arc)) - L) * room;
    }
    return L;
  };
  kids.forEach((_, i) => { len[i] = lenAt(i); });
  const put = (k: CNode, a: number, az: number, L: number) => {
    const dir = coneV(A, a, az);
    k.base = n.pos; k.pos = add(n.pos, mul(dir, L));
    k.ctrl = add(n.pos, mul(norm(add(mul(A, 1.1), dir)), L * 0.52));
    k.axis = passThrough ? dir : norm(add(dir, [0, p.LIFT, 0]));
    place(k);
  };
  // where each one's files will sit, roughly: out along its first stretch, then on along its own way for about half of what
  // grows from it; seen across the parent's way, as [u, v], for a lean a and a turn az
  const [u, v] = frame(A);
  const pullAt = (i: number, a: number, az: number): [number, number] => {
    const dir = coneV(A, a, az), ax = passThrough ? dir : norm(add(dir, [0, p.LIFT, 0])), h = 0.45 * (ext.get(kids[i]) ?? 0);
    const d = add(mul(dir, len[i]), mul(ax, h)), w = kids[i].leaves;
    return [w * dot(d, u), w * dot(d, v)];
  };
  const pullOf = (i: number) => Math.hypot(...pullAt(i, polar[i], 0));
  const m = n.files.length, ch = m ? rooms(m) : [], roomR = m ? sunR(ch[0], SPACING) * (ch.length > 1 ? 2.4 : 1) + 0.05 : 0;
  if (kids.length > 1 || m) {
    // the heaviest leans no further than the rest (and the folder's own files) can pull back: it stands over the fork
    let rest = m * roomR * 0.7 * Math.sin(1.0);
    for (let i = 1; i < kids.length; i++) rest += pullOf(i);
    const budget = 0.8 * rest, floor = Math.min(polar[0], MIN_LEAN * Math.max(0, 1 - tot / 30)), open = polar[0];
    for (let it = 0; it < 6; it++) {
      const p0 = pullOf(0); if (p0 <= budget || polar[0] <= floor + 1e-4) break;
      polar[0] = Math.max(floor, polar[0] * Math.max(0.15, budget / p0)); len[0] = lenAt(0);
    }
    // (as much of it as the tree is centred)
    if (c < 1) { polar[0] = open + (polar[0] - open) * c; len[0] = lenAt(0); }
  }
  // then turned so the pulls even out: the heaviest first, each next where it best cancels those before it, at least `gap` apart
  const gap = Math.min(1.25, TAU / kids.length * 0.62);
  const az = kids.length > 1 ? balanceTurns(kids.map((_, i) => (a: number) => pullAt(i, polar[i], a)), hash(K + '|ph') * TAU, gap) : [hash(K + '|a1') * TAU];
  kids.forEach((k, i) => put(k, polar[i], az[i], len[i]));
  // the folder's own files are the last counterweight: their spray turns away from what still pulls to one side
  if (m) {
    let x = 0, y = 0, z = 0;
    const walk = (q: CNode) => { for (const f of q.files) { x += f.pos[0] - n.pos[0]; y += f.pos[1] - n.pos[1]; z += f.pos[2] - n.pos[2]; } q.kids.forEach(walk); };
    kids.forEach(walk);
    const du = x * u[0] + y * u[1] + z * u[2], dv = x * v[0] + y * v[1] + z * v[2], R = Math.hypot(du, dv);
    const face0 = n.depth === 0 ? UP : norm(add(A, [0, 0.35, 0]));
    if (R > 1e-9) {
      const tilt = Math.asin(Math.min(Math.sin(1.0), R / (m * roomR * 0.7)));
      const [fu, fv] = frame(face0), ang = Math.atan2(dv, du) + Math.PI;
      // the turn opposite the pull, in the face's own frame
      const w = norm(add(mul(u, Math.cos(ang)), mul(v, Math.sin(ang))));
      n.face = coneV(face0, tilt, Math.atan2(dot(w, fv), dot(w, fu)));
    }
  }
}

/* ------------------------------------------------------------------ every file on its own twig */

/* a folder's files in the order they were first written (then by path) */
function filesByTime(n: CNode): CFile[] {
  return n.files.slice().sort((a, b) => {
    const x = a.t ?? NaN, y = b.t ?? NaN;
    const xx = Number.isFinite(x) ? x : Infinity, yy = Number.isFinite(y) ? y : Infinity;
    return xx - yy || (a.path < b.path ? -1 : a.path > b.path ? 1 : 0);
  });
}
/** where each of a folder's rooms is: its middle c, the way it faces f, its radius R and spacing s, its count m, and the
 *  lift of its middle off c (the dome) */
interface RoomAt { c: V; f: V; R: number; s: number; lift: number; m: number }
const hash2 = (h: HashFn, k: string, j: number) => h(k + j) - 0.5;
function roomsAt(n: CNode, p: CrownParams, chunks: number[], face: V): RoomAt[] {
  const K = p.key + '|' + n.path;
  const placed: Array<[V, number]> = [], out: RoomAt[] = [];
  chunks.forEach((m, j) => {
    const s = SPACING, R = sunR(m, s);
    let c: V = n.pos, f = face;
    if (chunks.length > 1) {
      // its own twig, around the node in golden-angle turns (a new room never turns the ones before), long enough that it
      // stays clear of the rooms before it
      const az = hash2(p.hash, K + '|tw', j) * 0.5 + j * GOLDEN, polar = 0.62 + 0.3 * p.hash(K + '|tp' + j);
      const d = coneV(face, polar, az + p.hash(K + '|tw0') * Math.PI * 2);
      const Rb = R * 1.05 + s;
      let tl = R * 1.9 + 0.05;
      for (let t = 0; t < 24; t++) {
        c = add(n.pos, mul(d, tl));
        if (placed.every(([q, r]) => Math.hypot(c[0] - q[0], c[1] - q[1], c[2] - q[2]) >= r + Rb + s)) break;
        tl *= 1.12;
      }
      placed.push([c, Rb]);
      f = norm(add(d, mul(face, 0.8)));
    }
    out.push({ c, f, R, s, m, lift: chunks.length > 1 ? s * 0.25 : s * 0.6 });
  });
  return out;
}

/** a spray's farthest leaf, as a share of its room's reach */
export const SPRAY_FIT = 0.96;
/** a file's own stalk is a little shorter than a twig of the same rank */
const STALK = 0.8;

function placeSpray(n: CNode, p: CrownParams, twigs: Twig[]) {
  const K = p.key + '|' + n.path + '|sp';
  if (!n.files.length) { n.head = 0; return; }
  const files = filesByTime(n);
  const chunks = rooms(files.length);
  // it faces out along the branch and up a little, toward the light (the trunk's own: up), or turned as a counterweight
  const face = n.face ?? (n.depth === 0 ? UP : norm(add(n.axis, [0, 0.35, 0])));
  let at = 0, maxR = 0;
  roomsAt(n, p, chunks, face).forEach(({ c, f, R, s, m, lift }, j) => {
    const run = files.slice(at, at + m); at += m;
    // how far the room reaches from where this spray starts: its farthest point on the dome
    let reach = 0;
    for (let i = 0; i < m; i++) { const r = SUN_C * s * Math.sqrt(i + 0.5); reach = Math.max(reach, Math.hypot(r, lift - r * r / (2 * DOME))); }
    let base = n.pos, par = -1, axis = face;
    if (chunks.length > 1) {
      // the twig to this room, stopping short of its middle: the spray fills the room from there
      const d = norm([c[0] - n.pos[0], c[1] - n.pos[1], c[2] - n.pos[2]]);
      base = add(c, mul(d, -R * 0.45)); axis = f;
      par = twigs.push({ from: n.pos, to: base, folder: n, leaves: m, par: -1 }) - 1;
    }
    sprayFrom(run, base, axis, reach * SPRAY_FIT, n, par, twigs, K + '|' + j, p.hash);
  });
  for (const fl of files) maxR = Math.max(maxR, Math.hypot(fl.pos[0] - n.pos[0], fl.pos[1] - n.pos[1], fl.pos[2] - n.pos[2]));
  n.head = maxR;
}

/** how many ways a run of n items forks: 2 to 4 (all of them when fewer), varied by hash */
export const forksOf = (n: number, h: number) => (n <= 2 ? n : Math.min(n, 2 + Math.floor(h * 3)));

/** an ordered run split into k contiguous parts of about equal weight, each at least one item: the parts' sizes */
export function splitOrdered(ws: number[], k: number): number[] {
  const n = ws.length; k = Math.max(1, Math.min(k, n));
  const P = [0]; for (const w of ws) P.push(P[P.length - 1] + w);
  const W = P[n], cuts = [0];
  for (let i = 1; i < k; i++) {
    const lo = cuts[i - 1] + 1, hi = n - (k - i);
    let best = lo, bd = Infinity;
    for (let c = lo; c <= hi; c++) { const d = Math.abs(P[c] - W * i / k); if (d < bd) { bd = d; best = c; } }
    cuts.push(best);
  }
  cuts.push(n);
  return cuts.slice(1).map((c, i) => c - cuts[i]);
}

/** one spray: a run of files (oldest first) from `base` along `axis`, its farthest leaf `reach` from the base */
function sprayFrom(run: CFile[], base: V, axis: V, reach: number, n: CNode, par0: number, twigs: Twig[], key: string, hash: HashFn) {
  // laid out at unit size, relative to the base, then scaled to its reach
  const segs: Array<{ from: V; to: V; leaves: number; par: number }> = [];
  const ends: Array<{ fl: CFile; from: V; to: V; par: number }> = [];
  const fork = (items: CFile[], P: V, A: V, par: number, depth: number, k0: string) => {
    // a folder of a few: that many stalks at the node; else 2 to 4 runs
    const k = depth === 0 && items.length <= 3 ? items.length : forksOf(items.length, hash(k0 + '|k'));
    const sizes = splitOrdered(items.map(() => 1), k);
    const phase = hash(k0 + '|ph') * TAU;
    let i0 = 0;
    sizes.forEach((sz, i) => {
      const part = items.slice(i0, i0 += sz), ck = k0 + '/' + part[0].path;
      const hr = hash(ck + '|r'), ha = hash(ck + '|a'), hl = hash(ck + '|l');
      // 0 for the oldest run here, 1 for the newest
      const t = k > 1 ? i / (k - 1) : 0.5;
      const spread = depth === 0 ? 1.05 : 0.78;
      const polar = spread * (1.1 - 0.6 * t) * (0.82 + 0.36 * hr);
      const az = phase + i * TAU / k + (ha - 0.5) * (TAU / k) * 0.45;
      const dir = coneV(A, polar, az);
      const len = Math.pow(0.64, depth) * (0.62 + 0.55 * t) * (0.85 + 0.3 * hl) * (part.length === 1 ? STALK : 1);
      const end = add(P, mul(dir, len));
      if (part.length === 1) ends.push({ fl: part[0], from: P, to: end, par });
      else {
        const j = segs.push({ from: P, to: end, leaves: part.length, par }) - 1;
        // what grows on leans back toward the spray's way a little, so it stays a spray and not a whorl
        fork(part, end, norm(add(dir, mul(A, 0.35))), j, depth + 1, ck);
      }
    });
  };
  fork(run, [0, 0, 0], axis, -1, 0, key);
  let far = 1e-9;
  for (const e of ends) far = Math.max(far, Math.hypot(e.to[0], e.to[1], e.to[2]));
  const sc = reach / far, W = (v: V): V => [base[0] + v[0] * sc, base[1] + v[1] * sc, base[2] + v[2] * sc];
  const off = twigs.length;
  for (const g of segs) twigs.push({ from: W(g.from), to: W(g.to), folder: n, leaves: g.leaves, par: g.par >= 0 ? off + g.par : par0 });
  for (const e of ends) {
    const fl = e.fl;
    fl.pos = W(e.to); fl.stalk = W(e.from); fl.folder = n;
    fl.tp = e.par >= 0 ? off + e.par : par0;
    fl.dir = norm([e.to[0] - e.from[0], e.to[1] - e.from[1], e.to[2] - e.from[2]]);
  }
}
