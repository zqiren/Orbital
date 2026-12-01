// SPDX-License-Identifier: GPL-3.0-or-later
//
// The galaxy's facts, from the page's data (pure: no DOM). Every point the
// picture draws is one of these, nothing is invented:
//
// * a file of the project folder is a star (one an agent wrote, or one of the
//   folder's own files, which no agent is recorded writing: a neutral star);
// * the files of one main folder are one swarm. The main folders are the
//   Tree's (canopy/scene.ts treeUnits: a folder that only holds another is
//   passed through, a very large one opened into its parts). A folder the
//   Tree opens or passes through keeps its own files as a swarm of its own,
//   named by its path; the files at the top of the project are the field,
//   loose near the core;
// * a swarm's own layout (`pack`): each folder's files a sunflower, the most
//   edited at its heart, its subfolders packed round it as tighter knots;
// * each star's place in its swarm's heavy-tailed profile (`starUnits`: a
//   Plummer profile, a dense heart and a long thin tail);
// * the memory files and their entries (the core), the sessions and the
//   files each one wrote (its anchors).
//
// Ported from the accepted prototype (run/1201-cosmos-band4/index.html:
// buildModel, packCluster, starUnits), its rules and numbers unchanged.

import { buildScene, treeUnits, type CNode } from '../canopy/scene.ts';
import type { MemoryKey, ProjectPageData } from '../data.ts';
import { inside, made, recentSince, serverNow, treeInput } from '../model.ts';
import { GOLD, TAU, clamp, hash, sstep } from './util.ts';

export interface GFile {
  i: number;
  path: string;
  name: string;
  /** edits per agent, in the model's agent order */
  ed: number[];
  tot: number;
  mask: number;
  /** written by more than one agent (drawn as a binary star) */
  multi: boolean;
  /** no agent is recorded writing it: a neutral star */
  stone: boolean;
  /** its agent (the one with the most edits when several); -1 none */
  ag: number;
  fresh: boolean;
  at: number;
  first: number;
  /** edits in the last 7 days */
  recent: number;
  c: GCluster;
  // its place in its swarm's own layout (pack)
  lx: number; ly: number; kx: number; ky: number; kr: number; ki: number; kn: number;
  // its place in the swarm's profile (starUnits)
  ex: number; ey: number; ez: number; kz: number; hj: number; hr2: number; hz2: number;
  uc: number; cx_: number; cy_: number; cz_: number; mix: number;
}

export interface GCluster {
  key: string;
  /** what the page names it (the Tree's name for a main folder) */
  name: string | null;
  /** the folder chosen when it is: its path inside the project */
  path: string;
  /** only the folder's own files (a folder the Tree opens or passes through), not what is under it */
  own: boolean;
  /** the files at the top of the project */
  field: boolean;
  files: GFile[];
  N: number;
  made: number;
  ed: number[];
  edits: number;
  last: number;
  fresh: number;
  big: boolean;
  /** the agent with the most edits in it; -1 none */
  dom: number;
  R: number;
  R80: number;
  ix: number;
}

export interface GMemEntry { a: number; text: string; created: string | null; by: string | null; fresh: boolean }
export interface GMem { key: MemoryKey; path: string; count: number | null; tokens: number; entries: GMemEntry[] }

export interface GSession {
  id: string;
  agent: string | undefined;
  /** its agent's index; -1 an agent the picture has no colour for */
  k: number;
  /** [file index, share of its writes] */
  anchors: Array<[number, number]>;
  /** one of the project's listed sessions (it can be opened); else a run the answer only names in a file's history */
  listed: boolean;
  title: string | null;
  at: string | null;
}

export interface GAgent { slug: string; k: number; sessions: number; edits: number; files: number }

export interface GModel {
  key: string;
  name: string;
  now: number;
  since: number;
  slugs: string[];
  agents: GAgent[];
  files: GFile[];
  /** the swarms, the field apart; the largest first */
  clusters: GCluster[];
  field: GCluster | null;
  /** clusters and the field */
  all: GCluster[];
  mem: GMem[];
  sessions: GSession[];
  total: number;
  made: number;
}

const ms = (s: string | null | undefined) => (s ? Date.parse(s) : NaN);
/** the memory files in the order the core and the bottom row lay them out */
export const MEM_ORDER: MemoryKey[] = ['goals', 'state', 'decisions', 'lessons'];

/** `data`: the page's whole answer (the folder's own files too); `agents`: the picture's agents (pictureAgents). */
export function galaxyData(data: ProjectPageData, agents: string[]): GModel {
  const now = serverNow(data), since = recentSince(data);
  const slugs = agents.slice();
  const ga: GAgent[] = slugs.map((slug, k) => ({ slug, k, sessions: data.by_agent[slug]?.sessions ?? 0, edits: 0, files: 0 }));
  const files: GFile[] = [];
  const seen = new Set<string>();
  for (const a of data.artifacts) {
    if (!inside(a) || seen.has(a.rel)) continue;
    seen.add(a.rel);
    const ed = slugs.map((s) => a.agents[s] || 0);
    let tot = 0, mask = 0;
    ed.forEach((e, k) => { tot += e; if (e) { mask |= 1 << k; ga[k].edits += e; ga[k].files++; } });
    let rec = 0;
    if (made(a)) for (const r of a.lineage) if (ms(r.at) >= since) for (const g of slugs) rec += r.agents[g] || 0;
    files.push({
      i: 0, path: a.rel, name: a.name, ed, tot, mask, multi: (mask & (mask - 1)) !== 0, stone: !tot,
      ag: mask ? 31 - Math.clz32(mask & -mask) : -1, fresh: made(a) && ms(a.first_at) >= since, at: ms(a.at), first: ms(a.first_at),
      recent: Math.min(rec, tot), c: null as unknown as GCluster,
      lx: 0, ly: 0, kx: 0, ky: 0, kr: 0, ki: 0, kn: 1, ex: 0, ey: 0, ez: 0, kz: 0, hj: 0, hr2: 0, hz2: 0, uc: 0, cx_: 0, cy_: 0, cz_: 0, mix: 0,
    });
  }
  files.sort((x, y) => (x.path < y.path ? -1 : 1));
  files.forEach((f, i) => { f.i = i; });
  // several agents: the one with the most edits (for its colour only)
  for (const f of files) if (f.multi) { let b = -1, bv = -1; f.ed.forEach((e, k) => { if (e > bv) { bv = e; b = k; } }); f.ag = b; }

  // the directory tree and the main folders: the Tree's own (treeUnits). The forest's scene ('all') has the same tree and
  // units as a project's page, without the crown's layout (a quarter of the time on a large project)
  const sc = buildScene([treeInput(data, slugs)], 'all', slugs.length);
  const root: CNode | undefined = sc.trees[0]?.root;
  const units = treeUnits(sc);
  const byPath = new Map(files.map((f) => [f.path, f]));
  const unitOf = new Map(units.map((u) => [u.node, u]));
  const clusters = new Map<string, GCluster>();
  const getC = (key: string, name: string | null, path: string, own: boolean): GCluster => {
    let c = clusters.get(key);
    if (!c) {
      c = { key, name, path, own, field: key === '', files: [], N: 0, made: 0, ed: [], edits: 0, last: -Infinity, fresh: 0, big: false, dom: -1, R: 0.8, R80: 0, ix: 0 };
      clusters.set(key, c);
    }
    return c;
  };
  for (const u of units) getC('u:' + u.node.path, u.name, u.node.path, false);
  const nodeOf = new Map<GFile, CNode>();
  if (root) {
    const walk = (n: CNode) => { for (const cf of n.files) { const f = byPath.get(cf.path); if (f) nodeOf.set(f, n); } n.kids.forEach(walk); };
    walk(root);
  }
  for (const f of files) {
    const folder = nodeOf.get(f) ?? root!;
    let u: CNode | null = null;
    for (let k: CNode | undefined = folder; k; k = k.parent) if (unitOf.has(k)) { u = k; break; }
    const c = u ? clusters.get('u:' + u.path)! : folder === root ? getC('', null, '', true) : getC('o:' + folder.path, folder.path, folder.path, true);
    c.files.push(f); f.c = c;
  }
  const total = files.length;
  const list = [...clusters.values()].filter((c) => c.files.length);
  for (const c of list) {
    c.N = c.files.length; c.made = c.files.filter((f) => !f.stone).length;
    c.ed = slugs.map((_, k) => c.files.reduce((s, f) => s + f.ed[k], 0));
    c.edits = c.ed.reduce((s, x) => s + x, 0);
    c.last = Math.max(...c.files.map((f) => f.at).filter(Number.isFinite), -Infinity);
    c.fresh = c.files.filter((f) => f.fresh).length; c.big = !c.field && c.N >= total * 0.015;
    let b = -1, bv = 0; c.ed.forEach((e, k) => { if (e > bv) { bv = e; b = k; } }); c.dom = b;
    const node = c.own ? null : units.find((u) => 'u:' + u.node.path === c.key)?.node ?? null;
    pack(c, node, byPath);
  }
  list.sort((a, b) => b.N - a.N || (a.key < b.key ? -1 : 1));
  list.forEach((c, ix) => { c.ix = ix; });
  const field = list.find((c) => c.field) ?? null;

  const mem: GMem[] = !data.memory.exists ? [] : data.memory.files.filter((f) => f.exists).map((f) => ({
    key: f.key, path: f.path, count: f.count, tokens: f.tokens,
    entries: f.count === null ? [] : f.entries.map((e) => ({
      a: e.by ? slugs.indexOf(e.by) : -1, text: e.text ?? '', created: e.created ?? null, by: e.by ?? null,
      fresh: Math.max(ms(e.created) || -Infinity, ms(e.touched) || -Infinity) >= since,
    })),
  }));

  const model: GModel = {
    key: data.project.id, name: data.project.name, now, since, slugs, agents: ga, files, clusters: list.filter((c) => !c.field), field, all: list,
    mem, sessions: [], total, made: files.filter((f) => !f.stone).length,
  };
  model.sessions = starUnits(model, data);
  return model;
}

/* A swarm's own layout, in units of one star's spacing: each folder's own files a sunflower (the most edited at its heart),
   its subfolders packed round it as tighter knots, recursively. `node`: the main folder's (null: the swarm is its files). */
interface PNode { path: string; own: GFile[]; kids: PNode[]; pts?: Array<{ f: GFile; x: number; y: number }>; rOwn?: number; x?: number; y?: number; ox?: number; oy?: number; R?: number }
function pack(c: GCluster, node: CNode | null, byPath: Map<string, GFile>) {
  const collapse = (k: CNode) => { while (k.files.length === 0 && k.kids.length === 1) k = k.kids[0]; return k; };
  const tree = (n: CNode): PNode => ({ path: n.path, own: n.files.map((f) => byPath.get(f.path)).filter((f): f is GFile => !!f), kids: n.kids.map((k) => tree(collapse(k))) });
  const T: PNode = node ? tree(node) : { path: c.path, own: c.files, kids: [] };
  const S = c.field ? 1.7 : 1;
  const place = (n: PNode, depth: number) => {
    const own = n.own.slice().sort((a, b) => b.tot - a.tot || (a.path < b.path ? -1 : 1));
    n.pts = own.map((f, i) => {
      const h = hash(f.path), h2 = hash(f.path + '|b');
      const rho = 0.6 * S * Math.sqrt(i + 0.5) * (0.86 + 0.28 * h), th = i * GOLD + (h2 - 0.5) * 0.8;
      return { f, x: rho * Math.cos(th), y: rho * Math.sin(th) };
    });
    n.rOwn = own.length ? 0.6 * S * Math.sqrt(own.length) + 0.55 : 0;
    n.kids.forEach((k) => place(k, depth + 1));
    const kids = n.kids.slice().sort((a, b) => b.R! - a.R! || (a.path < b.path ? -1 : 1));
    const placed: Array<{ x: number; y: number; r: number }> = own.length ? [{ x: 0, y: 0, r: n.rOwn }] : [];
    const gap = depth === 0 ? 1.0 : 0.7, a0 = hash(c.key + n.path) * TAU;
    for (const k of kids) {
      if (!placed.length) { k.x = 0; k.y = 0; placed.push({ x: 0, y: 0, r: k.R! }); continue; }
      let best: [number, number] | null = null, bd = Infinity;
      for (const q of placed) for (let s = 0; s < 20; s++) {
        const a = a0 + s / 20 * TAU, dd = q.r + k.R! + gap, x = q.x + dd * Math.cos(a), y = q.y + dd * Math.sin(a);
        const d2 = x * x + y * y; if (d2 >= bd) continue;
        if (placed.some((p) => Math.hypot(p.x - x, p.y - y) < p.r + k.R! + gap - 1e-6)) continue;
        bd = d2; best = [x, y];
      }
      k.x = best![0]; k.y = best![1]; placed.push({ x: k.x, y: k.y, r: k.R! });
    }
    // re-centre on the middle of what it holds
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const p of placed) { x0 = Math.min(x0, p.x - p.r); x1 = Math.max(x1, p.x + p.r); y0 = Math.min(y0, p.y - p.r); y1 = Math.max(y1, p.y + p.r); }
    const mx = placed.length ? (x0 + x1) / 2 : 0, my = placed.length ? (y0 + y1) / 2 : 0;
    n.ox = -mx; n.oy = -my; let R = 0;
    for (const p of placed) R = Math.max(R, Math.hypot(p.x - mx, p.y - my) + p.r);
    n.R = Math.max(R, 0.8);
  };
  place(T, 0);
  const walk = (n: PNode, ox: number, oy: number) => {
    const cx = ox + n.ox!, cy = oy + n.oy!;
    n.pts!.forEach((p, i) => { const f = p.f; f.lx = cx + p.x; f.ly = cy + p.y; f.kx = cx; f.ky = cy; f.kr = n.rOwn!; f.ki = i; f.kn = n.pts!.length; });
    for (const k of n.kids) walk(k, cx + k.x!, cy + k.y!);
  };
  walk(T, 0, 0);
  c.R = T.R!;
  // the radius that holds most of its stars (names sit by it, not by the enclosing circle of a sparse swarm)
  const ds = c.files.map((f) => Math.hypot(f.lx, f.ly)).sort((a, b) => a - b);
  c.R80 = Math.min(c.R, (ds[Math.floor(ds.length * 0.8)] ?? 0) + 0.9);
}

/* What does not depend on the layout: each star's place in its swarm's profile (the most edited take the inner quantiles;
   Plummer: the share inside R is R^2 / (R^2 + a^2)), its height above the disc, and the sessions with the files they wrote. */
function starUnits(M: GModel, data: ProjectPageData): GSession[] {
  const folderOf = (p: string) => (p.includes('/') ? p.slice(0, p.lastIndexOf('/')) : '');
  for (const f of M.files) {
    const h1 = hash(f.path + '|u'), h2 = hash(f.path + '|psi'), n = f.kn ?? 1, i = f.ki ?? 0;
    const u = clamp((i + 0.5 + (h1 - 0.5) * 0.9) / n, 0.02, 0.985), rho = Math.min(7.5, Math.sqrt(u / (1 - u)));
    f.ex = rho * Math.cos(h2 * TAU); f.ey = rho * Math.sin(h2 * TAU);
    f.ez = rho * Math.sin(hash(f.path + '|z') * TAU);
    f.kz = Math.hypot(f.kx ?? 0, f.ky ?? 0) * Math.sin(hash(folderOf(f.path) + '|kz') * TAU);
    f.hj = hash(f.path + '|j'); f.hr2 = hash(f.path + '|r2'); f.hz2 = hash(f.path + '|z2');
  }
  for (const c of M.all) {
    const fs = c.files.slice().sort((a, b) => b.tot - a.tot || hash(a.path + ':r') - hash(b.path + ':r'));
    fs.forEach((f, i) => {
      const uc = clamp((i + 0.5) / fs.length, 0.01, 0.965), h = hash(f.path + '|cpsi'), rho = Math.sqrt(uc / (1 - uc));
      f.uc = uc; f.cx_ = rho * Math.cos(h * TAU); f.cy_ = rho * Math.sin(h * TAU); f.cz_ = rho * Math.sin(hash(f.path + '|cz') * TAU); f.mix = sstep(0.42, 0.9, uc);
    });
  }
  const byPath = new Map(M.files.map((f) => [f.path, f])), ss = new Map<string, GSession>();
  const listed = new Map(data.sessions.map((s) => [s.id, s]));
  const get = (id: string, agent: string | undefined) => {
    let s = ss.get(id);
    if (!s) { const l = listed.get(id); s = { id, agent, k: -1, anchors: [], listed: !!l, title: l?.title ?? null, at: l?.at ?? null }; ss.set(id, s); }
    return s;
  };
  for (const s of data.sessions) get(s.id, s.agent);
  for (const a of data.artifacts) {
    const f = a.rel ? byPath.get(a.rel) : undefined; if (!f) continue;
    for (const r of a.lineage ?? []) get(r.session, Object.keys(r.agents)[0]).anchors.push([f.i, Math.max(1, r.edits || 1)]);
  }
  const sessions = [...ss.values()].sort((x, y) => (x.id < y.id ? -1 : 1));
  for (const s of sessions) {
    s.k = s.agent ? M.slugs.indexOf(s.agent) : -1;
    const w = s.anchors.reduce((a, x) => a + x[1], 0);
    s.anchors.forEach((x) => { x[1] /= w || 1; });
  }
  return sessions;
}
