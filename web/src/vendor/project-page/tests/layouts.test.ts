// SPDX-License-Identifier: GPL-3.0-or-later
//
// One project's tree (canopy/layouts.ts, the balanced crown) and the forest (canopy/scene.ts), as pure rules.

import { eq, near, ok, test } from './harness.ts';
import { buildScene, hash, snapshot, type TreeIn } from '../canopy/scene.ts';
import { CENTRE_FROM, CENTRE_FULL, balanceTurns, centring, forksOf, rooms, splitOrdered, tiltOf } from '../canopy/layouts.ts';
import { SLOT_ANG, treeAgents } from '../canopy/agents.ts';

const TAU = Math.PI * 2;
type Sc = ReturnType<typeof buildScene>;

/** a made-up project: nested folders, one big folder, a deep chain, a few loose files; when each was written: its number */
function project(n = 160, key = 'p'): TreeIn {
  const dirs = ['', 'docs', 'docs/specs', 'docs/specs/assets', 'out', 'a/b/c/d/e1', 'a/b/c/d/e2', 'a/b/c/d/e3', 'share/x', 'strategy'];
  const files = [];
  for (let i = 0; i < n; i++) {
    const d = i < n * 0.4 ? 'out' : dirs[Math.floor(hash(key + 'd' + i) * dirs.length)];
    files.push({ path: (d ? d + '/' : '') + `f${i}.md`, ed: [i % 3 ? 2 : 0, i % 3 ? 0 : 1], fresh: i % 11 === 0, t: i * 1000 });
  }
  return { id: key, key, name: key, born: 0, files };
}
/** a project with folders of every size the sprays meet: 1, 2, 3, 4, 7, 26, 40, 41 and 70 files (and 5 at the top) */
function sizes(): TreeIn {
  const files = []; let i = 0;
  for (const [d, n] of [['one', 1], ['two', 2], ['three', 3], ['four', 4], ['seven', 7], ['x/26', 26], ['x/40', 40], ['y/41', 41], ['out', 70], ['', 5]] as const) {
    for (let k = 0; k < n; k++, i++) files.push({ path: (d ? d + '/' : '') + `f${i}.md`, ed: [i % 3 ? 2 : 0, i % 3 ? 0 : 1], fresh: false, t: i * 1000 });
  }
  return { id: 's', key: 's', name: 's', born: 0, files };
}
const scene = (p: TreeIn) => buildScene([p], 'project', 2);
const tOf = (sc: Sc, i: number) => sc.L.file[i].t ?? NaN;
/** a short stable digest of a layout */
function digest(rec: Record<string, number[]>): string {
  const s = JSON.stringify(Object.keys(rec).sort().map((k) => [k, rec[k].map((x) => +x.toFixed(5))]));
  return (hash(s) * 1e9).toFixed(0) + ':' + s.length;
}
/** the lean: how far the files' centre of mass stands off the trunk, seen side on, as a share of the crown's half width,
 *  averaged over 12 turns */
function leanOf(sc: Sc) {
  const r = sc.trees[0].root, bx = r.base[0], bz = r.base[2];
  let cx = 0, cz = 0; for (let i = 0; i < sc.nL; i++) { cx += sc.L.x[i] - bx; cz += sc.L.z[i] - bz; } cx /= sc.nL || 1; cz /= sc.nL || 1;
  let s = 0;
  for (let a = 0; a < 12; a++) {
    const t = a / 12 * TAU, c = Math.cos(t), sn = Math.sin(t);
    let half = 1e-9; for (let i = 0; i < sc.nL; i++) half = Math.max(half, Math.abs((sc.L.x[i] - bx) * c + (sc.L.z[i] - bz) * sn));
    s += Math.abs(cx * c + cz * sn) / half;
  }
  return s / 12;
}
/** a child's lean off its parent's way */
const tilt = (k: Sc['F']['node'][number], A: number[]) => {
  const d = [k.pos[0] - k.base[0], k.pos[1] - k.base[1], k.pos[2] - k.base[2]], L = Math.hypot(d[0], d[1], d[2]);
  return Math.acos(Math.min(1, (d[0] * A[0] + d[1] * A[1] + d[2] * A[2]) / L));
};

/* ------------------------------------------------------------------ the forest */

test("the forest is today's, byte for byte (its hashed layout and dots: nothing already there ever moves)", () => {
  // the digest of the forest as it was before the crown (taken from the commit before it)
  const forest = [{ ...project(160, 'p'), born: 160e3 }, { ...project(34, 'q'), born: 34e3 }, { ...project(5, 'r'), born: 5e3 },
    { id: 'e', key: 'e', name: 'e', born: 1, files: [] }].map((p) => ({ ...p, files: p.files.map(({ t: _t, ...f }) => f) }));
  const sc = buildScene(forest, 'all', 2);
  eq(digest(snapshot(sc)), '938848657:11108');
  ok(!sc.T && !sc.L.dx, 'no twigs or leaves of the crown in the forest');
});

/* ------------------------------------------------------------------ the crown */

test('the same tree whatever order the data came in', () => {
  for (const p of [project(), project(34), sizes(), project(5)]) {
    const q = { ...p, files: p.files.slice().reverse() };
    eq(digest(snapshot(scene(q))), digest(snapshot(scene(p))), `${p.files.length} files`);
  }
});

test('every file ends exactly one twig of its own, and every fork has 2 to 4 ways', () => {
  eq(rooms(12), [12]); eq(rooms(40), [40]); eq(rooms(70), [26, 26, 18]); eq(rooms(55), [26, 29]);
  for (const p of [project(), sizes(), project(15), project(5)]) {
    const sc = scene(p), T = sc.T!, L = sc.L;
    ok(!!T && !!L.tp, 'spray twigs');
    // the ways out of each fork: a twig's end (by twig index), or a folder's node (by folder index)
    const outOfTwig = new Array<number>(T.n).fill(0), outOfNode = new Array<number>(sc.nF).fill(0);
    for (let j = 0; j < T.n; j++) { if (T.par[j] >= 0) outOfTwig[T.par[j]]++; else outOfNode[T.fol[j]]++; }
    const places = new Set<string>();
    for (let i = 0; i < sc.nL; i++) {
      const tp = L.tp![i];
      if (tp >= 0) outOfTwig[tp]++; else outOfNode[L.par[i]]++;
      // its stalk starts where that twig ends (or at its node), and is a stalk, not a point
      const sx = L.sx![i], sy = L.sy![i], sz = L.sz![i];
      const ex = tp >= 0 ? T.x1[tp] : sc.F.x[L.par[i]], ey = tp >= 0 ? T.y1[tp] : sc.F.y[L.par[i]], ez = tp >= 0 ? T.z1[tp] : sc.F.z[L.par[i]];
      ok(Math.hypot(sx - ex, sy - ey, sz - ez) < 1e-5, `${L.file[i].path}'s stalk starts at its fork`);
      ok(Math.hypot(L.x[i] - sx, L.y[i] - sy, L.z[i] - sz) > 1e-3, `${L.file[i].path} has a stalk`);
      const k = [L.x[i], L.y[i], L.z[i]].map((v) => v.toFixed(5)).join(',');
      ok(!places.has(k), `${L.file[i].path} has a place of its own`); places.add(k);
      // the way down reaches its own folder's node
      for (let t = tp, n = 0; t >= 0; t = T.par[t], n++) { ok(T.fol[t] === L.par[i] && n < 64, `${L.file[i].path}'s twigs are its folder's`); if (n > 64) break; }
    }
    for (let j = 0; j < T.n; j++) ok(outOfTwig[j] >= 1 && outOfTwig[j] <= 4, `twig ${j} forks ${outOfTwig[j]} ways`);
    for (let j = 0; j < T.n; j++) if (T.par[j] >= 0 || sc.F.node[T.fol[j]].files.length <= 40) ok(outOfTwig[j] >= 2, `twig ${j} inside a spray forks ${outOfTwig[j]} ways`);
    for (let i = 0; i < sc.nF; i++) {
      const n = sc.F.node[i].files.length;
      if (n) ok(outOfNode[i] >= Math.min(n, 2) && outOfNode[i] <= 4, `${sc.F.node[i].path || '(top)'} (${n} files) forks ${outOfNode[i]} ways`);
      if (n >= 1 && n <= 3) ok(outOfNode[i] === n, `${n} files are ${n} stalks at the node`);
    }
    // what a twig carries is what grows from it
    const carried = new Array<number>(T.n).fill(0);
    for (let i = 0; i < sc.nL; i++) for (let t = L.tp![i]; t >= 0; t = T.par[t]) carried[t]++;
    for (let j = 0; j < T.n; j++) ok(carried[j] === T.lv[j], `twig ${j} carries ${T.lv[j]}, ${carried[j]} grow from it`);
  }
  for (let n = 1; n < 30; n++) for (const h of [0, 0.4, 0.99]) {
    const k = forksOf(n, h);
    ok(k >= Math.min(n, 2) && k <= Math.min(n, 4), `n=${n}: ${k} ways`);
    const parts = splitOrdered(Array.from({ length: n }, (_, i) => 1 + (i % 3)), k);
    ok(parts.length === k && parts.every((x) => x >= 1) && parts.reduce((a, b) => a + b, 0) === n, `n=${n} k=${k}: ${parts}`);
  }
});

test('in a spray, neighbouring leaves were written close in time, the oldest nearest the node', () => {
  const sc = scene(sizes());
  for (const path of ['x/26', 'x/40', 'seven']) {
    const n = sc.byPath.get(path)!, ids: number[] = [];
    for (let i = n.l0; i < n.o1; i++) ids.push(i);
    ids.sort((a, b) => tOf(sc, a) - tOf(sc, b));
    const d = ids.map((i) => Math.hypot(sc.L.x[i] - n.pos[0], sc.L.y[i] - n.pos[1], sc.L.z[i] - n.pos[2]));
    // rank correlation of when it was written and how far out it hangs
    const rank = (xs: number[]) => { const o = xs.map((x, i) => [x, i]).sort((a, b) => a[0] - b[0]); const r = new Array<number>(xs.length); o.forEach(([, i], k) => { r[i] = k; }); return r; };
    const rd = rank(d), m = (ids.length - 1) / 2;
    let num = 0, den = 0; rd.forEach((r, k) => { num += (k - m) * (r - m); den += (k - m) ** 2; });
    ok(num / den > 0.5, `${path}: written later hangs further out (rho ${(num / den).toFixed(2)})`);
    // the files that grow from one twig are a run in time
    const tp = sc.L.tp!, T = sc.T!;
    for (let j = 0; j < T.n; j++) {
      if (T.fol[j] !== n.idx) continue;
      const under = ids.map((i, k) => { for (let t = tp[i]; t >= 0; t = T.par[t]) if (t === j) return k; return -1; }).filter((k) => k >= 0);
      ok(under.length > 0 && under[under.length - 1] - under[0] === under.length - 1, `${path}: twig ${j}'s files are a run in time (${under})`);
    }
  }
});

test('the turns even out the pulls, never closer than the gap, and siblings of one weight spread round the fork', () => {
  const az = balanceTurns([9, 5, 4, 2, 1], 0.4, 0.8);
  let x = 0, y = 0; [9, 5, 4, 2, 1].forEach((m, i) => { x += m * Math.cos(az[i]); y += m * Math.sin(az[i]); });
  ok(Math.hypot(x, y) <= 0.15 * 21, `left over ${Math.hypot(x, y).toFixed(2)} of 21`);
  for (let i = 0; i < az.length; i++) for (let j = i + 1; j < az.length; j++) ok(Math.abs(Math.atan2(Math.sin(az[i] - az[j]), Math.cos(az[i] - az[j]))) >= 0.8 - 1e-9, 'apart');
  ok(tiltOf(1) < tiltOf(0.5) && tiltOf(0.5) < tiltOf(0.1) && tiltOf(0) <= 1.08, 'the lean falls smoothly with the share');
  // a dozen alike (a folder of many small ones): round the whole fork, not two clusters on opposite sides (two lobes)
  const w = [15, 15, 13, 13, 12, 11, 11, 10, 10, 9, 9, 8], t = balanceTurns(w, 1.1, 0.32).map((a) => ((a % TAU) + TAU) % TAU).sort((a, b) => a - b);
  let widest = 0; for (let i = 0; i < t.length; i++) widest = Math.max(widest, (i + 1 < t.length ? t[i + 1] : t[0] + TAU) - t[i]);
  ok(widest <= 2.2 * TAU / w.length, `the widest empty arc ${widest.toFixed(2)} (an even share ${(TAU / w.length).toFixed(2)})`);
});

test('centring eases in with the project\'s size: none for a handful, all of it for a big one, no jump file by file', () => {
  eq(centring(1), 0); eq(centring(CENTRE_FROM), 0); eq(centring(CENTRE_FULL), 1); eq(centring(5000), 1);
  for (let n = 1; n < 400; n++) {
    const a = centring(n), b = centring(n + 1);
    ok(b >= a && b - a < 0.04, `${n} to ${n + 1} files: ${a.toFixed(3)} to ${b.toFixed(3)}`);
  }
});

test('in a big tree, at every fork the heaviest child is the most upright, and the forks of 30+ files balance their pulls', () => {
  // (a small tree's forks open instead: tested below.) The balance is greedy, not exact: a fork's leftover pull, as a share of
  // the sum of its children's pulls, is under 45% for most forks and never most of it (the prototype held every fork to 45% on
  // its two fixtures; on these 26 forks its median was 0.37, its worst 0.60, and 9 were over 45%: the same as here)
  const left: number[] = [];
  for (const p of [sizes(), ...[200, 240, 300, 400].flatMap((n) => ['p', 'q', 'r'].map((k) => project(n, k)))]) {
    const sc = scene(p);
    ok(centring(p.files.length) > 0.99, `${p.files.length} files: fully centred`);
    for (const n of sc.F.node) {
      const kids = n.kids.slice().sort((a, b) => b.leaves - a.leaves || (a.path < b.path ? -1 : 1));
      if (kids.length < 2) continue;
      const A = n.axis, t = kids.map((k) => tilt(k, A));
      for (let i = 1; i < kids.length; i++) if (kids[i].leaves < kids[0].leaves) ok(t[0] <= t[i] + 1e-9, `${n.path || '(top)'}: the heaviest (${kids[0].leaves}) leans ${t[0].toFixed(2)}, ${kids[i].path} (${kids[i].leaves}) ${t[i].toFixed(2)}`);
      if (n.leaves < 30) continue;
      // sideways pulls of what grows from it (each subtree's files, and the folder's own), in the plane across the parent's way
      let x = 0, y = 0, z = 0, tot = 0;
      const pullOf = (fs: Array<{ pos: number[] }>) => {
        let sx = 0, sy = 0, sz = 0;
        for (const f of fs) { const d = [f.pos[0] - n.pos[0], f.pos[1] - n.pos[1], f.pos[2] - n.pos[2]], al = d[0] * A[0] + d[1] * A[1] + d[2] * A[2]; sx += d[0] - A[0] * al; sy += d[1] - A[1] * al; sz += d[2] - A[2] * al; }
        x += sx; y += sy; z += sz; tot += Math.hypot(sx, sy, sz);
      };
      const filesUnder = (k: typeof n): Array<{ pos: number[] }> => [...k.files, ...k.kids.flatMap(filesUnder)];
      for (const k of kids) pullOf(filesUnder(k));
      pullOf(n.files);
      left.push(Math.hypot(x, y, z) / tot);
    }
  }
  left.sort((a, b) => a - b);
  ok(left.length >= 20, `${left.length} forks`);
  ok(left[left.length >> 1] <= 0.42, `the median fork leaves ${left[left.length >> 1].toFixed(2)} of its pull`);
  ok(left.filter((r) => r <= 0.45).length >= 0.6 * left.length, `${left.filter((r) => r <= 0.45).length} of ${left.length} forks within 45%`);
  ok(left[left.length - 1] <= 0.7, `the worst fork leaves ${left[left.length - 1].toFixed(2)}`);
});

test('a big crown leans little from every side (a share of its half width; Orbital-marketing, 311 files: 0.015, where the crown before it leaned 0.157)', () => {
  let sum = 0, n = 0;
  for (const size of [200, 240, 300, 400]) for (const key of ['p', 'q', 'r']) {
    const l = leanOf(scene(project(size, key)));
    ok(l <= 0.085, `${size} files (${key}): leans ${l.toFixed(3)}`); sum += l; n++;
  }
  ok(sum / n <= 0.06, `on average ${(sum / n).toFixed(3)}`);
});

test('the heaviest child is never less upright than a lighter sibling, whatever the size', () => {
  for (const p of [project(15), project(34), project(90)]) {
    const sc = scene(p);
    for (const n of sc.F.node) {
      const kids = n.kids.slice().sort((a, b) => b.leaves - a.leaves || (a.path < b.path ? -1 : 1));
      for (let i = 1; i < kids.length; i++) if (kids[i].leaves < kids[0].leaves && n.kids.length > 1) ok(tilt(kids[0], n.axis) <= tilt(kids[i], n.axis) + 1e-9, `${p.files.length}: ${n.path || '(top)'}`);
    }
  }
});

test('a small tree is a young plant, not a pole: its forks open, and it is about as wide as it is tall', () => {
  // two limbs of 13 and 2 files at the top fork: a big tree stands the heavy one nearly straight up; a small one opens
  const files = [];
  for (let i = 0; i < 13; i++) files.push({ path: `proto/${i % 2 ? 'a' : 'b'}/f${i}.md`, ed: [1, 0], fresh: false, t: i });
  files.push({ path: 'docs/x/g.md', ed: [0, 1], fresh: false, t: 20 }, { path: 'docs/y/h.md', ed: [0, 1], fresh: false, t: 21 });
  const small = scene({ id: 's', key: 's', name: 's', born: 0, files });
  const root = small.trees[0].root, heavy = small.byPath.get('proto')!;
  ok(tilt(heavy, root.axis) >= 0.4, `the heavy limb leans ${tilt(heavy, root.axis).toFixed(2)} (open fork)`);
  for (const p of [project(15), project(8), { id: 's', key: 's', name: 's', born: 0, files }]) {
    const sc = scene(p);
    ok(sc.fin.rh >= 0.45 * sc.fin.top, `${p.files.length} files: ${sc.fin.rh.toFixed(2)} wide, ${sc.fin.top.toFixed(2)} tall`);
  }
});

/* ------------------------------------------------------------------ the agents' marks */

test('every agent has a place for its mark, an unknown one too (none is dropped)', () => {
  const G = globalThis as { Path2D?: unknown };
  const had = G.Path2D; G.Path2D ??= class { constructor(_d?: string) { /* a stand-in: the marks' paths are not drawn here */ } };
  try {
    const AG = treeAgents(['claude-code', 'codex', 'orbital', 'pi', 'antigravity', 'something-else'], () => undefined, () => {});
    eq(AG.length, 6);
    for (const a of AG) ok(Number.isInteger(a.slot) && Number.isFinite(SLOT_ANG[a.slot]), `${a.slug}: slot ${a.slot}`);
    const ang = AG.map((a) => SLOT_ANG[a.slot]);
    ok(new Set(ang.slice(0, 5)).size === 5, `the first five agents in places of their own: ${ang}`);
    near(SLOT_ANG[AG.find((a) => a.slug === 'claude-code')!.slot], 180, 6, 'a known agent keeps its own place');
  } finally { if (!had) delete G.Path2D; }
});
