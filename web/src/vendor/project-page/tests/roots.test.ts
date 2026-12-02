// SPDX-License-Identifier: GPL-3.0-or-later
//
// The memory files as the tree's roots (canopy/roots.ts), as pure rules.

import { eq, ok, test } from './harness.ts';
import { buildScene, hash, type TreeIn } from '../canopy/scene.ts';
import { ROOTLET_CAP, layoutRoots, rootletCount, type RootIn } from '../canopy/roots.ts';
import { rootsInput } from '../model.ts';
import type { ProjectPageData } from '../data.ts';

const file = (key: string, n: number | null): RootIn => ({
  key, count: n, entries: n === null ? [] : Array.from({ length: n }, (_, i) => ({ a: i % 3 === 0 ? 0 : -1, t: 1e12 + i * 864e5, fresh: i > n - 3 })),
});
const ROOTS = [file('goals', null), file('state', 154), file('decisions', 5), file('lessons', 400)];
const rootlets = (segs: ReturnType<typeof layoutRoots>['segs'], key: string, roots = ROOTS) =>
  segs.filter((s) => s.tip && roots[s.root].key === key).length;

test('roots: one rootlet per entry, capped at ROOTLET_CAP; goals a bare taproot', () => {
  eq(ROOTLET_CAP, 160, 'the cap');
  eq(ROOTS.map(rootletCount), [0, 154, 5, 160], 'rootletCount');
  const g = layoutRoots(ROOTS, { key: 'p', hash, scale: 1 });
  eq(['goals', 'state', 'decisions', 'lessons'].map((k) => rootlets(g.segs, k)), [0, 154, 5, 160], 'drawn rootlets');
  eq(g.ends.map((e) => e.key), ['goals', 'state', 'decisions', 'lessons'], 'one end per file, in the fixed order');
  ok(g.ends[0].tap && !g.ends[1].tap, 'goals is the taproot');
  // a fuller file is a longer root
  const far = (k: string) => { const e = g.ends.find((x) => x.key === k)!.at; return Math.hypot(e[0], e[2]); };
  ok(far('state') > far('decisions'), 'Now (154) reaches further than Decisions (5)');
  // shallow: nothing deeper than the taproot's length, every lateral root wider than it is deep
  for (const s of g.segs) ok(s.to[1] <= 1e-9 && s.to[1] > -0.45, 'below the ground, and shallow');
  for (const k of ['state', 'decisions', 'lessons']) {
    const segs = g.segs.filter((s) => ROOTS[s.root].key === k);
    const deep = Math.max(...segs.map((s) => -s.to[1])), wide = Math.max(...segs.map((s) => Math.hypot(s.to[0], s.to[2])));
    ok(wide > deep * 2.5, `${k}: wider than deep (${wide.toFixed(2)} vs ${deep.toFixed(2)})`);
  }
  // a rootlet keeps its entry's agent and freshness
  ok(g.segs.some((s) => s.tip && s.a === 0) && g.segs.some((s) => s.tip && s.fresh), 'tips carry agent and fresh');
});

test('roots: none when the project has no memory', () => {
  const d = {
    now: '2026-11-30T00:00:00Z', memory: { exists: false, loads: 0, files: [] }, artifacts: [], sessions: [],
  } as unknown as ProjectPageData;
  eq(rootsInput(d, []), [], 'rootsInput');
  const t: TreeIn = { id: 'p', key: 'p', name: 'p', born: NaN, files: [{ path: 'a/b.md', ed: [1], fresh: false }], roots: [] };
  eq(buildScene([t], 'project', 1).R, undefined, 'no roots in the scene');
  eq(buildScene([{ ...t, roots: undefined }], 'project', 1).R, undefined, 'roots off');
  ok(buildScene([{ ...t, roots: ROOTS }], 'project', 1).R, 'roots on draws them');
});

test('roots: deterministic, whatever order the files come in', () => {
  const a = JSON.stringify(layoutRoots(ROOTS, { key: 'p', hash, scale: 0.8 }));
  eq(JSON.stringify(layoutRoots(ROOTS, { key: 'p', hash, scale: 0.8 })), a, 'same input, same roots');
  const geo = (rs: RootIn[]) => JSON.stringify(layoutRoots(rs, { key: 'p', hash, scale: 0.8 }).segs.map((s) => [rs[s.root].key, s.from, s.to]));
  eq(geo(ROOTS.slice().reverse()), geo(ROOTS), 'the files\' order in the answer does not matter');
  ok(JSON.stringify(layoutRoots(ROOTS, { key: 'q', hash, scale: 0.8 })) !== a, 'another project turns them differently');
});

// ---- where a root's name goes (canopy/render.ts rootLabelY)

import { ROOT_FOOT, rootLabelY, type Box } from '../canopy/render.ts';

const FS = 12, HALF = FS * 0.72;
/** a name 40 wide centred on x */
const at = (x: number) => (y: number): Box => [x - 20, y - HALF, x + 20, y + HALF];
const overlap = (a: Box, b: Box) => !(a[2] < b[0] || a[0] > b[2] || a[3] < b[1] || a[1] > b[3]);

test('root names: a name with room keeps its own spot', () => {
  eq(rootLabelY(300, FS, at(100), [], 565 - ROOT_FOOT), 300);
});

test('root names: the name of the taproot at the foot stays above the fade, clear of its neighbour', () => {
  // the picture is 565 tall; Now sits at 537..552 just right of the taproot, whose own spot (555) is in the fade
  const H = 565, floor = H - ROOT_FOOT, now: Box = [547, 537, 583, 552];
  const box = at(539);   // 519..559: overlaps Now in x
  const y = rootLabelY(555, FS, box, [now], floor);
  ok(box(y)[3] <= floor, `above the foot's fade (bottom ${box(y)[3]} <= ${floor})`);
  ok(!overlap(box(y), now), 'clear of Now');
  // the old rule: the first clear spot (555, under Now), then pushed up by what stuck out under H - 2: onto Now
  const old = 555 - (box(555)[3] - (H - 2));
  ok(overlap(box(old), now) || box(old)[3] > floor, 'the old place was on Now or in the fade');
});

test('root names: nowhere clear: still above the foot, lifted off what is in the way', () => {
  const floor = 200, wall: Box[] = [-3.75, -2.5, -1.25, 0, 1.25, 2.5, 3.75].map((q) => [0, 190 + q * FS - 1, 200, 190 + q * FS + 1] as Box);
  const y = rootLabelY(190, FS, at(100), wall, floor);
  ok(at(100)(y)[3] <= floor, 'above the foot');
  ok(!wall.some((b) => overlap(at(100)(y), b)), 'clear of every name in the way');
});

test('root names: a saved image has no fade: only its own edge (H - 2) holds the name', () => {
  const y = rootLabelY(560, FS, at(100), [], 565 - 2);
  ok(at(100)(y)[3] <= 563, 'inside the image');
  ok(at(100)(y)[3] > 565 - ROOT_FOOT, 'and lower than the page would let it (no fade to keep clear of)');
});
