// SPDX-License-Identifier: GPL-3.0-or-later
//
// The galaxy's pure rules (orbit/): points from the data, the size rule, the layout's determinism, hit testing and the
// click state machine. Runs in the app's Vitest and the plugin's `node --test` (harness.ts). The positions themselves were
// checked against the accepted prototype in a browser (0 px apart for all five of the owner's projects); Node's own Math
// differs from the browsers' in the last bits, so these tests compare the port with itself, not with browser numbers.

import { eq, near, ok, test } from './harness.ts';
import type { PageArtifact, PageMemoryFile, ProjectPageData } from '../data.ts';
import { pictureAgents } from '../model.ts';
import { galaxyData } from '../orbit/galaxyData.ts';
import { K, buildPoints, pointCount } from '../orbit/points.ts';
import { SC, sizeScale } from '../orbit/scale.ts';
import { layoutNow } from '../orbit/layout.ts';
import { NO_FOCUS, placePoints } from '../orbit/view.ts';
import { PointGrid, hitAt, hoverOf } from '../orbit/hit.ts';
import { act, escape } from '../orbit/choice.ts';

const art = (rel: string, agents: Record<string, number>, at = '2026-11-20T00:00:00Z', session = 's1'): PageArtifact => ({
  rel, name: rel.split('/').pop()!, dir: rel.includes('/') ? rel.slice(0, rel.lastIndexOf('/')) : '', exists: true, document: true, agents,
  edits: Object.values(agents).reduce((a, b) => a + b, 0), sessions: 1, first_at: at, at,
  lineage: Object.keys(agents).length ? [{ session, agents, at, edits: Object.values(agents).reduce((a, b) => a + b, 0), created: true }] : [],
});
const mem = (key: PageMemoryFile['key'], n: number): PageMemoryFile => ({
  key, path: `orbital/${key.toUpperCase()}.md`, exists: true, tokens: 10, loads: 10, budget: null, budget_tokens: null, over_soft: false,
  count: key === 'goals' ? null : n,
  entries: key === 'goals' ? [] : Array.from({ length: n }, (_, i) => ({ id: `${key}${i}`, text: `${key} entry ${i}`, section: null, created: '2026-11-01', touched: null, by: i % 2 ? 'codex' : null, edited: null, pinned: false, tokens: 3 })),
});

function project(): ProjectPageData {
  const artifacts: PageArtifact[] = [];
  for (let i = 0; i < 30; i++) artifacts.push(art(`site/page${i}.html`, { 'claude-code': 1 + (i % 3) }, '2026-11-25T00:00:00Z'));
  for (let i = 0; i < 20; i++) artifacts.push(art(`docs/guide/ch${i}.md`, i % 4 ? { codex: 1 } : { codex: 1, 'claude-code': 2 }, '2026-10-01T00:00:00Z', 's2'));
  for (let i = 0; i < 6; i++) artifacts.push(art(`notes/n${i}.md`, {}));   // the folder's own files: no agent
  artifacts.push(art('README.md', { 'claude-code': 2 }));
  artifacts.push({ ...art('../outside.md', { codex: 1 }), rel: '../outside.md' });   // outside the folder: not drawn
  return {
    project: { id: 'p1', name: '官网', workspace: '/w', path: '~/w', exists: true }, now: '2026-11-29T10:00:00Z',
    sessions: [
      { id: 's1', agent: 'claude-code', title: 'Site', at: '2026-11-25T00:00:00Z', tokens: 10, artifacts: 31, unfinished: false },
      { id: 's2', agent: 'codex', title: null, at: '2026-10-01T00:00:00Z', tokens: 10, artifacts: 20, unfinished: false },
      { id: 's3', agent: 'codex', title: 'Talk only', at: '2026-11-28T00:00:00Z', tokens: 10, artifacts: 0, unfinished: false },
    ],
    artifacts,
    by_agent: { 'claude-code': { sessions: 1, tokens: 10, artifacts: 0, edits: 0, entries: 0 }, codex: { sessions: 2, tokens: 20, artifacts: 0, edits: 0, entries: 0 } },
    tokens: 30, memory: { exists: true, loads: 40, files: [mem('goals', 0), mem('state', 3), mem('decisions', 5), mem('lessons', 2)] }, learnings: 7,
  };
}

test('galaxy: every point is a real thing (files, edits, memory, sessions), nothing decorative', () => {
  const d = project(), M = galaxyData(d, pictureAgents(d)), Pt = buildPoints(M);
  eq(M.files.length, 57, 'every file inside the folder, the folder\'s own too; none from outside');
  const edits = M.files.reduce((s, f) => s + f.tot, 0);
  eq(Pt.count, { files: 57 + 4, grains: edits, mem: 3 + 5 + 2, sess: 3 });
  eq(Pt.n, pointCount(M), 'the size rule counts exactly what is drawn');
  eq(M.files.filter((f) => f.stone).length, 6, 'the folder\'s own files are neutral stars');
  ok(M.files.find((f) => f.path === 'docs/guide/ch0.md')!.multi, 'a file two agents wrote is a binary star');
  const s3 = M.sessions.find((s) => s.id === 's3')!;
  eq([s3.anchors.length, s3.listed], [0, true], 'a session that wrote no file circles the core');
  near(M.sessions.find((s) => s.id === 's2')!.anchors.reduce((a, x) => a + x[1], 0), 1, 6, "a session's anchors are shares of its writes");
});

test('galaxy: swarms are the Tree\'s main folders; the top-level files are the field', () => {
  const d = project(), M = galaxyData(d, pictureAgents(d));
  eq(M.clusters.map((c) => [c.name, c.N]), [['site', 30], ['guide', 20], ['notes', 6]], 'docs only holds guide: passed through, as the Tree names it');
  eq(M.field?.files.map((f) => f.path), ['README.md']);
  eq(M.clusters.map((c) => c.path), ['site', 'docs/guide', 'notes'], 'choosing a swarm chooses that folder');
});

test('galaxy size rule: continuous, monotonic, exactly identity from about 2,500 points', () => {
  for (const n of [2500, 2982, 10000]) { const s = sizeScale(n); eq([s.e, s.share, s.glow, s.star, s.bright, s.fix], [1, SC.share1, 1, 1, 1, 0], `${n} points`); }
  let prev = sizeScale(1);
  for (let n = 2; n <= 3000; n = Math.ceil(n * 1.07)) {
    const s = sizeScale(n);
    ok(s.e >= prev.e && s.glow >= prev.glow && s.star <= prev.star && s.bright <= prev.bright && s.share >= prev.share, `monotonic at ${n}`);
    prev = s;
  }
  eq([sizeScale(5).star, sizeScale(5).glow], [SC.star0, SC.glow0], 'a handful of points: larger crisp stars, little glow');
  // the owner's five projects (their point counts on 2026-11-30): marketing at the accepted look, the others opened out
  const five: Array<[number, number]> = [[2982, 1], [1090, 0.939], [484, 0.787], [24, 0.067], [18, 0.032]];
  for (const [n, e] of five) near(sizeScale(n).e, e, 2, `${n} points`);
});

test('galaxy layout: deterministic, inside the picture, clear of the figures', () => {
  const d = project(), rs = { w: 480, h: 180 };
  const run = () => {
    const M = galaxyData(d, pictureAgents(d)), Pt = buildPoints(M), L = layoutNow(M, 1116, 661, rs, Pt);
    placePoints(L, M, Pt, { e: L.eD, yaw: L.yawD, roll: L.rollD }, 0, NO_FOCUS, { still: true });
    return { M, Pt, L, xy: Array.from(Pt.X).concat(Array.from(Pt.Y)) };
  };
  const a = run(), b = run();
  eq(a.xy, b.xy, 'the same data gives the same picture');
  ok(a.L.zoom > 1, 'a small project is zoomed, not padded with anything');
  let inside = 0, under = 0;
  for (let i = 0; i < a.Pt.n; i++) {
    const x = a.Pt.X[i], y = a.Pt.Y[i];
    if (x >= 0 && x <= 1116 && y >= 0 && y <= 661 - 40) inside++;
    if (x < rs.w && y < rs.h) under++;
  }
  eq([inside, under], [a.Pt.n, 0], 'every point in the picture above the bottom row, none under the figures');
  // the turn at rest keeps the same scale (the fit holds for every turn)
  placePoints(a.L, a.M, a.Pt, { e: a.L.eD, yaw: a.L.yawD, roll: a.L.rollD }, 600, NO_FOCUS, { still: false });
  near(a.L.Y - a.L.yawD, Math.PI, 6, 'ten minutes of the slow turn is half a turn');
});

test('galaxy hit testing: the nearest point within 12 px, a file ahead of its grains, a folder star stands for its folder', () => {
  const d = project(), M = galaxyData(d, pictureAgents(d)), Pt = buildPoints(M), L = layoutNow(M, 1116, 661, { w: 480, h: 180 }, Pt);
  placePoints(L, M, Pt, { e: L.eD, yaw: L.yawD, roll: L.rollD }, 0, NO_FOCUS, { still: true });
  const grid = new PointGrid(); grid.build(Pt, 1116, 661);
  const scene = { M, Pt, L, strip: null, names: [], chosen: null, grid };
  const f = M.files.find((x) => x.path === 'site/page3.html')!, i = Pt.fileAt[f.i];
  const h = hitAt(Pt.X[i] + 2, Pt.Y[i] - 1, scene);
  ok(h?.kind === 'star' || h?.kind === 'sess' || h?.kind === 'mem', 'a point is found');
  const hh = hitAt(Pt.X[i], Pt.Y[i], scene);
  eq(hh?.kind === 'star' ? hh.f.c.path : null, 'site', 'a star exactly under the pointer');
  eq(hoverOf(hh, null)?.kind, 'cluster', 'unchosen: it stands for its folder');
  eq(hoverOf(hh, f.c)?.kind, 'star', 'inside the chosen folder: it is its file');
  eq(hitAt(-50, -50, scene), null, 'empty sky');
  // the grid gives the same answer as a search of every point
  for (let k = 0; k < 400; k++) {
    const x = (k * 37) % 1116, y = (k * 53) % 621;
    let best = -1, bd = Infinity;
    const BIAS = [-10, 6, 0, 4, -6];
    for (let j = 0; j < Pt.n; j++) { if (Pt.H[j] < 0.15) continue; const d2 = (x - Pt.X[j]) ** 2 + (y - Pt.Y[j]) ** 2; if (d2 > 144) continue; const v = d2 + BIAS[Pt.kind[j]]; if (v < bd) { bd = v; best = j; } }
    const got = hitAt(x, y, scene);
    const pi = got && 'pi' in got ? got.pi : -1;
    if (best >= 0) eq(pi, best, `at ${x},${y}`);
  }
});

test('galaxy clicks: choose a folder, then open its files; loose files, memory and sessions open; marks keep; sky lets go', () => {
  const d = project(), M = galaxyData(d, pictureAgents(d)), site = M.clusters[0], f = site.files[0], top = M.field!.files[0];
  const none = { chosen: null, keep: -1 };
  const pick = (r: ReturnType<typeof act>) => ({ chosen: r.next.chosen?.path ?? null, keep: r.next.keep, open: r.open });
  eq(pick(act({ kind: 'star', f, pi: 0 }, none, M, true)), { chosen: 'site', keep: -1, open: null }, 'first click chooses the folder');
  eq(act({ kind: 'star', f, pi: 0 }, { chosen: site, keep: -1 }, M, true).open, { kind: 'file', path: f.path }, 'then a star in it opens');
  eq(pick(act({ kind: 'star', f: top, pi: 0 }, { chosen: site, keep: -1 }, M, true)), { chosen: null, keep: -1, open: { kind: 'file', path: 'README.md' } }, 'a loose file opens');
  eq(act({ kind: 'mem', key: 'decisions', ent: 2 }, none, M, true).open, { kind: 'memory', path: 'orbital/DECISIONS.md', key: 'decisions', entry: 2 });
  const j = M.sessions.findIndex((s) => s.id === 's3');
  eq(act({ kind: 'sess', j, pi: 0 }, none, M, true).open, { kind: 'session', id: 's3' });
  eq(pick(act({ kind: 'sess', j, pi: 0 }, { chosen: site, keep: -1 }, M, false)), { chosen: 'site', keep: -1, open: null }, 'no host callback: only pointed at');
  eq(pick(act({ kind: 'agent', k: 1 }, { chosen: site, keep: -1 }, M, true)), { chosen: null, keep: 1, open: null }, 'a mark keeps its agent');
  eq(pick(act({ kind: 'agent', k: 1 }, { chosen: null, keep: 1 }, M, true)).keep, -1, 'clicked again, it lets go');
  eq(pick(act({ kind: 'cluster', c: site, name: true }, { chosen: null, keep: 1 }, M, true)), { chosen: 'site', keep: -1, open: null }, 'a name chooses its folder');
  eq(pick(act(null, { chosen: site, keep: -1 }, M, true)), { chosen: null, keep: -1, open: null }, 'empty sky lets go');
  // Esc: one level back at a time
  eq(escape({ chosen: null, keep: 1 }, false), { next: none, home: false });
  eq(escape({ chosen: site, keep: -1 }, false)?.next.chosen, null);
  eq(escape(none, false), { next: none, home: true }, 'then the view glides home');
  eq(escape(none, true), null, 'at home with nothing chosen, Esc is not the picture\'s');
  ok(K.file === 0, 'kinds');
});

// ---- the rise that keeps a chosen swarm above the sheet (orbit/view.ts liftFor)

import { liftFor } from '../orbit/view.ts';

test('lift: nothing covering, or the swarm already clear: no rise', () => {
  eq(liftFor(426, 12, 565, 0), 0, 'no sheet');
  eq(liftFor(150, 12, 565, 243), 0, 'the swarm is above the sheet');
});

test('lift: a swarm under the sheet rises just clear of it, and never out by the top', () => {
  const H = 565, cover = 243, heart = 426, spread = 12;   // the report swarm of the verification project
  const up = liftFor(heart, spread, H, cover);
  ok(up > 0, 'it rises');
  ok(heart - up + spread <= H - cover, `the swarm is above the sheet (${heart - up + spread} <= ${H - cover})`);
  ok(heart - up - spread >= 0, 'and still in the picture');
  // a short stage where the sheet takes half: the swarm stops under the top instead of leaving
  const low = liftFor(300, 40, 345, 170);
  ok(300 - low - 40 >= 0, 'not out by the top');
  // a swarm so high and wide that it cannot rise: stays
  eq(liftFor(30, 48, 345, 330), 0, 'no room: no rise');
});

test('lift: the whole picture moves by it (stars, hearts, the core), nothing else changes', () => {
  const d = project(), M = galaxyData(d, pictureAgents(d)), Pt = buildPoints(M), L = layoutNow(M, 1116, 661, { w: 480, h: 180 }, Pt);
  const v = { e: L.eD, yaw: L.yawD, roll: L.rollD };
  placePoints(L, M, Pt, v, 0, NO_FOCUS, { still: true });
  const y0 = Array.from(L.fy), c0 = Array.from(L.csy), x0 = Array.from(L.fx), core0 = L.core.y;
  placePoints(L, M, Pt, v, 0, NO_FOCUS, { still: true, lift: 80 });
  ok(y0.every((y, i) => Math.abs(L.fy[i] - (y - 80)) < 1e-3), 'every star 80 higher');
  ok(x0.every((x, i) => Math.abs(L.fx[i] - x) < 1e-3), 'no star moved sideways');
  ok(c0.every((y, i) => Math.abs(L.csy[i] - (y - 80)) < 1e-3), 'every heart 80 higher');
  near(L.core.y, core0 - 80, 2, 'the core too');
});

// ---------------------------------------------------------------- what a frame places again (orbit/view.ts placeDue, litEnds)

import { LIT_STEPS, litEnds, placeDue, restWait, sameBut, type PlaceFor, type Placed } from '../orbit/view.ts';

const at0: PlaceFor = { e: 0.6, yaw: 0.3, roll: 0, tm: 10, lift: 0, still: false, snap: false, chosen: null, keep: -1, lit: null, litF: 0, hoverMem: null };
const placedAt = (p: PlaceFor, at: number, wait: number): Placed => ({ ...p, at, wait });

test('placing: a frame drawn for the pointer (a strand, a name, the ring) shows the points as they were', () => {
  const was = placedAt(at0, 1000, 200);
  // what the pointer changes is not in what the points are placed for: the same view, clock and focus a frame later
  eq(placeDue(was, { ...at0 }, 1016), false, 'the pointer moved, nothing the points depend on changed');
  eq(placeDue(was, { ...at0 }, 9000), false, 'however long it rests with the clock stopped (under the pointer)');
  eq(placeDue(null, at0, 0), true, 'nothing placed yet');
});

test('placing: the slow turn moves the points as often as at rest, not on every frame drawn for something else', () => {
  const was = placedAt(at0, 1000, 200);
  eq(placeDue(was, { ...at0, tm: 10.01 }, 1016), false, 'a frame later the clock moved a little: the points stay');
  eq(placeDue(was, { ...at0, tm: 10.2 }, 1170), false, 'not yet the rest frame');
  eq(placeDue(was, { ...at0, tm: 10.2 }, 1180), true, 'the rest frame (up to 25 ms early is it: the rest loop waits wait - 16 ms, then a frame)');
  eq(placeDue(placedAt({ ...at0, still: true }, 1000, Infinity), { ...at0, still: true }, 99999), false, 'reduced motion: never for the clock');
});

test('placing: any change of the view, the rise or the focus places them again at once', () => {
  const was = placedAt(at0, 1000, 200), c = { key: 'c' } as unknown as PlaceFor['lit'];
  for (const [k, v] of [['e', 0.61], ['yaw', 0.31], ['roll', 0.1], ['lift', 3], ['snap', true], ['chosen', c], ['keep', 1], ['litF', 0.25], ['hoverMem', 'goals']] as const) {
    eq(placeDue(was, { ...at0, [k]: v, ...(k === 'litF' ? { lit: c } : {}) }, 1001), true, `${k} changed`);
  }
  // a swarm lit at 0 dims nothing (placePoints): the same placing as none lit
  ok(sameBut({ ...at0, lit: c, litF: 0 }, at0), 'lit at 0 is none lit');
  ok(!sameBut({ ...at0, lit: c, litF: 0.5 }, { ...at0, lit: { key: 'd' } as unknown as PlaceFor['lit'], litF: 0.5 }), 'another swarm lit');
});

test('placing: a lit fade is placed at its steps only, each frame between two of them mixing them', () => {
  const c = { key: 'c' } as unknown as PlaceFor['lit'];
  eq(litEnds({ ...at0, lit: c, litF: 0 }), null, 'not fading: none lit');
  eq(litEnds({ ...at0, lit: c, litF: 1 }), null, 'not fading: fully lit');
  const steps = new Set<number>();
  for (let f = 0.01; f < 1; f += 0.01) {
    const e = litEnds({ ...at0, lit: c, litF: f })!;
    ok(e[0].litF < f + 1e-12 && e[1].litF > f - 1e-12 && e[1].litF - e[0].litF === 1 / LIT_STEPS, `f ${f}: between two neighbouring steps`);
    near(e[0].litF + (e[1].litF - e[0].litF) * e[2], f, 9, `f ${f}: the mix lands on it`);
    ok(e[0].litF ? e[0].lit === c : e[0].lit === null, 'the first step at 0 is none lit');
    steps.add(e[0].litF); steps.add(e[1].litF);
  }
  eq([...steps].sort(), Array.from({ length: LIT_STEPS + 1 }, (_, k) => k / LIT_STEPS), 'a whole fade places the points at its steps only');
  // a frame at a step is that step itself, placed exactly
  eq(litEnds({ ...at0, lit: c, litF: 0.5 })![2], 0, 'at a step: no mixing');
});

test('placing: the rest wait is the slow turn moving the outermost point about 0.6 px, a frame to a third of a second', () => {
  const L = { vs: 1, Rext: 600 };
  near(restWait(L, 1), 0.6 / (600 * Math.PI * 2 / 1200) * 1000, 6, 'at full motion');
  eq(restWait({ vs: 1, Rext: 1e6 }, 1), 1000 / 60, 'never faster than a frame');
  eq(restWait(L, 0), 330, 'never slower than a third of a second');
});

// ---------------------------------------------------------------- the slow turn behind another window (orbit/view.ts driftPaused,
// driftOn, restDue; bits.ts inFront, the rule the tree's turn reads too)

import { inFront, turnWanted } from '../bits.ts';
import { driftOn, driftPaused, restDue } from '../orbit/view.ts';

test('in front: the last focus or blur event, or document.hasFocus(); either is enough (a frame of the page holding the focus)', () => {
  ok(inFront(true, true) && inFront(true, false), 'the focus event last: in front');
  ok(inFront(false, true), 'a blur, but the document still has the focus (it moved into a frame of the page): in front');
  ok(!inFront(false, false), 'a blur and no focus: another window is in front');
  ok(inFront(false, undefined), 'no hasFocus() to ask: in front');
});

test('the orbit stands still while another window is in front, as the tree does, and picks up from where it stood', () => {
  const behind = inFront(false, false), front = inFront(true, true);
  // the same rule as the tree's turn: behind another window neither moves
  ok(!turnWanted({ focused: behind, shown: true, over: false, canHover: true }), 'the tree stands still behind');
  ok(driftPaused({ front: behind, over: false, dragging: false }), 'the orbit stands still behind');
  ok(!driftPaused({ front, over: false, dragging: false }), 'in front, the pointer elsewhere: it turns');
  ok(driftPaused({ front, over: true, dragging: false }) && driftPaused({ front, over: false, dragging: true }), 'under the pointer or dragged: still');
  // behind: the rest loop eases the motion out (as under the pointer), then schedules nothing and places nothing more
  const L = { vs: 1, Rext: 600 };
  let mv = 1, tm = 10, t = 0, frames = 0;
  while (restDue(mv, true, true) && frames < 1000) { const dt = restWait(L, mv) / 1000; mv = driftOn(mv, true, dt); tm += dt * mv; t += dt; frames++; }
  eq(mv, 0, 'standing still behind');
  ok(t < 5 && frames < 60, `stopped within a few seconds (${t.toFixed(2)} s, ${frames} frames)`);
  ok(!restDue(mv, true, true), 'behind and still: no frame and no timer');
  const was = placedAt({ ...at0, tm }, 50_000, restWait(L, mv));
  eq(placeDue(was, { ...at0, tm }, 500_000), false, 'a frame drawn behind (the pointer over it) places nothing');
  // back in front: the loop runs again, and its first frame (dt 0: the clock is not run on for the time behind) moves nothing
  ok(restDue(mv, false, true), 'back in front: a rest frame is scheduled');
  // (the clock moves dt * mv a frame: 0 here, and mv itself still 0, so the next frames ease in from standing)
  const mv0 = driftOn(mv, false, 0);
  eq(mv0, 0, 'the first frame back stands where it stood: no jump to where it would have been');
  let m = mv0; for (let i = 0; i < 30; i++) m = driftOn(m, false, 0.1);
  ok(m > 0.99, 'it picks the turn up again over a few seconds');
  // reduced motion: never a rest frame, in front or not
  ok(!restDue(1, false, false) && !restDue(0, false, false), 'reduced motion: no rest frames');
});
