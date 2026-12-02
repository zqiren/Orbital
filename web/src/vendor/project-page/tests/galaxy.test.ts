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
  rel, name: rel.split('/').pop()!, dir: rel.includes('/') ? rel.slice(0, rel.lastIndexOf('/')) : '', exists: true, agents,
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
