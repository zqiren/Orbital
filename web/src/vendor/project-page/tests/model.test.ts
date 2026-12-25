// SPDX-License-Identifier: GPL-3.0-or-later
//
// The page's pure rules (model.ts, strings.ts). Runs in the
// app's Vitest and the plugin's `node --test` (harness.ts).

import { eq, near, ok, test } from './harness.ts';
import {
  artifactsIn, cumulative, edgeFade, firstDay, fmtTok, agentMade, growthOrder, hasRoots, isBlank, isDocument, made, pictureAgents, pictures, rootsInput, sessionAgents,
  sheetGroups, sinceDay, sortedArtifacts, sparkPath, todayTokens, treeInput, when,
} from '../model.ts';
import { STRINGS, translate, translator } from '../strings.ts';
import { inSlotOrder } from '../agents.ts';
import type { PageArtifact, PageMemoryFile, PageSession, ProjectPageData } from '../data.ts';

function file(over: Partial<PageMemoryFile> = {}): PageMemoryFile {
  return {
    key: 'decisions', path: 'orbital/DECISIONS.md', exists: true, tokens: 0, loads: 0,
    budget: { soft: 7000, hard: 9000 }, budget_tokens: 0, over_soft: false, entries: [], count: 0, ...over,
  };
}

function page(over: Partial<ProjectPageData> = {}): ProjectPageData {
  return {
    project: { id: 'p1', name: 'P', workspace: '/w', path: '/w', exists: true },
    sessions: [], artifacts: [], by_agent: {}, tokens: null,
    memory: { exists: false, loads: 0, files: [file({ key: 'goals', budget: null, exists: false, count: null })] },
    learnings: 0, now: '2026-11-29T10:00:00Z', ...over,
  };
}

const sess = (id: string, at: string | null, tokens: number | null): PageSession =>
  ({ id, agent: 'orbital', title: null, at, tokens, artifacts: 0, unfinished: false });
const art = (rel: string | null, first: string | null, at: string | null = first, agents: Record<string, number> = { orbital: 1 }): PageArtifact =>
  ({ rel, name: rel ?? 'x', dir: rel == null ? null : rel.includes('/') ? rel.slice(0, rel.lastIndexOf('/')) : '', exists: true, document: true, agents,
    edits: Object.values(agents).reduce((s, x) => s + x, 0), sessions: 1, first_at: first, at, lineage: [] });

test('a list edge fades only where more of it is hidden', () => {
  eq(edgeFade(0, 200, 200), '');
  eq(edgeFade(0, 200, 600), 'bottom');
  eq(edgeFade(150, 200, 600), 'top bottom');
  eq(edgeFade(400, 200, 600), 'top');
  eq(edgeFade(399.5, 200, 600), 'top', 'sub-pixel rounding at the end is still the end');
});

test('token figures: 530 · 12k · 8.4M · 372M · 1.18B', () => {
  eq([530, 12_400, 8_400_000, 372_000_000, 1_180_000_000].map(fmtTok), ['530', '12k', '8.4M', '372M', '1.18B']);
});

test('the figures show the agents with sessions, in slot order (Orbital after the CLI agents)', () => {
  const d = page({
    by_agent: {
      orbital: { sessions: 3, tokens: 10, artifacts: 0, edits: 0, entries: 0 },
      codex: { sessions: 2, tokens: null, artifacts: 0, edits: 0, entries: 0 },
      'claude-code': { sessions: 1, tokens: 5, artifacts: 0, edits: 0, entries: 0 },
      pi: { sessions: 0, tokens: null, artifacts: 1, edits: 1, entries: 0 },
    },
    artifacts: [art('a.md', null, null, { pi: 1 })],
  });
  eq(sessionAgents(d), ['claude-code', 'codex', 'orbital']);
  eq(pictureAgents(d), ['claude-code', 'codex', 'orbital', 'pi'], 'the pictures also draw an agent that only wrote files');
  eq(inSlotOrder(['zed', 'pi', 'aider', 'claude-code']), ['claude-code', 'pi', 'aider', 'zed'], 'unknown agents after the known, by slug');
});

test('a project with nothing accumulated is blank', () => {
  ok(isBlank(page()), 'empty');
  ok(!isBlank(page({ memory: { exists: true, loads: 3, files: [file({ entries: [{ id: 'a', text: 'x', section: null, created: null, touched: null, by: null, edited: null, pinned: false, tokens: 2 }] })] } })), 'an entry');
  ok(!isBlank(page({ sessions: [sess('s', null, null)] })), 'a session');
});

test('a project with no artifact yet draws its tree (a stem on its roots) and its galaxy (its memory core and sessions)', () => {
  const entry = { id: 'a', text: 'x', section: null, created: null, touched: null, by: 'codex', edited: null, pinned: false, tokens: 2 };
  const mem = { exists: true, loads: 3, files: [file({ key: 'lessons', path: 'orbital/LESSONS.md', entries: [entry], count: 1 })] };
  eq(pictures(page()), [], 'blank: no picture');
  // memory and sessions, no artifact (openclaw-research, Harness-test)
  const young = page({ memory: mem, sessions: [sess('s', '2026-11-20T00:00:00Z', 5)],
    by_agent: { orbital: { sessions: 1, tokens: 5, artifacts: 0, edits: 0, entries: 0 } } });
  eq(pictures(young), ['tree', 'orbit'], 'both: the galaxy draws its memory and sessions');
  ok(hasRoots(young), 'with roots');
  eq(treeInput(young, pictureAgents(young)).files, [], 'and no leaf');
  eq(pictureAgents(young), ['orbital'], "the session's agent keeps its mark");
  eq(rootsInput(young, ['codex']).map((r) => [r.key, r.count, r.entries[0].a]), [['lessons', 1, 0]], 'the roots carry the entries');
  // sessions only: just the stem and its agents' marks
  const stem = page({ sessions: [sess('s', null, null)] });
  eq(pictures(stem), ['tree', 'orbit'], 'a stem');
  ok(!hasRoots(stem) && rootsInput(stem, []).length === 0, 'no roots without memory');
  // an artifact outside the folder is not drawn, so it does not bring the orbit either
  eq(pictures(page({ sessions: [sess('s', null, null)], artifacts: [art('../x.md', null)] })), ['tree', 'orbit'], 'outside only: a session');
  eq(pictures(page({ artifacts: [art('a.md', null)] })), ['tree', 'orbit'], 'an artifact: both');
});

test("the folder's own files (no agent): quiet leaves in the tree only; the rest of the page counts what agents made", () => {
  const ground = (rel: string, at: string) => ({ ...art(rel, at, at, {}), edits: 0, sessions: 0 });
  const d = page({ sessions: [sess('s', null, null)], artifacts: [
    art('docs/a.md', '2026-11-20T00:00:00Z'), ground('video/final.mp4', '2026-11-28T00:00:00Z'), ground('old.pdf', '2019-01-01T00:00:00Z')] });
  ok(made(d.artifacts[0]) && !made(d.artifacts[1]), 'empty agents: not made');
  eq(agentMade(d).artifacts.map((a) => a.rel), ['docs/a.md'], 'the figures, orbit, 产出 N and sheet');
  const plain = page({ artifacts: [art('x.md', null)] });
  ok(agentMade(plain) === plain, 'nothing to drop: the same object');
  const tree = treeInput(d, ['orbital']);
  eq(tree.files.map((f) => [f.path, f.ed, f.fresh]), [['docs/a.md', [1], false], ['video/final.mp4', [0], false], ['old.pdf', [0], false]],
    'the tree draws all three; a recent file of the folder is not fresh');
  eq(tree.born, Date.parse('2026-11-20T00:00:00Z'), 'born at the first agent write, not the oldest file');
  eq(growthOrder(d)('old.pdf'), 0, 'the ground is there from the start');
  // the folder's files alone with a session: both pictures; so do the files alone, before any agent worked there
  const only = page({ sessions: [sess('s', null, null)], artifacts: [ground('a.md', '2026-11-01T00:00:00Z')] });
  eq(pictures(only), ['tree', 'orbit'], 'both');
  const fresh = page({ artifacts: [ground('a.md', '2026-11-01T00:00:00Z')] });
  ok(!isBlank(fresh), 'a new project whose folder holds files is not blank');
  eq(pictures(fresh), ['tree', 'orbit'], 'and has its pictures');
  ok(isBlank(agentMade(fresh)), 'but no figures: nothing an agent made');
});

test('artifacts: the most edited first, then the latest', () => {
  const a = (rel: string, edits: number, at: string) => ({ ...art(rel, at), edits });
  eq(sortedArtifacts([a('x', 1, '2026-11-01T00:00:00Z'), a('y', 3, '2026-10-01T00:00:00Z'), a('z', 1, '2026-11-20T00:00:00Z')]).map((x) => x.rel), ['y', 'z', 'x']);
});

test('the sheet: documents first, then the other files agents wrote, each the most edited first', () => {
  const a = (rel: string, edits: number, document: boolean) => ({ ...art(rel, '2026-11-01T00:00:00Z'), edits, document });
  const g = sheetGroups([a('src/app.py', 9, false), a('docs/plan.md', 1, true), a('data.json', 4, false), a('site/index.html', 3, true)]);
  eq(g.docs.map((x) => x.rel), ['site/index.html', 'docs/plan.md'], 'a heavily edited code file does not push a document down');
  eq(g.other.map((x) => x.rel), ['src/app.py', 'data.json']);
  eq(sheetGroups([a('x.md', 1, true)]).other, [], 'documents only: one group');
  eq(sheetGroups([]), { docs: [], other: [] });
});

test('an artifact with no document mark (an answer from before it) is a document', () => {
  const old = { ...art('a.md', null) } as Partial<PageArtifact>;
  delete old.document;
  ok(isDocument(old as PageArtifact), 'unmarked: a document');
  ok(!isDocument({ ...art('a.py', null), document: false }), 'marked false: another file');
});

test('code an agent wrote is made by an agent, drawn in the tree like any file', () => {
  const d = page({ artifacts: [{ ...art('src/app.py', '2026-11-20T00:00:00Z', null, { codex: 3 }), document: false }] });
  ok(!isBlank(d), 'a project whose agents wrote only code is not blank');
  eq(agentMade(d).artifacts.length, 1);
  eq(treeInput(d, ['codex']).files.map((f) => [f.path, f.ed]), [['src/app.py', [3]]]);
});

test('the tree takes the artifacts inside the folder once each, edits in the agents’ order', () => {
  const d = page({ artifacts: [
    { ...art('site/index.html', '2026-11-01T00:00:00Z', null, { codex: 2, 'claude-code': 6 }) },
    art('../outside.md', null, null, { codex: 1 }),
    art(null, null, null, { codex: 1 }),          // the plugin's file outside the project folder
    art('site/index.html', '2026-11-02T00:00:00Z'), // the same file twice: drawn once
  ] });
  const t = treeInput(d, ['claude-code', 'codex']);
  eq(t.files, [{ path: 'site/index.html', ed: [6, 2], fresh: false, t: Date.parse('2026-11-01T00:00:00Z') }]);
  eq(t.born, Date.parse('2026-11-01T00:00:00Z'));
});

test('a file first written in the last 7 days is drawn fresh', () => {
  const d = page({ artifacts: [art('a.md', '2026-11-25T00:00:00Z'), art('b.md', '2026-11-01T00:00:00Z'), art('c.md', null)] });
  eq(treeInput(d, ['orbital']).files.map((f) => f.fresh), [true, false, false]);
});

const days = (...n: number[]) => n.map((tokens, i) => ({ day: `2026-11-${String(20 + i).padStart(2, '0')}`, tokens }));

test('today: the last day of the series, exact, when it has tokens', () => {
  eq(todayTokens(page({ tokens: 9, tokens_by_day: days(4, 0, 5) })), 5);
  eq(todayTokens(page({ tokens: 9, tokens_by_day: days(9, 0) })), null, 'zero today');
  eq(todayTokens(page({ tokens: null, tokens_by_day: [] })), null, 'no total');
  eq(todayTokens(page({ tokens: 9 })), null, 'a backend with no series (the plugin)');
});

test('the running total ends at the total; the line: first day at the left foot, the total at the right top', () => {
  eq(cumulative(page({ tokens: 9, tokens_by_day: days(4, 0, 5) })), [4, 4, 9]);
  eq(cumulative(page({ tokens: 9 })), [], 'no series: no line');
  eq(sparkPath([0, 5, 10], 100, 20), 'M0,20L50,10L100,0');
  eq(sparkPath([3, 3], 10, 4), 'M0,2L10,2', 'flat: a level line through the middle');
  eq(sparkPath([7], 10, 4), '', 'one day: nothing to draw');
});

test('the first day: the earliest session, first write or day with tokens recorded', () => {
  eq(firstDay(page()), null);
  const d = page({ sessions: [sess('a', '2026-11-28T10:00:00Z', 1), sess('b', null, 1)],
    artifacts: [art('x.md', '2026-10-19T06:00:00Z', '2026-11-02T00:00:00Z'), art('y.md', null)] });
  eq(firstDay(d), Date.parse('2026-10-19T06:00:00Z'));
  eq(firstDay(page({ sessions: [sess('a', 'not a date', 1)] })), null);
  eq(firstDay(page({ sessions: [sess('a', '2026-11-28T10:00:00Z', 1)], tokens_by_day: [{ day: '2026-10-12', tokens: 1 }] })), new Date(2026, 9, 12).getTime());
});

test('the first day reads as a date, the year only when it is not this one', () => {
  const now = Date.parse('2026-11-29T10:00:00Z');
  eq(sinceDay(new Date(2026, 9, 19, 12).getTime(), now, 'zh'), '10月19日');
  eq(sinceDay(new Date(2026, 9, 19, 12).getTime(), now, 'en'), 'Oct 19');
  eq(sinceDay(new Date(2025, 9, 13, 12).getTime(), now, 'zh'), '2025年10月13日');
  eq(sinceDay(new Date(2025, 9, 13, 12).getTime(), now, 'en'), 'Oct 13, 2025');
});

test('the growth orders files by when they were first written (0 first, 1 last)', () => {
  const at = growthOrder(page({ artifacts: [art('late.md', '2026-11-20T00:00:00Z'), art('early.md', '2026-10-20T00:00:00Z'),
    art('mid.md', '2026-11-04T12:00:00Z'), art('none.md', null)] }));
  eq([at('early.md'), at('late.md'), at('none.md'), at('unknown.md')], [0, 1, 1, 1]);
  near(at('mid.md'), 0.5);
  eq(growthOrder(page({ artifacts: [art('a.md', '2026-11-20T00:00:00Z')] }))('a.md'), 0, 'one moment for all');
});

test('a folder chosen in the picture narrows the artifacts to it', () => {
  const list = [art('docs/a.md', null), art('docs/guide/b.md', null), art('docsx/c.md', null), art('d.md', null), art(null, null)];
  eq(artifactsIn(list, null).length, 5);
  eq(artifactsIn(list, '').length, 5);
  eq(artifactsIn(list, 'docs').map((a) => a.rel), ['docs/a.md', 'docs/guide/b.md']);
});

test('times read as the app writes them, "—" with none', () => {
  const t = translator('en'), now = Date.parse('2026-11-29T10:00:00Z');
  eq(when(null, t, now), '—');
  eq(when('2026-11-29T09:59:30Z', t, now), '30s ago');
  eq(when('2026-11-29T09:15:00Z', t, now), '45m ago');
  eq(when('2026-11-29T03:00:00Z', translator('zh'), now), '7 小时前');
  eq(when('2026-11-19T10:00:00Z', t, now), '10d ago');
});

test('the catalog: every entry has English, zh where given, the same placeholders in both', () => {
  for (const [k, e] of Object.entries(STRINGS) as Array<[string, { zh?: string; en: string }]>) {
    ok(e.en, `${k}: English`);
    const ph = (s: string) => [...s.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort().join(',');
    if (e.zh != null) eq(ph(e.zh), ph(e.en), `${k}: placeholders`);
  }
  eq(translate('zh', 'today', { n: '302k' }), '+302k 今天');
  eq(translate('en', 'today', { n: '302k' }), '+302k today');
});

test('a small project stands on a shorter trunk, full by about fifty files; its leaves are named up to a dozen files', async () => {
  const { stemShare } = await import('../canopy/scene.ts');
  const { NAMED_LEAVES } = await import('../canopy/render.ts');
  eq([stemShare(1), stemShare(7), stemShare(48), stemShare(299)].map((x) => +x.toFixed(2)), [0.41, 0.49, 1, 1]);
  ok(stemShare(7) < stemShare(20) && stemShare(20) < stemShare(40), 'grows with the files');
  ok(stemShare(0) < stemShare(1), 'a bare stem (no file yet) is shorter than any tree with a leaf');
  eq(NAMED_LEAVES, 12);
});

// ---- the tree's turn at rest (bits.ts turnWanted, turnPhase, turnSpeed, turnDrawn), and the word for a memory file not written yet

import { TURN_EASE_S, TURN_FPS, turnDrawn, turnPhase, turnSpeed, turnWanted } from '../bits.ts';

test('the tree at rest turns while its window is in front and the pointer is elsewhere; under the pointer, behind another window or hidden it stands still', () => {
  const at = (focused: boolean, shown: boolean, over: boolean, canHover = true) => turnWanted({ focused, shown, over, canHover });
  ok(at(true, true, false), 'the window in front, the pointer not over the picture: it turns');
  ok(!at(true, true, true), 'the pointer over the picture: it stands still');
  ok(!at(false, true, false) && !at(false, true, true), 'another window in front: it stands still');
  ok(!at(true, false, false) && !at(false, false, false), 'the page hidden or the picture off screen: it stands still');
  ok(at(true, true, true, false) && at(true, true, false, false), 'a touch screen (no hovering pointer): the focus alone');
  ok(!at(false, true, false, false) && !at(true, false, false, false), 'a touch screen behind another window, or hidden: still');
  eq(TURN_FPS, 24, 'turning, it is drawn at the full rate');
});

test('the turn slows to a stop over half a second and picks up again the same way, with no jump in its speed', () => {
  eq(TURN_EASE_S, 0.5);
  const dt = 1 / TURN_FPS;
  // slowing: from turning to standing in 12 frames of 1/24 s, the speed falling a little every frame
  let p = 1, speeds = [turnSpeed(p)];
  for (let i = 0; i < 12; i++) { p = turnPhase(p, false, dt); speeds.push(turnSpeed(p)); }
  near(p, 0, 9, 'standing after half a second');
  ok(speeds.every((v, i) => i === 0 || v <= speeds[i - 1]), 'the speed only falls');
  ok(speeds.every((v, i) => i === 0 || speeds[i - 1] - v <= 0.13), 'never more than an eighth of the full speed from one frame to the next');
  // the angle covered while slowing is half of what half a second at full speed would turn: it does not stop dead
  let covered = 0; p = 1;
  for (let i = 0; i < 1200; i++) { p = turnPhase(p, false, 0.5 / 1200); covered += turnSpeed(p) * 0.5 / 1200; }
  near(covered / 0.5, 0.5, 2, 'half the angle');
  // picking up: the same way back
  p = 0; for (let i = 0; i < 12; i++) p = turnPhase(p, true, dt);
  near(p, 1, 9, 'turning again after half a second');
  eq([turnSpeed(0), turnSpeed(0.5), turnSpeed(1)], [0, 0.5, 1], 'eased in and out');
  // a change of mind halfway goes back from where it is
  p = turnPhase(turnPhase(1, false, 0.25), true, 0.125);
  near(p, 0.75, 6, 'back from halfway');
  eq([turnPhase(0.5, true, -0.1), turnPhase(0, false, 1), turnPhase(1, true, 1)], [0.5, 0, 1], 'no step back in time, no step past either end');
});

test('standing still, the tree schedules nothing: the loop draws while the turn is wanted or still slowing', () => {
  ok(turnDrawn(1, true) && turnDrawn(0, true), 'turning, or about to pick up');
  ok(turnDrawn(0.3, false), 'slowing down');
  ok(!turnDrawn(0, false), 'standing still: no frame, no timer');
});

test('a memory file not written yet has its word, in both languages', () => {
  eq(translate('zh', 'mem.unwritten'), '还没有写入');
  eq(translate('en', 'mem.unwritten'), 'Not written yet');
});
