// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

// The app's project page: the shared page (src/vendor/project-page, synced
// from the Orbit plugin) through this app's adapter: its data, words, marks,
// and where files open. The page's own pure rules are tested in the shared
// folder's tests/ (they run here too).

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import type { PageArtifact, ProjectPageData } from '@orbital/project-page/index.ts';

let answer: ProjectPageData | null = null;
vi.mock('../../config', async (orig) => ({
  ...(await orig<typeof import('../../config')>()),
  api: vi.fn(async () => answer),
}));
// The canvas pictures need a real canvas; here they are stubs that keep their props.
let treeProps: Array<Record<string, unknown>> = [];
let orbitProps: Record<string, unknown> = {};
vi.mock('@orbital/project-page/Tree.tsx', () => ({ default: (p: Record<string, unknown>) => { treeProps.push(p); return <div data-testid="context-tree" />; } }));
vi.mock('@orbital/project-page/Orbit.tsx', () => ({ default: (p: Record<string, unknown>) => { orbitProps = p; return <div data-testid="context-orbit" />; } }));

import ProjectContextPage, { useProjectStart } from './ProjectContextPage';
import { LocaleProvider } from '../../i18n/LocaleContext';
import { api } from '../../config';

const SAMPLE = Object.values(import.meta.glob('../../vendor/project-page/sample.json', { eager: true, import: 'default' }))[0] as ProjectPageData & { _shape?: unknown };

const mem = (key: 'goals' | 'state' | 'decisions' | 'lessons', n: number) => ({
  key, path: key === 'goals' ? 'orbital/instructions/project_goals.md' : `orbital/${key.toUpperCase()}.md`,
  exists: n > 0, tokens: n * 10, loads: n * 5, budget: key === 'goals' ? null : { soft: 7000, hard: 9000 },
  budget_tokens: key === 'goals' ? null : n * 8, over_soft: false,
  entries: Array.from({ length: key === 'goals' ? 0 : n }, (_, i) => ({ id: `${key}${i}`, text: 't', section: null, created: '2026-11-20', touched: '2026-11-28', by: null, edited: null, pinned: false, tokens: 3 })),
  count: key === 'goals' ? null : n,
});

const art = (rel: string, at: string, agents: Record<string, number> = { 'claude-code': 3 }): PageArtifact => ({
  rel, name: rel.slice(rel.lastIndexOf('/') + 1), dir: rel.includes('/') ? rel.slice(0, rel.lastIndexOf('/')) : '', exists: true,
  document: !/\.(py|json|txt|cjs|js|ts)$/.test(rel), agents, edits: Object.values(agents).reduce((s, x) => s + x, 0), sessions: 1, first_at: at, at, lineage: [],
});

function full(): ProjectPageData {
  return {
    project: { id: 'p1', name: 'Site', workspace: '/Users/x/site', path: '~/site', exists: true },
    sessions: [
      { id: 's1', agent: 'claude-code', title: 'Hero copy', at: '2026-11-28T10:00:00Z', tokens: 1_200_000, artifacts: 1, unfinished: false },
      { id: 's2', agent: 'kimi-code', title: 'Pricing', at: '2026-11-27T10:00:00Z', tokens: null, artifacts: 0, unfinished: true },
      { id: 's3', agent: 'claude-code', title: 'Docs', at: '2026-10-19T10:00:00Z', tokens: 8_800_000, artifacts: 2, unfinished: false },
    ],
    artifacts: [art('site/index.html', '2026-11-28T10:00:00Z'), art('docs/a.md', '2026-10-19T10:00:00Z', { 'claude-code': 5 }), art('docs/guide/b.md', '2026-10-20T10:00:00Z')],
    by_agent: {
      'claude-code': { sessions: 2, tokens: 10_000_000, artifacts: 3, edits: 11, entries: 0 },
      'kimi-code': { sessions: 1, tokens: null, artifacts: 0, edits: 0, entries: 0 },
    },
    tokens: 10_000_000,
    tokens_by_day: [{ day: '2026-10-19', tokens: 8_800_000 }, { day: '2026-10-20', tokens: 0 }, { day: '2026-11-29', tokens: 1_200_000 }],
    memory: { exists: true, loads: 530, files: [mem('goals', 1), mem('state', 2), mem('decisions', 12), mem('lessons', 3)] },
    learnings: 15,
    now: '2026-11-29T10:00:00Z',
  };
}

const blank = (): ProjectPageData => ({ ...full(), sessions: [], artifacts: [], by_agent: {}, tokens: null, learnings: 0,
  memory: { exists: false, loads: 0, files: [mem('goals', 0), mem('state', 0), mem('decisions', 0), mem('lessons', 0)] } });

let n = 0;
async function show(data: ProjectPageData | null, projectId = `p-${++n}`) {
  answer = data;
  const onOpenFile = vi.fn(), onOpenSession = vi.fn();
  const r = await act(async () => render(<LocaleProvider><ProjectContextPage projectId={projectId} projectName="Site" workspace="/Users/x/site" refreshKey={0}
    onOpenFile={onOpenFile} onOpenSession={onOpenSession} /></LocaleProvider>));
  return { onOpenFile, onOpenSession, ...r };
}

const sheet = () => screen.getByTestId('context-sheet');
const isOpen = () => sheet().getAttribute('data-open') === 'true';

beforeEach(() => { answer = null; treeProps = []; orbitProps = {}; localStorage.clear(); window.history.replaceState(null, '', '/'); });
afterEach(cleanup);

describe('ProjectContextPage', () => {
  it('the figures sit over the picture: the total, what today added, sessions per agent, learnings, loads, the first day', async () => {
    await show(full());
    expect(screen.getByTestId('context-name')).toHaveTextContent('Site');
    expect(screen.getByTestId('context-path')).toHaveTextContent('~/site');
    expect(screen.getByTestId('context-path')).toHaveAttribute('title', '/Users/x/site');
    const hero = screen.getByTestId('context-hero');
    const figs = screen.getByTestId('context-figures');
    expect(hero).toContainElement(figs);
    expect(hero).toContainElement(screen.getByTestId('context-tree'));
    expect(screen.getByTestId('context-tokens')).toHaveTextContent('10M');
    expect(screen.getByTestId('context-delta')).toHaveTextContent('+1.2M today');
    expect(screen.getAllByTestId('context-sessions-of').map((x) => x.getAttribute('data-agent'))).toEqual(['claude-code', 'kimi-code']);
    // the app's own agent marks
    expect(within(screen.getAllByTestId('context-sessions-of')[0]).getByRole('img', { name: 'Claude Code' })).toBeInTheDocument();
    expect(screen.getByTestId('context-learnings')).toHaveTextContent('15learnings');
    expect(screen.getByTestId('context-loads')).toHaveTextContent('≈ 530/session');
    // one compact block: the counts on one line, the agents as mark and number only (the word is their tip)
    const line = screen.getByTestId('context-counts');
    expect(line).toContainElement(screen.getByTestId('context-learnings'));
    expect(screen.getAllByTestId('context-sessions-of')[0]).toHaveTextContent(/^2$/);
    expect(screen.getAllByTestId('context-sessions-of')[0]).toHaveAttribute('title', 'Claude Code · 2 sessions');
    // the growth element: the first day at the left, the curve, today's change at the right
    const growth = screen.getByTestId('context-growth');
    expect([...growth.children].map((c) => c.getAttribute('data-testid') ?? c.className)).toEqual(['context-since', 'cx-g-curve', 'context-delta']);
    expect(screen.getByTestId('context-since')).toHaveTextContent(/^Oct 19$/);
  });

  it('pointing at the growth curve names a day, the total then and what it added', async () => {
    await show(full());
    const svg = screen.getByTestId('context-spark');
    svg.getBoundingClientRect = () => ({ left: 0, top: 0, width: 100, height: 20, right: 100, bottom: 20, x: 0, y: 0, toJSON: () => ({}) });
    fireEvent.pointerMove(svg, { clientX: 100, clientY: 5 });
    expect(screen.getByTestId('context-growth-tip')).toHaveTextContent('Nov 2910M+1.2M');
    fireEvent.pointerMove(svg, { clientX: 0, clientY: 5 });
    expect(screen.getByTestId('context-growth-tip')).toHaveTextContent('Oct 198.8M+8.8M');
    fireEvent.pointerLeave(svg);
    expect(screen.queryByTestId('context-growth-tip')).toBeNull();
  });

  it('a backend with no day-by-day series (the plugin): the first day as plain text, no curve, no today figure', async () => {
    const d = full();
    delete d.tokens_by_day;
    await show(d);
    expect(screen.getByTestId('context-tokens')).toHaveTextContent('10M');
    expect(screen.getByTestId('context-since')).toHaveTextContent('Since Oct 19');
    expect(screen.queryByTestId('context-spark')).toBeNull();
    expect(screen.queryByTestId('context-delta')).toBeNull();
  });

  it('the head shows before the answer arrives', async () => {
    await show(null);
    expect(screen.getByTestId('context-name')).toHaveTextContent('Site');
    expect(screen.getByTestId('context-path')).toHaveTextContent('/Users/x/site');
    expect(screen.queryByTestId('context-hero')).toBeNull();
  });

  it('nothing recorded today: the total stands alone (no +0)', async () => {
    const d = full();
    await show({ ...d, tokens_by_day: [...d.tokens_by_day!.slice(0, -1), { day: '2026-11-29', tokens: 0 }] });
    expect(screen.getByTestId('context-tokens')).toHaveTextContent('10M');
    expect(screen.queryByTestId('context-delta')).toBeNull();
  });

  it('no recorded tokens: no total and no delta (never a zero)', async () => {
    await show({ ...full(), tokens: null });
    expect(screen.queryByTestId('context-tokens')).toBeNull();
    expect(screen.queryByTestId('context-delta')).toBeNull();
  });

  it('a brand-new project: no figures, no picture; the navigation line is there, 产出 has nothing to open', async () => {
    await show(blank());
    expect(screen.queryByTestId('context-figures')).toBeNull();
    expect(screen.queryByTestId('context-stage')).toBeNull();
    expect(screen.queryByTestId('context-nav')).toBeNull();
  });

  it('a folder that already holds files draws its tree before any agent worked there, without figures', async () => {
    const own = { ...full().artifacts[0], agents: {}, edits: 0, sessions: 0 };
    await show({ ...blank(), artifacts: [own] });
    expect(screen.getByTestId('context-stage')).toBeInTheDocument();
    expect(screen.queryByTestId('context-figures')).toBeNull();
    expect(screen.queryByTestId('context-nav')).toBeNull();
  });

  it('says how far the project has come: unknown, then empty, untouched or used; empty when it cannot be read', async () => {
    const Probe = ({ id }: { id: string }) => <i data-testid={`start-${id}`}>{useProjectStart(id)}</i>;
    const own = { ...full().artifacts[0], agents: {}, edits: 0, sessions: 0 };
    render(<Probe id="start-later" />);
    expect(screen.getByTestId('start-start-later')).toHaveTextContent('unknown');
    const cases: Array<[string, ProjectPageData | null, string]> = [
      ['e', blank(), 'empty'], ['u', { ...blank(), artifacts: [own] }, 'untouched'], ['d', full(), 'used'], ['x', null, 'empty'],
    ];
    for (const [id, data, want] of cases) {
      render(<Probe id={`s-${id}`} />);
      await show(data, `s-${id}`);
      expect(screen.getByTestId(`start-s-${id}`)).toHaveTextContent(want);
    }
  });

  it('one line under the picture: 产出 N alone while the tree draws the memory files as its roots; no 会话 or 文件 tabs', async () => {
    await show(full());
    const nav = screen.getByTestId('context-nav');
    expect(within(nav).queryAllByTestId('context-memory-row')).toHaveLength(0);
    expect(within(nav).getByTestId('context-artifacts-open')).toHaveTextContent('Artifacts3');
    // the tree opens a root's file through the host's openFile
    expect(treeProps[treeProps.length - 1].openFile).toBeTypeOf('function');
    expect(screen.queryByRole('tablist')).toBeNull();
    expect(screen.queryByText('Sessions')).toBeNull();
    expect(screen.queryByText('Files')).toBeNull();
    expect(screen.queryByTestId('tree-save')).toBeNull();
    // Nothing sits between the line and the composer.
    expect(screen.getByTestId('project-context').lastElementChild).toBe(nav);
  });

  it('with the orbit up, the memory words leave the line (the galaxy draws them in its own bottom row)', async () => {
    const { onOpenFile, onOpenSession } = await show(full());
    fireEvent.click(screen.getByTestId('context-view-orbit'));
    expect(within(screen.getByTestId('context-nav')).queryAllByTestId('context-memory-row')).toHaveLength(0);
    expect(screen.getByTestId('context-artifacts-open')).toHaveTextContent('Artifacts3');
    // the app's side of the galaxy: a session point opens its session, a file or memory point its file
    const p = orbitProps as { openSession: (id: string) => void; openFile: (rel: string) => void; onChoose: (f: string | null, own?: boolean) => void };
    p.openSession('s1');
    expect(onOpenSession).toHaveBeenCalledWith('s1');
    p.openFile('orbital/DECISIONS.md');
    expect(onOpenFile).toHaveBeenCalledWith('orbital/DECISIONS.md');
    // choosing a swarm filters the artifact list to its folder
    await act(async () => p.onChoose('docs', false));
    expect(screen.getByTestId('context-sheet-folder')).toHaveTextContent('docs/');
    expect(within(sheet()).getAllByTestId('context-artifact-row').map((r) => r.getAttribute('title'))).toEqual(['docs/a.md', 'docs/guide/b.md']);
    // a swarm of a folder's own files (one the Tree opens into its parts) lists only those
    await act(async () => p.onChoose('docs', true));
    expect(within(sheet()).getAllByTestId('context-artifact-row').map((r) => r.getAttribute('title'))).toEqual(['docs/a.md']);
  });

  it('no artifact yet: both pictures (the galaxy draws its memory core and sessions); the tree still stands on its roots', async () => {
    localStorage.setItem('orbital:context.picture', 'tree');
    await show({ ...full(), artifacts: [] });
    expect(screen.getByTestId('context-tree')).toBeInTheDocument();
    expect(screen.getByTestId('context-view-orbit')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('context-view-orbit'));
    expect(screen.getByTestId('context-orbit')).toBeInTheDocument();
    expect(within(screen.getByTestId('context-nav')).queryAllByTestId('context-memory-row')).toHaveLength(0);
  });

  it('in Chinese: the page\'s own words', async () => {
    localStorage.setItem('orbital.locale', 'zh');
    try {
      await show(full());
      expect(screen.getByTestId('context-delta')).toHaveTextContent('+1.2M 今天');
      expect(screen.getByTestId('context-artifacts-open')).toHaveTextContent('产出3');
      fireEvent.click(screen.getByTestId('context-view-orbit'));
      expect(screen.getByTestId('context-view-orbit')).toHaveAttribute('aria-label', '轨道');
    } finally { localStorage.removeItem('orbital.locale'); }
  });

  it('产出 raises the artifact sheet; a row opens its file; Esc lowers it', async () => {
    const { onOpenFile } = await show(full());
    expect(isOpen()).toBe(false);
    expect(sheet()).toHaveAttribute('aria-hidden', 'true');
    fireEvent.click(screen.getByTestId('context-artifacts-open'));
    expect(isOpen()).toBe(true);
    expect(screen.getByTestId('context-artifacts-open')).toHaveAttribute('aria-expanded', 'true');
    const rows = within(sheet()).getAllByTestId('context-artifact-row');
    expect(rows.map((r) => r.getAttribute('title'))).toEqual(['docs/a.md', 'site/index.html', 'docs/guide/b.md']); // most edited first
    fireEvent.click(rows[1]);
    expect(onOpenFile).toHaveBeenCalledWith('site/index.html');
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(isOpen()).toBe(false);
  });

  it('the sheet lists the documents first, then the code and data agents wrote, each group named', async () => {
    const d = full();
    await show({ ...d, artifacts: [...d.artifacts, art('src/app.py', '2026-11-28T11:00:00Z', { codex: 40 }), art('data/out.json', '2026-11-20T10:00:00Z')] });
    expect(screen.getByTestId('context-artifacts-open')).toHaveTextContent('Artifacts5');
    fireEvent.click(screen.getByTestId('context-artifacts-open'));
    const rows = within(sheet()).getAllByTestId('context-artifact-row');
    // a heavily edited code file stays below the documents
    expect(rows.map((r) => r.getAttribute('title'))).toEqual(['docs/a.md', 'site/index.html', 'docs/guide/b.md', 'src/app.py', 'data/out.json']);
    expect(within(sheet()).getByTestId('context-group-docs')).toHaveTextContent('Documents3');
    expect(within(sheet()).getByTestId('context-group-other')).toHaveTextContent('Other files2');
    const order = [...sheet().querySelectorAll('[data-testid^="context-group-"], [data-testid="context-artifact-row"]')]
      .map((el) => el.getAttribute('data-testid') === 'context-artifact-row' ? el.getAttribute('title') : el.getAttribute('data-testid'));
    expect(order).toEqual(['context-group-docs', 'docs/a.md', 'site/index.html', 'docs/guide/b.md', 'context-group-other', 'src/app.py', 'data/out.json']);
  });

  it('documents only: the sheet names no group', async () => {
    await show(full());
    fireEvent.click(screen.getByTestId('context-artifacts-open'));
    expect(within(sheet()).queryByTestId('context-group-docs')).toBeNull();
    expect(within(sheet()).queryByTestId('context-group-other')).toBeNull();
  });

  it('a press outside lowers the sheet; a press inside keeps it; 产出 again lowers it', async () => {
    await show(full());
    const btn = screen.getByTestId('context-artifacts-open');
    fireEvent.click(btn);
    fireEvent.pointerDown(within(sheet()).getAllByTestId('context-artifact-row')[0]);
    expect(isOpen()).toBe(true);
    fireEvent.pointerDown(screen.getByTestId('context-name'));
    expect(isOpen()).toBe(false);
    fireEvent.click(btn);
    expect(isOpen()).toBe(true);
    fireEvent.pointerDown(btn);
    fireEvent.click(btn);
    expect(isOpen()).toBe(false);
  });

  it('a file opened from the sheet shows over the page: presses and Esc there leave the sheet up', async () => {
    await show(full());
    fireEvent.click(screen.getByTestId('context-artifacts-open'));
    const over = document.createElement('div');
    over.setAttribute('data-testid', 'context-file-view');
    const back = document.createElement('button');
    over.appendChild(back);
    document.body.appendChild(over);
    fireEvent.pointerDown(back);
    fireEvent.keyDown(back, { key: 'Escape' });
    expect(isOpen()).toBe(true);
    over.remove();
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(isOpen()).toBe(false);
  });

  it('the tree is the default; the orbit, once chosen, is remembered on this device', async () => {
    const first = await show(full(), 'p-view');
    expect(screen.getByTestId('context-tree')).toBeInTheDocument();
    expect(screen.getByTestId('context-view-tree')).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(screen.getByTestId('context-view-orbit'));
    expect(screen.getByTestId('context-orbit')).toBeInTheDocument();
    expect(screen.queryByTestId('context-tree')).toBeNull();
    expect(localStorage.getItem('orbital:context.picture')).toBe('orbit');
    first.unmount();
    await show(full(), 'p-view');
    expect(screen.getByTestId('context-orbit')).toBeInTheDocument();
  });

  it('the tree grows in once when the page opens, not again once it drew', async () => {
    await show(full());
    const last = () => treeProps[treeProps.length - 1];
    expect(typeof (last().intro as () => unknown)()).toBe('function');
    await act(async () => { (last().onGrown as () => void)(); });
    expect((last().intro as () => unknown)()).toBeUndefined();
  });

  it('the tree grows in once when the page opens, not again when it is switched back', async () => {
    await show(full());
    const ask = () => (treeProps[treeProps.length - 1].intro as () => unknown)();
    expect(typeof ask()).toBe('function');
    fireEvent.click(screen.getByTestId('context-view-orbit'));
    treeProps = [];
    fireEvent.click(screen.getByTestId('context-view-tree'));
    expect(treeProps.length).toBeGreaterThan(0);
    expect(ask()).toBeUndefined();
  });

  it('a folder chosen in the orbit raises the sheet on that folder; clearing it shows them all', async () => {
    localStorage.setItem('orbital:context.picture', 'orbit');
    await show(full());
    await act(async () => { (orbitProps.onChoose as (f: string | null) => void)('docs'); });
    expect(isOpen()).toBe(true);
    expect(screen.getByTestId('context-sheet-folder')).toHaveTextContent('docs/');
    expect(within(sheet()).getAllByTestId('context-artifact-row').map((r) => r.getAttribute('title'))).toEqual(['docs/a.md', 'docs/guide/b.md']);
    expect(orbitProps.chosen).toBe('docs');
    fireEvent.click(within(screen.getByTestId('context-sheet-folder')).getByRole('button'));
    expect(within(sheet()).getAllByTestId('context-artifact-row')).toHaveLength(3);
    await act(async () => { (orbitProps.onChoose as (f: string | null) => void)(null); });
    expect(isOpen()).toBe(false);
  });

  it('a stored answer (stale) is drawn at once, then the fresh one replaces it', async () => {
    const urls: string[] = [];
    let release: () => void = () => {};
    const later = new Promise<void>((r) => { release = r; });
    vi.mocked(api).mockImplementation(async (url: string) => {
      urls.push(url);
      if (url.endsWith('?fresh=1')) { await later; return { ...full(), stale: false }; }
      return { ...full(), tokens: 5_000_000, stale: true };
    });
    try {
      await show(full(), 'p-stale');
      expect(screen.getByTestId('context-tokens')).toHaveTextContent('5M');
      expect(urls).toEqual(['/api/v2/projects/p-stale/context', '/api/v2/projects/p-stale/context?fresh=1']);
      await act(async () => { release(); await later; });
      expect(screen.getByTestId('context-tokens')).toHaveTextContent('10M');
    } finally { vi.mocked(api).mockImplementation(async () => answer); }
  });

  it('a fresh answer is not asked for twice', async () => {
    vi.mocked(api).mockClear();
    await show({ ...full(), stale: false } as ProjectPageData);
    expect(vi.mocked(api)).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId('context-tokens')).toHaveTextContent('10M');
  });

  it('the shared shape\'s sample answer renders as a page', async () => {
    const sample = { ...SAMPLE };
    delete sample._shape;
    await show(sample);
    // the headline counts every recorded token, cached re-reads included
    expect(screen.getByTestId('context-tokens')).toHaveTextContent('1.2M');
    expect(screen.getByTestId('context-delta')).toHaveTextContent('+300k today');
    expect(screen.getByTestId('context-artifacts-open')).toHaveTextContent('Artifacts1');
  });
});
