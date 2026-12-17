// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * The Workbench (2026-12-17): what arrived without the user. Title, stage,
 * 添加来源 (the existing Task sources panel), the arrivals list. No composer,
 * no summary line, no section headers. The api client is mocked; the stores
 * are the real module stores.
 */

import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const apiMock = vi.hoisted(() => vi.fn());
vi.mock('../config', () => ({ api: apiMock, isRemotePhone: false, BASE_URL: '' }));

import WorkbenchPage from './WorkbenchPage';
import { __resetWorkbenchFeed } from '../hooks/useWorkbenchFeed';
import { __resetSources, refreshSources } from './sources/sourcesStore';
import { __resetCheckedMarks } from '../hooks/useSeenReplies';
import type { Project, WorkbenchArrivalRow } from '../types';

const NOW = Date.now();
const iso = (minsAgo: number) => new Date(NOW - minsAgo * 60_000).toISOString();

const PROJECTS: Project[] = [
  { project_id: 'scratch', name: 'Quick Tasks', workspace: '/ws/q', is_scratch: true } as Project,
  { project_id: 'proj-a', name: 'Marketing', workspace: '/ws/a' } as Project,
  { project_id: 'proj-b', name: 'Ops', workspace: '/ws/b' } as Project,
];

const GH = { source_id: 'src_1', type: 'github', name: 'GitHub', arrival_id: 'arr_1' };
const SOURCE = {
  id: 'src_1', type: 'github', family: 'account', name: '', display_name: 'GitHub', label: 'mira', on: true,
  is_new: false, registered_by: null, status: 'ok', failure: null, last_check_at: iso(1), waiting: 0, held: 0,
  catch_up: null, created_at: iso(60),
};

function arrival(over: Partial<WorkbenchArrivalRow> & { session_id: string }): WorkbenchArrivalRow {
  return {
    project_id: 'proj-a', name: 'A task', agent: null, kind: 'auto', source: null,
    arrived_at: iso(10), status: 'idle', worker_running: false, last_user_at: iso(10),
    last_reply_at: null, checked_reply_at: null, ...over,
  };
}

const ROWS: WorkbenchArrivalRow[] = [
  arrival({ session_id: 'gh1', kind: 'source', source: GH, name: 'Cart total is wrong', status: 'running', arrived_at: iso(4) }),
  arrival({ session_id: 'cron', kind: 'automation', trigger_type: 'schedule', agent: 'codex', project_id: 'proj-b', name: "[Triggered by schedule 'Nightly digest']…", arrived_at: iso(60), last_user_at: iso(60), last_reply_at: iso(50) }),
  arrival({ session_id: 'auto1', kind: 'auto', project_id: 'scratch', name: 'Book the dentist', arrived_at: iso(30), needs_you: { kind: 'question', text: 'which day?', source: 'manager' } }),
];

let routes: Record<string, (init?: { method?: string; body?: string }) => unknown>;
function setApi(map: typeof routes) {
  routes = map;
  apiMock.mockImplementation((path: string, init?: { method?: string; body?: string }) => {
    const handler = routes[`${init?.method ?? 'GET'} ${path}`];
    return handler ? Promise.resolve(handler(init)) : Promise.resolve({});
  });
}

async function renderPage(rows: WorkbenchArrivalRow[] = ROWS, sources: unknown[] = [SOURCE], phone = false) {
  setApi({
    'GET /api/v2/workbench/arrivals': () => ({ rows, window_days: 14 }),
    'GET /api/v2/sources': () => ({ sources, waiting: 0 }),
    'GET /api/v2/sources/catalog': () => ({
      platform: 'mac',
      types: [
        { type: 'github', family: 'account', available: true, unavailable_reason: null, platforms: [], interval_s: 60, lossy: false, connect: { method: 'cli_account', cli: 'gh' }, kinds: [], setup_link: null, agent_prompt: null },
        { type: 'website', family: 'check', available: true, unavailable_reason: null, platforms: [], interval_s: 60, lossy: false, connect: { method: 'fields', fields: [] }, kinds: [], setup_link: null, agent_prompt: null },
      ],
    }),
  });
  await act(async () => { await refreshSources(); });
  const setRoute = vi.fn();
  render(<WorkbenchPage setRoute={setRoute} projects={PROJECTS} phone={phone} />);
  await waitFor(() => expect(apiMock.mock.calls.some((c) => c[0] === '/api/v2/workbench/arrivals')).toBe(true));
  return { setRoute };
}

afterEach(cleanup);
beforeEach(() => {
  apiMock.mockReset();
  __resetWorkbenchFeed();
  __resetCheckedMarks();
  __resetSources();
});

describe('Workbench page — what arrived without the user', () => {
  it('title, stage, 添加来源, then the arrivals newest first; no composer, summary or headers', async () => {
    await renderPage();
    await waitFor(() => expect(screen.getByTestId('workbench-arrivals')).toBeInTheDocument());
    const col = screen.getByTestId('workbench-column');
    const order = [...col.children].map((el) => el.getAttribute('data-testid') ?? el.className);
    expect(order).toEqual(['workbench-title', 'wb-stage', 'wb6-bar', 'workbench-arrivals']);
    expect(screen.getByTestId('workbench-title')).toHaveTextContent('Workbench');
    expect(screen.queryByTestId('wb-composer-input')).toBeNull();
    expect(screen.queryByTestId('workbench-summary')).toBeNull();
    const rows = within(screen.getByTestId('workbench-arrivals')).getAllByRole('button');
    expect(rows.map((r) => r.getAttribute('data-testid'))).toEqual([
      'workbench-arrival-gh1', 'workbench-arrival-auto1', 'workbench-arrival-cron',
    ]);
  });

  it('a row: state mark, source or agent mark, title, project (or a muted 无项目), time; a click opens the session', async () => {
    const { setRoute } = await renderPage();
    const gh = await screen.findByTestId('workbench-arrival-gh1');
    expect(gh.querySelector('.session-spin')).not.toBeNull();
    expect(gh.querySelector('.src-mk[data-type="github"]')).not.toBeNull();
    expect(gh).toHaveTextContent('Cart total is wrong');
    expect(gh).toHaveTextContent('Marketing');
    const auto = screen.getByTestId('workbench-arrival-auto1');
    expect(auto.querySelector('.mk-need')).not.toBeNull();
    expect(auto.querySelector('.wb6-proj.none')).toHaveTextContent('No project');
    const cron = screen.getByTestId('workbench-arrival-cron');
    expect(cron).toHaveTextContent('Nightly digest');
    expect(cron.querySelector('.session-unread-dot')).not.toBeNull();
    fireEvent.click(gh);
    expect(setRoute).toHaveBeenCalledWith({ name: 'project', projectId: 'proj-a', sessionId: 'gh1' });
  });

  it('the stage: one tile per source with its count, automations one tile, the router\'s today count, project tiles', async () => {
    await renderPage();
    await screen.findByTestId('workbench-arrival-gh1');
    expect(screen.getByTestId('wb-stage-source-src_1')).toHaveTextContent('GitHub');
    expect(screen.getByTestId('wb-stage-source-src_1')).toHaveTextContent('1');
    expect(screen.getByTestId('wb-stage-source-automation')).toHaveTextContent('Automation');
    expect(screen.getByTestId('wb-stage-today')).toHaveTextContent('3');
    expect(screen.getByTestId('wb-stage-today')).toHaveTextContent('Today');
    expect(screen.getByTestId('wb-stage-need-scratch')).toHaveTextContent('1');
    expect(screen.getByTestId('wb-stage-project-scratch')).toHaveTextContent('No project');
  });

  it('hovering a source dims the list to its rows; a click pins it, a second click lets it go', async () => {
    await renderPage();
    await screen.findByTestId('workbench-arrival-gh1');
    const list = screen.getByTestId('workbench-arrivals');
    const tile = screen.getByTestId('wb-stage-source-src_1');
    fireEvent.mouseEnter(tile);
    expect(list.className).toContain('is-filter');
    const hits = [...list.querySelectorAll('li.hit button')].map((b) => b.getAttribute('data-testid'));
    expect(hits).toEqual(['workbench-arrival-gh1']);
    fireEvent.mouseLeave(tile);
    expect(list.className).not.toContain('is-filter');
    fireEvent.click(tile);
    expect(tile.className).toContain('pinned');
    expect(list.className).toContain('is-filter');
    fireEvent.click(tile);
    expect(list.className).not.toContain('is-filter');
  });

  it('a "?" filters to the rows waiting on the user there; a click elsewhere releases a pin', async () => {
    await renderPage();
    await screen.findByTestId('workbench-arrival-gh1');
    fireEvent.click(screen.getByTestId('wb-stage-need-scratch'));
    const list = screen.getByTestId('workbench-arrivals');
    expect([...list.querySelectorAll('li.hit button')].map((b) => b.getAttribute('data-testid'))).toEqual(['workbench-arrival-auto1']);
    fireEvent.pointerDown(document.body);
    await waitFor(() => expect(list.className).not.toContain('is-filter'));
  });

  it('添加来源 opens the Task sources panel in the docked pane; a second press closes it', async () => {
    await renderPage();
    const add = screen.getByTestId('workbench-add-source');
    expect(add).toHaveTextContent('Add source');
    expect(add.className).toContain('new-session-raised');
    fireEvent.click(add);
    expect(screen.getByTestId('wb-sources-pane')).toHaveAttribute('data-variant', 'dock');
    expect(screen.getByTestId('src-panel')).toBeInTheDocument();
    fireEvent.click(add);
    expect(screen.queryByTestId('wb-sources-pane')).toBeNull();
  });

  it('no source and nothing arrived: ghost sources from the catalog open their connect form; ghost projects; no list', async () => {
    await renderPage([], []);
    const ghost = await screen.findByTestId('wb-stage-connect-github');
    expect(ghost.className).toContain('is-ghost');
    expect(screen.getByTestId('wb-stage-connect-website')).toBeInTheDocument();
    expect(screen.queryByTestId('workbench-arrivals')).toBeNull();
    expect(screen.queryByTestId('wb-stage-today')).toBeNull();
    const pj = within(screen.getByTestId('wb-stage-projects'));
    expect(pj.getByText('Marketing').closest('.st-tile')?.className).toContain('is-ghost');
    fireEvent.click(ghost);
    expect(screen.getByTestId('wb-sources-pane')).toBeInTheDocument();
    await waitFor(() => expect(screen.getByTestId('src-panel')).toHaveAttribute('data-view', 'new'));
  });

  it('a click on a source tile opens its details in the docked pane (and pins its rows); Enter does the same', async () => {
    await renderPage();
    await screen.findByTestId('workbench-arrival-gh1');
    routes['GET /api/v2/sources/src_1'] = () => ({ ...SOURCE, kinds: {}, account: 'mira', config: {}, secrets: {}, command: null, instruction: '', history: [], history_more: false });
    const tile = screen.getByTestId('wb-stage-source-src_1');
    await act(async () => { fireEvent.click(tile); });
    expect(screen.getByTestId('wb-sources-pane')).toBeInTheDocument();
    await waitFor(() => expect(screen.getByTestId('src-panel')).toHaveAttribute('data-view', 'detail'));
    expect(await screen.findByTestId('src-detail')).toHaveAttribute('data-id', 'src_1');
    expect(screen.getByTestId('workbench-arrivals').className).toContain('is-filter');
    // Back in the pane goes to the list; Enter on the tile opens the detail again.
    fireEvent.click(screen.getByTestId('src-back'));
    await waitFor(() => expect(screen.getByTestId('src-panel')).toHaveAttribute('data-view', 'list'));
    await act(async () => { fireEvent.keyDown(tile, { key: 'Enter' }); });
    await waitFor(() => expect(screen.getByTestId('src-panel')).toHaveAttribute('data-view', 'detail'));
  });

  it('the automation tile keeps its click: it pins, no pane opens', async () => {
    await renderPage();
    await screen.findByTestId('workbench-arrival-gh1');
    const tile = screen.getByTestId('wb-stage-source-automation');
    fireEvent.click(tile);
    expect(tile.className).toContain('pinned');
    expect(screen.queryByTestId('wb-sources-pane')).toBeNull();
  });

  it('off sources fold into "+N" under the column: not a tile, no thread; hover filters to their rows; a click opens the list and pins nothing', async () => {
    const off = (n: number, type = 'command') => ({ ...SOURCE, id: `src_off${n}`, type, family: 'external', display_name: `Check ${n}`, label: null, on: false, is_new: false, last_check_at: null });
    const OFF_ROW = arrival({ session_id: 'offrow', kind: 'source', source: { source_id: 'src_off1', type: 'command', name: 'Check 1', arrival_id: 'x' }, arrived_at: iso(90) });
    await renderPage([...ROWS, OFF_ROW], [SOURCE, off(1), off(2, 'website'), off(3), off(4)]);
    await screen.findByTestId('workbench-arrival-gh1');
    const col = screen.getByTestId('wb-stage-sources');
    expect([...col.querySelectorAll('.st-tile')].map((el) => el.getAttribute('data-testid'))).toEqual([
      'wb-stage-source-src_1', 'wb-stage-source-automation',
    ]);
    const fold = screen.getByTestId('wb-stage-sources-more');
    expect(fold.tagName).toBe('BUTTON');
    expect(fold.closest('.st-tile')).toBeNull();
    expect(fold).not.toHaveAttribute('data-src');
    // Three marks (in drawing order), then "+N" for all four; no word beside it.
    expect([...fold.querySelectorAll('.src-mk')].map((el) => el.getAttribute('data-type'))).toEqual(['command', 'website', 'command']);
    expect(fold).toHaveTextContent(/^\+4$/);
    expect(fold).toHaveAttribute('title', 'Check 1 · Check 2 · Check 3 · Check 4');
    expect(fold).toHaveAttribute('aria-label', 'Other sources: Check 1, Check 2, Check 3, Check 4');
    // The folded source's arrival has no thread from the left: no route starts at the fold.
    expect(document.querySelectorAll('[data-key^="sources-more"]')).toHaveLength(0);
    fireEvent.mouseEnter(fold);
    const list = screen.getByTestId('workbench-arrivals');
    expect([...list.querySelectorAll('li.hit button')].map((b) => b.getAttribute('data-testid'))).toEqual(['workbench-arrival-offrow']);
    expect(fold.className).toContain('hot');
    fireEvent.mouseLeave(fold);
    expect(list.className).not.toContain('is-filter');
    await act(async () => { fireEvent.click(fold); });
    await waitFor(() => expect(screen.getByTestId('src-panel')).toHaveAttribute('data-view', 'list'));
    expect(screen.getAllByTestId('src-row')).toHaveLength(5);
    expect(document.querySelectorAll('.wb-stage .pinned')).toHaveLength(0);
    expect(list.className).not.toContain('is-filter');
  });

  it('sources registered and never switched on: an "N new sources" link under the column (not a tile); a click opens the list with them first and lets a pin go', async () => {
    const fresh = (n: number) => ({ ...SOURCE, id: `src_new${n}`, type: 'command', family: 'external', display_name: `New ${n}`, on: false, is_new: true, last_check_at: null });
    await renderPage(ROWS, [SOURCE, fresh(1), fresh(2)]);
    await screen.findByTestId('workbench-arrival-gh1');
    const col = screen.getByTestId('wb-stage-sources');
    expect([...col.querySelectorAll('.st-tile')].map((el) => el.getAttribute('data-testid'))).toEqual([
      'wb-stage-source-src_1', 'wb-stage-source-automation',
    ]);
    // A pinned filter lets go when the link opens the list.
    fireEvent.mouseEnter(screen.getByTestId('wb-stage-source-automation'));
    fireEvent.click(screen.getByTestId('wb-stage-source-automation'));
    fireEvent.mouseLeave(screen.getByTestId('wb-stage-source-automation'));
    expect(screen.getByTestId('workbench-arrivals').className).toContain('is-filter');
    const link = screen.getByTestId('wb-stage-new-sources');
    expect(link.tagName).toBe('BUTTON');
    expect(link.closest('.st-tile')).toBeNull();
    expect(link).toHaveTextContent(/^2 new sources$/);
    expect(screen.queryByTestId('wb-stage-sources-more')).toBeNull();
    await act(async () => { fireEvent.click(link); });
    await waitFor(() => expect(screen.getByTestId('src-panel')).toHaveAttribute('data-view', 'list'));
    expect(screen.getAllByTestId('src-row').map((r) => r.getAttribute('data-id'))).toEqual(['src_new1', 'src_new2', 'src_1']);
    expect(screen.getByTestId('src-turn-on-all')).toHaveTextContent('Turn on all');
    expect(screen.getByTestId('workbench-arrivals').className).not.toContain('is-filter');
  });

  it('folded and new on one line, folded first; one new source reads in the singular; neither, no line', async () => {
    const fresh = { ...SOURCE, id: 'src_new1', type: 'command', family: 'external', display_name: 'New 1', on: false, is_new: true, last_check_at: null };
    const off = { ...fresh, id: 'src_off1', display_name: 'Off 1', is_new: false };
    await renderPage(ROWS, [SOURCE, off, fresh]);
    const foot = await screen.findByTestId('wb-stage-foot');
    expect([...foot.children].map((el) => el.getAttribute('data-testid'))).toEqual(['wb-stage-sources-more', 'wb-stage-new-sources']);
    expect(screen.getByTestId('wb-stage-new-sources')).toHaveTextContent(/^1 new source$/);
    cleanup();
    await renderPage(ROWS, [SOURCE]);
    await screen.findByTestId('workbench-arrival-gh1');
    expect(screen.queryByTestId('wb-stage-foot')).toBeNull();
  });

  it('no tile but new sources: the link alone, not the empty catalog', async () => {
    const fresh = { ...SOURCE, id: 'src_new1', type: 'command', family: 'external', display_name: 'New 1', on: false, is_new: true, last_check_at: null };
    await renderPage([], [fresh]);
    expect(await screen.findByTestId('wb-stage-new-sources')).toBeInTheDocument();
    expect(screen.queryByTestId('wb-stage-connect-github')).toBeNull();
    expect(screen.getByTestId('wb-stage-sources').querySelectorAll('.st-tile')).toHaveLength(0);
  });

  it('phone: no stage; the title, 添加来源 and the list', async () => {
    await renderPage(ROWS, [SOURCE], true);
    await screen.findByTestId('workbench-arrival-gh1');
    expect(screen.queryByTestId('wb-stage')).toBeNull();
    expect(screen.getByTestId('workbench-add-source')).toBeInTheDocument();
  });
});
