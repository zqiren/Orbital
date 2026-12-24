// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * 最近 / Recent's rows on the New session page (2026-12-24): the sidebar's own
 * session menu with the same calls, the list following each at once, and
 * "Show more" reaching every session with no project. The api is mocked; the
 * list, feed and unread stores are the real ones.
 */

import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const apiMock = vi.hoisted(() => vi.fn());
vi.mock('../../config', () => ({ api: apiMock, isRemotePhone: false, BASE_URL: '', ApiError: class extends Error {} }));
vi.mock('../../hooks/useWebSocket', () => ({
  useWebSocket: () => ({ on: vi.fn(), off: vi.fn(), connectionState: 'connected' }),
}));
// The real menu, counted: both places must draw this very component.
const menus = vi.hoisted(() => ({ drawn: [] as string[] }));
vi.mock('../SessionMenu', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../SessionMenu')>();
  const Real = actual.default;
  return { default: (p: React.ComponentProps<typeof Real>) => { menus.drawn.push(p.session.session_id); return <Real {...p} />; } };
});

import NewSessionPage from '../NewSessionPage';
import ProjectConversations from '../sidebar/ProjectConversations';
import { __resetWorkbenchFeed, refreshFeed } from '../../hooks/useWorkbenchFeed';
import { __resetCheckedMarks } from '../../hooks/useSeenReplies';
import type { Project, SessionListEntry, WorkbenchFeedRow } from '../../types';

const PROJECTS = [
  { project_id: 'scratch', name: 'Quick Tasks', workspace: '/q', is_scratch: true },
  { project_id: 'p1', name: 'Marketing', workspace: '/a' },
  { project_id: 'p2', name: 'Ops', workspace: '/b' },
] as Project[];
const at = (minsAgo: number) => new Date(Date.now() - minsAgo * 60_000).toISOString();

/** The daemon, as far as these lists go. */
let lists: Record<string, SessionListEntry[]>;
let cards: Set<string>;
let refuse: string | null;
const entry = (id: string, mins: number, over: Partial<SessionListEntry> = {}): SessionListEntry => ({
  session_id: id, session_uuid: `u-${id}`, status: 'idle', name: `Task ${id}`, last_terminal_event: null,
  last_activity_at: at(mins), last_user_at: at(mins), last_reply_at: null, ...over,
});
function feed() {
  const all = Object.entries(lists).flatMap(([pid, rows]) => rows.map((s) => ({ pid, s })));
  const live = all.filter(({ s }) => cards.has(s.session_id));
  return {
    rows: live.map(({ pid, s }) => ({ project_id: pid, ...s, agent: null, ask: null, result_line: null, stop: null }) as unknown as WorkbenchFeedRow),
    recent: all.filter(({ s }) => !cards.has(s.session_id))
      .sort((a, b) => Date.parse(b.s.last_activity_at!) - Date.parse(a.s.last_activity_at!)).slice(0, 10)
      .map(({ pid, s }) => ({ project_id: pid, project_name: pid, session_id: s.session_id, title: s.name, agent: null, updated_at: s.last_activity_at })),
  };
}
const calls = (method: string) => apiMock.mock.calls
  .filter(([, init]) => init?.method === method).map(([path, init]) => [path, init.body ? JSON.parse(init.body) : undefined]);

beforeEach(() => {
  __resetWorkbenchFeed();
  __resetCheckedMarks();
  menus.drawn = [];
  cards = new Set();
  refuse = null;
  // Newest first: p1-a, n0, p2-a, n1, n2 | n3..n17, with n9 pinned; p1-old is older than n2.
  lists = {
    p1: [entry('p1-a', 1), entry('p1-old', 60)],
    p2: [entry('p2-a', 3)],
    scratch: Array.from({ length: 18 }, (_, i) => entry(`n${i}`, i === 0 ? 2 : 10 + i, i === 9 ? { pinned: true } : {})),
  };
  apiMock.mockReset();
  apiMock.mockImplementation(async (path: string, init?: { method?: string; body?: string }) => {
    const method = init?.method ?? 'GET';
    const body = init?.body ? JSON.parse(init.body) : {};
    if (method === refuse) throw new Error('409');
    if (path === '/api/v2/workbench/feed') return feed();
    const list = /^\/api\/v2\/projects\/([^/]+)\/sessions$/.exec(path);
    if (list) return { sessions: lists[list[1]].map((s) => ({ ...s })) };
    const one = /^\/api\/v2\/agents\/([^/]+)\/sessions\/([^/]+)(\/move)?$/.exec(path);
    if (one) {
      const [, pid, sid, move] = one;
      const s = lists[pid].find((x) => x.session_id === sid)!;
      if (method === 'PATCH') Object.assign(s, body);
      if (method === 'DELETE' || move) lists[pid] = lists[pid].filter((x) => x !== s);
      if (move) lists[body.to_project_id].push(s);
      return move ? { project_id: body.to_project_id, session_id: sid } : {};
    }
    return {};
  });
});
afterEach(cleanup);

async function page() {
  await act(async () => { await refreshFeed(); });
  const setRoute = vi.fn();
  render(<NewSessionPage setRoute={setRoute} projects={PROJECTS} agents={[]} />);
  await waitFor(() => expect(within(recent()).getAllByTestId('session-three-dot-trigger')).toHaveLength(5));
  return setRoute;
}
const recent = () => screen.getByTestId('workbench-recent');
const rowEls = () => within(recent()).queryAllByTestId(/^workbench-recent-(?!more)/);
const ids = () => rowEls().map((e) => e.getAttribute('data-testid')!.replace('workbench-recent-', ''));
const li = (id: string) => screen.getByTestId(`workbench-recent-${id}`).closest('li')!;
function pick(host: HTMLElement, action: string) {
  fireEvent.click(within(host).getByTestId('session-three-dot-trigger'));
  fireEvent.click(within(host).getByTestId(`session-action-${action}`));
}
const settle = () => act(async () => { await new Promise((r) => setTimeout(r, 0)); });
const more = () => fireEvent.click(screen.getByTestId('workbench-recent-more'));

const FIRST = ['p1-a', 'n0', 'p2-a', 'n1', 'n2'];

describe('最近 — the sidebar\'s session menu on every row', () => {
  it('both places draw one component, with the same actions; ticking stays in the sidebar', async () => {
    await page();
    expect(ids()).toEqual(FIRST);
    expect(new Set(menus.drawn)).toEqual(new Set(FIRST));
    fireEvent.click(within(li('p1-a')).getByTestId('session-three-dot-trigger'));
    const here = within(li('p1-a')).getAllByRole('menuitem').map((b) => b.getAttribute('data-testid'));
    cleanup();
    menus.drawn = [];
    render(<ProjectConversations projectId="p1" projects={PROJECTS} openId={null} current={false} activeOnly={false}
      kind="all" onOpen={vi.fn()} onDeleted={vi.fn()} onMoved={vi.fn()} onNew={vi.fn()} selectionHere onSelectionStart={vi.fn()} foot={null} />);
    const side = await screen.findByTestId('session-list-item-p1-a');
    expect(menus.drawn).toContain('p1-a');
    fireEvent.click(within(side).getByTestId('session-three-dot-trigger'));
    const there = within(side).getAllByRole('menuitem').map((b) => b.getAttribute('data-testid'));
    expect(here).toEqual(there.filter((x) => x !== 'session-action-select'));
    expect(here).toHaveLength(5);
  });

  it('right-click opens it; opening it does not open the session', async () => {
    const setRoute = await page();
    fireEvent.contextMenu(screen.getByTestId('workbench-recent-n0'));
    expect(within(li('n0')).getByRole('menu')).toBeTruthy();
    expect(setRoute).not.toHaveBeenCalled();
  });

  it.each([['n0', 'scratch'], ['p1-a', 'p1']])('rename %s: the sidebar\'s PATCH, the new name at once and after a refetch', async (id, pid) => {
    await page();
    pick(li(id), 'rename');
    const input = screen.getByTestId('session-rename-input') as HTMLInputElement;
    expect(input.value).toBe(`Task ${id}`);
    fireEvent.change(input, { target: { value: 'Better name' } });
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(li(id).textContent).toContain('Better name');
    await act(async () => { await refreshFeed(); });
    expect(li(id).textContent).toContain('Better name');
    expect(calls('PATCH')).toEqual([[`/api/v2/agents/${pid}/sessions/${id}`, { name: 'Better name' }]]);
  });

  it('a refused rename puts the old name back', async () => {
    const quiet = vi.spyOn(console, 'error').mockImplementation(() => {});
    await page();
    refuse = 'PATCH';
    pick(li('n0'), 'rename');
    fireEvent.change(screen.getByTestId('session-rename-input'), { target: { value: 'Nope' } });
    await act(async () => { fireEvent.keyDown(screen.getByTestId('session-rename-input'), { key: 'Enter' }); });
    await waitFor(() => expect(li('n0').textContent).toContain('Task n0'));
    quiet.mockRestore();
  });

  it('pin: the PATCH, its mark and Unpin; the five stay by recency', async () => {
    await page();
    pick(li('n1'), 'pin'); await settle();
    expect(calls('PATCH')).toEqual([['/api/v2/agents/scratch/sessions/n1', { pinned: true }]]);
    expect(within(li('n1')).getByTestId('session-pin-glyph')).toBeTruthy();
    expect(ids()).toEqual(FIRST);
    fireEvent.click(within(li('n1')).getByTestId('session-three-dot-trigger'));
    expect(within(li('n1')).getByTestId('session-action-pin').textContent).toBe('Unpin');
  });

  it('mark as unread: the sidebar\'s POST and the dot at once', async () => {
    await page();
    for (const id of ['n1', 'p2-a']) {
      pick(li(id), 'mark-unread'); await settle();
      expect(within(li(id)).getByTestId('session-unread-dot')).toBeTruthy();
    }
    expect(calls('POST')).toEqual([
      ['/api/v2/workbench/unread', { project_id: 'scratch', session_id: 'u-n1' }],
      ['/api/v2/workbench/unread', { project_id: 'p2', session_id: 'u-p2-a' }],
    ]);
  });

  it('delete asks first, then the row leaves and the next one comes in', async () => {
    await page();
    pick(li('n0'), 'delete');
    fireEvent.click(screen.getByTestId('session-delete-cancel'));
    expect(calls('DELETE')).toEqual([]);
    pick(li('n0'), 'delete');
    await act(async () => { fireEvent.click(screen.getByTestId('session-delete-confirm-button')); });
    expect(calls('DELETE')).toEqual([['/api/v2/agents/scratch/sessions/n0', undefined]]);
    await waitFor(() => expect(ids()).toEqual(['p1-a', 'p2-a', 'n1', 'n2', 'n3']));
  });

  it('move: a session with no project gets one, in place', async () => {
    await page();
    pick(li('n0'), 'move');
    await act(async () => { fireEvent.click(within(screen.getByTestId('session-move-picker')).getByTestId('wb-opt-project-p2')); });
    expect(calls('POST')).toEqual([['/api/v2/agents/scratch/sessions/n0/move', { to_project_id: 'p2' }]]);
    await waitFor(() => expect(li('n0').textContent).toContain('Ops'));
    expect(ids()).toEqual(FIRST);
  });

  it('a rename here shows in the open sidebar list too', async () => {
    await page();
    render(<ProjectConversations projectId="p1" projects={PROJECTS} openId={null} current={false} activeOnly={false}
      kind="all" onOpen={vi.fn()} onDeleted={vi.fn()} onMoved={vi.fn()} onNew={vi.fn()} selectionHere onSelectionStart={vi.fn()} foot={null} />);
    const side = await screen.findByTestId('session-list-item-p1-a');
    pick(li('p1-a'), 'rename');
    fireEvent.change(screen.getByTestId('session-rename-input'), { target: { value: 'Shared' } });
    await act(async () => { fireEvent.keyDown(screen.getByTestId('session-rename-input'), { key: 'Enter' }); });
    expect(side.textContent).toContain('Shared');
  });
});

describe('最近 — Show more', () => {
  it('goes on with no-project sessions only, pinned first, ten at a time, to the last', async () => {
    const setRoute = await page();
    more();
    expect(ids().slice(5)).toEqual(['n9', 'n3', 'n4', 'n5', 'n6', 'n7', 'n8', 'n10', 'n11', 'n12']);
    more();
    expect(ids().slice(15)).toEqual(['n13', 'n14', 'n15', 'n16', 'n17']);
    expect(ids()).not.toContain('p1-old');
    expect(screen.queryByTestId('workbench-recent-more')).toBeNull();
    fireEvent.click(screen.getByTestId('workbench-recent-n17'));
    expect(setRoute).toHaveBeenCalledWith({ name: 'project', projectId: 'scratch', sessionId: 'n17' });
  });

  it('a session just pinned leads what it reveals', async () => {
    await page();
    more();
    pick(li('n12'), 'pin'); await settle();
    expect(ids().slice(5, 8)).toEqual(['n9', 'n12', 'n3']);
  });

  it('a no-project session that is a card is reached there, with its menu', async () => {
    cards.add('n0');
    lists.scratch[0].status = 'running';
    await page();
    expect(ids()).not.toContain('n0');
    more();
    expect(ids().slice(5, 7)).toEqual(['n9', 'n0']);
    expect(within(li('n0')).getByTestId('session-mark-working')).toBeTruthy();
    expect(within(li('n0')).getByTestId('session-three-dot-trigger')).toBeTruthy();
  });

  it('nothing further: no row', async () => {
    lists.scratch = lists.scratch.slice(0, 3);
    await page();
    expect(screen.queryByTestId('workbench-recent-more')).toBeNull();
  });
});
