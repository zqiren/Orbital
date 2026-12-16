// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * 2026-12-17: tick sessions in a column, move them together, or make a
 * project from them (Move picker → 新建项目… → the sheet → 创建).
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type { Project, SessionListEntry } from '../../types';

let mockSessions: SessionListEntry[] = [];
const moveSessionMock = vi.fn(async (sid: string, to: string, _minMs?: number) => {
  mockSessions = mockSessions.filter((s) => s.session_id !== sid);
  return { project_id: to, session_id: sid };
});

vi.mock('../../hooks/useSessions', () => ({
  useSessions: () => ({
    sessions: mockSessions,
    loading: false,
    error: null,
    refresh: vi.fn(),
    renameSession: vi.fn(),
    pinSession: vi.fn(),
    deleteSession: vi.fn(),
    moveSession: moveSessionMock,
  }),
}));
vi.mock('../../hooks/useWebSocket', () => ({
  useWebSocket: () => ({ on: vi.fn(), off: vi.fn(), connectionState: 'connected', subscribe: vi.fn() }),
}));

type ApiCall = [string, { method?: string; body?: string } | undefined];
const apiCalls: ApiCall[] = [];
let apiImpl: (path: string, init?: { method?: string; body?: string }) => unknown = () => ({});
vi.mock('../../config', () => {
  class ApiError extends Error {
    constructor(public status: number, public detail: string) { super(detail); }
  }
  return {
    api: vi.fn(async (path: string, init?: { method?: string; body?: string }) => {
      apiCalls.push([path, init]);
      return apiImpl(path, init);
    }),
    ApiError,
    isRemotePhone: false,
  };
});
vi.mock('../FolderBrowserPanel', () => ({
  default: ({ onSelect }: { onSelect: (p: string) => void }) => (
    <button type="button" data-testid="fake-pick" onClick={() => onSelect('/tmp/新项目')}>pick</button>
  ),
}));

import { SessionSidebar } from '../SessionSidebar';
import { __resetCheckedMarks } from '../../hooks/useSeenReplies';
import { OPEN_PROJECT_EVENT } from '../../utils/launchProject';

const minsAgo = (m: number) => new Date(Date.now() - m * 60_000).toISOString();
const row = (id: string, m: number, o: Partial<SessionListEntry> = {}): SessionListEntry => ({
  session_id: id, session_uuid: `u-${id}`, status: 'idle', last_terminal_event: null,
  last_activity_at: minsAgo(m), name: `Session ${id}`, ...o,
});

const PROJECTS = [
  { project_id: 'scratch', name: 'Quick Tasks', workspace: '/w/qt', is_scratch: true },
  { project_id: 'p1', name: 'Finance', workspace: '/w/fin' },
] as unknown as Project[];

const TOGGLE = { metaKey: true, ctrlKey: true };

function seed() {
  mockSessions = [
    row('a', 1), row('b', 2), row('c', 3),
    row('wt', 4, { worktree: { path: '/w/x', branch: 'orbital/x' } }),
    row('d', 5),
  ];
}

function renderSidebar(props: Partial<Parameters<typeof SessionSidebar>[0]> = {}) {
  return render(
    <SessionSidebar
      projectId="scratch"
      projects={PROJECTS}
      onSessionSelect={vi.fn()}
      {...props}
    />,
  );
}

const item = (id: string) => screen.getByTestId(`session-list-item-${id}`);
const ticked = () => within(screen.getByTestId('session-list')).queryAllByRole('checkbox', { checked: true })
  .map((c) => c.closest('[data-testid^="session-list-item-"]')!.getAttribute('data-testid')!.replace('session-list-item-', ''));

beforeEach(() => {
  seed();
  apiCalls.length = 0;
  apiImpl = () => ({});
  moveSessionMock.mockClear();
  __resetCheckedMarks();
});
afterEach(() => cleanup());

describe('selecting rows', () => {
  it('Cmd/Ctrl-click ticks a row without opening it; every tickable row then shows a checkbox in its mark slot', () => {
    const onSessionSelect = vi.fn();
    renderSidebar({ onSessionSelect });
    expect(screen.queryByTestId('session-select-box')).toBeNull();
    fireEvent.click(item('b'), TOGGLE);
    expect(onSessionSelect).not.toHaveBeenCalled();
    expect(ticked()).toEqual(['b']);
    expect(within(item('a')).getByTestId('session-select-box')).toBeInTheDocument();
    expect(within(item('a')).queryByTestId('session-status-glyph')).toBeNull();
    // The worktree session cannot move: no checkbox, its mark stays.
    expect(within(item('wt')).queryByTestId('session-select-box')).toBeNull();
    expect(within(item('wt')).getByTestId('session-status-glyph')).toBeInTheDocument();
  });

  it('while selecting, a plain click toggles instead of opening; Enter too', () => {
    const onSessionSelect = vi.fn();
    renderSidebar({ onSessionSelect });
    fireEvent.click(item('b'), TOGGLE);
    fireEvent.click(item('c'));
    fireEvent.keyDown(item('a'), { key: 'Enter' });
    expect(ticked().sort()).toEqual(['a', 'b', 'c']);
    fireEvent.click(item('b'));
    expect(ticked().sort()).toEqual(['a', 'c']);
    expect(onSessionSelect).not.toHaveBeenCalled();
  });

  it('a row that cannot move is never ticked (its click opens it)', () => {
    const onSessionSelect = vi.fn();
    renderSidebar({ onSessionSelect });
    fireEvent.click(item('wt'), TOGGLE);
    expect(ticked()).toEqual([]);
    expect(onSessionSelect).toHaveBeenCalledWith('wt');
  });

  it('Shift-click ticks the range from the last toggled row, skipping what cannot move', () => {
    renderSidebar();
    fireEvent.click(item('b'), TOGGLE);
    fireEvent.click(item('d'), { shiftKey: true });
    expect(ticked().sort()).toEqual(['b', 'c', 'd']);
  });

  it('Shift-click with nothing ticked starts from the open session', () => {
    renderSidebar({ selectedSessionId: 'a' });
    fireEvent.click(item('c'), { shiftKey: true });
    expect(ticked().sort()).toEqual(['a', 'b', 'c']);
  });

  it('⋯ → 选择 (just above Move) starts a selection with that row', () => {
    renderSidebar();
    fireEvent.click(within(item('c')).getByTestId('session-three-dot-trigger'));
    const items = screen.getAllByRole('menuitem').map((b) => b.getAttribute('data-testid'));
    expect(items.indexOf('session-action-select')).toBe(items.indexOf('session-action-move') - 1);
    fireEvent.click(screen.getByTestId('session-action-select'));
    expect(ticked()).toEqual(['c']);
  });

  it('Esc clears; the ✕ clears', () => {
    renderSidebar();
    fireEvent.click(item('a'), TOGGLE);
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(ticked()).toEqual([]);
    expect(screen.queryByTestId('session-selbar')).toBeNull();
    fireEvent.click(item('a'), TOGGLE);
    fireEvent.click(screen.getByTestId('session-selbar-clear'));
    expect(screen.queryByTestId('session-select-box')).toBeNull();
  });

  it('no selection where rows have no menus (the phone)', () => {
    const onSessionSelect = vi.fn();
    renderSidebar({ rowMenus: false, onSessionSelect });
    fireEvent.click(item('a'), TOGGLE);
    expect(onSessionSelect).toHaveBeenCalledWith('a');
    expect(screen.queryByTestId('session-selbar')).toBeNull();
  });

  it('a project switch starts with nothing ticked', () => {
    const r = renderSidebar();
    fireEvent.click(item('a'), TOGGLE);
    r.rerender(<SessionSidebar projectId="p1" projects={PROJECTS} onSessionSelect={vi.fn()} />);
    expect(screen.queryByTestId('session-selbar')).toBeNull();
  });
});

describe('the bar', () => {
  it('shows the count while something is ticked, and pads the list so it covers no row', () => {
    renderSidebar();
    expect(screen.getByTestId('session-list').className).not.toContain('has-selbar');
    fireEvent.click(item('a'), TOGGLE);
    expect(screen.getByTestId('session-selbar-count')).toHaveTextContent('1 selected');
    fireEvent.click(item('b'));
    expect(screen.getByTestId('session-selbar-count')).toHaveTextContent('2 selected');
    expect(screen.getByTestId('session-selbar-move')).toHaveTextContent('Move to…');
    expect(screen.getByTestId('session-list').className).toContain('has-selbar');
  });

  it('移动到… opens the picker with 新建项目… first; picking a project moves every ticked session, in order', async () => {
    const onSessionMoved = vi.fn();
    renderSidebar({ onSessionMoved });
    fireEvent.click(item('a'), TOGGLE);
    fireEvent.click(item('c'));
    fireEvent.click(screen.getByTestId('session-selbar-move'));
    const pop = screen.getByTestId('session-select-picker');
    expect(pop.firstElementChild).toHaveAttribute('data-testid', 'wb-opt-new-project');
    await act(async () => { fireEvent.click(screen.getByTestId('wb-opt-project-p1')); });
    expect(moveSessionMock.mock.calls.map((c) => [c[0], c[1]])).toEqual([['a', 'p1'], ['c', 'p1']]);
    expect(onSessionMoved).toHaveBeenCalledWith('a', 'p1');
    expect(onSessionMoved).toHaveBeenCalledWith('c', 'p1');
  });

  it('a session that fails stays ticked and is reported; the rest move', async () => {
    moveSessionMock.mockImplementationOnce(async () => { throw new Error('409 moving'); });
    renderSidebar();
    fireEvent.click(item('a'), TOGGLE);
    fireEvent.click(item('b'));
    fireEvent.click(screen.getByTestId('session-selbar-move'));
    await act(async () => { fireEvent.click(screen.getByTestId('wb-opt-project-p1')); });
    await waitFor(() => expect(screen.getByTestId('session-select-notice')).toHaveTextContent('1 session was not moved'));
    expect(moveSessionMock).toHaveBeenCalledTimes(2);
  });

  it('⋯ → Move on a ticked row acts on the whole selection', async () => {
    renderSidebar();
    fireEvent.click(item('a'), TOGGLE);
    fireEvent.click(item('b'));
    fireEvent.click(within(item('b')).getByTestId('session-three-dot-trigger'));
    fireEvent.click(screen.getByTestId('session-action-move'));
    expect(screen.queryByTestId('session-move-picker')).toBeNull();
    await act(async () => { fireEvent.click(within(screen.getByTestId('session-select-picker')).getByTestId('wb-opt-project-p1')); });
    expect(moveSessionMock.mock.calls.map((c) => c[0])).toEqual(['a', 'b']);
  });
});

describe('新建项目… → the sheet → 创建', () => {
  function routes(over: Record<string, unknown> = {}) {
    apiImpl = (path, init) => {
      if (path.startsWith('/api/v2/project-for-folder')) return over.find ?? { project: null };
      if (path.includes('/created-files?')) return { scratch: true, count: over.count ?? 3, files: [] };
      if (path.endsWith('/created-files/copy')) return { copied: ['x'], kept_existing: [], missing: [], refused: [] };
      if (path === '/api/v2/projects' && init?.method === 'POST') {
        if (over.createFails) throw over.createFails;
        return { project_id: 'pnew', name: '新项目', workspace: '/tmp/新项目' };
      }
      return {};
    };
  }

  it('creates, moves the ticked sessions, copies their files, then opens the new project on the open session', async () => {
    routes();
    const opened = vi.fn();
    window.addEventListener(OPEN_PROJECT_EVENT, opened);
    renderSidebar({ selectedSessionId: 'c' });
    fireEvent.click(item('b'), TOGGLE);
    fireEvent.click(item('c'));
    fireEvent.click(screen.getByTestId('session-selbar-move'));
    fireEvent.click(screen.getByTestId('wb-opt-new-project'));
    await waitFor(() => expect(screen.getByTestId('new-project-bring')).toHaveTextContent('Bring 3 files'));
    expect(apiCalls[0][0]).toBe('/api/v2/agents/scratch/created-files?session_id=b&session_id=u-b&session_id=c&session_id=u-c');
    expect(screen.getByTestId('new-project-create')).toBeDisabled();
    fireEvent.click(screen.getByTestId('new-project-choose'));
    fireEvent.click(screen.getByTestId('fake-pick'));
    await act(async () => { fireEvent.click(screen.getByTestId('new-project-create')); });
    await waitFor(() => expect(opened).toHaveBeenCalled());
    const seq = apiCalls.slice(1).map(([p, i]) => `${i?.method ?? 'GET'} ${p.split('?')[0]}`);
    expect(seq).toEqual([
      'GET /api/v2/project-for-folder',
      'POST /api/v2/projects',
      'POST /api/v2/agents/scratch/created-files/copy',
    ]);
    expect(JSON.parse(apiCalls[2][1]!.body!)).toEqual({
      name: '新项目', workspace: '/tmp/新项目', autonomy: 'hands_off', safe_mode: false,
    });
    expect(JSON.parse(apiCalls[3][1]!.body!)).toEqual({ session_ids: ['b', 'u-b', 'c', 'u-c'], to_project_id: 'pnew' });
    expect(moveSessionMock.mock.calls.map((c) => [c[0], c[1]])).toEqual([['b', 'pnew'], ['c', 'pnew']]);
    expect((opened.mock.calls[0][0] as CustomEvent).detail).toEqual({ projectId: 'pnew', sessionId: 'c' });
    expect(screen.queryByTestId('new-project-sheet')).toBeNull();
    window.removeEventListener(OPEN_PROJECT_EVENT, opened);
  });

  it('a single row’s ⋯ → Move picker has 新建项目… too; a real project’s sessions get no box and no copy', async () => {
    routes();
    mockSessions = [row('a', 1), row('b', 2)];
    const opened = vi.fn();
    window.addEventListener(OPEN_PROJECT_EVENT, opened);
    render(<SessionSidebar projectId="p1" projects={PROJECTS} onSessionSelect={vi.fn()} />);
    fireEvent.click(within(item('b')).getByTestId('session-three-dot-trigger'));
    fireEvent.click(screen.getByTestId('session-action-move'));
    fireEvent.click(within(screen.getByTestId('session-move-picker')).getByTestId('wb-opt-new-project'));
    expect(screen.getByTestId('new-project-sheet')).toBeInTheDocument();
    expect(screen.queryByTestId('new-project-bring')).toBeNull();
    expect(apiCalls.some(([p]) => p.includes('created-files'))).toBe(false);
    fireEvent.click(screen.getByTestId('new-project-choose'));
    fireEvent.click(screen.getByTestId('fake-pick'));
    await act(async () => { fireEvent.click(screen.getByTestId('new-project-create')); });
    await waitFor(() => expect(opened).toHaveBeenCalled());
    expect(moveSessionMock.mock.calls.map((c) => [c[0], c[1]])).toEqual([['b', 'pnew']]);
    expect(apiCalls.some(([p]) => p.includes('created-files'))).toBe(false);
    expect((opened.mock.calls[0][0] as CustomEvent).detail).toEqual({ projectId: 'pnew', sessionId: 'b' });
    window.removeEventListener(OPEN_PROJECT_EVENT, opened);
  });

  it('no files: no box; unticked box: no copy', async () => {
    routes({ count: 0 });
    renderSidebar();
    fireEvent.click(item('a'), TOGGLE);
    fireEvent.click(screen.getByTestId('session-selbar-move'));
    fireEvent.click(screen.getByTestId('wb-opt-new-project'));
    await waitFor(() => expect(apiCalls.length).toBe(1));
    expect(screen.queryByTestId('new-project-bring')).toBeNull();
    fireEvent.click(screen.getByTestId('new-project-choose'));
    fireEvent.click(screen.getByTestId('fake-pick'));
    await act(async () => { fireEvent.click(screen.getByTestId('new-project-create')); });
    await waitFor(() => expect(moveSessionMock).toHaveBeenCalledTimes(1));
    expect(apiCalls.some(([p]) => p.endsWith('/copy'))).toBe(false);
  });

  it('a folder that already is a project: the sessions move into it, nothing created', async () => {
    routes({ find: { project: { project_id: 'p1', name: 'Finance', workspace: '/w/fin' } } });
    renderSidebar();
    fireEvent.click(item('a'), TOGGLE);
    fireEvent.click(screen.getByTestId('session-selbar-move'));
    fireEvent.click(screen.getByTestId('wb-opt-new-project'));
    fireEvent.click(screen.getByTestId('new-project-choose'));
    fireEvent.click(screen.getByTestId('fake-pick'));
    await act(async () => { fireEvent.click(screen.getByTestId('new-project-create')); });
    await waitFor(() => expect(moveSessionMock).toHaveBeenCalledWith('a', 'p1', 0));
    expect(apiCalls.some(([p, i]) => p === '/api/v2/projects' && i?.method === 'POST')).toBe(false);
  });

  it('a create that fails keeps the sheet open, says why, and moves nothing', async () => {
    const { ApiError } = await import('../../config');
    routes({ createFails: new ApiError(409, "agent_name '新项目' already in use") });
    renderSidebar();
    fireEvent.click(item('a'), TOGGLE);
    fireEvent.click(screen.getByTestId('session-selbar-move'));
    fireEvent.click(screen.getByTestId('wb-opt-new-project'));
    fireEvent.click(screen.getByTestId('new-project-choose'));
    fireEvent.click(screen.getByTestId('fake-pick'));
    await act(async () => { fireEvent.click(screen.getByTestId('new-project-create')); });
    await waitFor(() => expect(screen.getByTestId('new-project-error')).toHaveTextContent('A project already has this name'));
    expect(moveSessionMock).not.toHaveBeenCalled();
    expect(ticked()).toEqual(['a']);
  });

  it('Esc in the sheet closes the sheet and keeps the selection', async () => {
    routes();
    renderSidebar();
    fireEvent.click(item('a'), TOGGLE);
    fireEvent.click(screen.getByTestId('session-selbar-move'));
    fireEvent.click(screen.getByTestId('wb-opt-new-project'));
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.queryByTestId('new-project-sheet')).toBeNull();
    expect(ticked()).toEqual(['a']);
  });
});
