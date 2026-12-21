// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, cleanup, within, fireEvent, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import type { SessionListEntry } from '../types';

afterEach(() => cleanup());

// ---------------------------------------------------------------------------
// Mock useSessions and useSession before importing the component
// ---------------------------------------------------------------------------

let mockSessions: SessionListEntry[] = [];
const renameSessionMock = vi.fn(async () => 'renamed');
const deleteSessionMock = vi.fn(async () => undefined);
const pinSessionMock = vi.fn(async () => true);
const moveSessionMock = vi.fn(async (sid: string, to: string, _minMs?: number) => ({ project_id: to, session_id: sid }));

vi.mock('../hooks/useSessions', () => ({
  useSessions: (_projectId: string | null) => ({
    sessions: mockSessions,
    loading: false,
    error: null,
    refresh: vi.fn(),
    renameSession: renameSessionMock,
    pinSession: pinSessionMock,
    deleteSession: deleteSessionMock,
    moveSession: moveSessionMock,
  }),
}));

// SessionSidebar is CONTROLLED — it no longer uses useSession internally
// (selection is driven by the selectedSessionId prop, owned by ChatTab). No
// useSession mock is needed.

// useSessions internally uses useWebSocket — mock to prevent import errors.
vi.mock('../hooks/useWebSocket', () => ({
  useWebSocket: () => ({
    on: vi.fn(),
    off: vi.fn(),
    connectionState: 'connected',
    subscribe: vi.fn(),
  }),
}));

// Spec 154: checking a reply POSTs to the daemon through api().
const apiMock = vi.fn(async (..._args: unknown[]) => ({ status: 'ok' }));
vi.mock('../config', () => ({
  api: (...args: unknown[]) => apiMock(...args),
  isRemotePhone: false,
}));

import { SessionRail, SessionSidebar } from './SessionSidebar';
import SessionColumnEdge from './SessionColumnEdge';
import { readSessionColumnCollapsed, writeSessionColumnCollapsed } from '../utils/sessionColumn';
import { __resetCheckedMarks } from '../hooks/useSeenReplies';

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function makeSession(overrides: Partial<SessionListEntry> = {}): SessionListEntry {
  return {
    session_id: 'sess-default',
    status: 'idle',
    session_uuid: 'uuid-default',
    last_terminal_event: null,
    last_activity_at: null,
    ...overrides,
  };
}

/** Spec 222: fixtures written with fixed 2026 dates, mapped into the last
 * few days (order kept) so the 7-day fold does not hide them: these tests
 * are about order and grouping, not age. */
function recent(iso: string): string {
  const REF = Date.UTC(2026, 8, 10);
  return new Date(Date.now() - 60_000 - (REF - Date.parse(iso)) / 60).toISOString();
}

function resetMocks() {
  mockSessions = [];
  apiMock.mockClear();
  __resetCheckedMarks();
  renameSessionMock.mockClear();
  pinSessionMock.mockClear();
  deleteSessionMock.mockClear();
  moveSessionMock.mockClear();
}

// ---------------------------------------------------------------------------
// Unified session list (no archived bucket — every session in one list)
// ---------------------------------------------------------------------------

describe('SessionSidebar — unified session list', () => {
  it('all sessions (running/waiting/pending_approval/idle) appear in the single list', () => {
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'sess-run', status: 'running', session_uuid: 'u1' }),
      makeSession({ session_id: 'sess-wait', status: 'waiting', session_uuid: 'u2' }),
      makeSession({ session_id: 'sess-blocked', status: 'pending_approval', session_uuid: 'u3' }),
      makeSession({ session_id: 'sess-idle', status: 'idle', session_uuid: 'u4' }),
    ];

    render(<SessionSidebar projectId="proj-1" />);

    const list = screen.getByTestId('session-list');
    expect(list).toBeInTheDocument();

    expect(screen.getByTestId('session-list-item-sess-run')).toBeInTheDocument();
    expect(screen.getByTestId('session-list-item-sess-wait')).toBeInTheDocument();
    expect(screen.getByTestId('session-list-item-sess-blocked')).toBeInTheDocument();
    expect(screen.getByTestId('session-list-item-sess-idle')).toBeInTheDocument();
  });

  it('error and new_session statuses appear in the unified list (none filtered out)', () => {
    // DO-NOT #12: ALL sessions must appear. There is no archived bucket and no
    // active/archived split — every status renders in the one list.
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'sess-error', status: 'error', session_uuid: 'ue' }),
      makeSession({ session_id: 'sess-new', status: 'new_session', session_uuid: 'un' }),
      makeSession({ session_id: 'sess-idle', status: 'idle', session_uuid: 'ui' }),
    ];

    render(<SessionSidebar projectId="proj-1" />);

    expect(screen.getByTestId('session-list-item-sess-error')).toBeInTheDocument();
    expect(screen.getByTestId('session-list-item-sess-new')).toBeInTheDocument();
    expect(screen.getByTestId('session-list-item-sess-idle')).toBeInTheDocument();
    // Count reflects ALL sessions.
    expect(screen.getByTestId('session-active-count')).toHaveTextContent('3');
  });

  it('never renders an archived section or any "archived" affordance', () => {
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'sess-a', status: 'idle', session_uuid: 'u1' }),
      makeSession({ session_id: 'sess-b', status: 'error', session_uuid: 'u2' }),
    ];

    render(<SessionSidebar projectId="proj-1" />);

    expect(screen.queryByTestId('session-archived-section')).toBeNull();
    expect(screen.queryByTestId('session-archived-toggle')).toBeNull();
    expect(screen.queryByTestId('session-archived-list')).toBeNull();
    expect(screen.queryByText(/archived/i)).toBeNull();
  });

  it('header count reflects the total number of sessions', () => {
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 's1', status: 'running', session_uuid: 'u1' }),
      makeSession({ session_id: 's2', status: 'idle', session_uuid: 'u2' }),
      makeSession({ session_id: 's3', status: 'error', session_uuid: 'u3' }),
    ];

    render(<SessionSidebar projectId="proj-1" />);
    expect(screen.getByTestId('session-active-count')).toHaveTextContent('3');
  });

  it('sorts sessions by last-activity descending (most recent first)', () => {
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'sess-old', session_uuid: 'u1', last_activity_at: recent('2026-01-01T00:00:00Z') }),
      makeSession({ session_id: 'sess-newest', session_uuid: 'u2', last_activity_at: recent('2026-06-01T00:00:00Z') }),
      makeSession({ session_id: 'sess-mid', session_uuid: 'u3', last_activity_at: recent('2026-03-15T00:00:00Z') }),
    ];

    render(<SessionSidebar projectId="proj-1" />);

    const items = screen.getAllByTestId(/^session-list-item-/);
    expect(items.map((el) => el.getAttribute('data-testid'))).toEqual([
      'session-list-item-sess-newest',
      'session-list-item-sess-mid',
      'session-list-item-sess-old',
    ]);
  });

  // Spec 081 — a queued session is listed like any other row: it sorts to the
  // top on its enqueue time and highlights when selected. No new row type.
  it('a queued session sorts to the top on its enqueue time', () => {
    resetMocks();
    mockSessions = [
      makeSession({
        session_id: 'sess-holder', session_uuid: 'u1', status: 'running',
        last_activity_at: recent('2026-06-01T00:00:00Z'),
      }),
      makeSession({
        session_id: 'sess-queued', session_uuid: 'sess-queued', status: 'queued',
        name: 'Say hello', last_activity_at: recent('2026-06-01T00:05:00Z'),
      }),
    ];

    render(<SessionSidebar projectId="proj-1" />);

    const items = screen.getAllByTestId(/^session-list-item-/);
    expect(items.map((el) => el.getAttribute('data-testid'))).toEqual([
      'session-list-item-sess-queued',
      'session-list-item-sess-holder',
    ]);
    expect(screen.getByText('Say hello')).toBeInTheDocument();
  });

  it('highlights the queued session when it is the selected one', () => {
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'sess-holder', session_uuid: 'u1', status: 'running' }),
      makeSession({ session_id: 'sess-queued', session_uuid: 'sess-queued', status: 'queued' }),
    ];

    render(<SessionSidebar projectId="proj-1" selectedSessionId="sess-queued" />);

    expect(screen.getByTestId('session-list-item-sess-queued')).toHaveAttribute(
      'aria-selected', 'true',
    );
    expect(screen.getByTestId('session-list-item-sess-holder')).toHaveAttribute(
      'aria-selected', 'false',
    );
  });
});

// ---------------------------------------------------------------------------
// + new session button
// ---------------------------------------------------------------------------

describe('SessionSidebar — new session row (item 157)', () => {
  it('renders New session as the first row of the list, not at the bottom', () => {
    resetMocks();
    mockSessions = [makeSession({ session_id: 'a', session_uuid: 'ua', name: 'Chat' })];
    render(<SessionSidebar projectId="proj-1" onNewSession={vi.fn()} />);
    const button = screen.getByTestId('session-new-button');
    expect(button).toHaveTextContent('New session');
    // The row carries a + glyph, so the copy has no leading "+".
    expect(button.textContent).not.toMatch(/\+/);
    const list = screen.getByTestId('session-list');
    expect(list.firstElementChild).toBe(screen.getByTestId('session-new-row'));
    expect(list.contains(button)).toBe(true);
  });

  // Design pass D (8.7): a solid raised button (index.css .new-session-raised:
  // --color-new-session + the nested float shadow), sticky while the list
  // scrolls, on a wrapper that repaints the chrome rather than a grey band.
  it('is a solid raised button, sticky while the list scrolls', () => {
    resetMocks();
    render(<SessionSidebar projectId="proj-1" onNewSession={vi.fn()} />);
    const button = screen.getByTestId('session-new-button');
    expect(button.className).toContain('new-session-raised');
    const row = screen.getByTestId('session-new-row');
    expect(row.className).toContain('sticky');
    expect(row.className).not.toMatch(/\bbg-sidebar\b/);
  });

  it('calls onNewSession when clicked', async () => {
    resetMocks();
    const onNewSession = vi.fn();
    render(<SessionSidebar projectId="proj-1" onNewSession={onNewSession} />);
    await userEvent.click(screen.getByTestId('session-new-button'));
    expect(onNewSession).toHaveBeenCalledTimes(1);
  });

  // 2026-11-30: sessions with no project start from the Workbench composer,
  // so their column passes no handler and gets no row.
  it('is absent when there is no onNewSession; the first session leads the list', () => {
    resetMocks();
    mockSessions = [makeSession({ session_id: 'a', session_uuid: 'ua', name: 'Chat' })];
    render(<SessionSidebar projectId="proj-1" />);
    expect(screen.queryByTestId('session-new-row')).toBeNull();
    expect(screen.queryByTestId('session-new-button')).toBeNull();
    const list = screen.getByTestId('session-list');
    expect(list.firstElementChild).toBe(screen.getByTestId('session-list-item-a'));
  });
});

describe('SessionSidebar — the 概览 row (2026-11-29)', () => {
  it('sits at the very top of the panel, above the header and New session', () => {
    resetMocks();
    mockSessions = [makeSession({ session_id: 'a', session_uuid: 'ua', name: 'Chat' })];
    render(<SessionSidebar projectId="proj-1" onNewSession={vi.fn()} overview={{ active: false, onOpen: vi.fn() }} />);
    const row = screen.getByTestId('session-overview-row');
    expect(row).toHaveTextContent('Overview');
    const panel = screen.getByTestId('session-sidebar');
    expect(panel.firstElementChild).toContainElement(row);
    expect(row.compareDocumentPosition(screen.getByTestId('session-new-button')) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it('is current while the context page shows, and opens it', async () => {
    resetMocks();
    const onOpen = vi.fn();
    const { rerender } = render(<SessionSidebar projectId="proj-1" overview={{ active: true, onOpen }} />);
    expect(screen.getByTestId('session-overview-row')).toHaveAttribute('aria-current', 'page');
    rerender(<SessionSidebar projectId="proj-1" overview={{ active: false, onOpen }} />);
    expect(screen.getByTestId('session-overview-row')).not.toHaveAttribute('aria-current');
    await userEvent.click(screen.getByTestId('session-overview-row'));
    expect(onOpen).toHaveBeenCalledTimes(1);
  });

  it('is absent without the prop (工作台, the phone)', () => {
    resetMocks();
    render(<SessionSidebar projectId="proj-1" />);
    expect(screen.queryByTestId('session-overview-row')).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// Queue-origin session present in list
// ---------------------------------------------------------------------------

describe('SessionSidebar — ALL sessions included regardless of origin', () => {
  it('a queue-origin session appears in the active list', () => {
    resetMocks();
    mockSessions = [
      makeSession({
        session_id: 'sess-manual',
        status: 'idle',
        origin: 'chat',
        session_uuid: 'um',
      }),
      makeSession({
        session_id: 'sess-queue',
        status: 'running',
        origin: 'queue',
        session_uuid: 'uq',
      }),
    ];

    render(<SessionSidebar projectId="proj-1" />);

    expect(screen.getByTestId('session-list-item-sess-manual')).toBeInTheDocument();
    expect(screen.getByTestId('session-list-item-sess-queue')).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// Row selection
// ---------------------------------------------------------------------------

describe('SessionSidebar — session selection (controlled)', () => {
  it('onSessionSelect callback fires with the session_id when a row is clicked', async () => {
    resetMocks();
    const onSessionSelect = vi.fn();
    mockSessions = [
      makeSession({ session_id: 'sess-cb', status: 'idle', session_uuid: 'uc' }),
    ];

    render(<SessionSidebar projectId="proj-1" onSessionSelect={onSessionSelect} />);
    await userEvent.click(screen.getByTestId('session-list-item-sess-cb'));
    expect(onSessionSelect).toHaveBeenCalledWith('sess-cb');
  });

  it('highlights the row named by the selectedSessionId prop (controlled)', () => {
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'sess-a', status: 'idle', session_uuid: 'ua' }),
      makeSession({ session_id: 'sess-b', status: 'running', session_uuid: 'ub' }),
    ];

    render(<SessionSidebar projectId="proj-1" selectedSessionId="sess-b" />);

    // SessionListItem sets aria-selected from its `selected` prop.
    expect(screen.getByTestId('session-list-item-sess-a')).toHaveAttribute(
      'aria-selected',
      'false',
    );
    expect(screen.getByTestId('session-list-item-sess-b')).toHaveAttribute(
      'aria-selected',
      'true',
    );
  });

  it('highlights no row when selectedSessionId is undefined', () => {
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'sess-a', status: 'idle', session_uuid: 'ua' }),
      makeSession({ session_id: 'sess-b', status: 'running', session_uuid: 'ub' }),
    ];

    render(<SessionSidebar projectId="proj-1" />);

    expect(screen.getByTestId('session-list-item-sess-a')).toHaveAttribute(
      'aria-selected',
      'false',
    );
    expect(screen.getByTestId('session-list-item-sess-b')).toHaveAttribute(
      'aria-selected',
      'false',
    );
  });

  it('updates the highlight when selectedSessionId changes (rerender)', () => {
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'sess-a', status: 'idle', session_uuid: 'ua' }),
      makeSession({ session_id: 'sess-b', status: 'running', session_uuid: 'ub' }),
    ];

    const { rerender } = render(
      <SessionSidebar projectId="proj-1" selectedSessionId="sess-a" />,
    );
    expect(screen.getByTestId('session-list-item-sess-a')).toHaveAttribute(
      'aria-selected',
      'true',
    );

    rerender(<SessionSidebar projectId="proj-1" selectedSessionId="sess-b" />);
    expect(screen.getByTestId('session-list-item-sess-a')).toHaveAttribute(
      'aria-selected',
      'false',
    );
    expect(screen.getByTestId('session-list-item-sess-b')).toHaveAttribute(
      'aria-selected',
      'true',
    );
  });
});

// ---------------------------------------------------------------------------
// Display names (label = name → session_id fallback)
// ---------------------------------------------------------------------------

describe('SessionSidebar — display names', () => {
  it('shows the human-readable name instead of the session_id when present', () => {
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'sess_8badf00d', session_uuid: 'u1', name: 'Fix the deploy' }),
    ];
    render(<SessionSidebar projectId="proj-1" />);
    expect(screen.getByTestId('session-name')).toHaveTextContent('Fix the deploy');
    expect(screen.getByTestId('session-name')).not.toHaveTextContent('sess_8badf00d');
  });
});

// ---------------------------------------------------------------------------
// Delete → navigation callback
// ---------------------------------------------------------------------------

describe('SessionSidebar — delete + navigation', () => {
  it('calls deleteSession and onSessionDeleted with the remaining sessions', async () => {
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'sess-keep', session_uuid: 'uk', last_activity_at: recent('2026-06-01T00:00:00Z') }),
      makeSession({ session_id: 'sess-del', session_uuid: 'ud', last_activity_at: recent('2026-05-01T00:00:00Z') }),
    ];
    const onSessionDeleted = vi.fn();

    render(<SessionSidebar projectId="proj-1" onSessionDeleted={onSessionDeleted} />);

    // Open the menu for the row to delete, click Delete, confirm.
    const row = screen.getByTestId('session-list-item-sess-del');
    await userEvent.pointer({ keys: '[MouseRight]', target: row });
    await userEvent.click(screen.getByTestId('session-action-delete'));
    await userEvent.click(screen.getByTestId('session-delete-confirm-button'));

    expect(deleteSessionMock).toHaveBeenCalledWith('sess-del');
    expect(onSessionDeleted).toHaveBeenCalledTimes(1);
    const [deletedId, remaining] = onSessionDeleted.mock.calls[0];
    expect(deletedId).toBe('sess-del');
    expect((remaining as SessionListEntry[]).map((s) => s.session_id)).toEqual(['sess-keep']);
  });
});

// ---------------------------------------------------------------------------
// Pin to top (BACKLOG spec 067)
// ---------------------------------------------------------------------------

describe('SessionSidebar — pinned sessions', () => {
  function ids() {
    return screen
      .getAllByTestId(/^session-list-item-/)
      .map((el) => el.getAttribute('data-testid'));
  }

  it('pinned sessions lead the list even when far less recent', () => {
    resetMocks();
    mockSessions = [
      makeSession({
        session_id: 'fresh', session_uuid: 'u-fresh',
        last_activity_at: recent('2026-08-20T12:00:00Z'),
      }),
      makeSession({
        session_id: 'stale-pinned', session_uuid: 'u-stale',
        last_activity_at: recent('2026-01-01T00:00:00Z'), pinned: true,
      }),
    ];
    render(<SessionSidebar projectId="p1" />);
    expect(ids()).toEqual([
      'session-list-item-stale-pinned',
      'session-list-item-fresh',
    ]);
  });

  it('a pin outranks a RUNNING session (the decision recorded in the sort)', () => {
    resetMocks();
    mockSessions = [
      makeSession({
        session_id: 'running-now', session_uuid: 'u-run', status: 'running',
        last_activity_at: recent('2026-08-20T12:00:00Z'),
      }),
      makeSession({
        session_id: 'pinned-idle', session_uuid: 'u-pin',
        last_activity_at: recent('2026-02-02T00:00:00Z'), pinned: true,
      }),
    ];
    render(<SessionSidebar projectId="p1" />);
    expect(ids()[0]).toBe('session-list-item-pinned-idle');
  });

  it('pinned rows stay activity-sorted among themselves', () => {
    resetMocks();
    mockSessions = [
      makeSession({
        session_id: 'pin-old', session_uuid: 'u-po',
        last_activity_at: recent('2026-03-01T00:00:00Z'), pinned: true,
      }),
      makeSession({
        session_id: 'pin-new', session_uuid: 'u-pn',
        last_activity_at: recent('2026-07-01T00:00:00Z'), pinned: true,
      }),
      makeSession({
        session_id: 'plain', session_uuid: 'u-pl',
        last_activity_at: recent('2026-08-01T00:00:00Z'),
      }),
    ];
    render(<SessionSidebar projectId="p1" />);
    expect(ids()).toEqual([
      'session-list-item-pin-new',
      'session-list-item-pin-old',
      'session-list-item-plain',
    ]);
  });

  it('renders a divider under the pinned block, and none when nothing is pinned', () => {
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'a', session_uuid: 'ua', pinned: true }),
      makeSession({ session_id: 'b', session_uuid: 'ub' }),
    ];
    const { unmount } = render(<SessionSidebar projectId="p1" />);
    expect(screen.getAllByTestId('session-pin-divider')).toHaveLength(1);
    unmount();

    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'a', session_uuid: 'ua' }),
      makeSession({ session_id: 'b', session_uuid: 'ub' }),
    ];
    render(<SessionSidebar projectId="p1" />);
    expect(screen.queryByTestId('session-pin-divider')).toBeNull();
  });

  it('draws no divider when EVERY session is pinned (it would separate nothing)', () => {
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'a', session_uuid: 'ua', pinned: true }),
      makeSession({ session_id: 'b', session_uuid: 'ub', pinned: true }),
    ];
    render(<SessionSidebar projectId="p1" />);
    expect(screen.queryByTestId('session-pin-divider')).toBeNull();
  });

  it('the row menu pins an unpinned session and unpins a pinned one', async () => {
    const user = userEvent.setup();
    resetMocks();
    mockSessions = [makeSession({ session_id: 's1', session_uuid: 'u1' })];
    const { unmount } = render(<SessionSidebar projectId="p1" />);
    await user.click(screen.getByTestId('session-three-dot-trigger'));
    expect(screen.getByTestId('session-action-pin')).toHaveTextContent('Pin to top');
    await user.click(screen.getByTestId('session-action-pin'));
    expect(pinSessionMock).toHaveBeenCalledWith('s1', true);
    unmount();

    resetMocks();
    mockSessions = [makeSession({ session_id: 's1', session_uuid: 'u1', pinned: true })];
    render(<SessionSidebar projectId="p1" />);
    await user.click(screen.getByTestId('session-three-dot-trigger'));
    expect(screen.getByTestId('session-action-pin')).toHaveTextContent('Unpin');
    await user.click(screen.getByTestId('session-action-pin'));
    expect(pinSessionMock).toHaveBeenCalledWith('s1', false);
  });

  it('a pinned RESTING row shows the pin glyph; a running one keeps its status glyph', () => {
    resetMocks();
    mockSessions = [makeSession({ session_id: 'idle-pin', session_uuid: 'u1', pinned: true })];
    const { unmount } = render(<SessionSidebar projectId="p1" />);
    expect(screen.getByTestId('session-pin-glyph')).toBeInTheDocument();
    unmount();

    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'run-pin', session_uuid: 'u2', pinned: true, status: 'running' }),
    ];
    render(<SessionSidebar projectId="p1" />);
    expect(screen.queryByTestId('session-pin-glyph')).toBeNull();
    // Spec 222: the working mark is the green spinner.
    expect(screen.getByTestId('session-mark-working')).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// Spec 066 4b — automation sessions are grouped apart from chats
// ---------------------------------------------------------------------------

describe('SessionSidebar — filter and automation groups', () => {
  function ids() {
    return screen
      .getAllByTestId(/^session-list-item-/)
      .map((el) => el.getAttribute('data-testid'));
  }

  afterEach(() => {
    try {
      localStorage.clear();
    } catch {
      /* storage unavailable in this environment */
    }
  });

  const daily = (id: string, at: string, extra: Partial<SessionListEntry> = {}) =>
    makeSession({
      session_id: id, session_uuid: `u-${id}`, trigger_type: 'schedule',
      name: "[Triggered by schedule 'Daily' (Every day)]", last_activity_at: at, ...extra,
    });

  // Two chats around three runs of one automation, plus a lone queue item.
  const mixed = () => [
    daily('run-3', recent('2026-09-10T00:00:00Z')),
    makeSession({ session_id: 'chat-new', session_uuid: 'u-cn', name: 'Fix the bug', last_activity_at: recent('2026-09-09T00:00:00Z') }),
    daily('run-2', recent('2026-09-08T00:00:00Z')),
    makeSession({ session_id: 'queue-one', session_uuid: 'u-q', origin: 'queue', last_activity_at: recent('2026-09-05T00:00:00Z') }),
    makeSession({ session_id: 'chat-old', session_uuid: 'u-co', origin: 'chat', name: 'Plan the launch', last_activity_at: recent('2026-09-01T00:00:00Z') }),
    daily('run-1', recent('2026-08-01T00:00:00Z')),
  ];

  it("folds an automation's runs into ONE collapsed row, placed at its latest run — not parked below the chats", () => {
    resetMocks();
    mockSessions = mixed();
    render(<SessionSidebar projectId="p1" onNewSession={vi.fn()} />);

    // Runs are folded away; the lone queue item is a plain row (a group of one
    // has nothing to collapse).
    expect(ids()).toEqual([
      'session-list-item-chat-new',
      'session-list-item-queue-one',
      'session-list-item-chat-old',
    ]);
    const group = screen.getByTestId('session-automation-group-toggle');
    expect(group).toHaveTextContent('Daily');
    expect(group).toHaveTextContent('3 runs');
    expect(group).toHaveAttribute('aria-expanded', 'false');
    // The group leads the list: its latest run is the most recent activity.
    // (After the New session row, which is always first — item 157.)
    const list = screen.getByTestId('session-list');
    expect(list.firstElementChild).toBe(screen.getByTestId('session-new-row'));
    expect(list.children[1]).toBe(screen.getByTestId('session-automation-group'));
    // Every session is still counted (no hidden bucket).
    expect(screen.getByTestId('session-active-count')).toHaveTextContent('6');
  });

  it('expanding a group lists its runs, most recent first', async () => {
    const user = userEvent.setup();
    resetMocks();
    mockSessions = mixed();
    render(<SessionSidebar projectId="p1" />);

    await user.click(screen.getByTestId('session-automation-group-toggle'));
    expect(screen.getByTestId('session-automation-group-toggle')).toHaveAttribute('aria-expanded', 'true');
    const runs = within(screen.getByTestId('session-automation-group'))
      .getAllByTestId(/^session-list-item-/)
      .map((el) => el.getAttribute('data-testid'));
    expect(runs).toEqual(['session-list-item-run-3', 'session-list-item-run-2', 'session-list-item-run-1']);
  });

  it('a collapsed group still shows its active runs and the selected one', () => {
    resetMocks();
    mockSessions = [...mixed(), daily('run-live', '2026-07-01T00:00:00Z', { status: 'running' })];
    render(<SessionSidebar projectId="p1" selectedSessionId="run-2" />);

    expect(screen.getByTestId('session-automation-group-toggle')).toHaveAttribute('aria-expanded', 'false');
    expect(screen.getByTestId('session-list-item-run-2')).toBeInTheDocument();
    expect(screen.getByTestId('session-list-item-run-live')).toBeInTheDocument();
    expect(screen.queryByTestId('session-list-item-run-3')).toBeNull();
  });

  it('a collapsed group still shows a run whose worker is running (spec 102)', () => {
    resetMocks();
    mockSessions = [
      ...mixed(),
      daily('run-worker', '2026-07-02T00:00:00Z', { status: 'idle', worker_running: true }),
    ];
    render(<SessionSidebar projectId="p1" selectedSessionId="chat-new" />);

    expect(screen.getByTestId('session-automation-group-toggle')).toHaveAttribute('aria-expanded', 'false');
    expect(screen.getByTestId('session-list-item-run-worker')).toBeInTheDocument();
    expect(screen.queryByTestId('session-list-item-run-3')).toBeNull();
  });

  it('Chats shows only conversations; Automations shows only automation sessions', async () => {
    const user = userEvent.setup();
    resetMocks();
    mockSessions = mixed();
    render(<SessionSidebar projectId="p1" />);

    await user.click(screen.getByTestId('session-filter-toggle'));
    await user.click(screen.getByTestId('session-filter-chats'));
    expect(ids()).toEqual(['session-list-item-chat-new', 'session-list-item-chat-old']);
    expect(screen.queryByTestId('session-automation-group')).toBeNull();
    expect(screen.getByTestId('session-active-count')).toHaveTextContent('2');

    await user.click(screen.getByTestId('session-filter-automations'));
    expect(ids()).toEqual(['session-list-item-queue-one']);
    expect(screen.getByTestId('session-automation-group-toggle')).toHaveTextContent('3 runs');
    expect(screen.getByTestId('session-active-count')).toHaveTextContent('4');
  });

  it('recognises a renamed-away trigger session by its trigger_type', async () => {
    const user = userEvent.setup();
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'a', session_uuid: 'ua', trigger_type: 'file_watch', name: 'Renamed' }),
      makeSession({ session_id: 'b', session_uuid: 'ub', name: 'Chat' }),
    ];
    render(<SessionSidebar projectId="p1" />);
    await user.click(screen.getByTestId('session-filter-toggle'));
    await user.click(screen.getByTestId('session-filter-automations'));
    expect(ids()).toEqual(['session-list-item-a']);
  });

  it('falls back to the name prefix when the backend sends no trigger_type', async () => {
    const user = userEvent.setup();
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'a', session_uuid: 'ua', name: "[Triggered by file_watch 'Inbox']" }),
      makeSession({ session_id: 'b', session_uuid: 'ub', name: 'Chat' }),
    ];
    render(<SessionSidebar projectId="p1" />);
    await user.click(screen.getByTestId('session-filter-toggle'));
    await user.click(screen.getByTestId('session-filter-chats'));
    expect(ids()).toEqual(['session-list-item-b']);
  });

  it('an empty filter says so instead of showing a blank list', async () => {
    const user = userEvent.setup();
    resetMocks();
    mockSessions = [makeSession({ session_id: 'a', session_uuid: 'ua', name: 'Chat' })];
    render(<SessionSidebar projectId="p1" />);
    await user.click(screen.getByTestId('session-filter-toggle'));
    await user.click(screen.getByTestId('session-filter-automations'));
    expect(screen.getByTestId('session-empty')).toHaveTextContent('No automation runs yet');
  });

  // Item 157 (2026-11-04, reverses the 2026-10-28 "always shown" call): the
  // filter hides behind a bare chevron on the "Sessions · N" header.
  it('the filter is hidden by default; the header chevron expands the boxed segmented control', async () => {
    const user = userEvent.setup();
    resetMocks();
    mockSessions = [makeSession({ session_id: 'a', session_uuid: 'ua', name: 'Chat' })];
    render(<SessionSidebar projectId="p1" />);
    expect(screen.queryByRole('tablist', { name: 'Filter sessions' })).toBeNull();
    const toggle = screen.getByTestId('session-filter-toggle');
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(toggle).toHaveAttribute('data-tip', 'Filter');
    expect(toggle).not.toHaveAttribute('title');

    await user.click(toggle);
    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    const tablist = screen.getByRole('tablist', { name: 'Filter sessions' });
    for (const c of ['rounded-lg', 'border', 'bg-nav', 'p-0.5']) expect(tablist.className).toContain(c);
    expect(tablist.parentElement?.className).toContain('px-4');
    expect(screen.getByTestId('session-sidebar-header').className).toContain('px-4');
    const all = screen.getByTestId('session-filter-all');
    expect(all).toHaveAttribute('aria-selected', 'true');
    expect(all.className).toContain('bg-segment-on');

    await user.click(toggle);
    expect(screen.queryByRole('tablist', { name: 'Filter sessions' })).toBeNull();
  });

  it('the header reads "Sessions · 6": sentence case, the count without parentheses', () => {
    resetMocks();
    mockSessions = mixed();
    render(<SessionSidebar projectId="p1" />);
    const header = screen.getByTestId('session-sidebar-header');
    expect(header.textContent).toBe('Sessions·6');
    expect(header.innerHTML).not.toMatch(/uppercase|font-mono/);
  });

  it('a filter left on while closed reads in the header, chevron in accent', async () => {
    const user = userEvent.setup();
    resetMocks();
    mockSessions = mixed();
    render(<SessionSidebar projectId="p1" />);
    const toggle = screen.getByTestId('session-filter-toggle');
    expect(toggle.className).not.toContain('text-accent');
    await user.click(toggle);
    await user.click(screen.getByTestId('session-filter-automations'));
    // Open: the control shows the choice, the header keeps the plain count.
    expect(screen.queryByTestId('session-header-filter')).toBeNull();
    await user.click(toggle);
    expect(screen.getByTestId('session-sidebar-header').textContent).toBe('Sessions·Automations·4');
    expect(toggle.className).toContain('text-accent');
  });

  it('remembers the filter open/closed state across remounts', async () => {
    const user = userEvent.setup();
    resetMocks();
    mockSessions = mixed();
    const { unmount } = render(<SessionSidebar projectId="p1" />);
    await user.click(screen.getByTestId('session-filter-toggle'));
    unmount();
    render(<SessionSidebar projectId="p1" />);
    expect(screen.getByTestId('session-filter-toggle')).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByRole('tablist', { name: 'Filter sessions' })).toBeInTheDocument();
  });

  it('remembers the chosen filter across remounts', async () => {
    const user = userEvent.setup();
    resetMocks();
    mockSessions = mixed();
    const { unmount } = render(<SessionSidebar projectId="p1" />);
    await user.click(screen.getByTestId('session-filter-toggle'));
    await user.click(screen.getByTestId('session-filter-chats'));
    unmount();

    render(<SessionSidebar projectId="p1" />);
    expect(screen.getByTestId('session-filter-chats')).toHaveAttribute('aria-selected', 'true');
    expect(ids()).toEqual(['session-list-item-chat-new', 'session-list-item-chat-old']);
  });

  // Spec 201: an opened group shows its 5 most recent runs, then one
  // "Show older (n)" row; closing it goes back to 5. Selected and non-resting
  // runs stay visible past the cap; the header counts waiting runs not shown.
  describe('an opened group is capped at 5 runs (spec 201)', () => {
    // Recent, inside the 14-day unread window: run-0 is the newest.
    const minsAgo = (i: number) => new Date(Date.now() - (i + 1) * 60 * 1000).toISOString();
    const manyRuns = (n: number, extra: Record<number, Partial<SessionListEntry>> = {}) =>
      Array.from({ length: n }, (_, i) => daily(`run-${i}`, minsAgo(i), extra[i] ?? {}));
    const groupRunIds = () =>
      within(screen.getByTestId('session-automation-group'))
        .queryAllByTestId(/^session-list-item-/)
        .map((el) => el.getAttribute('data-testid')!.replace('session-list-item-', ''));
    const toggle = () => screen.getByTestId('session-automation-group-toggle');

    it('8 idle runs: collapsed 0; open 5 + Show older (3); reveal shows 8; close and reopen shows 5', async () => {
      const user = userEvent.setup();
      resetMocks();
      mockSessions = manyRuns(8);
      render(<SessionSidebar projectId="p1" />);
      expect(groupRunIds()).toEqual([]);
      expect(screen.queryByTestId('session-group-show-older')).toBeNull();

      await user.click(toggle());
      expect(groupRunIds()).toEqual(['run-0', 'run-1', 'run-2', 'run-3', 'run-4']);
      const older = screen.getByTestId('session-group-show-older');
      expect(older).toHaveTextContent(/^Show older \(3\)$/);
      // Inside the group's indented block, after its runs.
      const group = screen.getByTestId('session-automation-group');
      expect(group.contains(older)).toBe(true);
      // 2026-12-02: its label starts where the run rows' names do: the same
      // padding and gap, and the rows' 14px glyph slot before the text.
      const indent = within(older).getByTestId('session-group-show-older-indent');
      expect(indent.className).toContain('w-[14px]');
      expect(older.firstElementChild).toBe(indent);
      for (const cls of ['flex', 'gap-1.5', 'px-2.5']) expect(older.className.split(' ')).toContain(cls);
      const run = within(group).getAllByTestId(/^session-list-item-/)[0];
      for (const cls of ['gap-1.5', 'px-2.5']) expect(run.className.split(' ')).toContain(cls);

      await user.click(older);
      expect(groupRunIds()).toEqual(['run-0', 'run-1', 'run-2', 'run-3', 'run-4', 'run-5', 'run-6', 'run-7']);
      expect(screen.queryByTestId('session-group-show-older')).toBeNull();
      // The whole-list cap is untouched.
      expect(screen.queryByTestId('session-show-older')).toBeNull();

      await user.click(toggle());
      expect(groupRunIds()).toEqual([]);
      await user.click(toggle());
      expect(groupRunIds()).toEqual(['run-0', 'run-1', 'run-2', 'run-3', 'run-4']);
      expect(screen.getByTestId('session-group-show-older')).toHaveTextContent('Show older (3)');
    });

    it('a group of exactly 5 runs opens to all 5 and no Show older row', async () => {
      const user = userEvent.setup();
      resetMocks();
      mockSessions = manyRuns(5);
      render(<SessionSidebar projectId="p1" />);
      await user.click(toggle());
      expect(groupRunIds()).toEqual(['run-0', 'run-1', 'run-2', 'run-3', 'run-4']);
      expect(screen.queryByTestId('session-group-show-older')).toBeNull();
    });

    it('the selected run past the cap stays visible in place; n counts the rest', async () => {
      const user = userEvent.setup();
      resetMocks();
      mockSessions = manyRuns(8);
      render(<SessionSidebar projectId="p1" selectedSessionId="run-7" />);
      await user.click(toggle());
      expect(groupRunIds()).toEqual(['run-0', 'run-1', 'run-2', 'run-3', 'run-4', 'run-7']);
      expect(screen.getByTestId('session-group-show-older')).toHaveTextContent('Show older (2)');
    });

    it('a run whose worker is running past the cap stays visible while capped (spec 102)', async () => {
      const user = userEvent.setup();
      resetMocks();
      mockSessions = manyRuns(8, { 6: { worker_running: true } });
      render(<SessionSidebar projectId="p1" />);
      await user.click(toggle());
      expect(groupRunIds()).toEqual(['run-0', 'run-1', 'run-2', 'run-3', 'run-4', 'run-6']);
      expect(screen.getByTestId('session-group-show-older')).toHaveTextContent('Show older (2)');
    });

    it('a hidden unread run is counted on the header while capped, and not once revealed', async () => {
      const user = userEvent.setup();
      resetMocks();
      mockSessions = manyRuns(8, {
        7: { last_reply_at: minsAgo(7), last_user_at: minsAgo(30), checked_reply_at: null },
      });
      render(<SessionSidebar projectId="p1" />);
      // Collapsed: counted, as before.
      expect(screen.getByTestId('session-group-waiting-count')).toHaveTextContent(/^1$/);

      await user.click(toggle());
      expect(groupRunIds()).not.toContain('run-7');
      expect(screen.getByTestId('session-group-waiting-count')).toHaveTextContent(/^1$/);

      await user.click(screen.getByTestId('session-group-show-older'));
      expect(groupRunIds()).toContain('run-7');
      expect(screen.queryByTestId('session-group-waiting-count')).toBeNull();
      expect(
        within(screen.getByTestId('session-list-item-run-7')).queryByTestId('session-unread-dot'),
      ).not.toBeNull();
    });

    it('the reveal belongs to its project: a same-named group in another project opens capped', async () => {
      const user = userEvent.setup();
      resetMocks();
      mockSessions = manyRuns(8);
      const { rerender } = render(<SessionSidebar projectId="p1" />);
      await user.click(toggle());
      await user.click(screen.getByTestId('session-group-show-older'));
      expect(groupRunIds()).toHaveLength(8);

      rerender(<SessionSidebar projectId="p2" />);
      // Open state is left as it is today; only the reveal is per project.
      if (toggle().getAttribute('aria-expanded') !== 'true') await user.click(toggle());
      expect(groupRunIds()).toHaveLength(5);
      expect(screen.getByTestId('session-group-show-older')).toHaveTextContent('Show older (3)');
    });
  });

  it('a pinned automation stays in the pinned block', () => {
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'chat', session_uuid: 'u1', last_activity_at: recent('2026-09-09T00:00:00Z') }),
      makeSession({
        session_id: 'cron-pinned', session_uuid: 'u2', trigger_type: 'schedule',
        pinned: true, last_activity_at: recent('2026-01-01T00:00:00Z'),
      }),
    ];
    render(<SessionSidebar projectId="p1" />);
    expect(ids()).toEqual(['session-list-item-cron-pinned', 'session-list-item-chat']);
    expect(screen.queryByTestId('session-automation-group')).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// Spec 108 — unread badge, its checked state moved into the daemon by spec
// 154 §5.1: rows carry `checked_reply_at`; viewing a row POSTs
// /api/v2/workbench/checked; a reply older than 14 days never badges. The
// retired per-device localStorage map is neither read nor written.
// ---------------------------------------------------------------------------

describe('SessionSidebar — unread badge (spec 108 on the daemon checked state)', () => {
  const SEEN_KEY = 'orbital:seenReplies:proj-1';
  // Recent times (inside the 14-day window): an hour ago plus `secs`.
  const BASE = Date.now() - 60 * 60 * 1000;
  const at = (secs: number) => new Date(BASE + secs * 1000).toISOString();

  function replied(id: string, replyAt: string, userAt = at(0), checked: string | null = null) {
    return makeSession({
      session_id: id,
      session_uuid: id,
      name: id,
      last_activity_at: replyAt,
      last_user_at: userAt,
      last_reply_at: replyAt,
      checked_reply_at: checked,
    });
  }

  function dotIn(id: string) {
    return within(screen.getByTestId(`session-list-item-${id}`)).queryByTestId('session-unread-dot');
  }

  function checkedPosts() {
    return apiMock.mock.calls
      .filter((c) => c[0] === '/api/v2/workbench/checked')
      .map((c) => JSON.parse(((c[1] as { body: string }).body)));
  }

  it('rows the daemon already counts as checked (its upgrade seed) show no dot', () => {
    resetMocks();
    mockSessions = [replied('a', at(10), at(0), at(10)), replied('b', at(20), at(0), at(20))];
    render(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('a')).toBeNull();
    expect(dotIn('b')).toBeNull();
    expect(checkedPosts()).toEqual([]);
  });

  it('the retired per-device seen map is neither read nor written', () => {
    resetMocks();
    // An old build's map says "b" was seen; the daemon says it was not.
    localStorage.setItem(SEEN_KEY, JSON.stringify({ b: at(20) }));
    mockSessions = [replied('a', at(10)), replied('b', at(20))];
    render(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('b')).not.toBeNull();
    expect(localStorage.getItem(SEEN_KEY)).toBe(JSON.stringify({ b: at(20) }));
  });

  it('a non-selected row with a new reply renders the dot; the selected one never does', () => {
    resetMocks();
    mockSessions = [replied('a', at(10)), replied('b', at(20))];
    render(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('a')).toBeNull();
    expect(dotIn('b')).not.toBeNull();
    // Viewing "a" checked its reply in the daemon.
    expect(checkedPosts()).toEqual([{ project_id: 'proj-1', session_id: 'a', reply_at: at(10) }]);
  });

  it('selecting the badged row clears its dot at once and checks it in the daemon', () => {
    resetMocks();
    mockSessions = [replied('a', at(10)), replied('b', at(20))];
    const { rerender } = render(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('b')).not.toBeNull();
    rerender(<SessionSidebar projectId="proj-1" selectedSessionId="b" />);
    expect(dotIn('b')).toBeNull();
    // Going back to "a": "b" stays read (the optimistic mark holds until the
    // refetch carries the daemon's checked_reply_at).
    rerender(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('b')).toBeNull();
    expect(checkedPosts()).toEqual([
      { project_id: 'proj-1', session_id: 'a', reply_at: at(10) },
      { project_id: 'proj-1', session_id: 'b', reply_at: at(20) },
    ]);
  });

  it('a reply checked on another device clears the dot here', () => {
    resetMocks();
    mockSessions = [replied('a', at(10), at(0), at(10)), replied('b', at(20))];
    const { rerender } = render(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('b')).not.toBeNull();
    // The workbench.changed refetch brings the other device's check.
    mockSessions = [replied('a', at(10), at(0), at(10)), replied('b', at(20), at(0), at(20))];
    rerender(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('b')).toBeNull();
  });

  it("a refetch that advances the SELECTED row's reply never shows a dot, and checks it", () => {
    resetMocks();
    mockSessions = [replied('a', at(10), at(0), at(10))];
    const { rerender } = render(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    mockSessions = [replied('a', at(40), at(0), at(10))];
    rerender(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('a')).toBeNull();
    expect(checkedPosts()).toEqual([{ project_id: 'proj-1', session_id: 'a', reply_at: at(40) }]);
  });

  it("a refetch that advances a NON-selected row's reply lights it", () => {
    resetMocks();
    mockSessions = [replied('a', at(10), at(0), at(10)), replied('b', at(20), at(0), at(20))];
    const { rerender } = render(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('b')).toBeNull();
    mockSessions = [replied('a', at(10), at(0), at(10)), replied('b', at(50), at(0), at(20))];
    rerender(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('b')).not.toBeNull();
  });

  it("the user's own newer message clears the dot without a write", () => {
    resetMocks();
    mockSessions = [replied('a', at(10), at(0), at(10)), replied('b', at(20), at(30))];
    render(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('b')).toBeNull();
    expect(checkedPosts()).toEqual([]);
  });

  it('a reply older than 14 days never badges (spec 154 window)', () => {
    resetMocks();
    const old = new Date(Date.now() - 15 * 24 * 60 * 60 * 1000).toISOString();
    const older = new Date(Date.now() - 16 * 24 * 60 * 60 * 1000).toISOString();
    mockSessions = [replied('a', at(10), at(0), at(10)), replied('b', old, older)];
    render(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    // Not unread; with only two sessions the main list's minimum of five
    // rows still lists it.
    expect(screen.getByTestId('session-list-item-b')).toBeTruthy();
    expect(dotIn('b')).toBeNull();
  });

  it('a running row is never badged; it lights once it rests with a reply', () => {
    resetMocks();
    mockSessions = [
      replied('a', at(10), at(0), at(10)),
      { ...replied('b', at(20)), status: 'running' },
    ];
    const { rerender } = render(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('b')).toBeNull();
    mockSessions = [replied('a', at(10), at(0), at(10)), replied('b', at(25))];
    rerender(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('b')).not.toBeNull();
  });

  it('rows from an older daemon (no timestamps) never badge', () => {
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'a', session_uuid: 'a', last_activity_at: at(10) }),
      makeSession({ session_id: 'b', session_uuid: 'b', last_activity_at: at(20) }),
    ];
    render(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('b')).toBeNull();
  });

  it('a collapsed automation group shows how many runs wait (spec 150, now a number); expanded, only the runs carry dots', async () => {
    // The count does not change grouping or visibility: only active and
    // selected runs escape a collapsed group.
    const user = userEvent.setup();
    resetMocks();
    const daily = (id: string, replyAt: string, checked: string | null = null) => ({
      ...replied(id, replyAt, at(0), checked),
      name: "[Triggered by schedule 'Daily' (9am)]\n\nrun",
      trigger_type: 'schedule' as const,
    });
    mockSessions = [
      replied('chat', at(10), at(0), at(10)),
      daily('run1', at(20)),
      daily('run2', at(30)),
      daily('run3', at(40), at(40)),
    ];
    render(<SessionSidebar projectId="proj-1" selectedSessionId="chat" />);
    expect(screen.queryByTestId('session-list-item-run1')).toBeNull();
    expect(screen.queryByTestId('session-list-item-run2')).toBeNull();
    const count = screen.getByTestId('session-group-waiting-count');
    expect(count).toHaveTextContent(/^2$/);
    expect(count).toHaveAttribute('aria-label', '2 waiting on you');
    expect(screen.queryByTestId('session-group-unread-dot')).toBeNull();
    await user.click(screen.getByTestId('session-automation-group-toggle'));
    expect(screen.queryByTestId('session-group-waiting-count')).toBeNull();
    expect(dotIn('run1')).not.toBeNull();
    expect(dotIn('run2')).not.toBeNull();
    expect(dotIn('run3')).toBeNull();
    expect(dotIn('chat')).toBeNull();
  });

  it('the group count follows the checked state: a run checked elsewhere leaves the count', () => {
    resetMocks();
    const daily = (id: string, replyAt: string, checked: string | null = null) => ({
      ...replied(id, replyAt, at(0), checked),
      name: "[Triggered by schedule 'Daily' (9am)]\n\nrun",
      trigger_type: 'schedule' as const,
    });
    mockSessions = [replied('chat', at(10), at(0), at(10)), daily('run1', at(20)), daily('run2', at(30))];
    const { rerender } = render(<SessionSidebar projectId="proj-1" selectedSessionId="chat" />);
    expect(screen.getByTestId('session-group-waiting-count')).toHaveTextContent(/^2$/);
    mockSessions = [replied('chat', at(10), at(0), at(10)), daily('run1', at(20), at(20)), daily('run2', at(30))];
    rerender(<SessionSidebar projectId="proj-1" selectedSessionId="chat" />);
    expect(screen.getByTestId('session-group-waiting-count')).toHaveTextContent(/^1$/);
    expect(screen.getByTestId('session-group-waiting-count')).toHaveAttribute('aria-label', '1 waiting on you');
  });

  it('a collapsed group with every run checked shows no count', () => {
    resetMocks();
    mockSessions = [
      replied('chat', at(10), at(0), at(10)),
      { ...replied('run1', at(20), at(0), at(20)), name: "[Triggered by schedule 'Daily' (9am)]", trigger_type: 'schedule' as const },
      { ...replied('run2', at(30), at(0), at(30)), name: "[Triggered by schedule 'Daily' (9am)]", trigger_type: 'schedule' as const },
    ];
    render(<SessionSidebar projectId="proj-1" selectedSessionId="chat" />);
    expect(screen.queryByTestId('session-group-waiting-count')).toBeNull();
    expect(screen.queryByTestId('session-group-unread-dot')).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// Spec 222 (replaces the 50-row cap of the session import, 2026-10-21): the
// main list holds only live sessions; the rest sits behind "Earlier (N)".
// Imported rows still sort inline by recency.
// ---------------------------------------------------------------------------
describe('SessionSidebar — live rows, Earlier and search (spec 222)', () => {
  const DAY = 24 * 60 * 60 * 1000;
  const at = (minutesAgo: number) => new Date(Date.now() - minutesAgo * 60_000).toISOString();
  const daysAgo = (d: number) => new Date(Date.now() - d * DAY).toISOString();
  const rowIds = () =>
    screen.queryAllByTestId(/^session-list-item-/).map((el) => el.getAttribute('data-testid')!.replace('session-list-item-', ''));

  it('imported rows sort inline with everything else by last activity', () => {
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'chat-old', session_uuid: 'u1', last_activity_at: at(30) }),
      makeSession({
        session_id: 'imp_codex_a', session_uuid: 'imp_codex_a', origin: 'imported', name: 'Imported one',
        last_activity_at: at(10),
        imported: { agent: 'codex', native_id: 'a', materialized: false, size_bytes: 1 },
      }),
      makeSession({ session_id: 'chat-new', session_uuid: 'u2', last_activity_at: at(1) }),
    ];
    render(<SessionSidebar projectId="p1" />);
    expect(rowIds()).toEqual(['chat-new', 'imp_codex_a', 'chat-old']);
    expect(screen.getAllByTestId('session-agent-mark')).toHaveLength(1);
  });

  /** n sessions, one per day back from `fromDay`. */
  function daily(n: number, fromDay: number, prefix = 's') {
    return Array.from({ length: n }, (_, k) => makeSession({
      session_id: `${prefix}${k}`, session_uuid: `${prefix}u${k}`, name: `Chat ${prefix}${k}`,
      last_activity_at: daysAgo(fromDay + k),
    }));
  }

  it('no row cap: every session of the last 7 days is listed, older ones behind Earlier (N)', () => {
    resetMocks();
    mockSessions = [
      ...Array.from({ length: 60 }, (_, k) => makeSession({
        session_id: `r${k}`, session_uuid: `ru${k}`, name: `Recent ${k}`, last_activity_at: at(k + 1),
      })),
      ...daily(3, 10, 'old'),
    ];
    render(<SessionSidebar projectId="p1" />);
    expect(rowIds()).toHaveLength(60);
    expect(screen.getByTestId('session-earlier').textContent).toBe('Earlier (3)');
    expect(screen.getByTestId('session-earlier')).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByTestId('session-show-older')).toBeNull();
    // The header still counts every session.
    expect(screen.getByTestId('session-active-count').textContent).toBe('63');
  });

  it('nothing older than the window: no Earlier row', () => {
    resetMocks();
    mockSessions = daily(5, 1);
    render(<SessionSidebar projectId="p1" />);
    expect(rowIds()).toHaveLength(5);
    expect(screen.queryByTestId('session-earlier')).toBeNull();
  });

  it('a project opened rarely still lists its five newest rows; pins count toward the five', () => {
    resetMocks();
    mockSessions = daily(8, 10, 'old');
    const { unmount } = render(<SessionSidebar projectId="p1" />);
    expect(rowIds()).toEqual(['old0', 'old1', 'old2', 'old3', 'old4']);
    expect(screen.getByTestId('session-earlier').textContent).toBe('Earlier (3)');
    unmount();
    mockSessions = [
      makeSession({ session_id: 'pin', session_uuid: 'pin', pinned: true, last_activity_at: daysAgo(30) }),
      ...daily(8, 10, 'old'),
    ];
    render(<SessionSidebar projectId="p1" />);
    expect(rowIds()).toEqual(['pin', 'old0', 'old1', 'old2', 'old3']);
    expect(screen.getByTestId('session-earlier').textContent).toBe('Earlier (4)');
  });

  it('a topped-up row opened keeps its place like any main-list row', () => {
    resetMocks();
    mockSessions = daily(8, 10, 'old');
    const { rerender } = render(<SessionSidebar projectId="p1" />);
    rerender(<SessionSidebar projectId="p1" selectedSessionId="old4" />);
    // Five new sessions arrive: the minimum no longer lifts old4, but it is open.
    mockSessions = [...daily(5, 1, 'new'), ...daily(8, 10, 'old')];
    rerender(<SessionSidebar projectId="p1" selectedSessionId="old4" />);
    expect(rowIds()).toContain('old4');
    rerender(<SessionSidebar projectId="p1" selectedSessionId={null} />);
    expect(rowIds()).not.toContain('old4');
  });

  it('every live state keeps a 30-day-old session in the main list', () => {
    resetMocks();
    const old = daysAgo(30);
    mockSessions = [
      makeSession({ session_id: 'pinned', session_uuid: 'a', pinned: true, last_activity_at: old }),
      makeSession({ session_id: 'working', session_uuid: 'b', worker_running: true, last_activity_at: old }),
      makeSession({
        session_id: 'need', session_uuid: 'c', last_activity_at: old,
        needs_you: { kind: 'question', text: 'Which account?', source: 'codex' },
      }),
      makeSession({ session_id: 'approval', session_uuid: 'd', status: 'pending_approval', last_activity_at: old }),
      makeSession({ session_id: 'marked', session_uuid: 'e', marked_unread: true, last_activity_at: old }),
      makeSession({ session_id: 'resting', session_uuid: 'f', last_activity_at: old }),
    ];
    render(<SessionSidebar projectId="p1" />);
    expect(rowIds().sort()).toEqual(['approval', 'marked', 'need', 'pinned', 'working']);
    expect(screen.getByTestId('session-earlier').textContent).toBe('Earlier (1)');
  });

  it('Earlier opens in place 25 at a time, Show more adds 25, a second click folds it', async () => {
    resetMocks();
    mockSessions = [...daily(5, 1, 'new'), ...daily(60, 10, 'old')];
    render(<SessionSidebar projectId="p1" />);
    expect(rowIds()).toHaveLength(5);
    await userEvent.click(screen.getByTestId('session-earlier'));
    expect(screen.getByTestId('session-earlier')).toHaveAttribute('aria-expanded', 'true');
    let ids = rowIds();
    expect(ids).toHaveLength(30);
    // The toggle sits between the live rows and the folded ones.
    const toggle = screen.getByTestId('session-earlier');
    const first = screen.getByTestId('session-list-item-old0');
    expect(toggle.compareDocumentPosition(first) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    await userEvent.click(screen.getByTestId('session-earlier-more'));
    expect(rowIds()).toHaveLength(55);
    await userEvent.click(screen.getByTestId('session-earlier-more'));
    ids = rowIds();
    expect(ids).toHaveLength(65);
    expect(screen.queryByTestId('session-earlier-more')).toBeNull();
    await userEvent.click(screen.getByTestId('session-earlier'));
    expect(rowIds()).toHaveLength(5);
  });

  it('the fold is per project: another project starts folded', async () => {
    resetMocks();
    mockSessions = [...daily(5, 1, 'new'), ...daily(3, 10, 'old')];
    const { rerender } = render(<SessionSidebar projectId="p1" />);
    await userEvent.click(screen.getByTestId('session-earlier'));
    expect(rowIds()).toHaveLength(8);
    rerender(<SessionSidebar projectId="p2" />);
    expect(rowIds()).toHaveLength(5);
  });

  it('a folded automation group counts its runs in N', () => {
    resetMocks();
    const runs = Array.from({ length: 4 }, (_, k) => makeSession({
      session_id: `run${k}`, session_uuid: `ur${k}`, name: "[Triggered by schedule 'Nightly' (Every day)]", trigger_type: 'schedule',
      last_activity_at: daysAgo(10 + k),
    }));
    mockSessions = [...daily(5, 1), ...runs];
    render(<SessionSidebar projectId="p1" />);
    expect(screen.getByTestId('session-earlier').textContent).toBe('Earlier (4)');
  });

  it('a session opened from the main list keeps its place after its unread ends', () => {
    resetMocks();
    // 20 days old, kept on top only by its unread reply.
    const reply = daysAgo(20);
    const row = makeSession({
      session_id: 'unread-old', session_uuid: 'uo', last_activity_at: reply,
      last_user_at: daysAgo(21), last_reply_at: reply, marked_unread: true,
    });
    // Five recent rows, so the five-row minimum does not hold it up either.
    mockSessions = [...daily(5, 1), row];
    const { rerender } = render(<SessionSidebar projectId="p1" />);
    expect(rowIds()).toContain('unread-old');
    // Opened (and so checked: the daemon drops the mark): it stays in place.
    mockSessions = [...daily(5, 1), { ...row, marked_unread: false, checked_reply_at: reply }];
    rerender(<SessionSidebar projectId="p1" selectedSessionId="unread-old" />);
    expect(rowIds()).toContain('unread-old');
    expect(screen.queryByTestId('session-earlier')).toBeNull();
    // Left: it folds.
    rerender(<SessionSidebar projectId="p1" selectedSessionId={null} />);
    expect(rowIds()).not.toContain('unread-old');
  });

  it('a session opened from Earlier stays in Earlier (it does not jump to the top)', async () => {
    resetMocks();
    mockSessions = [...daily(5, 1, 'new'), ...daily(2, 10, 'old')];
    const { rerender } = render(<SessionSidebar projectId="p1" />);
    await userEvent.click(screen.getByTestId('session-earlier'));
    rerender(<SessionSidebar projectId="p1" selectedSessionId="old1" />);
    expect(rowIds()).toEqual(['new0', 'new1', 'new2', 'new3', 'new4', 'old0', 'old1']);
    const toggle = screen.getByTestId('session-earlier');
    expect(toggle.compareDocumentPosition(screen.getByTestId('session-list-item-old1')) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  describe('search', () => {
    function sessions() {
      return [
        makeSession({ session_id: 'a', session_uuid: 'a', name: 'Fix the release script', last_activity_at: daysAgo(1) }),
        makeSession({ session_id: 'b', session_uuid: 'b', name: '我们是不是应该有一个新的发布流程', last_activity_at: daysAgo(40) }),
        makeSession({ session_id: 'c', session_uuid: 'c', name: 'unrelated', last_activity_at: daysAgo(2) }),
        // Two more recent rows so the five-row minimum does not lift 'b'.
        makeSession({ session_id: 'd', session_uuid: 'd', name: 'Notes one', last_activity_at: daysAgo(2) }),
        makeSession({ session_id: 'e', session_uuid: 'e', name: 'Notes two', last_activity_at: daysAgo(2) }),
        ...Array.from({ length: 3 }, (_, k) => makeSession({
          session_id: `run${k}`, session_uuid: `ru${k}`, name: "[Triggered by schedule 'Release digest' (Every day)]",
          trigger_type: 'schedule', last_activity_at: daysAgo(3 + k),
        })),
      ];
    }

    it('the magnifier turns the header into a field in place', async () => {
      resetMocks();
      mockSessions = sessions();
      render(<SessionSidebar projectId="p1" />);
      const header = screen.getByTestId('session-sidebar-header');
      await userEvent.click(screen.getByTestId('session-search-toggle'));
      expect(within(header).getByTestId('session-search-input')).toHaveFocus();
    });

    it('finds folded sessions by a Chinese title, flat, and Esc returns to the list', async () => {
      resetMocks();
      mockSessions = sessions();
      render(<SessionSidebar projectId="p1" />);
      expect(rowIds()).not.toContain('b');
      await userEvent.click(screen.getByTestId('session-search-toggle'));
      await userEvent.type(screen.getByTestId('session-search-input'), '发布');
      expect(rowIds()).toEqual(['b']);
      expect(screen.getByTestId('session-list-item-b').querySelector('mark')?.textContent).toBe('发布');
      expect(screen.queryByTestId('session-earlier')).toBeNull();
      await userEvent.keyboard('{Escape}');
      expect(screen.queryByTestId('session-search-input')).toBeNull();
      expect(rowIds()).not.toContain('b');
    });

    it('an automation is one result row; results are newest first', async () => {
      resetMocks();
      mockSessions = sessions();
      render(<SessionSidebar projectId="p1" />);
      await userEvent.click(screen.getByTestId('session-search-toggle'));
      await userEvent.type(screen.getByTestId('session-search-input'), 'RELEASE');
      expect(rowIds()).toEqual(['a', 'run0']);
    });

    it('searches every session whatever the filter shows', async () => {
      resetMocks();
      window.localStorage.setItem('orbital:sessionSidebar.filter', 'automations');
      try {
        mockSessions = sessions();
        render(<SessionSidebar projectId="p1" />);
        await userEvent.click(screen.getByTestId('session-search-toggle'));
        await userEvent.type(screen.getByTestId('session-search-input'), 'release');
        expect(rowIds()).toEqual(['a', 'run0']);
      } finally {
        window.localStorage.removeItem('orbital:sessionSidebar.filter');
      }
    });

    it('a quiet empty state; clearing returns to the list', async () => {
      resetMocks();
      mockSessions = sessions();
      render(<SessionSidebar projectId="p1" />);
      await userEvent.click(screen.getByTestId('session-search-toggle'));
      await userEvent.type(screen.getByTestId('session-search-input'), 'zzz');
      expect(screen.getByTestId('session-search-empty').textContent).toBe('No matching sessions');
      await userEvent.click(screen.getByTestId('session-search-clear'));
      expect(screen.getByTestId('session-search-input')).toHaveValue('');
      expect(rowIds()).toContain('a');
    });
  });

  it('zh copy', async () => {
    resetMocks();
    mockSessions = [...daily(5, 1), ...daily(2, 10, 'old')];
    window.localStorage.setItem('orbital.locale', 'zh');
    try {
      const { LocaleProvider } = await import('../i18n/LocaleContext');
      render(<LocaleProvider><SessionSidebar projectId="p1" /></LocaleProvider>);
      expect(screen.getByTestId('session-earlier').textContent).toBe('更早 (2)');
      expect(screen.getByTestId('session-search-toggle')).toHaveAttribute('data-tip', '搜索会话');
    } finally {
      window.localStorage.removeItem('orbital.locale');
    }
  });

  it('zh header, New session row and filter tooltip (item 157)', async () => {
    resetMocks();
    mockSessions = daily(3, 1);
    window.localStorage.setItem('orbital.locale', 'zh');
    window.localStorage.setItem('orbital:sessionSidebar.filter', 'chats');
    try {
      const { LocaleProvider } = await import('../i18n/LocaleContext');
      render(<LocaleProvider><SessionSidebar projectId="p1" onNewSession={vi.fn()} /></LocaleProvider>);
      expect(screen.getByTestId('session-sidebar-header').textContent).toBe('会话·对话·3');
      expect(screen.getByTestId('session-filter-toggle')).toHaveAttribute('data-tip', '筛选');
      expect(screen.getByTestId('session-new-button').textContent).toBe('新建会话');
    } finally {
      window.localStorage.removeItem('orbital.locale');
    }
  });
});

// ---------------------------------------------------------------------------
// Spec 137 (the folder shell): the list lives in the project column, which
// stays while a page fills the right area.
// ---------------------------------------------------------------------------

describe('SessionSidebar — in the project column', () => {
  afterEach(() => cleanup());

  it('with a page open, the viewed session is only "was here": no selected fill, secondary text', () => {
    resetMocks();
    mockSessions = [
      makeSession({ session_id: 'sess-a', session_uuid: 'ua' }),
      makeSession({ session_id: 'sess-b', session_uuid: 'ub' }),
    ];
    const { rerender } = render(<SessionSidebar projectId="proj-1" selectedSessionId="sess-a" />);
    const row = () => screen.getByTestId('session-list-item-sess-a');
    expect(row()).toHaveAttribute('aria-selected', 'true');
    expect(row()).not.toHaveAttribute('data-was-here');
    expect(within(row()).getByTestId('session-name').className).toContain('text-primary');

    rerender(<SessionSidebar projectId="proj-1" selectedSessionId="sess-a" pageOpen />);
    expect(row()).toHaveAttribute('aria-selected', 'false');
    expect(row()).toHaveAttribute('data-was-here', 'true');
    expect(row().getAttribute('style') ?? '').not.toContain('session-selected');
    const name = within(row()).getByTestId('session-name');
    expect(name.className).toContain('text-secondary');
    expect(name.className).toContain('font-normal');
    expect(screen.getByTestId('session-list-item-sess-b')).not.toHaveAttribute('data-was-here');
  });

  it('clicking the "was here" row still selects it (that is the way back to the chat)', async () => {
    resetMocks();
    mockSessions = [makeSession({ session_id: 'sess-a', session_uuid: 'ua' })];
    const onSelect = vi.fn();
    render(<SessionSidebar projectId="proj-1" selectedSessionId="sess-a" pageOpen onSessionSelect={onSelect} />);
    await userEvent.click(screen.getByTestId('session-list-item-sess-a'));
    expect(onSelect).toHaveBeenCalledWith('sess-a');
  });

  it('owns no width, border or inset shadow — the column does', () => {
    resetMocks();
    render(<SessionSidebar projectId="proj-1" />);
    const el = screen.getByTestId('session-sidebar');
    expect(el.getAttribute('style')).toBeNull();
    expect(el.className).not.toMatch(/\bborder|shadow-well|bg-sidebar/);
  });

  // Spec 137 round 4 ("status card only"): the status line is the column's
  // single white card; the session group sits on the column tint.
  it('sits on the column tint: no card, shadow, rounding or inset of its own', () => {
    resetMocks();
    render(<SessionSidebar projectId="proj-1" />);
    const el = screen.getByTestId('session-sidebar');
    expect(el.className).not.toMatch(/bg-card|shadow|rounded|\bmx-|\bmt-/);
  });

  // Design pass D (8.7): New session and the selected session differ by
  // elevation and solidity — the button is solid and raised, the selected
  // row a FLAT translucent pill — never by a border or a new hue.
  it('the selected row is a flat pill; New session is the raised button above it', () => {
    resetMocks();
    mockSessions = [makeSession({ session_id: 'sess-a', session_uuid: 'ua' })];
    render(<SessionSidebar projectId="proj-1" selectedSessionId="sess-a" onNewSession={vi.fn()} />);
    const row = screen.getByTestId('session-list-item-sess-a');
    expect(row.style.background).toBe('var(--color-session-selected)');
    expect(row.style.boxShadow).toBe('');
    const button = screen.getByTestId('session-new-button');
    expect(button.className).toMatch(/\bnew-session-raised\b/);
    expect(button.className).not.toMatch(/\bborder\b/);
    // 12px of air below it before the first session (was 6).
    expect(screen.getByTestId('session-new-row').className).toMatch(/\bpb-3\b/);
  });
});


// ---------------------------------------------------------------------------
// Spec 180: move to project from the row's menu
// ---------------------------------------------------------------------------

describe('SessionSidebar — move to project (spec 180)', () => {
  const PROJECTS = [
    { project_id: 'proj-1', name: 'Here', workspace: '/w/1' },
    { project_id: 'proj-2', name: 'There', workspace: '/w/2' },
  ] as unknown as import('../types').Project[];

  it('moves through useSessions (after the fold) and reports where it went', async () => {
    resetMocks();
    mockSessions = [makeSession({ session_id: 'sess-a', session_uuid: 'ua', name: 'Alpha' })];
    const onSessionMoved = vi.fn();
    render(<SessionSidebar projectId="proj-1" projects={PROJECTS} onSessionMoved={onSessionMoved} />);
    fireEvent.click(screen.getByTestId('session-three-dot-trigger'));
    fireEvent.click(screen.getByTestId('session-action-move'));
    fireEvent.click(screen.getByTestId('wb-opt-project-proj-2'));
    await waitFor(() => expect(onSessionMoved).toHaveBeenCalledWith('sess-a', 'proj-2'));
    expect(moveSessionMock).toHaveBeenCalledWith('sess-a', 'proj-2', 340);
  });

  it('without the project list there is no 移动到项目…', () => {
    resetMocks();
    mockSessions = [makeSession({ session_id: 'sess-a', session_uuid: 'ua' })];
    render(<SessionSidebar projectId="proj-1" />);
    fireEvent.click(screen.getByTestId('session-three-dot-trigger'));
    expect(screen.queryByTestId('session-action-move')).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// 2026-11-18: a chevron in the column headers means only "collapse this
// column", so the filter toggle wears a filter icon. The collapsed session
// column is a 20px rail (SessionRail): expand, New session, and one dot when
// any other session waits on the user.
// ---------------------------------------------------------------------------

describe('SessionSidebar — the filter toggle is a filter icon, not a chevron', () => {
  it('draws the list-filter icon and no chevron, keeping its label and aria-expanded', async () => {
    const user = userEvent.setup();
    resetMocks();
    mockSessions = [makeSession({ session_id: 'a', session_uuid: 'ua', name: 'Chat' })];
    render(<SessionSidebar projectId="p1" />);
    const toggle = screen.getByTestId('session-filter-toggle');
    expect(toggle.querySelector('svg.lucide-list-filter')).not.toBeNull();
    expect(screen.getByTestId('session-sidebar-header').querySelector('svg[class*="lucide-chevron"]')).toBeNull();
    expect(toggle).toHaveAttribute('aria-label', 'Filter');
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    await user.click(toggle);
    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByRole('tablist', { name: 'Filter sessions' })).toBeInTheDocument();
  });
});

describe('SessionRail — the collapsed session column', () => {
  const BASE = Date.now() - 60 * 60 * 1000;
  const at = (secs: number) => new Date(BASE + secs * 1000).toISOString();
  function replied(id: string, checked: string | null = null) {
    return makeSession({
      session_id: id,
      session_uuid: id,
      name: id,
      last_activity_at: at(10),
      last_user_at: at(0),
      last_reply_at: at(10),
      checked_reply_at: checked,
    });
  }

  it('is an expand chevron (pointing right) that reports it is collapsed', async () => {
    const user = userEvent.setup();
    resetMocks();
    const onExpand = vi.fn();
    render(<SessionRail projectId="p1" onExpand={onExpand} />);
    const expand = screen.getByRole('button', { name: 'Expand sessions' });
    expect(expand).toHaveAttribute('aria-expanded', 'false');
    // Hover label with its key (2026-12-19), never a native title.
    expect(expand).toHaveAttribute('data-tip', 'Expand sessions');
    expect(expand).toHaveAttribute('data-tip-keys', 'mod+shift+b');
    expect(expand).not.toHaveAttribute('title');
    const chevron = screen.getByTestId('session-rail-chevron');
    const svg = chevron.querySelector('svg.lucide-chevron-right');
    expect(svg).not.toBeNull();
    // Round 3: at the rail's vertical centre (where the open column's handle
    // is). 2026-11-30: the folded right panel's chevron (PanelHandle): 16px
    // secondary at rest, its box lighting on hover. No pill. 2026-12-21: the
    // app's one icon weight, 1px drawn (24/16 on the grid).
    expect(svg).toHaveAttribute('width', '16');
    expect(Number(svg!.getAttribute('stroke-width')) * 16 / 24).toBeCloseTo(1, 5);
    expect(chevron).toHaveClass('absolute', 'top-1/2', '-translate-y-1/2');
    expect(chevron).toHaveClass('h-7', 'w-5', 'rounded-md', 'text-secondary', 'group-hover:bg-chrome-hover', 'group-hover:text-primary');
    expect(chevron).not.toHaveClass('border');
    expect(chevron).not.toHaveClass('bg-card');
    expect(chevron.className).not.toMatch(/opacity-/);
    await user.click(expand);
    expect(onExpand).toHaveBeenCalledTimes(1);
  });

  it('carries only its chevron: no New session, gear, 概览 or panel button (2026-11-30)', () => {
    resetMocks();
    mockSessions = [replied('a'), replied('b')];
    render(<SessionRail projectId="p1" selectedSessionId="a" onExpand={vi.fn()} />);
    const buttons = screen.getAllByRole('button');
    expect(buttons).toHaveLength(1);
    expect(buttons[0]).toHaveAttribute('data-testid', 'session-rail-expand');
    for (const id of ['session-rail-new', 'session-rail-settings', 'session-rail-overview', 'panel-open-button']) {
      expect(screen.queryByTestId(id)).toBeNull();
    }
    // The waiting dot is a signal, not a control: it stays.
    expect(screen.getByTestId('session-rail-dot')).toBeInTheDocument();
  });

  it('nothing on the rail has a hover tip, dot included', () => {
    resetMocks();
    mockSessions = [replied('a'), replied('b')];
    const { container } = render(
      <SessionRail projectId="p1" selectedSessionId="a" onExpand={vi.fn()} />,
    );
    expect(screen.getByTestId('session-rail-dot')).toBeInTheDocument();
    expect(container.querySelectorAll('[title]')).toHaveLength(0);
    expect(screen.queryByRole('tooltip')).toBeNull();
  });

  it('shows one dot when another session has a reply the user has not checked', () => {
    resetMocks();
    mockSessions = [replied('a'), replied('b')];
    render(<SessionRail projectId="p1" selectedSessionId="a" onExpand={vi.fn()} />);
    const dots = screen.getAllByTestId('session-rail-dot');
    expect(dots).toHaveLength(1);
    expect(dots[0]).toHaveAttribute('aria-label', 'A session needs you');
    expect(dots[0]).not.toHaveAttribute('title');
    expect(dots[0].textContent).toBe('');
  });

  it('shows one dot for a session waiting on an approval', () => {
    resetMocks();
    mockSessions = [makeSession({ session_id: 'x', session_uuid: 'x', status: 'pending_approval' })];
    render(<SessionRail projectId="p1" onExpand={vi.fn()} />);
    expect(screen.getByTestId('session-rail-dot')).toBeInTheDocument();
  });

  it('shows no dot when only the session on screen has a new reply, or nothing waits', () => {
    resetMocks();
    mockSessions = [replied('a'), replied('b', at(10))];
    const { unmount } = render(<SessionRail projectId="p1" selectedSessionId="a" onExpand={vi.fn()} />);
    expect(screen.queryByTestId('session-rail-dot')).toBeNull();
    unmount();
    mockSessions = [];
    render(<SessionRail projectId="p1" onExpand={vi.fn()} />);
    expect(screen.queryByTestId('session-rail-dot')).toBeNull();
  });
});

// 2026-11-30: one hairline on the boundary between the project list (or the
// edge strip) and the session column, open or folded, in the chrome's border
// token. Absolutely placed so it moves nothing, and it starts below the
// macOS band so it never runs through the traffic lights.
describe('SessionColumnEdge — the line on the session column\'s left edge', () => {
  it('is a 1px border-token line, out of the layout and below the band', () => {
    render(<div className="relative"><SessionColumnEdge /></div>);
    const line = screen.getByTestId('session-column-edge');
    expect(line).toHaveAttribute('aria-hidden', 'true');
    expect(line).toHaveClass('pointer-events-none', 'absolute', 'left-0', 'bottom-0', 'w-px', 'bg-border');
    // Above the sticky New session strip (z-[2], it repaints the chrome),
    // or the line breaks beside it.
    expect(line).toHaveClass('z-[3]');
    expect(line.style.top).toBe('var(--titlebar-h)');
  });
});

describe('session column collapsed state — storage', () => {
  it('reads and writes orbital:sessionSidebar.collapsed', () => {
    localStorage.removeItem('orbital:sessionSidebar.collapsed');
    expect(readSessionColumnCollapsed()).toBe(false);
    writeSessionColumnCollapsed(true);
    expect(localStorage.getItem('orbital:sessionSidebar.collapsed')).toBe('1');
    expect(readSessionColumnCollapsed()).toBe(true);
    writeSessionColumnCollapsed(false);
    expect(localStorage.getItem('orbital:sessionSidebar.collapsed')).toBe('0');
    expect(readSessionColumnCollapsed()).toBe(false);
  });

  it('never throws when storage is unavailable', () => {
    const get = vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('blocked');
    });
    const set = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('blocked');
    });
    try {
      expect(readSessionColumnCollapsed()).toBe(false);
      expect(() => writeSessionColumnCollapsed(true)).not.toThrow();
    } finally {
      get.mockRestore();
      set.mockRestore();
    }
  });
});

// ---------------------------------------------------------------------------
// #207 — Mark as unread: a flag in the daemon's checked store. The dot comes
// back (on the viewed row too), and it clears through the same check-on-open
// that records a reply as checked — but only when the session is OPENED, so
// marking the session being viewed does not clear at once.
// ---------------------------------------------------------------------------

describe('SessionSidebar — mark as unread (#207)', () => {
  const BASE = Date.now() - 60 * 60 * 1000;
  const at = (secs: number) => new Date(BASE + secs * 1000).toISOString();
  function checkedRow(id: string, marked = false) {
    return makeSession({
      session_id: id, session_uuid: id, name: id, last_activity_at: at(10),
      last_user_at: at(0), last_reply_at: at(10), checked_reply_at: at(10), marked_unread: marked,
    });
  }
  function dotIn(id: string) {
    return within(screen.getByTestId(`session-list-item-${id}`)).queryByTestId('session-unread-dot');
  }
  function posts(path: string) {
    return apiMock.mock.calls
      .filter((c) => c[0] === path)
      .map((c) => JSON.parse(((c[1] as { body: string }).body)));
  }
  function markFromMenu(id: string) {
    const row = screen.getByTestId(`session-list-item-${id}`);
    fireEvent.click(within(row).getByTestId('session-three-dot-trigger'));
    fireEvent.click(within(row).getByTestId('session-action-mark-unread'));
  }

  it('marking a read row puts its dot back and writes the flag to the daemon', async () => {
    resetMocks();
    mockSessions = [checkedRow('a'), checkedRow('b')];
    render(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('b')).toBeNull();
    markFromMenu('b');
    expect(dotIn('b')).not.toBeNull();
    await waitFor(() =>
      expect(posts('/api/v2/workbench/unread')).toEqual([{ project_id: 'proj-1', session_id: 'b' }]),
    );
    // Showing as unread now: the menu no longer offers it.
    const row = screen.getByTestId('session-list-item-b');
    fireEvent.click(within(row).getByTestId('session-three-dot-trigger'));
    expect(within(row).queryByTestId('session-action-mark-unread')).toBeNull();
  });

  it('a row the daemon carries as marked shows the dot; opening it clears the flag', async () => {
    resetMocks();
    mockSessions = [checkedRow('a'), checkedRow('b', true)];
    const { rerender } = render(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('b')).not.toBeNull();
    rerender(<SessionSidebar projectId="proj-1" selectedSessionId="b" />);
    expect(dotIn('b')).toBeNull();
    await waitFor(() =>
      expect(posts('/api/v2/workbench/checked')).toEqual([
        { project_id: 'proj-1', session_id: 'b', reply_at: at(10) },
      ]),
    );
  });

  it('marking the session being viewed keeps it unread until it is left and opened again', async () => {
    resetMocks();
    mockSessions = [checkedRow('a'), checkedRow('b')];
    const { rerender } = render(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    markFromMenu('a');
    expect(dotIn('a')).not.toBeNull();
    // The refetch carries the daemon's flag; the view stays on "a".
    mockSessions = [checkedRow('a', true), checkedRow('b')];
    rerender(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    await waitFor(() => expect(posts('/api/v2/workbench/unread')).toHaveLength(1));
    expect(dotIn('a')).not.toBeNull();
    expect(posts('/api/v2/workbench/checked')).toEqual([]);
    // A new reply landing while it is viewed does not clear it either.
    mockSessions = [{ ...checkedRow('a', true), last_reply_at: at(40), last_activity_at: at(40) }, checkedRow('b')];
    rerender(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('a')).not.toBeNull();
    expect(posts('/api/v2/workbench/checked')).toEqual([]);
    // Left, then opened again: cleared.
    rerender(<SessionSidebar projectId="proj-1" selectedSessionId="b" />);
    expect(dotIn('a')).not.toBeNull();
    rerender(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('a')).toBeNull();
    await waitFor(() =>
      expect(posts('/api/v2/workbench/checked')).toEqual([
        { project_id: 'proj-1', session_id: 'a', reply_at: at(40) },
      ]),
    );
  });

  it('a marked session with no reply yet is cleared with no reply time', async () => {
    resetMocks();
    mockSessions = [checkedRow('a'), makeSession({ session_id: 'n', session_uuid: 'n', name: 'n', marked_unread: true })];
    const { rerender } = render(<SessionSidebar projectId="proj-1" selectedSessionId="a" />);
    expect(dotIn('n')).not.toBeNull();
    rerender(<SessionSidebar projectId="proj-1" selectedSessionId="n" />);
    expect(dotIn('n')).toBeNull();
    await waitFor(() =>
      expect(posts('/api/v2/workbench/checked')).toEqual([{ project_id: 'proj-1', session_id: 'n' }]),
    );
  });

  it('the folded rail lights for a marked session, the viewed one included', () => {
    resetMocks();
    mockSessions = [checkedRow('a', true), checkedRow('b')];
    render(<SessionRail projectId="p1" selectedSessionId="a" onExpand={vi.fn()} />);
    expect(screen.getByTestId('session-rail-dot')).toBeInTheDocument();
  });
});
