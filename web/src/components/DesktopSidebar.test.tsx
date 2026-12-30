// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { useState } from 'react';
import type { Project, SessionListEntry } from '../types';
import type { Route } from '../route';

const store = vi.hoisted(() => ({ lists: {} as Record<string, unknown[]>, loading: false }));
vi.mock('../hooks/useSessions', () => ({
  useSessions: (id: string) => ({
    sessions: store.lists[id] ?? [], loading: store.loading, error: null, refresh: vi.fn(),
    renameSession: vi.fn(), pinSession: vi.fn(), deleteSession: vi.fn(async () => {}), moveSession: vi.fn(),
  }),
}));
vi.mock('../hooks/useWebSocket', () => ({
  useWebSocket: () => ({ on: vi.fn(), off: vi.fn(), connectionState: 'connected', subscribe: vi.fn() }),
}));
vi.mock('../config', () => ({ api: vi.fn(async () => ({})), isRemotePhone: false }));

import DesktopSidebar, { type DesktopSidebarProps } from './DesktopSidebar';
import { __resetCheckedMarks } from '../hooks/useSeenReplies';

const at = (h: number) => new Date(Date.now() - h * 3600_000).toISOString();
function sess(id: string, h: number, extra: Partial<SessionListEntry> = {}): SessionListEntry {
  return {
    session_id: id, session_uuid: id, status: 'idle', name: `Talk ${id}`, last_terminal_event: null,
    last_activity_at: at(h), ...extra,
  } as SessionListEntry;
}
const proj = (id: string, name: string, extra: Partial<Project> = {}) =>
  ({ project_id: id, name, workspace: `/w/${id}`, ...extra }) as Project;
const PROJECTS = [
  proj('qt', 'Quick Tasks', { is_scratch: true }), proj('p1', 'Corner Shop'), proj('p2', '课程讲义'), proj('p3', 'Empty'),
];

const spies = {
  onOpenProject: vi.fn(), onOpenSession: vi.fn(), onSessionDeleted: vi.fn(), onSessionMoved: vi.fn(),
  onNewInProject: vi.fn(), onOpenAutomations: vi.fn(), onOpenProjectSettings: vi.fn(), onNewProject: vi.fn(),
  onImportProjects: vi.fn(), onSearch: vi.fn(), onNewSession: vi.fn(),
};
const NO_UPDATES: DesktopSidebarProps['agentUpdates'] = {
  rows: [], heldUntil: 0, quiet: false, ran: false, hidden: false, open: false, view: null,
  start: vi.fn(), toggle: vi.fn(), close: vi.fn(), reopen: vi.fn(),
};
function Harness({ start = { name: 'list' }, ...over }: { start?: Route } & Partial<DesktopSidebarProps>) {
  const [route, setRoute] = useState<Route>(start);
  return (
    <>
      <button type="button" onClick={() => setRoute({ name: 'project', projectId: 'p2', sessionId: 'c1' })}>elsewhere</button>
      <DesktopSidebar
        agentUpdates={NO_UPDATES}
        projects={PROJECTS} agentStatuses={{}} statusSummaries={{}} pendingApprovals={{}} subAgentsRunning={{}}
        unreadCounts={{}} route={route} connectionState="connected" waiting={false} todoCount={0} todoNeedsYou={false}
        importing={false} importFailed={false} onRetryImport={vi.fn()} onDismissImportFailure={vi.fn()}
        onWorkbench={vi.fn()} onTodo={vi.fn()} onArtifacts={vi.fn()} onPeople={vi.fn()} peopleAsking={false} onSettings={vi.fn()}
        onReorderProjects={vi.fn(async () => {})}
        {...spies}
        onOpenProject={(projectId) => { spies.onOpenProject(projectId); setRoute({ name: 'project', projectId }); }}
        onOpenSession={(projectId, sessionId) => {
          spies.onOpenSession(projectId, sessionId); setRoute({ name: 'project', projectId, sessionId });
        }}
        {...over}
      />
    </>
  );
}
const id = (x: string) => screen.getByTestId(x);
const has = (x: string) => screen.queryByTestId(x) !== null;
const isOpen = (p: string) => id(`sidebar-fold-${p}`).getAttribute('aria-expanded') === 'true';
const selected = () => [...document.querySelectorAll('.is-sel')].map((e) => e.getAttribute('data-testid'));

beforeEach(() => {
  localStorage.clear();
  __resetCheckedMarks();
  Object.values(spies).forEach((f) => f.mockClear());
  store.lists = {
    p1: [sess('a1', 1), sess('a2', 2), sess('a3', 3), sess('a4', 4), sess('a5', 5), sess('a6', 400), sess('a7', 401)],
    p2: [sess('c1', 1), sess('c2', 2)],
    qt: [sess('q1', 1)],
  };
});

describe('DesktopSidebar — the footer', () => {
  const line = () => id('sidebar-connection');
  const run = (view: 'waiting' | 'updating', states: Array<'running' | 'waiting' | 'done'>): DesktopSidebarProps['agentUpdates'] => ({
    ...NO_UPDATES, hidden: true, view,
    rows: states.map((state, i) => ({ slug: `a${i}`, name: `A${i}`, from: '1', to: '2', state, kind: 'auto' as const })),
  });

  it('says nothing while connected, and its box is gone', () => {
    render(<Harness />);
    expect(line()).toHaveClass('is-empty');
    expect(line()).toHaveTextContent('');
    expect(id('app-sidebar')).not.toHaveTextContent('Connected');
  });

  it('warns at once when the link drops, and clears when it is back', () => {
    const { rerender } = render(<Harness />);
    rerender(<Harness connectionState="disconnected" />);
    expect(line()).not.toHaveClass('is-empty');
    expect(line()).toHaveClass('is-bad');
    expect(line()).toHaveTextContent('Disconnected');
    rerender(<Harness connectionState="reconnecting" />);
    expect(line()).toHaveTextContent('Reconnecting…');
    rerender(<Harness connectionState="connected" />);
    expect(line()).toHaveClass('is-empty');
  });

  it('shows nothing during the first connect; a first attempt that fails does show', () => {
    const { rerender, unmount } = render(<Harness connectionState="reconnecting" />);
    expect(line()).toHaveClass('is-empty');
    expect(line()).toHaveTextContent('');
    rerender(<Harness connectionState="connected" />);
    expect(line()).toHaveClass('is-empty');
    rerender(<Harness connectionState="reconnecting" />); // a later drop
    expect(line()).toHaveTextContent('Reconnecting…');
    unmount();
    const again = render(<Harness connectionState="reconnecting" />);
    again.rerender(<Harness connectionState="disconnected" />);
    expect(line()).toHaveTextContent('Disconnected');
  });

  it('the phone button sits after Settings, outside it, and opens Settings at Phone Pairing with a connect request', () => {
    render(<Harness />);
    const settings = id('sidebar-settings');
    const phone = id('sidebar-phone');
    expect(settings).not.toContainElement(phone);
    expect(settings.compareDocumentPosition(phone) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(phone).toHaveAccessibleName('Phone Pairing');
    expect(phone).toHaveAttribute('data-tip', 'Phone Pairing');
    const heard = vi.fn();
    window.addEventListener('open-global-settings', heard);
    fireEvent.click(phone);
    window.removeEventListener('open-global-settings', heard);
    expect(heard).toHaveBeenCalledTimes(1);
    // One click: the section, and the request to connect a phone there.
    expect((heard.mock.calls[0][0] as CustomEvent).detail).toEqual({ section: 'phone-pairing', connectPhone: true });
  });

  it('a closed agent update run is said in words, its spinner in the mark column', () => {
    const { rerender } = render(<Harness agentUpdates={run('waiting', ['waiting'])} />);
    expect(line()).not.toHaveClass('is-empty');
    expect(id('agent-update-count')).toHaveTextContent('1 agent update waiting');
    expect(id('agent-update-count')).not.toHaveAttribute('data-tip');
    expect(line().querySelector('.session-spin')).toBeNull();
    rerender(<Harness agentUpdates={run('updating', ['running', 'waiting'])} />);
    expect(id('agent-update-count')).toHaveTextContent('Updating agents 1/2');
    expect(line().querySelector('.side-line-mark .session-spin')).not.toBeNull();
    expect(id('agent-update-count').querySelector('.session-spin')).toBeNull();
    // Beside a warning the words stay, and are the tip too.
    rerender(<Harness agentUpdates={run('waiting', ['waiting', 'waiting'])} connectionState="disconnected" />);
    expect(line()).toHaveTextContent('Disconnected');
    expect(id('agent-update-count')).toHaveTextContent('2 agent updates waiting');
    expect(id('agent-update-count')).toHaveAttribute('data-tip', '2 agent updates waiting');
    expect(line().querySelector('.session-spin')).toBeNull();
  });
});

describe('DesktopSidebar — the line under the Projects row', () => {
  it('is off at rest, on while the projects are scrolled, and off again at the top', () => {
    render(<Harness />);
    const scroll = id('sidebar-scroll');
    const to = (top: number) => { scroll.scrollTop = top; fireEvent.scroll(scroll); };
    expect(id('sidebar-pinned')).not.toHaveClass('is-scrolled');
    to(40);
    expect(id('sidebar-pinned')).toHaveClass('is-scrolled');
    to(0);
    expect(id('sidebar-pinned')).not.toHaveClass('is-scrolled');
  });
});

describe('DesktopSidebar — projects open in place', () => {
  it('nothing remembered: the first project is open, the rest folded', () => {
    render(<Harness />);
    expect(['p1', 'p2'].map(isOpen)).toEqual([true, false]);
    expect(within(id('project-sessions-p1')).getAllByTestId(/^session-list-item-/)).toHaveLength(5);
  });

  it('People is a row under Artifacts: its page is current, its dot says someone asks to connect', () => {
    const onPeople = vi.fn();
    const { unmount } = render(<Harness onPeople={onPeople} peopleAsking />);
    expect(id('sidebar-artifacts').nextElementSibling).toBe(id('sidebar-people'));
    expect(has('sidebar-people-dot')).toBe(true);
    fireEvent.click(id('sidebar-people'));
    expect(onPeople).toHaveBeenCalledTimes(1);
    unmount();
    render(<Harness start={{ name: 'people' }} />);
    expect(id('sidebar-people')).toHaveAttribute('aria-current', 'page');
    expect(has('sidebar-people-dot')).toBe(false);
    expect(selected()).toEqual(['sidebar-people']);
  });

  it('a request with a person carries their mark after its name', () => {
    store.lists.p1 = [sess('a1', 1, { person_request: { request_id: 'r1', contact_name: '小王' } } as Partial<SessionListEntry>)];
    render(<Harness />);
    expect(id('session-person-mark')).toHaveTextContent('小');
    expect(id('session-list-item-a1').getAttribute('title')).toContain('小王');
  });

  it('the name goes to the project’s page with its conversations showing, and folds only from that page', () => {
    render(<Harness />);
    fireEvent.click(id('sidebar-project-name-p2')); // folded: opens
    expect(['p1', 'p2'].map(isOpen)).toEqual([true, true]);
    expect(selected()).toEqual(['sidebar-project-p2']);
    fireEvent.click(id('sidebar-project-name-p1')); // open, another page up: stays open
    expect(['p1', 'p2'].map(isOpen)).toEqual([true, true]);
    expect(selected()).toEqual(['sidebar-project-p1']);
    fireEvent.click(id('sidebar-project-name-p1')); // its page is up: folds, and stays there
    expect(isOpen('p1')).toBe(false);
    expect(selected()).toEqual(['sidebar-project-p1']);
    fireEvent.click(id('sidebar-project-name-p1'));
    expect(isOpen('p1')).toBe(true);
    expect(spies.onOpenProject).toHaveBeenCalledTimes(2);
  });

  it('from a conversation the name leaves it for the page and keeps the row open', () => {
    render(<Harness />);
    fireEvent.click(id('session-list-item-a2'));
    fireEvent.click(id('sidebar-project-name-p1'));
    expect(spies.onOpenProject).toHaveBeenCalledWith('p1');
    expect(isOpen('p1')).toBe(true);
  });

  it('the name of a folded project opens it on the way to its page', () => {
    render(<Harness />);
    fireEvent.click(id('session-list-item-a2'));
    fireEvent.click(id('sidebar-fold-p1'));
    fireEvent.click(id('sidebar-project-name-p1'));
    expect(isOpen('p1')).toBe(true);
    expect(selected()).toEqual(['sidebar-project-p1']);
  });

  it('a double-click on a name counts once when it moves, twice when it does not', () => {
    render(<Harness />);
    fireEvent.click(id('sidebar-project-name-p2'), { detail: 1 });
    fireEvent.click(id('sidebar-project-name-p2'), { detail: 2 });
    expect(isOpen('p2')).toBe(true);
    fireEvent.click(id('sidebar-project-name-p2'), { detail: 1 });
    fireEvent.click(id('sidebar-project-name-p2'), { detail: 2 });
    expect(isOpen('p2')).toBe(true);
  });

  it('the folder only folds and unfolds, says which, and is remembered', () => {
    const { unmount } = render(<Harness />);
    expect(id('sidebar-fold-p1')).toHaveAccessibleName('Collapse Corner Shop');
    fireEvent.click(id('sidebar-fold-p1'));
    fireEvent.click(id('sidebar-fold-p2'));
    expect(id('sidebar-fold-p1')).toHaveAccessibleName('Expand Corner Shop');
    unmount();
    render(<Harness />);
    expect(['p1', 'p2'].map(isOpen)).toEqual([false, true]);
  });

  it('a conversation opens; folding its project moves the highlight to the project, unfolding moves it back', () => {
    render(<Harness />);
    fireEvent.click(id('session-list-item-a2'));
    expect(spies.onOpenSession).toHaveBeenCalledWith('p1', 'a2');
    expect(selected()).toEqual(['session-list-item-a2']);
    fireEvent.click(id('sidebar-fold-p1'));
    expect(isOpen('p1')).toBe(false); // it stays folded with its conversation open
    expect(selected()).toEqual(['sidebar-project-p1']);
    fireEvent.click(id('sidebar-fold-p1'));
    expect(selected()).toEqual(['session-list-item-a2']);
  });

  it('a conversation reached from elsewhere opens its project', () => {
    render(<Harness />);
    act(() => screen.getByText('elsewhere').click());
    expect(isOpen('p2')).toBe(true);
    expect(selected()).toEqual(['session-list-item-c1']);
  });

  it('sessions with no project have no row here, also while one is open', () => {
    render(<Harness start={{ name: 'project', projectId: 'qt', sessionId: 'q1' }} />);
    expect(screen.getAllByTestId(/^sidebar-project-(qt|p\d)$/).map((e) => e.getAttribute('data-testid')))
      .toEqual(['sidebar-project-p1', 'sidebar-project-p2', 'sidebar-project-p3']);
    expect(id('app-sidebar')).not.toHaveTextContent(/No project|Quick Tasks/);
    expect(has('session-list-item-q1')).toBe(false);
    expect(selected()).toEqual([]);
    expect(isOpen('p1')).toBe(true); // the first project's default is untouched
  });

  it('a project with no conversations offers New session, and only that', () => {
    render(<Harness />);
    store.loading = true;
    fireEvent.click(id('sidebar-fold-p3'));
    expect(has('sidebar-new-in-p3')).toBe(false); // not known yet
    store.loading = false;
    act(() => screen.getByText('elsewhere').click());
    fireEvent.click(id('sidebar-new-in-p3'));
    expect(spies.onNewInProject).toHaveBeenCalledWith('p3');
    expect(id('project-sessions-p3').querySelectorAll('button')).toHaveLength(1);
  });
});

describe('DesktopSidebar — rows and marks', () => {
  it('Workbench, To-do, Artifacts, People and the Projects row sit above the scroller; only the projects scroll', () => {
    render(<Harness importing />);
    const scroll = id('sidebar-scroll');
    const order = ['sidebar-workbench', 'sidebar-todo', 'sidebar-artifacts', 'sidebar-people', 'sidebar-import-spinner', 'sidebar-filter', 'sidebar-add'];
    const pinned = order.map(id);
    for (const el of pinned) {
      expect(id('sidebar-pinned')).toContainElement(el);
      expect(scroll).not.toContainElement(el);
      expect(el.closest('nav')).toBe(scroll.closest('nav'));
    }
    for (const x of ['sidebar-project-p1', 'sidebar-project-p3', 'session-list-item-a1']) {
      expect(scroll).toContainElement(id(x));
    }
    // Tab order: the four rows, filter, add, then the projects.
    const following = (a: Element, b: Element) => Boolean(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING);
    pinned.slice(1).forEach((el, i) => expect(following(pinned[i], el)).toBe(true));
    expect(following(id('sidebar-add'), scroll)).toBe(true);
  });

  it('Show more reveals the rest and goes when nothing is left; refolding starts over', () => {
    render(<Harness />);
    fireEvent.click(id('sidebar-show-more-p1'));
    expect(within(id('project-sessions-p1')).getAllByTestId(/^session-list-item-/)).toHaveLength(7);
    expect(has('sidebar-show-more-p1')).toBe(false);
    fireEvent.click(id('sidebar-fold-p1'));
    fireEvent.click(id('sidebar-fold-p1'));
    expect(has('sidebar-show-more-p1')).toBe(true);
  });

  it('the filter lists running and unread only, and is remembered', () => {
    store.lists.p1 = [sess('a1', 1), sess('a2', 2, { status: 'running' }), sess('a3', 3, { last_reply_at: at(3), last_user_at: at(4) })];
    const { unmount } = render(<Harness />);
    expect(id('sidebar-filter')).toHaveAttribute('aria-pressed', 'false');
    fireEvent.click(id('sidebar-filter'));
    const ids = () => screen.getAllByTestId(/^session-list-item-/).map((e) => e.getAttribute('data-testid'));
    expect(ids()).toEqual(['session-list-item-a2', 'session-list-item-a3']);
    unmount();
    render(<Harness />);
    expect(id('sidebar-filter')).toHaveAttribute('aria-pressed', 'true');
    expect(ids()).toHaveLength(2);
  });

  it('a right-click on the filter keeps the column’s chats / automations choice', () => {
    store.lists.p1 = [sess('a1', 1), sess('r1', 2, { trigger_type: 'schedule', name: "[Triggered by schedule 'Daily' (x)]" })];
    render(<Harness />);
    fireEvent.contextMenu(id('sidebar-filter'));
    fireEvent.click(id('sidebar-filter-menu-automations'));
    expect(screen.getAllByTestId(/^session-list-item-/).map((e) => e.getAttribute('data-testid'))).toEqual(['session-list-item-r1']);
    expect(id('sidebar-filter')).toHaveAccessibleName('Unread and running only · Automations');
  });

  it('unread is the dot alone: the same weight and ink as a read row', () => {
    store.lists.p1 = [sess('a1', 1), sess('a3', 3, { last_reply_at: at(3), last_user_at: at(4) })];
    render(<Harness />);
    const title = (s: string) => within(id(`session-list-item-${s}`)).getByTestId('session-name').className;
    expect(within(id('session-list-item-a3')).getByTestId('session-unread-dot')).toBeInTheDocument();
    expect(title('a3')).toBe(title('a1'));
  });

  it('a project’s name is 600, or 500 for a Chinese one, folded and open alike', () => {
    render(<Harness />);
    const weight = (p: string) => id(`sidebar-project-name-${p}`).style.fontWeight;
    const isOpen = (p: string) => id(`sidebar-fold-${p}`).getAttribute('aria-expanded');
    for (const [p, w] of [['p1', '600'], ['p2', '500'], ['p3', '600']]) {
      const before = isOpen(p);
      expect(weight(p)).toBe(w);
      fireEvent.click(id(`sidebar-fold-${p}`));
      expect(isOpen(p)).not.toBe(before);
      expect(weight(p)).toBe(w);
    }
  });

  it('folded, the corner shows the status first and else unread; open, its rows say it', () => {
    render(<Harness unreadCounts={{ p1: 1, p2: 2, p3: 1 }} agentStatuses={{ p3: 'running' }} />);
    expect(has('project-badge-p1')).toBe(false); // open
    expect(id('project-badge-p2')).toHaveAttribute('data-state', 'unread');
    expect(id('project-badge-p3')).toHaveAttribute('data-state', 'running');
  });

  it('an automation’s runs are one row that opens in place', () => {
    const run = (s: string, h: number) => sess(s, h, { trigger_type: 'schedule', name: "[Triggered by schedule 'Daily' (x)]" });
    store.lists.p1 = [sess('a1', 1), run('r1', 2), run('r2', 26), run('r3', 50)];
    render(<Harness />);
    expect(has('session-list-item-r1')).toBe(false);
    const group = id('session-automation-group-toggle');
    expect(group).toHaveTextContent('Daily');
    fireEvent.click(group);
    expect(screen.getAllByTestId(/^session-list-item-r/)).toHaveLength(3);
  });

  it('a live row keeps to one line; what it is doing is in its tip', () => {
    store.lists.p1 = [sess('a1', 1, { status: 'pending_approval', needs_you: { kind: 'approval', text: 'rm -rf build' } } as Partial<SessionListEntry>)];
    render(<Harness />);
    expect(has('session-line2')).toBe(false);
    expect(id('session-list-item-a1').getAttribute('title')).toContain('rm -rf build');
  });
});

describe('DesktopSidebar — menus', () => {
  it('the arrow says what it does, and folds another project without moving', () => {
    render(<Harness start={{ name: 'project', projectId: 'p2' }} />);
    expect(id('sidebar-fold-p1').getAttribute('data-tip')).toBe('Collapse');
    fireEvent.click(id('sidebar-fold-p1'));
    expect(id('sidebar-fold-p1').getAttribute('data-tip')).toBe('Expand');
    expect(has('project-sessions-p1')).toBe(false);
    expect(id('sidebar-project-name-p2').getAttribute('aria-current')).toBe('page');
    expect(spies.onOpenProject).not.toHaveBeenCalled();
  });

  it('a project’s + starts a conversation there, and opens a folded project', () => {
    render(<Harness />);
    expect(id('sidebar-project-new-p1').className).toContain('is-kept'); // open: always shown
    expect(id('sidebar-project-new-p2').className).not.toContain('is-kept');
    fireEvent.click(id('sidebar-project-new-p2'));
    expect(spies.onNewInProject).toHaveBeenCalledWith('p2');
    expect(has('project-sessions-p2')).toBe(true);
  });

  it('a project’s … has Automations and Settings, and a right-click opens the same', () => {
    render(<Harness />);
    fireEvent.click(id('sidebar-project-more-p1'));
    expect(within(id('sidebar-project-menu')).getAllByRole('menuitem').map((e) => e.textContent)).toEqual(['Automations', 'Settings']);
    fireEvent.click(id('sidebar-project-menu-automations'));
    expect(spies.onOpenAutomations).toHaveBeenCalledWith('p1');
    expect(has('sidebar-project-menu')).toBe(false);
    fireEvent.contextMenu(id('sidebar-project-p2'));
    fireEvent.click(id('sidebar-project-menu-settings'));
    expect(spies.onOpenProjectSettings).toHaveBeenCalledWith('p2');
  });

  it('+ offers New project and Import projects…; no import while one is out; Esc closes', () => {
    const { unmount } = render(<Harness />);
    fireEvent.click(id('sidebar-add'));
    expect(screen.getAllByRole('menuitem').map((e) => e.textContent)).toEqual(['New project', 'Import projects…']);
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(has('sidebar-add-menu')).toBe(false);
    unmount();
    render(<Harness onImportProjects={undefined} />);
    fireEvent.click(id('sidebar-add'));
    expect(screen.getAllByRole('menuitem')).toHaveLength(1);
  });

  it('a conversation keeps its own menu', () => {
    render(<Harness />);
    fireEvent.contextMenu(id('session-list-item-a1'));
    const items = within(id('session-three-dot-dropdown')).getAllByRole('menuitem').map((e) => e.textContent);
    expect(items).toEqual(['Pin to top', 'Rename', 'Mark as unread', 'Select', 'Move to project…', 'Delete']);
  });

  it('ticking conversations shows one bar at the column’s foot; ticking in another project starts over', () => {
    render(<Harness />);
    fireEvent.click(id('sidebar-fold-p2'));
    const tick = (s: string) => {
      fireEvent.contextMenu(id(`session-list-item-${s}`));
      fireEvent.click(id('session-action-select'));
    };
    tick('a1');
    expect(document.querySelectorAll('.session-selbar')).toHaveLength(1);
    expect(document.querySelector('.side-foot-slot .session-selbar')).not.toBeNull();
    fireEvent.click(id('session-list-item-a2')); // while selecting, a click ticks
    expect(spies.onOpenSession).not.toHaveBeenCalled();
    expect(document.querySelectorAll('.session-cbox.is-on')).toHaveLength(2);
    tick('c1');
    expect(document.querySelectorAll('.session-selbar')).toHaveLength(1);
    expect(document.querySelectorAll('.session-cbox.is-on')).toHaveLength(1);
  });
});
