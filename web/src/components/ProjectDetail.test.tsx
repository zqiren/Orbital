// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import ProjectDetail from './ProjectDetail';
import type { Project, SessionListEntry, Trigger } from '../types';
import { useContext } from 'react';
import { OpenPathContext, PathProjectContext } from './filePreviewContext';
import { pathCheckKey, pathCheckStore } from '../utils/pathCheckStore';
import type { Route } from '../route';
import { __resetPanelState, usePanelState } from '../hooks/usePanelState';
import { renderHook } from '@testing-library/react';

// The project column lists the sessions (useSessions) and ProjectDetail reads
// the queue (useQueue); both need a WebSocketProvider. Mock them to avoid the
// provider requirement in these unit tests. The session list is mutable so
// the column tests can put rows in it.
const sessionsMock = vi.hoisted(() => ({ sessions: [] as SessionListEntry[] }));
vi.mock('../hooks/useSessions', () => ({
  useSessions: () => ({
    sessions: sessionsMock.sessions,
    loading: false,
    error: null,
    refresh: vi.fn(),
    renameSession: vi.fn(),
    pinSession: vi.fn(),
    deleteSession: vi.fn(),
  }),
}));
// "+ new session" in the column mints through useAgent.
const mintMock = vi.hoisted(() => ({ newSession: vi.fn(async () => ({ status: 'ok', session_id: 'sess-new' })) }));
vi.mock('../hooks/useAgent', () => ({
  useAgent: () => ({ newSession: mintMock.newSession }),
}));
// A mutable queue snapshot, so the status-line tests can put work in it.
const queueMock = vi.hoisted(() => ({ snapshot: null as null | { items: Array<{ state: string }> } }));
vi.mock('../hooks/useQueue', () => ({
  useQueue: () => ({
    snapshot: queueMock.snapshot,
    loading: false,
    error: null,
    refresh: vi.fn(),
    addItem: vi.fn(),
    removeItem: vi.fn(),
    editItem: vi.fn(),
    stopQueue: vi.fn(),
    resumeQueue: vi.fn(),
  }),
}));
// The Automations pane mounts useTriggers (→ useWebSocket). These tests only
// care about which pane renders, so stub it empty.
vi.mock('../hooks/useTriggers', () => ({
  useTriggers: () => ({
    triggers: [],
    loading: false,
    fetchTriggers: vi.fn(async () => []),
    createTrigger: vi.fn(),
    updateTrigger: vi.fn(),
    toggleTrigger: vi.fn(),
    deleteTrigger: vi.fn(),
  }),
}));
// BudgetCorner (in the header) calls useCost → useWebSocket. Mock it to a
// no-spend response so the corner renders nothing and the header label tests
// stay focused on the model label.
vi.mock('../hooks/useCost', () => ({
  useCost: () => ({ cost: null, loading: false, error: null, refresh: vi.fn() }),
}));
// The preview drawer's fetches. Off by default (the real hook); the
// note-link test turns it on to serve files without a daemon.
const filesMock = vi.hoisted(() => ({
  on: false,
  files: {} as Record<string, string>,
  getFileContent: vi.fn(),
  // 2026-12-16: the outside read (always mocked; null unless a test serves one).
  getOutside: vi.fn(async (..._args: unknown[]) => null as unknown),
}));
vi.mock('../hooks/useFiles', async (importOriginal) => {
  const real = await importOriginal<typeof import('../hooks/useFiles')>();
  return {
    ...real,
    getOutsideFileContent: (...args: unknown[]) => filesMock.getOutside(...args),
    useFiles: () => {
      const hook = real.useFiles();
      if (!filesMock.on) return hook;
      return {
        ...hook,
        getFileContent: filesMock.getFileContent,
        resolvePath: async () => null,
      };
    },
  };
});

const mockProject: Project = {
  project_id: 'proj-42',
  name: 'Alpha Project',
  workspace: '/tmp/alpha',
  model: 'claude-3-5-sonnet',
  api_key: '',
  base_url: null,
  autonomy: 'hands_off',
  instructions: '',
};

const baseRoute: Extract<Route, { name: 'project' }> = {
  name: 'project',
  projectId: 'proj-42',
  sessionId: 'sess-xyz',
};

function makeTrigger(over: Partial<Trigger> = {}): Trigger {
  return {
    id: 'trg-1',
    name: 'Daily build',
    enabled: true,
    type: 'schedule',
    schedule: { cron: '0 9 * * *', human: 'Every day at 09:00', timezone: 'UTC' },
    task: 'Build',
    autonomy: null,
    last_triggered: null,
    trigger_count: 0,
    created_at: '2026-01-01T00:00:00Z',
    ...over,
  } as Trigger;
}

afterEach(() => {
  queueMock.snapshot = null;
  sessionsMock.sessions = [];
  __resetPanelState();
  setViewportWidth(1024);
});

/** usePanelDockable / usePanelMobile read window.innerWidth. jsdom's 1024 is a
 * narrow desktop window: the column layout without a docked panel. */
function setViewportWidth(width: number) {
  Object.defineProperty(window, 'innerWidth', {
    value: width,
    configurable: true,
    writable: true,
  });
}

/** Spec 222: a fixed date ages into the session list's Earlier fold; these
 * tests are about the column, so their sessions are recent (order kept). */
function recent(iso: string): string {
  return new Date(Date.now() - 60_000 - (Date.UTC(2026, 9, 28, 9) - Date.parse(iso)) / 60).toISOString();
}

function session(id: string): SessionListEntry {
  return {
    session_id: id,
    status: 'idle',
    session_uuid: `uuid-${id}`,
    last_terminal_event: null,
    last_activity_at: recent('2026-10-28T09:00:00Z'),
  };
}

function renderProjectDetail(
  routeOverride?: Partial<Extract<Route, { name: 'project' }>>,
  setRoute = vi.fn(),
) {
  const route = { ...baseRoute, ...routeOverride };
  return render(
    <ProjectDetail
      project={mockProject}
      agentStatus="idle"
      route={route}
      setRoute={setRoute}
    />,
  );
}

describe('ProjectDetail — phone header (item 157)', () => {
  beforeEach(() => setViewportWidth(390));

  function renderPhone(agentStatus: 'idle' | 'error' | 'running', subAgentsRunning?: boolean) {
    return render(
      <ProjectDetail
        project={mockProject}
        agentStatus={agentStatus}
        subAgentsRunning={subAgentsRunning}
        route={baseRoute}
        setRoute={vi.fn()}
      />,
    );
  }

  it('the state badge left the header: no Active / Idle / Error word', () => {
    for (const [status, worker] of [['idle', true], ['idle', false], ['error', true]] as const) {
      const { unmount } = renderPhone(status, worker);
      for (const word of ['Active', 'Idle', 'Error']) expect(screen.queryByText(word)).toBeNull();
      unmount();
    }
  });

  it('the spend pill left the header (spend lives in project settings)', () => {
    renderPhone('idle');
    expect(screen.queryByTestId('project-spend')).toBeNull();
  });

  it('New session is a + beside the gear, and mints a session', () => {
    mintMock.newSession.mockClear();
    renderPhone('idle');
    const plus = screen.getByTestId('phone-new-session');
    expect(plus).toHaveAttribute('aria-label', 'New session');
    const gear = screen.getByRole('button', { name: /project settings/i });
    expect(plus.compareDocumentPosition(gear) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    fireEvent.click(plus);
    expect(mintMock.newSession).toHaveBeenCalledWith('proj-42');
  });

  it('desktop: the column shows neither the word nor a dot', () => {
    setViewportWidth(1440);
    renderPhone('idle', true);
    const column = screen.getByTestId('project-column');
    expect(within(column).queryByText('Active')).toBeNull();
    expect(within(column).queryByTestId('status-dot')).toBeNull();
  });
});

describe('ProjectDetail — gear icon in header', () => {
  it('renders the gear icon button in the project header', () => {
    renderProjectDetail();
    expect(screen.getByRole('button', { name: /project settings/i })).toBeInTheDocument();
  });

  it('clicking the gear icon opens the settings page, preserving projectId and sessionId', () => {
    const setRoute = vi.fn();
    renderProjectDetail({}, setRoute);
    fireEvent.click(screen.getByRole('button', { name: /project settings/i }));
    expect(setRoute).toHaveBeenCalledTimes(1);
    expect(setRoute).toHaveBeenCalledWith({
      name: 'project',
      projectId: 'proj-42',
      sessionId: 'sess-xyz',
      page: 'settings',
      previewPath: undefined,
    });
  });
});

// Spec 137: the Chat / Tasks / Files tab bar is gone. Chat is the only home;
// Tasks and Settings are pages under the shared toolbar.
describe('ProjectDetail — no tab bar, one page at a time', () => {
  it('renders no tab bar: no Chat, Tasks or Files buttons', () => {
    renderProjectDetail();
    expect(screen.queryByRole('button', { name: /^Chat$/i })).toBeNull();
    expect(screen.queryByRole('button', { name: /^Files$/i })).toBeNull();
    expect(screen.queryByRole('button', { name: /^Tasks/i })).toBeNull();
    expect(document.querySelector('[data-tour^="tab-"]')).toBeNull();
  });

  it('home (no page) renders the header and the chat children', () => {
    render(
      <ProjectDetail project={mockProject} agentStatus="idle" route={baseRoute} setRoute={vi.fn()}>
        <div data-testid="chat-children" />
      </ProjectDetail>,
    );
    expect(screen.getByRole('heading', { level: 1 }).textContent).toBe('Alpha Project');
    expect(screen.getByTestId('chat-children')).toBeInTheDocument();
  });

  it('a page replaces the chat in the right area; the column stays', () => {
    render(
      <ProjectDetail
        project={mockProject}
        agentStatus="idle"
        route={{ ...baseRoute, page: 'settings' }}
        setRoute={vi.fn()}
        pageContent={{ settings: <div data-testid="settings-body" /> }}
      >
        <div data-testid="chat-children" />
      </ProjectDetail>,
    );
    const main = screen.getByTestId('project-main');
    expect(within(main).getByTestId('settings-body')).toBeInTheDocument();
    expect(screen.queryByTestId('chat-children')).toBeNull();
    // The column is still the project: name, gear, status line, sessions.
    const column = screen.getByTestId('project-column');
    expect(within(column).getByRole('heading', { level: 1 }).textContent).toBe('Alpha Project');
    expect(within(column).getByRole('button', { name: /project settings/i })).toBeInTheDocument();
    expect(within(column).getByTestId('trigger-summary')).toBeInTheDocument();
    expect(within(column).getByTestId('session-sidebar')).toBeInTheDocument();
    // The page opens with its own heading — no bar, no crumb (the column
    // names the project, and Settings sits directly under it).
    expect(within(main).getByTestId('page-heading')).toBeInTheDocument();
    expect(within(main).queryByRole('navigation', { name: 'Location' })).toBeNull();
    expect(screen.getByTestId('settings-modal-title').textContent).toBe('Settings');
  });

  it('Pricing nests under Settings: the parent is a link line above the title', () => {
    const setRoute = vi.fn();
    renderProjectDetail({ page: 'pricing' }, setRoute);
    const heading = screen.getByTestId('page-heading');
    const parent = within(heading).getByRole('navigation', { name: 'Location' });
    expect(parent.textContent).toBe('Settings');
    expect(within(heading).getByTestId('pricing-title').textContent).toBe('Pricing table');
    fireEvent.click(within(parent).getByRole('button', { name: 'Settings' }));
    expect(setRoute).toHaveBeenCalledWith(expect.objectContaining({ page: 'settings' }));
  });

  // Spec 137 round 3: no toolbar beside the column — a heading on the page.
  it('a desktop page renders a heading and no toolbar; the phone keeps the toolbar with Back', () => {
    for (const w of [1440, 1000]) {
      setViewportWidth(w);
      const { container, unmount } = renderProjectDetail({ page: 'tasks' });
      expect(container.querySelector('header')).toBeNull();
      const h1 = within(screen.getByTestId('page-heading')).getByRole('heading', { level: 1 });
      expect(h1.textContent).toBe('Tasks');
      expect(h1.className).toContain('text-title');
      expect(screen.queryByTestId('tasks-back-button')).toBeNull();
      unmount();
    }
    setViewportWidth(390);
    const { container } = renderProjectDetail({ page: 'tasks' });
    expect(screen.queryByTestId('page-heading')).toBeNull();
    expect(container.querySelector('header')).not.toBeNull();
    expect(screen.getByTestId('tasks-back-button')).toBeInTheDocument();
  });
});

// Spec 137 item 10: the column is the navigation on desktop and narrow
// windows, so pages have no Back there. The phone has no column and keeps
// Back + `Project / Page` (item 11).
describe('ProjectDetail — Back exists on the phone only', () => {
  it.each([1440, 1000])('no Back on the Tasks, Settings and Pricing pages at %ipx', (width) => {
    setViewportWidth(width);
    for (const [page, back] of [
      ['tasks', 'tasks-back-button'],
      ['settings', 'settings-back-button'],
      ['pricing', 'pricing-back-button'],
    ] as const) {
      const { unmount } = renderProjectDetail({ page });
      expect(screen.queryByTestId(back)).toBeNull();
      expect(screen.queryByRole('button', { name: 'Back' })).toBeNull();
      unmount();
    }
  });

  it('phone: a page is full-screen with Back + `Project / Page`, the header folded away', () => {
    setViewportWidth(390);
    render(
      <ProjectDetail
        project={mockProject}
        agentStatus="idle"
        route={{ ...baseRoute, page: 'settings' }}
        setRoute={vi.fn()}
        pageContent={{ settings: <div data-testid="settings-body" /> }}
      >
        <div data-testid="chat-children" />
      </ProjectDetail>,
    );
    expect(screen.getByTestId('settings-body')).toBeInTheDocument();
    expect(screen.queryByTestId('chat-children')).toBeNull();
    expect(screen.queryByTestId('project-column')).toBeNull();
    expect(screen.queryByRole('button', { name: /project settings/i })).toBeNull();
    expect(screen.getByRole('navigation', { name: 'Location' }).textContent).toBe('Alpha Project/Settings');
    expect(screen.getByTestId('settings-back-button')).toBeInTheDocument();
  });

  it('phone: Back from Settings returns to chat with the session kept', () => {
    setViewportWidth(390);
    const setRoute = vi.fn();
    renderProjectDetail({ page: 'settings', settingsAnchor: 'budget' }, setRoute);
    fireEvent.click(screen.getByTestId('settings-back-button'));
    expect(setRoute).toHaveBeenCalledWith(
      expect.objectContaining({ name: 'project', projectId: 'proj-42', sessionId: 'sess-xyz', page: undefined }),
    );
  });

  it('phone: the project crumb is a link home', () => {
    setViewportWidth(390);
    const setRoute = vi.fn();
    renderProjectDetail({ page: 'tasks' }, setRoute);
    fireEvent.click(screen.getByRole('button', { name: 'Alpha Project' }));
    expect(setRoute).toHaveBeenCalledWith(expect.objectContaining({ page: undefined }));
  });

  it('phone: Pricing nests under Settings: Project / Settings / Pricing, Back goes up one level to Budget', () => {
    setViewportWidth(390);
    const setRoute = vi.fn();
    renderProjectDetail({ page: 'pricing' }, setRoute);
    expect(screen.getByRole('navigation', { name: 'Location' }).textContent).toBe(
      'Alpha Project/Settings/Pricing table',
    );
    fireEvent.click(screen.getByTestId('pricing-back-button'));
    expect(setRoute).toHaveBeenCalledWith(
      expect.objectContaining({ page: 'settings', settingsAnchor: 'budget' }),
    );
    setRoute.mockClear();
    fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
    expect(setRoute).toHaveBeenCalledWith(expect.objectContaining({ page: 'settings' }));
  });
});

describe('ProjectDetail — Tasks page', () => {
  it('is a page titled Tasks (Project / Tasks on the phone)', () => {
    const { unmount } = renderProjectDetail({ page: 'tasks' });
    expect(screen.queryByRole('navigation', { name: 'Location' })).toBeNull();
    expect(screen.getByTestId('tasks-title').textContent).toBe('Tasks');
    unmount();

    setViewportWidth(390);
    renderProjectDetail({ page: 'tasks' });
    expect(screen.getByRole('navigation', { name: 'Location' }).textContent).toBe('Alpha Project/Tasks');
  });

  it('shows the Queue│Automations switch only on the Tasks page', () => {
    const { unmount } = renderProjectDetail();
    expect(screen.queryByTestId('queue-pane-automations')).toBeNull();
    unmount();

    renderProjectDetail({ page: 'tasks' });
    expect(screen.getByTestId('queue-pane-queue')).toBeInTheDocument();
    expect(screen.getByTestId('queue-pane-automations')).toBeInTheDocument();
  });

  it('defaults to the queue pane and renders the queue content there', () => {
    render(
      <ProjectDetail
        project={mockProject}
        agentStatus="idle"
        route={{ ...baseRoute, page: 'tasks' }}
        setRoute={vi.fn()}
        pageContent={{ tasks: <div data-testid="queue-children" /> }}
      />,
    );
    expect(screen.getByTestId('queue-children')).toBeInTheDocument();
    expect(screen.getByTestId('queue-pane-queue')).toHaveAttribute('aria-selected', 'true');
    expect(screen.queryByTestId('automations-pane')).toBeNull();
  });

  it('renders the automations pane (not the queue content) when queuePane=automations', () => {
    render(
      <ProjectDetail
        project={mockProject}
        agentStatus="idle"
        route={{ ...baseRoute, page: 'tasks', queuePane: 'automations' }}
        setRoute={vi.fn()}
        pageContent={{ tasks: <div data-testid="queue-children" /> }}
      />,
    );
    expect(screen.getByTestId('automations-pane')).toBeInTheDocument();
    expect(screen.queryByTestId('queue-children')).toBeNull();
  });

  it('clicking the Automations pane sets route.queuePane', () => {
    const setRoute = vi.fn();
    renderProjectDetail({ page: 'tasks' }, setRoute);
    fireEvent.click(screen.getByTestId('queue-pane-automations'));
    expect(setRoute).toHaveBeenCalledWith(
      expect.objectContaining({ page: 'tasks', queuePane: 'automations' }),
    );
  });

  it('"New automation" goes back to chat with /automate picked and the schedule example as the draft', () => {
    const setRoute = vi.fn();
    renderProjectDetail({ page: 'tasks', queuePane: 'automations' }, setRoute);
    fireEvent.click(screen.getByTestId('automations-new'));
    expect(setRoute).toHaveBeenCalledWith(
      expect.objectContaining({
        page: undefined,
        draftSkill: 'automate',
        draft: 'Every weekday at 9am, summarize new GitHub issues',
      }),
    );
  });

  it('the empty state\'s examples go back to chat with /automate picked', () => {
    const setRoute = vi.fn();
    renderProjectDetail({ page: 'tasks', queuePane: 'automations' }, setRoute);
    fireEvent.click(screen.getByText('When a new spreadsheet lands in this folder, write up a data analysis report'));
    expect(setRoute).toHaveBeenCalledWith(
      expect.objectContaining({
        page: undefined,
        draftSkill: 'automate',
        draft: 'When a new spreadsheet lands in this folder, write up a data analysis report',
      }),
    );
  });
});

// Spec 137 gap 4 + decision 6: the status line under the title is the only
// way into Tasks, so it renders always — with queued work and no
// automations too, and as a teaching line when there is nothing at all.
describe('ProjectDetail — the status line', () => {
  it('renders with something queued and zero automations, and opens the Queue pane', () => {
    queueMock.snapshot = { items: [{ state: 'queued' }] };
    const setRoute = vi.fn();
    renderProjectDetail({}, setRoute);
    const line = screen.getByTestId('trigger-summary');
    expect(line.textContent).toContain('1 queued');
    expect(line.textContent).not.toContain('automation');
    fireEvent.click(line);
    expect(setRoute).toHaveBeenCalledWith(expect.objectContaining({ page: 'tasks', queuePane: 'queue' }));
  });

  it('counts running and queued items separately', () => {
    queueMock.snapshot = { items: [{ state: 'running' }, { state: 'queued' }, { state: 'queued' }, { state: 'completed' }] };
    renderProjectDetail();
    const line = screen.getByTestId('trigger-summary');
    expect(line.textContent).toContain('1 running');
    expect(line.textContent).toContain('2 queued');
  });

  it('with automations only, shows the count and the off-count and opens the Automations pane', () => {
    const setRoute = vi.fn();
    render(
      <ProjectDetail
        project={mockProject}
        agentStatus="idle"
        route={baseRoute}
        setRoute={setRoute}
        triggers={[makeTrigger(), makeTrigger({ id: 'trg-2', enabled: false })]}
      />,
    );
    const line = screen.getByTestId('trigger-summary');
    expect(line.textContent).toContain('2 automations');
    expect(line.textContent).toContain('1 off');
    // No management controls on the line — one home for that.
    expect(screen.queryByRole('switch')).toBeNull();
    fireEvent.click(line);
    expect(setRoute).toHaveBeenCalledWith(expect.objectContaining({ page: 'tasks', queuePane: 'automations' }));
  });

  it('with nothing scheduled or queued, still renders: the teaching line, opening Automations', () => {
    const setRoute = vi.fn();
    renderProjectDetail({}, setRoute);
    const line = screen.getByTestId('trigger-summary');
    // The column: two deliberate lines — a title, then the /automate hint —
    // neither of which wraps.
    expect(screen.getByTestId('status-line-teach-title').textContent).toBe('Nothing scheduled');
    expect(screen.getByTestId('status-line-teach-hint').textContent).toBe('Type /automate to add one');
    expect(screen.getByTestId('status-line-teach-hint').querySelector('kbd')?.textContent).toBe('/automate');
    // <kbd> defaults to monospace; the column has none.
    expect(screen.getByTestId('status-line-teach-hint').querySelector('kbd')?.className).toContain('font-sans');
    expect(line.className).toContain('whitespace-nowrap');
    expect(screen.getByTestId('status-line-teach').innerHTML).not.toMatch(/truncate/);
    expect(line).toHaveAttribute('title', 'Nothing scheduled · Type /automate to add one');
    expect(line).toHaveAttribute('data-tour', 'status-line');
    fireEvent.click(line);
    expect(setRoute).toHaveBeenCalledWith(expect.objectContaining({ page: 'tasks', queuePane: 'automations' }));
  });

  // Keyless (2026-11-09): `/automate` is not offered without a key, so the
  // empty state keeps its title and drops the hint.
  it('keyless: nothing scheduled shows the title only, no /automate hint, still opening Automations', () => {
    const setRoute = vi.fn();
    render(
      <ProjectDetail
        project={{ ...mockProject, manager_ready: false } as Project}
        agentStatus="idle"
        route={baseRoute}
        setRoute={setRoute}
      />,
    );
    const line = screen.getByTestId('trigger-summary');
    expect(screen.getByTestId('status-line-teach-title').textContent).toBe('Nothing scheduled');
    expect(screen.queryByTestId('status-line-teach-hint')).toBeNull();
    expect(line.textContent).not.toContain('/automate');
    expect(line).toHaveAttribute('title', 'Nothing scheduled');
    fireEvent.click(line);
    expect(setRoute).toHaveBeenCalledWith(expect.objectContaining({ page: 'tasks', queuePane: 'automations' }));
  });

  it('phone (keyless too): no line in the chat, not even the teaching one', () => {
    setViewportWidth(390);
    render(
      <ProjectDetail
        project={{ ...mockProject, manager_ready: false } as Project}
        agentStatus="idle"
        route={baseRoute}
        setRoute={vi.fn()}
      />,
    );
    expect(screen.queryByTestId('trigger-summary')).toBeNull();
    expect(screen.queryByTestId('status-line-teach')).toBeNull();
  });

  it('stays in the column on a page, and shows as the chosen row while Tasks is open', () => {
    const { unmount } = renderProjectDetail();
    expect(screen.getByTestId('trigger-summary')).not.toHaveAttribute('aria-current');
    unmount();

    const tasks = renderProjectDetail({ page: 'tasks' });
    expect(screen.getByTestId('trigger-summary')).toHaveAttribute('aria-current', 'page');
    tasks.unmount();

    renderProjectDetail({ page: 'settings' });
    expect(screen.getByTestId('trigger-summary')).not.toHaveAttribute('aria-current');
  });

  it('phone: no band in the chat, with work queued and automations set too', () => {
    setViewportWidth(390);
    queueMock.snapshot = { items: [{ state: 'running' }, { state: 'queued' }] };
    render(
      <ProjectDetail
        project={mockProject}
        agentStatus="idle"
        route={baseRoute}
        setRoute={vi.fn()}
        triggers={[makeTrigger()]}
      />,
    );
    expect(screen.queryByTestId('trigger-summary')).toBeNull();
    expect(screen.queryByText(/queued|automation/)).toBeNull();
    expect(document.querySelector('[data-tour="status-line"]')).toBeNull();
  });

  it('in the column it is ONE line, truncating with the facts as the tooltip, on a white surface at rest', () => {
    render(
      <ProjectDetail
        project={mockProject}
        agentStatus="idle"
        route={baseRoute}
        setRoute={vi.fn()}
        triggers={[makeTrigger(), makeTrigger({ id: 'trg-2', enabled: false })]}
      />,
    );
    const line = screen.getByTestId('trigger-summary');
    expect(line.className).toContain('whitespace-nowrap');
    expect(line.className).not.toMatch(/flex-wrap/);
    // Design pass D: a chip on the chrome (white .6 on the tint, a .5px
    // ring), never a grey tint and never a bordered box.
    expect(line.className).toMatch(/(^|\s)chrome-chip(\s|$)/);
    expect(line.className).not.toContain('hover:bg-card-hover');
    expect(line.className).not.toMatch(/border/);
    expect(line).toHaveAttribute('title', '2 automations 1 off');
  });

  it('selected on Tasks: keeps the surface and adds the accent ring (no hover tint)', () => {
    renderProjectDetail({ page: 'tasks' });
    const line = screen.getByTestId('trigger-summary');
    expect(line).toHaveAttribute('aria-current', 'page');
    expect(line.className).toMatch(/(^|\s)chrome-chip(\s|$)/);
    expect(line.className).toContain('ring-accent');
    expect(line.className).not.toContain('hover:bg-card-hover');
  });

  it('phone: not on a page — the toolbar replaces the whole header', () => {
    setViewportWidth(390);
    renderProjectDetail({ page: 'tasks' });
    expect(screen.queryByTestId('trigger-summary')).toBeNull();
  });
});

describe('ProjectDetail — no model · spend line (item 157)', () => {
  // Spend lives in project settings (Budget); the model shows in the
  // composer's pin menu. Only a budget that paused the queue still shows.
  it('the column renders no model and no spend row', () => {
    setViewportWidth(1000);
    render(
      <ProjectDetail
        project={{ ...mockProject, model: 'OpenCode Go · deepseek-v4.1-flash' }}
        agentStatus="idle"
        route={baseRoute}
        setRoute={vi.fn()}
        globalDefaultModel="deepseek-chat"
      />,
    );
    const column = screen.getByTestId('project-column');
    expect(within(column).queryByTestId('project-state-row')).toBeNull();
    expect(within(column).queryByTestId('project-credential-chip')).toBeNull();
    expect(within(column).queryByTestId('project-spend')).toBeNull();
    expect(within(column).queryByText(/deepseek/)).toBeNull();
    expect(within(column).queryByText(/\$/)).toBeNull();
  });

  it('a budget that paused the queue still shows in the column', () => {
    setViewportWidth(1000);
    queueMock.snapshot = { items: [], pause_reason: 'budget' } as unknown as typeof queueMock.snapshot;
    renderProjectDetail();
    expect(within(screen.getByTestId('project-column')).getByTestId('project-spend')).toBeInTheDocument();
  });
});

describe('ProjectDetail — calendar lens tab visibility', () => {
  it('never shows Calendar or Workbench tabs — they are global workspace surfaces', () => {
    // User decision 2026-07-24: per-project lenses removed; aggregation
    // surfaces live only in the Workspace section of the sidebar.
    const project = { ...mockProject, enabled_connectors: ['google-calendar'] } as Project;
    render(
      <ProjectDetail
        project={project}
        agentStatus="idle"
        route={baseRoute}
        setRoute={vi.fn()}
      />,
    );
    expect(screen.queryByRole('button', { name: /^Calendar/i })).toBeNull();
    expect(screen.queryByRole('button', { name: /^Workbench/i })).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// Spec 078 §5.1/§9.10 — who owns route.previewPath
//
// On the Chat tab, above the push threshold, the docked workspace panel
// (rendered by ChatTab) shows the preview. ProjectDetail must suppress its
// overlay drawer there, or a chat path click opens both at once. Everywhere
// else — Queue, Files, settings, mobile, narrow windows — the overlay stays.
// ---------------------------------------------------------------------------

describe('ProjectDetail — overlay drawer vs. the docked panel', () => {
  afterEach(() => setViewportWidth(1024));

  // The drawer is always mounted; `inert` is what says "closed" (it is off
  // screen and out of the a11y tree, so getByRole cannot see it).
  function drawer(container: HTMLElement) {
    const el = container.querySelector('[role="dialog"]');
    expect(el).not.toBeNull();
    return el as HTMLElement;
  }

  it('keeps the overlay closed on a wide chat home — the panel has the preview', () => {
    setViewportWidth(1440);
    const { container } = renderProjectDetail({ previewPath: 'docs/plan.md' });
    expect(drawer(container)).toHaveAttribute('inert');
  });

  it('still opens the overlay on the chat home below the push threshold', () => {
    setViewportWidth(1024);
    const { container } = renderProjectDetail({ previewPath: 'docs/plan.md' });
    expect(drawer(container)).not.toHaveAttribute('inert');
  });

  it('still opens the overlay on the Tasks and Settings pages at any width', () => {
    setViewportWidth(1440);
    const tasks = renderProjectDetail({ page: 'tasks', previewPath: 'docs/plan.md' });
    expect(drawer(tasks.container)).not.toHaveAttribute('inert');
    tasks.unmount();

    const settings = renderProjectDetail({ page: 'settings', previewPath: 'docs/plan.md' });
    expect(drawer(settings.container)).not.toHaveAttribute('inert');
  });
});

// Spec 137 gap 3: below the dock threshold the panel has no handle, so the
// header gets a button for it — rendered only there.
describe('ProjectDetail — the narrow-window panel button', () => {
  afterEach(() => setViewportWidth(1024));

  it('is not rendered at or above the dock threshold', () => {
    setViewportWidth(1440);
    renderProjectDetail();
    expect(screen.queryByTestId('panel-open-button')).toBeNull();
  });

  it('is rendered below the dock threshold and on phones, and opens the panel overlay', () => {
    setViewportWidth(1000);
    const { unmount } = renderProjectDetail();
    const button = screen.getByTestId('panel-open-button');
    expect(button).toHaveAttribute('data-tour', 'panel-button');
    const panel = renderHook(() => usePanelState('proj-42', 'sess-xyz'));
    expect(panel.result.current.overlayOpen).toBe(false);
    act(() => fireEvent.click(button));
    expect(panel.result.current.overlayOpen).toBe(true);
    unmount();

    setViewportWidth(390);
    renderProjectDetail();
    expect(screen.getByTestId('panel-open-button')).toBeInTheDocument();
  });

  it('narrow: the button sits in the column\'s name row, beside the gear', () => {
    setViewportWidth(1000);
    renderProjectDetail();
    const column = screen.getByTestId('project-column');
    expect(within(column).getByTestId('panel-open-button')).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// Spec 137 items 8–13 — the folder shell: the project is the left column, the
// right area is what was opened from it.
// ---------------------------------------------------------------------------

describe('ProjectDetail — the project column (desktop, narrow)', () => {
  it('holds the header content; the chat area renders no header and no status line', () => {
    setViewportWidth(1440);
    render(
      <ProjectDetail project={mockProject} agentStatus="idle" route={baseRoute} setRoute={vi.fn()}>
        <div data-testid="chat-children" />
      </ProjectDetail>,
    );
    const column = screen.getByTestId('project-column');
    expect(within(column).getByRole('heading', { level: 1 }).textContent).toBe('Alpha Project');
    // No state in the column at all — no word, no dot: inside the project the
    // agents' rows show what runs; the dot lives in the project list.
    expect(within(column).queryByText('Idle')).toBeNull();
    expect(within(column).queryByTestId('status-dot')).toBeNull();
    const name = within(column).getByRole('heading', { level: 1 });
    expect(name).toHaveAttribute('data-tour', 'project-header');
    // Item 157: no "model · spend" row.
    expect(within(column).queryByTestId('project-state-row')).toBeNull();
    expect(within(column).getByRole('button', { name: /project settings/i })).toBeInTheDocument();
    expect(within(column).getByTestId('trigger-summary')).toBeInTheDocument();
    expect(within(column).getByTestId('session-sidebar')).toBeInTheDocument();
    expect(within(column).getByTestId('session-new-button')).toBeInTheDocument();
    // Order, top to bottom: name, status line, the sessions header, New
    // session (the list's first row), the list.
    const order = [
      within(column).getByRole('heading', { level: 1 }),
      within(column).getByTestId('trigger-summary'),
      within(column).getByTestId('session-sidebar-header'),
      within(column).getByTestId('session-new-button'),
    ];
    for (let i = 1; i < order.length; i++) {
      expect(order[i - 1].compareDocumentPosition(order[i]) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    }

    const main = screen.getByTestId('project-main');
    expect(within(main).getByTestId('chat-children')).toBeInTheDocument();
    expect(within(main).queryByRole('heading')).toBeNull();
    expect(within(main).queryByTestId('trigger-summary')).toBeNull();
    expect(within(main).queryByRole('button', { name: /project settings/i })).toBeNull();
  });

  it('reads as words: no monospace anywhere in the column', () => {
    setViewportWidth(1440);
    sessionsMock.sessions = [session('sess-xyz')];
    renderProjectDetail();
    const column = screen.getByTestId('project-column');
    expect(column.querySelector('.font-mono')).toBeNull();
  });

  it('keeps the tour anchors on the column (spec 138)', () => {
    setViewportWidth(1000);
    renderProjectDetail();
    const column = screen.getByTestId('project-column');
    for (const id of ['project-header', 'project-settings', 'status-line', 'panel-button']) {
      expect(column.querySelector(`[data-tour="${id}"]`)).not.toBeNull();
    }
  });

  it('is 260px beside a docked panel and 220px on a narrow window, tinted, with no border', () => {
    setViewportWidth(1440);
    const wide = renderProjectDetail();
    const column = screen.getByTestId('project-column');
    expect(column.style.width).toBe('260px');
    // Design pass D: the column is part of the window's chrome and paints
    // nothing of its own (no fill, no edge shadow).
    expect(column.className).not.toMatch(/\bbg-|float-panel-column/);
    expect(column.className).not.toMatch(/\bborder/);
    // 2026-11-30: one hairline on its left edge, against the project list.
    expect(column.querySelectorAll(':scope > [data-testid="session-column-edge"]')).toHaveLength(1);
    wide.unmount();

    setViewportWidth(1000);
    renderProjectDetail();
    expect(screen.getByTestId('project-column').style.width).toBe('220px');
  });

  it('draws no lines across the window: no header border, no banded status line', () => {
    setViewportWidth(1440);
    const { container } = renderProjectDetail();
    expect(screen.getByTestId('trigger-summary').parentElement?.className ?? '').not.toContain('border-y');
    expect(screen.getByTestId('session-sidebar').className).not.toMatch(/\bborder|shadow-well/);
    // Nothing folds on desktop: the header→toolbar View Transition is the phone's.
    expect(container.querySelector('.vt-project-header')).toBeNull();
    expect(container.querySelector('.vt-project-title')).toBeNull();
    // The right area swaps as one — inside its sheet (design pass D): the
    // sheet stays put and one wrapper inside it carries the name.
    const main = screen.getByTestId('project-main');
    expect(main.className).toContain('sheet');
    expect(main.className).not.toContain('vt-project-body');
    expect(main.querySelectorAll('.vt-project-body')).toHaveLength(1);
  });

  it('a page keeps the column free of View Transition names too', () => {
    setViewportWidth(1440);
    const { container } = renderProjectDetail({ page: 'pricing' });
    expect(container.querySelector('.vt-project-header')).toBeNull();
    expect(container.querySelector('.vt-project-title')).toBeNull();
    expect(container.querySelector('.vt-settings-back')).toBeNull();
  });

  it('phone keeps the compact header (a hairline under it, no status band) and the View Transition names', () => {
    setViewportWidth(390);
    const { container } = renderProjectDetail();
    expect(screen.queryByTestId('project-column')).toBeNull();
    expect(container.querySelector('.vt-project-header')).not.toBeNull();
    expect(container.querySelector('.vt-project-header')?.className).toContain('border-b');
    expect(screen.queryByTestId('trigger-summary')).toBeNull();
    expect(screen.getByRole('heading', { level: 1 }).textContent).toBe('Alpha Project');
  });

  it('the gear shows as chosen on Settings and on a page under it, not elsewhere', () => {
    for (const [page, chosen] of [
      [undefined, false],
      ['tasks', false],
      ['settings', true],
      ['pricing', true],
    ] as const) {
      const { unmount } = renderProjectDetail({ page });
      const gear = screen.getByRole('button', { name: /project settings/i });
      if (chosen) expect(gear).toHaveAttribute('aria-current', 'page');
      else expect(gear).not.toHaveAttribute('aria-current');
      unmount();
    }
  });

  it('the session you came from keeps a faint "was here" mark while a page is open', () => {
    sessionsMock.sessions = [session('sess-xyz'), session('sess-other')];
    const chat = renderProjectDetail();
    const row = screen.getByTestId('session-list-item-sess-xyz');
    expect(row).toHaveAttribute('aria-selected', 'true');
    expect(row).not.toHaveAttribute('data-was-here');
    chat.unmount();

    renderProjectDetail({ page: 'tasks' });
    const was = screen.getByTestId('session-list-item-sess-xyz');
    expect(was).toHaveAttribute('aria-selected', 'false');
    expect(was).toHaveAttribute('data-was-here', 'true');
    expect(within(was).getByTestId('session-name').className).toContain('text-secondary');
    expect(screen.getByTestId('session-list-item-sess-other')).not.toHaveAttribute('data-was-here');
  });

  it('clicking any session from a page returns to the chat on that session', () => {
    sessionsMock.sessions = [session('sess-xyz'), session('sess-other')];
    const setRoute = vi.fn();
    renderProjectDetail({ page: 'settings' }, setRoute);
    for (const id of ['sess-xyz', 'sess-other']) {
      setRoute.mockClear();
      fireEvent.click(screen.getByTestId(`session-list-item-${id}`));
      const updater = setRoute.mock.calls[0][0] as (prev: Route) => Route;
      expect(updater({ ...baseRoute, page: 'settings' })).toMatchObject({ sessionId: id, page: undefined });
    }
  });

  // 2026-11-29: a desktop project starts new sessions from its context page
  // (the page's composer mints the session on the first send), so "New
  // session" goes there and mints nothing; Quick Tasks still mints one.
  it('"New session" in the column opens the context page, minting nothing', async () => {
    mintMock.newSession.mockClear();
    const setRoute = vi.fn();
    renderProjectDetail({ page: 'tasks', sessionId: 'sess-xyz' }, setRoute);
    await act(async () => {
      fireEvent.click(screen.getByTestId('session-new-button'));
    });
    expect(mintMock.newSession).not.toHaveBeenCalled();
    const next = setRoute.mock.calls[setRoute.mock.calls.length - 1][0] as Route;
    expect(next).toMatchObject({ sessionId: undefined, page: undefined });
  });

  // 2026-11-29: Quick Tasks is "sessions with no project" on desktop: its
  // column reads 工作台 (no project name, gear or automations line).
  // 工作台 is the way back to it.
  it('Quick Tasks: the column reads 无项目 (2026-12-17), and the header goes to the New session page', () => {
    mintMock.newSession.mockClear();
    const setRoute = vi.fn();
    render(
      <ProjectDetail project={{ ...mockProject, name: 'Quick Tasks', is_scratch: true }} agentStatus="idle"
        route={{ ...baseRoute, sessionId: 'sess-xyz' }} setRoute={setRoute} />,
    );
    const column = screen.getByTestId('project-column');
    expect(within(column).getByTestId('home-column-name')).toHaveTextContent('No project');
    expect(within(column).queryByText('Quick Tasks')).toBeNull();
    expect(within(column).queryByRole('button', { name: /settings/i })).toBeNull();
    fireEvent.click(within(column).getByTestId('home-column-name'));
    expect(setRoute).toHaveBeenLastCalledWith({ name: 'list' });
    expect(mintMock.newSession).not.toHaveBeenCalled();
  });

  // 2026-12-17 (reverses #208's mint on desktop): the New session row of a
  // session with no project goes to the New session page, its chip empty;
  // nothing is minted until a send.
  it('Quick Tasks: New session goes to the New session page and mints nothing', async () => {
    mintMock.newSession.mockClear();
    const setRoute = vi.fn();
    render(
      <ProjectDetail project={{ ...mockProject, name: 'Quick Tasks', is_scratch: true }} agentStatus="idle"
        route={{ ...baseRoute, sessionId: 'sess-xyz' }} setRoute={setRoute} />,
    );
    const column = screen.getByTestId('project-column');
    expect(within(column).getByTestId('session-new-row')).toBeInTheDocument();
    await act(async () => {
      fireEvent.click(within(column).getByTestId('session-new-button'));
    });
    expect(mintMock.newSession).not.toHaveBeenCalled();
    expect(setRoute).toHaveBeenLastCalledWith({ name: 'list' });
  });

  it('Quick Tasks without a key (keyless) keeps the New session row, as a project does', () => {
    render(
      <ProjectDetail project={{ ...mockProject, name: 'Quick Tasks', is_scratch: true, manager_ready: false }}
        agentStatus="idle" route={{ ...baseRoute, sessionId: 'sess-xyz' }} setRoute={vi.fn()} />,
    );
    expect(within(screen.getByTestId('project-column')).getByTestId('session-new-row')).toBeInTheDocument();
  });

  it('the project name opens the context page; it never carries the selection', () => {
    const setRoute = vi.fn();
    const { unmount } = renderProjectDetail({ sessionId: 'sess-xyz' }, setRoute);
    const name = screen.getByTestId('project-column-name');
    fireEvent.click(name);
    expect(setRoute.mock.calls.at(-1)![0]).toMatchObject({ sessionId: undefined, page: undefined });
    unmount();
    renderProjectDetail({ sessionId: undefined });
    expect(screen.getByTestId('project-column-name')).not.toHaveAttribute('aria-current');
  });

  // 2026-11-29: 概览, the persistent row at the top of the session panel.
  it('概览 is current on the context page, and no session row is', () => {
    sessionsMock.sessions = [session('sess-xyz')];
    renderProjectDetail({ sessionId: undefined });
    expect(screen.getByTestId('session-overview-row')).toHaveAttribute('aria-current', 'page');
    expect(screen.getByTestId('session-overview-row')).toHaveTextContent('Overview');
    expect(screen.getByTestId('session-list-item-sess-xyz')).not.toHaveAttribute('aria-current');
  });

  it('概览 stays current while a file opened from the page shows', () => {
    renderProjectDetail({ sessionId: undefined, contextFile: 'drafts/a.md' });
    expect(screen.getByTestId('session-overview-row')).toHaveAttribute('aria-current', 'page');
  });

  it('in a chat 概览 is not current, and a click goes to the context page', () => {
    const setRoute = vi.fn();
    renderProjectDetail({ sessionId: 'sess-xyz', contextFile: 'stale.md' }, setRoute);
    const row = screen.getByTestId('session-overview-row');
    expect(row).not.toHaveAttribute('aria-current');
    fireEvent.click(row);
    expect(setRoute.mock.calls.at(-1)![0]).toMatchObject({ sessionId: undefined, page: undefined, contextFile: undefined });
  });

  it('on Settings 概览 is not current either', () => {
    renderProjectDetail({ page: 'settings', sessionId: undefined });
    expect(screen.getByTestId('session-overview-row')).not.toHaveAttribute('aria-current');
  });

  it('a session with no project (工作台) has no 概览 row', () => {
    render(
      <ProjectDetail project={{ ...mockProject, name: 'Quick Tasks', is_scratch: true }} agentStatus="idle"
        route={{ ...baseRoute, sessionId: 'sess-xyz' }} setRoute={vi.fn()} />,
    );
    expect(screen.queryByTestId('session-overview-row')).toBeNull();
  });
});

// Spec 137 item 12, amended 2026-11-04: maximized, the panel covers the whole
// window except the 20px edge strip (FilePreviewDrawer's window-cover class),
// so the column is no longer kept visible beside it. It stays mounted under
// the panel, and opening anything from it needs the right area back.
describe('ProjectDetail — maximize and the column', () => {
  function maximized() {
    setViewportWidth(1440);
    const panel = renderHook(() => usePanelState('proj-42', 'sess-xyz'));
    act(() => {
      panel.result.current.expand();
      panel.result.current.maximize();
    });
    return panel;
  }

  it('the column stays mounted under the window-wide panel, so restore brings it back as it was', () => {
    maximized();
    renderProjectDetail();
    const column = screen.getByTestId('project-column');
    expect(column.className).not.toMatch(/(^|\s)hidden(\s|$)/);
    expect(within(column).getByRole('button', { name: /project settings/i })).toBeInTheDocument();
    expect(within(column).getByTestId('trigger-summary')).toBeInTheDocument();
  });

  it('opening a session while maximized restores the panel to its docked width', () => {
    sessionsMock.sessions = [session('sess-xyz'), session('sess-other')];
    const panel = maximized();
    renderProjectDetail();
    act(() => {
      fireEvent.click(screen.getByTestId('session-list-item-sess-other'));
    });
    expect(panel.result.current.maximized).toBe(false);
    expect(panel.result.current.expanded).toBe(true);
  });

  it('the status line and the gear restore it too', () => {
    for (const open of [
      () => fireEvent.click(screen.getByTestId('trigger-summary')),
      () => fireEvent.click(screen.getByRole('button', { name: /project settings/i })),
    ]) {
      const panel = maximized();
      const { unmount } = renderProjectDetail();
      act(open);
      expect(panel.result.current.maximized).toBe(false);
      unmount();
      __resetPanelState();
    }
  });
});

// Spec 153 × phone: a note link inside a markdown file shown in the overlay
// drawer opens the note it names. The drawer must sit inside the
// OpenPathContext provider, or every link renders as dead text.
describe('ProjectDetail — links inside the preview drawer', () => {
  afterEach(() => {
    filesMock.on = false;
    filesMock.files = {};
    filesMock.getFileContent.mockReset();
  });

  function Opener() {
    const open = useContext(OpenPathContext);
    return (
      <button type="button" onClick={() => open?.('orbital/imported/claude-code/INDEX.md')}>
        open-index
      </button>
    );
  }

  it('a relative link in the drawer opens the note through the same opener', async () => {
    setViewportWidth(390);
    filesMock.on = true;
    filesMock.files = {
      'orbital/imported/claude-code/INDEX.md': '# Notes\n\n- [Deploy rig](deploy-rig.md) — how we ship\n',
      'orbital/imported/claude-code/deploy-rig.md': '# Deploy rig\n',
    };
    filesMock.getFileContent.mockImplementation(async (_pid: string, path: string) => {
      const content = filesMock.files[path];
      return content === undefined ? null : { path, content, size: content.length, truncated: false, type: 'text' };
    });
    render(
      <ProjectDetail project={mockProject} agentStatus="idle" route={baseRoute} setRoute={vi.fn()}>
        <Opener />
      </ProjectDetail>,
    );
    await act(async () => {
      fireEvent.click(screen.getByText('open-index'));
    });
    const link = await screen.findByRole('button', { name: 'Deploy rig', hidden: true });
    await act(async () => {
      fireEvent.click(link);
    });
    // No worktree session here: no session scope (undefined revision, undefined session).
    expect(filesMock.getFileContent).toHaveBeenLastCalledWith('proj-42', 'orbital/imported/claude-code/deploy-rig.md', undefined, undefined);
  });
});

// Spec 213: the chat's path links are checked against this project, and a
// link whose file has gone since its check toasts and is checked again.
describe('ProjectDetail — chat path links (spec 213)', () => {
  afterEach(() => {
    filesMock.on = false;
    filesMock.getFileContent.mockReset();
    vi.restoreAllMocks();
  });

  function Chat() {
    const open = useContext(OpenPathContext);
    const projectId = useContext(PathProjectContext);
    return (
      <button type="button" onClick={() => open?.('gone.md')}>
        chat-in-{projectId}
      </button>
    );
  }

  it('hands the chat its project, and a click on a file gone since its check toasts and drops the answer', async () => {
    filesMock.on = true;
    filesMock.getFileContent.mockResolvedValue(null);
    const drop = vi.spyOn(pathCheckStore, 'drop');
    render(
      <ProjectDetail project={mockProject} agentStatus="idle" route={baseRoute} setRoute={vi.fn()}>
        <Chat />
      </ProjectDetail>,
    );
    await act(async () => {
      fireEvent.click(screen.getByText('chat-in-proj-42'));
    });
    expect(await screen.findByText('File not found in this workspace')).toBeInTheDocument();
    // Keyed by the chat session on screen too (2026-12-16: it scopes outside paths).
    expect(drop).toHaveBeenCalledWith(pathCheckKey('proj-42', undefined, 'gone.md', 'sess-xyz'));
  });

  // 2026-12-16: a link the daemon answered `outside` for opens read-only,
  // read for the chat session on screen.
  it('an outside path opens read-only, read for the session on screen', async () => {
    setViewportWidth(390);
    const OUT = '/tmp/run/notes.md';
    filesMock.getOutside.mockImplementation(async () => ({
      path: OUT, content: '# Notes', size: 7, truncated: false, type: 'text', outside: true,
    }));
    function OutsideChat() {
      const open = useContext(OpenPathContext);
      return <button type="button" onClick={() => open?.(OUT)}>open-outside</button>;
    }
    render(
      <ProjectDetail project={mockProject} agentStatus="idle" route={baseRoute} setRoute={vi.fn()}>
        <OutsideChat />
      </ProjectDetail>,
    );
    await act(async () => {
      fireEvent.click(screen.getByText('open-outside'));
    });
    expect(filesMock.getOutside).toHaveBeenCalledWith('proj-42', 'sess-xyz', OUT);
    expect(filesMock.getFileContent).not.toHaveBeenCalled();
    expect(await screen.findByText('Notes', {}, { timeout: 2000 })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Edit', hidden: true })).toBeNull();
    filesMock.getOutside.mockReset();
  });

  it('an outside path the daemon refuses toasts not found', async () => {
    filesMock.getOutside.mockResolvedValue(null);
    function OutsideChat() {
      const open = useContext(OpenPathContext);
      return <button type="button" onClick={() => open?.('/etc/passwd')}>open-refused</button>;
    }
    render(
      <ProjectDetail project={mockProject} agentStatus="idle" route={baseRoute} setRoute={vi.fn()}>
        <OutsideChat />
      </ProjectDetail>,
    );
    await act(async () => {
      fireEvent.click(screen.getByText('open-refused'));
    });
    expect(await screen.findByText('File not found in this workspace')).toBeInTheDocument();
    filesMock.getOutside.mockReset();
  });
});

// The closed overlay sheets wait just below the project body, which clips
// them. An overflow-hidden box can still be scrolled (focus, scroll-into-view,
// a phone keyboard), and a 214px scroll lifted the closed 撤销这一轮 sheet into
// view under the history sheet. The body clips without being scrollable.
describe('ProjectDetail — the overlay container cannot scroll', () => {
  it('the drawers sit in a clip container, not a scrollable overflow-hidden box', () => {
    setViewportWidth(390);
    const { container } = renderProjectDetail({ previewPath: 'docs/plan.md' });
    const body = container.querySelector('[role="dialog"]')!.parentElement as HTMLElement;
    expect(body).toHaveClass('project-body-clip');
    expect(body).not.toHaveClass('overflow-hidden');
  });
});

// 2026-11-18: the session column collapses to a 20px rail, like the project
// list's edge strip. The handle on the column's right edge collapses it (the
// header chevron of round 2 is gone); the rail brings it back. Remembered for
// every project.
describe('ProjectDetail — collapsing the session column', () => {
  const KEY = 'orbital:sessionSidebar.collapsed';
  beforeEach(() => localStorage.removeItem(KEY));
  afterEach(() => localStorage.removeItem(KEY));

  it('the name row ends at the gear: no collapse control in the header', () => {
    setViewportWidth(1440);
    renderProjectDetail();
    const column = screen.getByTestId('project-column');
    const name = within(column).getByRole('heading', { level: 1 });
    const row = name.parentElement as HTMLElement;
    expect(within(row).queryByRole('button', { name: 'Collapse sessions' })).toBeNull();
    expect(row.querySelector('svg.lucide-chevron-left')).toBeNull();
    const gear = within(row).getByRole('button', { name: /project settings/i });
    const cluster = name.nextElementSibling as HTMLElement;
    expect(cluster.lastElementChild?.contains(gear)).toBe(true);
  });

  // Round 3 (2026-11-18): the collapse control is a small handle on the
  // column's right edge, at its vertical centre. 2026-11-29: shown at rest
  // (hidden until hover, nobody found it). 2026-11-30: in the look of the
  // folded right panel's chevron (PanelHandle) instead of a raised pill.
  it('the edge handle: a real button on the column, centred, visible at rest', () => {
    setViewportWidth(1440);
    renderProjectDetail();
    const column = screen.getByTestId('project-column');
    const handle = within(column).getByRole('button', { name: 'Collapse sessions' });
    expect(handle).toBe(screen.getByTestId('session-column-handle'));
    expect(handle.tagName).toBe('BUTTON');
    expect(handle).toHaveAttribute('aria-expanded', 'true');
    expect(handle).toHaveAttribute('data-tip', 'Collapse sessions');
    expect(handle).not.toHaveAttribute('title');
    // A direct child of the column, not of the scrolling list: never clipped,
    // never scrolls.
    expect(handle.parentElement).toBe(column);
    expect(within(screen.getByTestId('session-list')).queryByTestId('session-column-handle')).toBeNull();
    // Centred on the column's content box (below the chrome's top pad), so it
    // sits where the folded rail's chevron sits; inside the column's right edge.
    expect(handle).toHaveClass('absolute', 'top-[calc(50%+var(--chrome-top)/2)]', '-translate-y-1/2', 'right-0');
    expect(handle).toHaveClass('h-7', 'w-5', 'rounded-md', 'text-secondary', 'hover:bg-chrome-hover', 'hover:text-primary');
    expect(handle).not.toHaveClass('border');
    expect(handle).not.toHaveClass('bg-card');
    // On screen and clickable at rest: never faded out, never click-through.
    expect(handle.className).not.toMatch(/(^|\s)opacity-0(\s|$)/);
    expect(handle.className).not.toMatch(/(^|\s)pointer-events-none(\s|$)/);
    const svg = handle.querySelector('svg.lucide-chevron-left');
    expect(svg).not.toBeNull();
    expect(svg).toHaveAttribute('width', '16');
    // 2026-12-21: the app's one icon weight, 1px drawn (24/16 on the grid).
    expect(Number(svg!.getAttribute('stroke-width')) * 16 / 24).toBeCloseTo(1, 5);
    // Reachable by Tab.
    expect(handle.tabIndex).toBe(0);
    handle.focus();
    expect(document.activeElement).toBe(handle);
  });

  // In every state the column is open in, the handle is there.
  it.each([
    ['a session being viewed, wide', 1440, { sessionId: 'sess-xyz' }],
    ['the new-session page (no session), wide', 1440, { sessionId: undefined }],
    ['a page open from the column (Settings)', 1440, { page: 'settings' as const }],
    ['a narrow window, beside the panel button', 1100, { sessionId: 'sess-xyz' }],
    ['a narrow window, new-session page', 1024, { sessionId: undefined }],
  ])('the handle is present: %s', (_label, width, route) => {
    setViewportWidth(width);
    render(
      <ProjectDetail
        project={{ ...mockProject, name: 'Quarterly infrastructure migration and observability overhaul' }}
        agentStatus="idle"
        route={{ ...baseRoute, ...route }}
        setRoute={vi.fn()}
      />,
    );
    const column = screen.getByTestId('project-column');
    const handle = within(column).getByTestId('session-column-handle');
    expect(handle).toHaveAccessibleName('Collapse sessions');
    expect(handle.parentElement).toBe(column);
    // The name truncates; nothing else is in its row to squeeze. It is the
    // button that opens the project's context page (2026-11-29).
    expect(within(column).getByRole('heading', { level: 1 })).toHaveClass('min-w-0');
    const name = within(column).getByTestId('project-column-name');
    expect(name).toHaveClass('truncate', 'min-w-0');
  });

  it('collapses to the rail and back, and remembers it', () => {
    setViewportWidth(1440);
    const first = renderProjectDetail();
    fireEvent.click(screen.getByRole('button', { name: 'Collapse sessions' }));
    expect(screen.queryByTestId('project-column')).toBeNull();
    const rail = screen.getByTestId('session-rail');
    expect(rail.className).toContain('w-5');
    expect(rail.className).not.toMatch(/\bbg-|float-panel-column/);
    // The same hairline on the folded rail's left edge.
    expect(rail.querySelectorAll(':scope > [data-testid="session-column-edge"]')).toHaveLength(1);
    expect(localStorage.getItem(KEY)).toBe('1');
    // The right area stays.
    expect(screen.getByTestId('project-main')).toBeInTheDocument();
    first.unmount();

    // Another project (or a reload) opens collapsed too: the state is global.
    render(
      <ProjectDetail
        project={{ ...mockProject, project_id: 'proj-other', name: 'Other' }}
        agentStatus="idle"
        route={{ name: 'project', projectId: 'proj-other' }}
        setRoute={vi.fn()}
      />,
    );
    expect(screen.getByTestId('session-rail')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Expand sessions' }));
    expect(screen.queryByTestId('session-rail')).toBeNull();
    expect(screen.getByTestId('project-column')).toBeInTheDocument();
    expect(localStorage.getItem(KEY)).toBe('0');
  });

  it('applies on a narrow window too', () => {
    setViewportWidth(1000);
    localStorage.setItem(KEY, '1');
    renderProjectDetail();
    expect(screen.getByTestId('session-rail')).toBeInTheDocument();
  });

  // 2026-11-30: folded, the rail carries only its expand chevron (and the
  // waiting dot): the gear, New session, 概览 and the narrow-window panel
  // button that sat on it are gone. They are one click away on the open
  // column.
  it.each([
    ['a chat, wide', 1440, { sessionId: 'sess-xyz' }],
    ['the context page, wide', 1440, { sessionId: undefined }],
    ['Settings, wide', 1440, { page: 'settings' as const }],
    ['a chat, below the dock threshold', 1000, { sessionId: 'sess-xyz' }],
  ])('collapsed, the rail holds one button, its chevron: %s', (_label, width, route) => {
    setViewportWidth(width);
    localStorage.setItem(KEY, '1');
    renderProjectDetail(route);
    const rail = screen.getByTestId('session-rail');
    const buttons = within(rail).getAllByRole('button');
    expect(buttons).toHaveLength(1);
    expect(buttons[0]).toHaveAccessibleName('Expand sessions');
    expect(rail.querySelectorAll('[title]')).toHaveLength(0);
  });

  // 2026-11-30: a session with no project always arrives with its column open
  // (the way between quick tasks). A fold there lasts while the user stays in
  // project-less chats and never touches the projects' remembered fold.
  const scratchProject = { ...mockProject, project_id: 'proj-qt', name: 'Quick Tasks', is_scratch: true };
  const scratchRoute: Route = { name: 'project', projectId: 'proj-qt', sessionId: 'sess-qt' };

  it.each([['1'], ['0']])('a session with no project arrives open; folding it writes nothing (stored %s)', (stored) => {
    setViewportWidth(1440);
    localStorage.setItem(KEY, stored);
    const first = render(<ProjectDetail project={scratchProject} agentStatus="idle" route={scratchRoute} setRoute={vi.fn()} />);
    expect(screen.getByTestId('project-column')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Collapse sessions' }));
    expect(screen.getByTestId('session-rail')).toBeInTheDocument();
    expect(localStorage.getItem(KEY)).toBe(stored);
    // Another quick task while folded keeps the fold.
    first.rerender(<ProjectDetail project={scratchProject} agentStatus="idle" route={{ ...scratchRoute, sessionId: 'sess-qt2' }} setRoute={vi.fn()} />);
    expect(screen.getByTestId('session-rail')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Expand sessions' }));
    expect(screen.getByTestId('project-column')).toBeInTheDocument();
    expect(localStorage.getItem(KEY)).toBe(stored);
    first.unmount();
    // The next arrival is open again.
    localStorage.setItem(KEY, '1');
    render(<ProjectDetail project={scratchProject} agentStatus="idle" route={scratchRoute} setRoute={vi.fn()} />);
    expect(screen.getByTestId('project-column')).toBeInTheDocument();
  });

  it('from a folded project to a session with no project and back, without a remount', () => {
    setViewportWidth(1440);
    localStorage.setItem(KEY, '1');
    const view = renderProjectDetail({ sessionId: 'sess-xyz' });
    expect(screen.getByTestId('session-rail')).toBeInTheDocument();
    view.rerender(<ProjectDetail project={scratchProject} agentStatus="idle" route={scratchRoute} setRoute={vi.fn()} />);
    expect(screen.getByTestId('project-column')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Collapse sessions' }));
    fireEvent.click(screen.getByRole('button', { name: 'Expand sessions' }));
    view.rerender(<ProjectDetail project={mockProject} agentStatus="idle" route={{ ...baseRoute, sessionId: 'sess-xyz' }} setRoute={vi.fn()} />);
    // The project keeps what the user set for projects.
    expect(screen.getByTestId('session-rail')).toBeInTheDocument();
    expect(localStorage.getItem(KEY)).toBe('1');
    // And back into a project-less chat: open again.
    view.rerender(<ProjectDetail project={scratchProject} agentStatus="idle" route={scratchRoute} setRoute={vi.fn()} />);
    expect(screen.getByTestId('project-column')).toBeInTheDocument();
  });

  it('a phone has no session column, so there is nothing to collapse', () => {
    setViewportWidth(390);
    localStorage.setItem(KEY, '1');
    renderProjectDetail();
    expect(screen.queryByTestId('session-rail')).toBeNull();
    expect(screen.queryByRole('button', { name: 'Collapse sessions' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Expand sessions' })).toBeNull();
  });
});

// 2026-11-29: Settings comes back to where it was opened from (the context
// page or the chat): a second click on the gear, or Esc.
describe('ProjectDetail — back from Settings', () => {
  beforeEach(() => setViewportWidth(1440));

  it('a second click on the gear goes back, keeping the session the route named', () => {
    const setRoute = vi.fn();
    renderProjectDetail({ page: 'settings', sessionId: undefined }, setRoute);
    fireEvent.click(screen.getByRole('button', { name: 'Project settings' }));
    expect(setRoute.mock.calls.at(-1)![0]).toMatchObject({ page: undefined, sessionId: undefined });
  });

  it('Esc goes back from Settings, not from the chat', () => {
    const setRoute = vi.fn();
    const { unmount } = renderProjectDetail({ page: 'settings', sessionId: 'sess-xyz' }, setRoute);
    fireEvent.keyDown(window, { key: 'Escape' });
    const updater = setRoute.mock.calls.at(-1)![0] as (prev: Route) => Route;
    expect(updater({ ...baseRoute, page: 'settings', sessionId: 'sess-xyz' })).toMatchObject({ page: undefined, sessionId: 'sess-xyz' });
    unmount();
    setRoute.mockClear();
    renderProjectDetail({ sessionId: 'sess-xyz' }, setRoute);
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(setRoute).not.toHaveBeenCalled();
  });
});

// ---------------------------------------------------------------------------
// Batch 1214 — the phone's single project row. App stops drawing its own
// phone header over a project; this row carries Back (the project list), the
// Orbital mark (home), the project name that opens this project's sessions in
// a bottom sheet, then +, the panel and the gear. The sheet lists sessions
// only.
describe('ProjectDetail — phone single header + session sheet (batch 1214)', () => {
  beforeEach(() => setViewportWidth(390));

  function renderPhoneRow(
    over: {
      route?: Partial<Extract<Route, { name: 'project' }>>;
      project?: Project;
      setRoute?: ReturnType<typeof vi.fn<(r: unknown) => void>>;
      onHome?: () => void;
      onProjects?: () => void;
    } = {},
  ) {
    const setRoute = over.setRoute ?? vi.fn<(r: unknown) => void>();
    const onHome = over.onHome ?? vi.fn();
    const onProjects = over.onProjects ?? vi.fn();
    const utils = render(
      <ProjectDetail
        project={over.project ?? mockProject}
        agentStatus="idle"
        route={{ ...baseRoute, ...over.route }}
        setRoute={setRoute}
        onHome={onHome}
        onProjects={onProjects}
      />,
    );
    return { ...utils, setRoute, onHome, onProjects };
  }

  it('a project chat shows the project name exactly once, in one header row', () => {
    renderPhoneRow();
    expect(screen.getAllByText('Alpha Project')).toHaveLength(1);
    const row = screen.getByTestId('phone-project-header');
    expect(within(row).getByTestId('mobile-home')).toBeInTheDocument();
    expect(within(row).getByTestId('phone-session-switcher')).toHaveTextContent('Alpha Project');
    // The old project-list button is gone from the header.
    expect(screen.queryByTestId('mobile-projects')).toBeNull();
    // No Tasks line under the row (2026-12-14): the chat follows it.
    expect(screen.queryByTestId('trigger-summary')).toBeNull();
  });

  it('the mark goes home', () => {
    const { onHome, onProjects } = renderPhoneRow();
    fireEvent.click(screen.getByTestId('mobile-home'));
    expect(onHome).toHaveBeenCalledTimes(1);
    expect(onProjects).not.toHaveBeenCalled();
  });

  it('Back, at the very left, goes to the project list', () => {
    const { onProjects, onHome } = renderPhoneRow();
    const back = screen.getByTestId('phone-back-projects');
    expect(back).toHaveAttribute('aria-label', 'Projects');
    expect(back).toHaveTextContent('');
    // 44px tall, visually narrow.
    expect(back.className).toMatch(/\bh-11\b/);
    expect(back.className).toMatch(/\bw-8\b/);
    fireEvent.click(back);
    expect(onProjects).toHaveBeenCalledTimes(1);
    expect(onHome).not.toHaveBeenCalled();
  });

  it('no Back without a project-list handler', () => {
    render(
      <ProjectDetail project={mockProject} agentStatus="idle" route={baseRoute} setRoute={vi.fn()} onHome={vi.fn()} />,
    );
    expect(screen.queryByTestId('phone-back-projects')).toBeNull();
    expect(screen.getByTestId('mobile-home')).toBeInTheDocument();
  });

  it('the row reads Back · mark · name, then exactly +, the panel and the gear', () => {
    renderPhoneRow();
    const row = screen.getByTestId('phone-project-header');
    const buttons = within(row).getAllByRole('button');
    expect(buttons.map((b) => b.getAttribute('data-testid') ?? b.getAttribute('aria-label'))).toEqual([
      'phone-back-projects',
      'mobile-home',
      'phone-session-switcher',
      'phone-new-session',
      'panel-open-button',
      'Project settings',
    ]);
    // 40px touch targets.
    for (const b of buttons.slice(3)) expect(b.className).toMatch(/\bw-10\b.*\bh-10\b|\bmax-md:w-10\b/);
  });

  it('keeps the header → toolbar View Transition names on the row', () => {
    const { container } = renderPhoneRow();
    expect(container.querySelector('.vt-project-header')).toContainElement(
      screen.getByTestId('phone-project-header'),
    );
    expect(container.querySelector('.vt-project-title')?.textContent).toBe('Alpha Project');
  });

  it('the name opens a sheet listing this project\'s sessions, the current one marked', () => {
    sessionsMock.sessions = [session('sess-xyz'), session('sess-other')];
    renderPhoneRow();
    expect(screen.queryByTestId('phone-session-sheet')).toBeNull();
    const switcher = screen.getByTestId('phone-session-switcher');
    expect(switcher).toHaveAttribute('aria-expanded', 'false');
    fireEvent.click(switcher);
    expect(switcher).toHaveAttribute('aria-expanded', 'true');
    const sheet = screen.getByTestId('phone-session-sheet');
    // Portalled out of the header, over the chat's floating composer.
    expect(screen.getByTestId('phone-project-header')).not.toContainElement(sheet);
    expect(within(sheet).getByTestId('session-list-item-sess-xyz')).toHaveAttribute('aria-selected', 'true');
    expect(within(sheet).getByTestId('session-list-item-sess-other')).toHaveAttribute('aria-selected', 'false');
    // A row only switches sessions here: no ⋯ menu, no New session row.
    expect(within(sheet).queryByTestId('session-three-dot-menu')).toBeNull();
    expect(within(sheet).queryByTestId('session-new-row')).toBeNull();
  });

  it('lists newest first, the same order as the desktop column', () => {
    sessionsMock.sessions = [
      { ...session('old'), last_activity_at: recent('2026-10-01T09:00:00Z') },
      { ...session('new'), last_activity_at: recent('2026-10-28T09:00:00Z') },
      { ...session('mid'), last_activity_at: recent('2026-10-15T09:00:00Z') },
    ];
    renderPhoneRow();
    fireEvent.click(screen.getByTestId('phone-session-switcher'));
    const ids = within(screen.getByTestId('phone-session-sheet'))
      .getAllByTestId(/^session-list-item-/)
      .map((el) => el.getAttribute('data-testid'));
    expect(ids).toEqual(['session-list-item-new', 'session-list-item-mid', 'session-list-item-old']);
  });

  it('picking a session switches to it and closes the sheet', () => {
    sessionsMock.sessions = [session('sess-xyz'), session('sess-other')];
    const { setRoute } = renderPhoneRow();
    fireEvent.click(screen.getByTestId('phone-session-switcher'));
    fireEvent.click(screen.getByTestId('session-list-item-sess-other'));
    const updater = setRoute.mock.calls[0][0] as (prev: Route) => Route;
    expect(updater({ ...baseRoute })).toEqual(
      expect.objectContaining({ name: 'project', projectId: 'proj-42', sessionId: 'sess-other' }),
    );
    expect(screen.queryByTestId('phone-session-sheet')).toBeNull();
  });

  it('the sheet lists sessions only: no "All projects" row', () => {
    sessionsMock.sessions = [session('sess-xyz')];
    renderPhoneRow();
    fireEvent.click(screen.getByTestId('phone-session-switcher'));
    const sheet = screen.getByTestId('phone-session-sheet');
    expect(within(sheet).queryByTestId('phone-all-projects')).toBeNull();
    expect(within(sheet).queryByText('All projects')).toBeNull();
    expect(within(sheet).queryByText('Projects')).toBeNull();
    expect(within(sheet).getByTestId('session-list-item-sess-xyz')).toBeInTheDocument();
  });

  it('a tap on the scrim, or Escape, closes the sheet', () => {
    renderPhoneRow();
    fireEvent.click(screen.getByTestId('phone-session-switcher'));
    fireEvent.click(screen.getByTestId('phone-session-scrim'));
    expect(screen.queryByTestId('phone-session-sheet')).toBeNull();
    fireEvent.click(screen.getByTestId('phone-session-switcher'));
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.queryByTestId('phone-session-sheet')).toBeNull();
  });

  it('a project page keeps its toolbar: the name shows once (the crumb), no header row', () => {
    renderPhoneRow({ route: { page: 'settings' } });
    expect(screen.queryByTestId('phone-project-header')).toBeNull();
    expect(screen.queryByTestId('phone-back-projects')).toBeNull();
    expect(screen.getByTestId('page-toolbar')).toBeInTheDocument();
    expect(screen.getAllByText('Alpha Project')).toHaveLength(1);
  });

  it('Quick Tasks gets the same row (Back included), and its sheet lists its sessions', () => {
    sessionsMock.sessions = [session('q-1')];
    const { onProjects } = renderPhoneRow({
      project: { ...mockProject, project_id: 'scratch', name: 'scratch', is_scratch: true },
      route: { projectId: 'scratch', sessionId: 'q-1' },
    });
    fireEvent.click(screen.getByTestId('phone-back-projects'));
    expect(onProjects).toHaveBeenCalledTimes(1);
    const switcher = screen.getByTestId('phone-session-switcher');
    expect(switcher).toHaveTextContent('No project');
    fireEvent.click(switcher);
    expect(
      within(screen.getByTestId('phone-session-sheet')).getByTestId('session-list-item-q-1'),
    ).toHaveAttribute('aria-selected', 'true');
    // Quick Tasks has no Tasks (its desktop column has no line either).
    expect(within(screen.getByTestId('phone-session-sheet')).queryByTestId('trigger-summary')).toBeNull();
  });
});

// 2026-12-14: queue and automations are not a first concept on a phone. The
// chat has no Tasks line; the one way in is a navigation row at the top of the
// session sheet, above "Sessions · n".
describe('ProjectDetail — the phone sheet\'s Tasks row', () => {
  beforeEach(() => setViewportWidth(390));

  function renderPhone(triggers: Trigger[] = [], setRoute = vi.fn()) {
    render(
      <ProjectDetail
        project={mockProject}
        agentStatus="idle"
        route={baseRoute}
        setRoute={setRoute}
        triggers={triggers}
        onHome={vi.fn()}
        onProjects={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByTestId('phone-session-switcher'));
    return within(screen.getByTestId('phone-session-sheet'));
  }

  it('sits first in the sheet, above the Sessions heading', () => {
    sessionsMock.sessions = [session('sess-xyz')];
    const sheet = renderPhone();
    const row = sheet.getByTestId('trigger-summary');
    const heading = sheet.getByTestId('session-active-count');
    expect(row.compareDocumentPosition(heading) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    // A navigation row: full width, a touch height, not a tour anchor.
    expect(row.className).toMatch(/\bw-full\b/);
    expect(row.className).toContain('min-h-[48px]');
    expect(row).not.toHaveAttribute('data-tour');
  });

  it('shows "Tasks" and the band\'s counts in secondary, opens the Queue pane and closes the sheet', () => {
    queueMock.snapshot = { items: [{ state: 'queued' }, { state: 'queued' }, { state: 'queued' }] };
    const setRoute = vi.fn();
    const sheet = renderPhone([makeTrigger(), makeTrigger({ id: 'trg-2' })], setRoute);
    const row = sheet.getByTestId('trigger-summary');
    expect(row.textContent).toContain('Tasks');
    const facts = sheet.getByTestId('tasks-row-facts');
    expect(facts.textContent).toBe('3 queued·2 automations');
    expect(within(facts).getByText('3 queued').className).toContain('text-secondary');
    expect(row.querySelector('svg.lucide-chevron-right')).not.toBeNull();
    fireEvent.click(row);
    expect(setRoute).toHaveBeenCalledWith(expect.objectContaining({ page: 'tasks', queuePane: 'queue' }));
    expect(screen.queryByTestId('phone-session-sheet')).toBeNull();
  });

  it('a running count shows as the band showed it', () => {
    queueMock.snapshot = { items: [{ state: 'running' }, { state: 'queued' }] };
    const sheet = renderPhone();
    expect(sheet.getByTestId('tasks-row-facts').textContent).toBe('1 running·1 queued');
  });

  it('nothing queued, running or scheduled: just "Tasks" and the chevron, opening Automations', () => {
    const setRoute = vi.fn();
    const sheet = renderPhone([], setRoute);
    const row = sheet.getByTestId('trigger-summary');
    expect(row.textContent).toBe('Tasks');
    expect(sheet.queryByTestId('status-line-teach')).toBeNull();
    expect(row.textContent).not.toContain('/automate');
    fireEvent.click(row);
    expect(setRoute).toHaveBeenCalledWith(expect.objectContaining({ page: 'tasks', queuePane: 'automations' }));
    expect(screen.queryByTestId('phone-session-sheet')).toBeNull();
  });

  it('desktop keeps its status line in the column, and has no sheet', () => {
    setViewportWidth(1440);
    queueMock.snapshot = { items: [{ state: 'queued' }] };
    renderProjectDetail();
    const line = within(screen.getByTestId('project-column')).getByTestId('trigger-summary');
    expect(line).toHaveAttribute('data-tour', 'status-line');
    expect(line.textContent).toContain('1 queued');
    expect(screen.queryByTestId('phone-session-switcher')).toBeNull();
  });
});
