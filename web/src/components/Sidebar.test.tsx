// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest';
import { render, screen, cleanup, fireEvent, within } from '@testing-library/react';
import type { Project } from '../types';

afterEach(() => cleanup());

// The Sidebar no longer renders BlockedBadge, so useBlockedCount is not in its
// module graph and needs no mock here. BlockedBadge.test.tsx still covers the
// component itself.

// Sidebar's Workbench badge count fetches GET /api/v2/workbench directly
// (no dedicated hook module to mock) — stub the api client. Defaults to an
// empty response (count 0) so pre-existing tests that don't care about the
// Workbench badge are unaffected; individual tests override with mockResolvedValueOnce.
const apiMock = vi.hoisted(() => vi.fn());
vi.mock('../config', () => ({ api: apiMock }));

// The update pill's presence (UpdatePill.tsx) — false unless a test sets it.
const pillShownMock = vi.hoisted(() => ({ value: false }));
vi.mock('./UpdatePill', () => ({ useUpdatePillShown: () => pillShownMock.value }));

import Sidebar from './Sidebar';
import { LocaleProvider } from '../i18n/LocaleContext';

const mockProject: Project = {
  project_id: 'proj-1',
  name: 'Test Project',
  workspace: '/tmp/test',
  model: 'claude-3-5-sonnet',
  api_key: '',
  base_url: null,
  autonomy: 'hands_off',
  instructions: '',
};

const defaultProps = {
  projects: [mockProject],
  agentStatuses: {},
  statusSummaries: {},
  pendingApprovals: {},
  route: { name: 'list' } as const,
  connectionState: 'connected' as const,
  onSelectProject: vi.fn(),
  onSelectHome: vi.fn(),
  onNewProject: vi.fn(),
  onSettings: vi.fn(),
  onReorderProjects: vi.fn().mockResolvedValue([]),
};

beforeEach(() => {
  apiMock.mockReset();
  apiMock.mockResolvedValue({ entries: [] });
});

describe('Sidebar — base render', () => {
  it('renders the Sidebar without crashing', () => {
    render(<Sidebar {...defaultProps} />);
    expect(screen.getByText('Orbital')).toBeInTheDocument();
  });

  // Deliberate removal, not an oversight: the row was a non-clickable status
  // readout that greyed itself out at zero, so users read it as a state they
  // had to act on with nowhere to act. Pending approvals still surface as a
  // badge on the project row's folder.
  it('does NOT render the global "Blocked" row', () => {
    render(<Sidebar {...defaultProps} />);
    expect(screen.queryByText('Blocked')).toBeNull();
    expect(screen.queryByTestId('blocked-badge-pill')).toBeNull();
  });

  it('still renders project list entries', () => {
    render(<Sidebar {...defaultProps} />);
    expect(screen.getByText('Test Project')).toBeInTheDocument();
  });

  it('still renders New Project and Settings buttons', () => {
    render(<Sidebar {...defaultProps} />);
    expect(screen.getByText('+ New Project')).toBeInTheDocument();
    expect(screen.getByText('Settings')).toBeInTheDocument();
  });

  it('still shows connection indicator', () => {
    render(<Sidebar {...defaultProps} />);
    expect(screen.getByText('Connected')).toBeInTheDocument();
  });

  // The update pill is fixed over this corner and takes the line's place:
  // nothing of the line may paint beside a narrow pill ("Verifying…"), and the
  // line keeps its box so the footer never changes height.
  describe('under the update pill', () => {
    afterEach(() => { pillShownMock.value = false; });

    it('the connection line is visible when no pill shows', () => {
      render(<Sidebar {...defaultProps} />);
      expect(screen.getByTestId('sidebar-connection')).not.toHaveClass('invisible');
    });

    it('the line goes invisible but stays in the layout while the pill shows', () => {
      pillShownMock.value = true;
      render(<Sidebar {...defaultProps} />);
      const line = screen.getByTestId('sidebar-connection');
      expect(line).toHaveClass('invisible');
      expect(line).not.toHaveClass('hidden');
      expect(line).toHaveTextContent('Connected');
    });
  });
});

describe('Sidebar — Workspace zone (two-zone IA)', () => {
  const scratchProject: Project = {
    ...mockProject,
    project_id: 'scratch-1',
    name: 'Quick Tasks',
    is_scratch: true,
  };

  it('renders the Workspace zone label and a Workbench row, and no Calendar row', () => {
    render(<Sidebar {...defaultProps} />);
    expect(screen.getByText('Workspace')).toBeInTheDocument();
    expect(screen.getByTestId('sidebar-workbench')).toHaveTextContent('Workbench');
    expect(screen.queryByText('Calendar')).toBeNull();
  });

  // 2026-12-18: below 768px App passes no onSelectHome (and keeps the scratch
  // row: hideScratch is false there); at desktop width it passes one.
  it('phone: no Workbench row; New session, To-do, Artifacts, projects and Settings stay', () => {
    const onSettings = vi.fn();
    render(
      <Sidebar
        {...defaultProps}
        projects={[scratchProject, mockProject]}
        onSelectHome={undefined}
        onNewSession={vi.fn()}
        onSelectTodo={vi.fn()}
        onSelectArtifacts={vi.fn()}
        onSettings={onSettings}
        waiting
        route={{ name: 'list' }}
      />,
    );
    expect(screen.queryByTestId('sidebar-workbench')).toBeNull();
    expect(screen.queryByTestId('sidebar-workbench-dot')).toBeNull();
    expect(screen.queryByRole('button', { name: /^Workbench/ })).toBeNull();
    expect(screen.getByText('Workspace')).toBeInTheDocument();
    expect(screen.getByTestId('sidebar-new-session')).toBeInTheDocument();
    expect(screen.getByTestId('sidebar-todo')).toBeInTheDocument();
    expect(screen.getByTestId('sidebar-artifacts')).toBeInTheDocument();
    expect(screen.getByText('Test Project')).toBeInTheDocument();
    // The scratch project keeps its pinned row on the phone (named 无项目).
    expect(screen.getByText('No project')).toBeInTheDocument();
    fireEvent.click(screen.getByText('Settings'));
    expect(onSettings).toHaveBeenCalledOnce();
  });

  it('desktop: the Workbench row is there beside To-do and Artifacts', () => {
    render(
      <Sidebar
        {...defaultProps}
        hideScratch
        onSelectHome={vi.fn()}
        onSelectTodo={vi.fn()}
        onSelectArtifacts={vi.fn()}
      />,
    );
    expect(screen.getByTestId('sidebar-workbench')).toHaveTextContent('Workbench');
    expect(screen.getByTestId('sidebar-todo')).toBeInTheDocument();
    expect(screen.getByTestId('sidebar-artifacts')).toBeInTheDocument();
  });

  it('clicking the Workbench row goes home', () => {
    const onSelectHome = vi.fn();
    render(<Sidebar {...defaultProps} onSelectHome={onSelectHome} />);
    fireEvent.click(screen.getByTestId('sidebar-workbench'));
    expect(onSelectHome).toHaveBeenCalledOnce();
  });

  it('marks the Workbench row selected on the Workbench page only (2026-12-17: not on the New session page)', () => {
    const { rerender } = render(<Sidebar {...defaultProps} route={{ name: 'workbench' }} />);
    const row = screen.getByTestId('sidebar-workbench');
    expect(row).toHaveAttribute('aria-current', 'page');
    expect(row.className).toContain('bg-nav-selected');
    rerender(<Sidebar {...defaultProps} route={{ name: 'list' }} />);
    expect(screen.getByTestId('sidebar-workbench')).not.toHaveAttribute('aria-current');
    expect(screen.getByTestId('sidebar-workbench').className).not.toContain('bg-nav-selected');
    rerender(<Sidebar {...defaultProps} route={{ name: 'settings' }} />);
    expect(screen.getByTestId('sidebar-workbench')).not.toHaveAttribute('aria-current');
    expect(screen.getByTestId('sidebar-workbench').className).not.toContain('bg-nav-selected');
  });

  it('the Workbench row carries the Workbench glyph as its icon', () => {
    render(<Sidebar {...defaultProps} />);
    expect(screen.getByTestId('sidebar-workbench').querySelector('svg.lucide-layout-grid')).not.toBeNull();
  });

  it('the row glyph shows the blue dot while something waits, except on the Workbench', () => {
    const { rerender } = render(<Sidebar {...defaultProps} route={{ name: 'settings' }} waiting={false} />);
    expect(screen.queryByTestId('sidebar-workbench-dot')).toBeNull();
    rerender(<Sidebar {...defaultProps} route={{ name: 'settings' }} waiting />);
    expect(screen.getByTestId('sidebar-workbench-dot').className).toContain('bg-accent');
    rerender(<Sidebar {...defaultProps} route={{ name: 'workbench' }} waiting />);
    expect(screen.queryByTestId('sidebar-workbench-dot')).toBeNull();
  });

  it('2026-12-17: the compose icon on the wordmark row opens the New session page and reads current there', () => {
    const onNewSession = vi.fn();
    const { rerender } = render(<Sidebar {...defaultProps} route={{ name: 'list' }} onNewSession={onNewSession} />);
    const btn = screen.getByTestId('sidebar-new-session');
    expect(btn).toHaveAttribute('aria-label', 'New session');
    // Hover label (2026-12-19), never a native title; ⌘N from aria-keyshortcuts.
    expect(btn).toHaveAttribute('data-tip', 'New session');
    expect(btn).not.toHaveAttribute('title');
    expect(btn).toHaveAttribute('aria-current', 'page');
    expect(btn.className).toContain('is-on');
    expect(btn.closest('nav')).toBeNull();
    expect(btn.parentElement?.parentElement?.textContent).toContain('Orbital');
    const svg = btn.querySelector('svg')!;
    expect(svg).toHaveAttribute('width', '17');
    // 2026-12-21: the app's one icon weight, 1px drawn (24/17 on the grid).
    expect(Number(svg.getAttribute('stroke-width')) * 17 / 24).toBeCloseTo(1, 5);
    fireEvent.click(btn);
    expect(onNewSession).toHaveBeenCalledTimes(1);
    rerender(<Sidebar {...defaultProps} route={{ name: 'workbench' }} onNewSession={onNewSession} />);
    expect(screen.getByTestId('sidebar-new-session')).not.toHaveAttribute('aria-current');
  });

  it('pins the is_scratch project at the top of the Projects list, above the rest', () => {
    const { container } = render(
      <Sidebar {...defaultProps} projects={[mockProject, scratchProject]} />,
    );
    // Quick Tasks renders exactly once (pinned, not duplicated).
    expect(screen.getAllByText('No project')).toHaveLength(1);

    // It now lives inside the Projects zone (<nav>) rather than the Workspace
    // block above it, and sorts first even though the prop order puts it last.
    const nav = container.querySelector('nav') as HTMLElement;
    expect(within(nav).getByText('No project')).toBeInTheDocument();
    expect(within(nav).getByText('Test Project')).toBeInTheDocument();

    const rows = within(nav).getAllByRole('button');
    expect(rows[0]).toHaveTextContent('No project');

    // Pinning changes placement only — it still routes like any project row.
    fireEvent.click(screen.getByText('No project'));
    expect(defaultProps.onSelectProject).toHaveBeenCalledWith('scratch-1');
  });

  it('drops the pinned hairline when there are no regular projects', () => {
    const { rerender } = render(
      <Sidebar {...defaultProps} projects={[scratchProject]} />,
    );
    expect(screen.getByTestId('pinned-projects').className).not.toMatch(/border-b/);

    rerender(<Sidebar {...defaultProps} projects={[scratchProject, mockProject]} />);
    expect(screen.getByTestId('pinned-projects').className).toMatch(/border-b/);
  });

  it('the Projects count reflects non-scratch projects only', () => {
    render(<Sidebar {...defaultProps} projects={[scratchProject, mockProject]} />);
    // Two projects total, one scratch → Projects header count is 1.
    const header = screen.getByText('Projects').parentElement as HTMLElement;
    expect(within(header).getByText('1')).toBeInTheDocument();
  });
});

describe('Sidebar — manual project order (spec 056)', () => {
  const scratchProject: Project = {
    ...mockProject,
    project_id: 'scratch-1',
    name: 'Quick Tasks',
    is_scratch: true,
  };
  const alpha: Project = { ...mockProject, project_id: 'p-a', name: 'Alpha' };
  const beta: Project = { ...mockProject, project_id: 'p-b', name: 'Beta' };
  const gamma: Project = { ...mockProject, project_id: 'p-c', name: 'Gamma' };

  function navRowNames(container: HTMLElement): string[] {
    const nav = container.querySelector('nav') as HTMLElement;
    return within(nav)
      .getAllByRole('button')
      .map((b) => b.textContent ?? '');
  }

  it('renders regular projects in prop order — the API order is the render order', () => {
    const { container } = render(
      <Sidebar {...defaultProps} projects={[gamma, alpha, beta]} />,
    );
    expect(navRowNames(container)).toEqual(['Gamma', 'Alpha', 'Beta']);
  });

  it('re-renders in the new order when the reordered list arrives as props', () => {
    const { container, rerender } = render(
      <Sidebar {...defaultProps} projects={[alpha, beta, gamma]} />,
    );
    expect(navRowNames(container)).toEqual(['Alpha', 'Beta', 'Gamma']);

    rerender(<Sidebar {...defaultProps} projects={[gamma, alpha, beta]} />);
    expect(navRowNames(container)).toEqual(['Gamma', 'Alpha', 'Beta']);
  });

  it('gives every regular project a drag handle', () => {
    render(<Sidebar {...defaultProps} projects={[alpha, beta]} />);
    expect(screen.getByTestId('project-drag-handle-p-a')).toBeInTheDocument();
    expect(screen.getByTestId('project-drag-handle-p-b')).toBeInTheDocument();
  });

  it('does NOT give the pinned Quick Tasks row a handle', () => {
    // Scratch-first is an invariant of the list, not a position the user owns.
    render(<Sidebar {...defaultProps} projects={[scratchProject, alpha]} />);
    expect(screen.queryByTestId('project-drag-handle-scratch-1')).toBeNull();
    expect(screen.getByTestId('project-drag-handle-p-a')).toBeInTheDocument();
  });

  it('labels the handle with the translated, project-named string', () => {
    render(<Sidebar {...defaultProps} projects={[alpha]} />);
    expect(screen.getByTestId('project-drag-handle-p-a')).toHaveAttribute(
      'title',
      'Drag to reorder Alpha',
    );
  });

  it('keeps the handle out of the tab order and out of the a11y tree', () => {
    // §6 decision 5 dropped keyboard reordering on purpose, so the handle must
    // not advertise itself as a control that keyboard/AT users can operate —
    // and the list's own tab order must not change.
    const { container } = render(
      <Sidebar {...defaultProps} projects={[scratchProject, alpha, beta]} />,
    );
    const handle = screen.getByTestId('project-drag-handle-p-a');
    expect(handle).not.toHaveAttribute('tabindex');
    expect(handle).toHaveAttribute('aria-hidden', 'true');
    // One focusable row per project, exactly as before the handles existed.
    expect(navRowNames(container)).toEqual(['No project', 'Alpha', 'Beta']);
  });
});

describe('Sidebar — the brand row is plain again (2026-11-04)', () => {
  it('the Orbital wordmark is not a control', () => {
    const onSelectHome = vi.fn();
    render(<Sidebar {...defaultProps} onSelectHome={onSelectHome} />);
    expect(screen.queryByTestId('sidebar-brand-home')).toBeNull();
    const word = screen.getByText('Orbital');
    expect(word.closest('button')).toBeNull();
    fireEvent.click(word);
    expect(onSelectHome).not.toHaveBeenCalled();
  });

  it('there is exactly one way home in the list: the Workbench row', () => {
    render(<Sidebar {...defaultProps} />);
    expect(screen.getAllByRole('button', { name: /^Workbench/ })).toHaveLength(1);
    expect(screen.queryByTestId('workbench-badge-count')).toBeNull();
    expect(apiMock).not.toHaveBeenCalledWith('/api/v2/workbench');
  });
});

describe('Sidebar — unread count per project (2026-11-05; spec 151 folded into 154)', () => {
  it('shows nothing at zero', () => {
    render(<Sidebar {...defaultProps} unreadCounts={{}} />);
    expect(screen.queryByTestId('project-unread-count-proj-1')).toBeNull();
  });

  it('shows the number of unread sessions with a labelled pill', () => {
    render(<Sidebar {...defaultProps} unreadCounts={{ 'proj-1': 3 }} />);
    const pill = screen.getByTestId('project-unread-count-proj-1');
    expect(pill).toHaveTextContent('3');
    expect(pill).toHaveAttribute('aria-label', '3 unread');
  });

  it('caps at 99+', () => {
    render(<Sidebar {...defaultProps} unreadCounts={{ 'proj-1': 120 }} />);
    expect(screen.getByTestId('project-unread-count-proj-1')).toHaveTextContent('99+');
  });
});

// 2026-12-18 (prototype C1): every project row leads with a thin folder;
// its state is a 6px badge on the folder's top-right corner, none when idle.
describe('Sidebar — project folder and status badge', () => {
  const badge = () => screen.queryByTestId('project-badge-proj-1');

  it('draws the folder on every row, idle included, hidden from screen readers', () => {
    render(<Sidebar {...defaultProps} agentStatuses={{ 'proj-1': 'idle' }} />);
    const folder = screen.getByTestId('project-folder-proj-1');
    expect(folder.tagName.toLowerCase()).toBe('svg');
    expect(folder).toHaveAttribute('aria-hidden', 'true');
    // It sits in the row's 14px leading box, before the name.
    const row = screen.getByText('Test Project').closest('button') as HTMLElement;
    expect(row.firstElementChild).toContainElement(folder);
    expect(row.firstElementChild).toHaveClass('w-3.5', 'text-muted');
  });

  it('has no badge and no cut-out while idle', () => {
    render(<Sidebar {...defaultProps} agentStatuses={{ 'proj-1': 'idle' }} />);
    expect(badge()).toBeNull();
    expect(screen.getByTestId('project-folder-proj-1').getAttribute('style')).toBeNull();
  });

  it('running: a pulsing green badge named "Active", the folder cut out behind it', () => {
    render(<Sidebar {...defaultProps} agentStatuses={{ 'proj-1': 'running' }} />);
    expect(badge()).toHaveAttribute('data-state', 'running');
    expect(badge()).toHaveClass('bg-success-text', 'project-badge-running');
    expect(badge()).toHaveAttribute('aria-label', 'Active');
    expect(badge()).toHaveAttribute('title', 'Active');
    expect(screen.getByTestId('project-folder-proj-1').getAttribute('style')).toContain('radial-gradient');
  });

  it('approval: an accent badge named "Awaiting Approval"', () => {
    render(<Sidebar {...defaultProps} pendingApprovals={{ 'proj-1': 1 }} />);
    expect(badge()).toHaveAttribute('data-state', 'approval');
    expect(badge()).toHaveClass('bg-accent');
    expect(badge()).not.toHaveClass('project-badge-running');
    expect(badge()).toHaveAttribute('aria-label', 'Awaiting Approval');
  });

  it('error: an amber badge named "Error"', () => {
    render(<Sidebar {...defaultProps} agentStatuses={{ 'proj-1': 'error' }} />);
    expect(badge()).toHaveAttribute('data-state', 'error');
    expect(badge()).toHaveClass('bg-warning-text');
    expect(badge()).toHaveAttribute('aria-label', 'Error');
  });

  it('the pinned Quick Tasks row gets the same mark', () => {
    const scratch: Project = { ...mockProject, project_id: 'scratch', name: 'Quick Tasks', is_scratch: true };
    render(
      <Sidebar
        {...defaultProps}
        projects={[scratch, mockProject]}
        agentStatuses={{ scratch: 'running' }}
      />,
    );
    expect(screen.getByTestId('project-folder-scratch')).toBeInTheDocument();
    expect(screen.getByTestId('project-badge-scratch')).toHaveAttribute('data-state', 'running');
  });

  it('labels the badge in Chinese under the zh locale', () => {
    localStorage.setItem('orbital.locale', 'zh');
    try {
      render(<LocaleProvider><Sidebar {...defaultProps} agentStatuses={{ 'proj-1': 'running' }} /></LocaleProvider>);
      expect(badge()).toHaveAttribute('aria-label', '运行中');
    } finally {
      localStorage.removeItem('orbital.locale');
    }
  });
});

describe('Sidebar — workspace zone glyphs', () => {
  it('draw at the project folder\'s weight (14px, 1px drawn), the same as the edge strip', () => {
    render(<Sidebar {...defaultProps} onSelectTodo={vi.fn()} onSelectArtifacts={vi.fn()} />);
    for (const id of ['sidebar-workbench', 'sidebar-todo', 'sidebar-artifacts']) {
      const svg = screen.getByTestId(id).querySelector('svg')!;
      expect(svg.getAttribute('width')).toBe('14');
      expect(Number(svg.getAttribute('stroke-width')) * 14 / 24).toBeCloseTo(1, 5);
    }
  });
});

// Spec 095: a pinned dispatch runs no management turn, so the manager status
// stays idle for the worker's whole run. The row reads the worker flag too.
describe('Sidebar — project badge while a worker runs (spec 095)', () => {
  const badge = () => screen.queryByTestId('project-badge-proj-1');

  it('is the green working badge with the manager idle and a worker running', () => {
    render(
      <Sidebar
        {...defaultProps}
        agentStatuses={{ 'proj-1': 'idle' }}
        subAgentsRunning={{ 'proj-1': true }}
      />,
    );
    expect(badge()).toHaveAttribute('data-state', 'running');
  });

  it('is gone once the worker is done', () => {
    render(
      <Sidebar
        {...defaultProps}
        agentStatuses={{ 'proj-1': 'idle' }}
        subAgentsRunning={{ 'proj-1': false }}
      />,
    );
    expect(badge()).toBeNull();
    expect(screen.getByTestId('project-folder-proj-1')).toBeInTheDocument();
  });

  it('keeps a manager error amber while a worker runs', () => {
    render(
      <Sidebar
        {...defaultProps}
        agentStatuses={{ 'proj-1': 'error' }}
        subAgentsRunning={{ 'proj-1': true }}
      />,
    );
    expect(badge()).toHaveAttribute('data-state', 'error');
    expect(badge()).toHaveClass('bg-warning-text');
  });
});

// Spec 117 D10: one dismissible notice for upgraded users, on the project
// list. A brand-new install (no project in safe mode) never sees it.
describe('Sidebar — safe-mode upgrade notice (spec 117)', () => {
  const NOTICE =
    'New projects now run without the sandbox. Your existing projects keep Safe mode on; you can turn it off in Project settings → Safe mode.';

  beforeEach(() => {
    localStorage.clear();
  });

  it('shows when at least one project is in safe mode', () => {
    render(<Sidebar {...defaultProps} projects={[{ ...mockProject, safe_mode: true }]} />);
    expect(screen.getByTestId('safe-mode-notice')).toHaveTextContent(NOTICE);
  });

  it('never shows on a fresh install: no projects, projects created open, or only Quick Tasks', () => {
    const { unmount } = render(<Sidebar {...defaultProps} projects={[]} />);
    expect(screen.queryByTestId('safe-mode-notice')).toBeNull();
    unmount();

    const { unmount: unmount2 } = render(
      <Sidebar {...defaultProps} projects={[{ ...mockProject, safe_mode: false }]} />,
    );
    expect(screen.queryByTestId('safe-mode-notice')).toBeNull();
    unmount2();

    // A daemon that predates the field sends no safe_mode at all: no notice.
    const { unmount: unmount3 } = render(<Sidebar {...defaultProps} projects={[mockProject]} />);
    expect(screen.queryByTestId('safe-mode-notice')).toBeNull();
    unmount3();

    render(
      <Sidebar
        {...defaultProps}
        projects={[{ ...mockProject, project_id: 'scratch', is_scratch: true, safe_mode: true }]}
      />,
    );
    expect(screen.queryByTestId('safe-mode-notice')).toBeNull();
  });

  it('dismisses for good on this device', () => {
    const projects = [{ ...mockProject, safe_mode: true }];
    const { unmount } = render(<Sidebar {...defaultProps} projects={projects} />);
    fireEvent.click(screen.getByRole('button', { name: 'Dismiss' }));
    expect(screen.queryByTestId('safe-mode-notice')).toBeNull();
    expect(localStorage.getItem('orbital.safeModeNotice.dismissed')).toBe('1');
    unmount();

    render(<Sidebar {...defaultProps} projects={projects} />);
    expect(screen.queryByTestId('safe-mode-notice')).toBeNull();
  });
});

describe('Sidebar — import entry on the New Project split button (batch 1026)', () => {
  it('shows no menu toggle when import is not offered', () => {
    render(<Sidebar {...defaultProps} />);
    expect(screen.queryByTestId('new-project-more')).toBeNull();
  });

  it('opens a one-item menu above the button and imports from it', () => {
    const onImportProjects = vi.fn();
    const onNewProject = vi.fn();
    render(<Sidebar {...defaultProps} onNewProject={onNewProject} onImportProjects={onImportProjects} />);
    const more = screen.getByTestId('new-project-more');
    expect(more.getAttribute('aria-expanded')).toBe('false');
    expect(screen.queryByTestId('new-project-menu')).toBeNull();

    fireEvent.click(more);
    expect(more.getAttribute('aria-expanded')).toBe('true');
    const menu = screen.getByTestId('new-project-menu');
    expect(within(menu).getAllByRole('menuitem')).toHaveLength(1);

    fireEvent.click(screen.getByTestId('sidebar-import-projects'));
    expect(onImportProjects).toHaveBeenCalledTimes(1);
    expect(onNewProject).not.toHaveBeenCalled();
    expect(screen.queryByTestId('new-project-menu')).toBeNull();
  });

  it('keeps New Project a single click', () => {
    const onNewProject = vi.fn();
    render(<Sidebar {...defaultProps} onNewProject={onNewProject} onImportProjects={vi.fn()} />);
    fireEvent.click(screen.getByText('+ New Project'));
    expect(onNewProject).toHaveBeenCalledTimes(1);
    expect(screen.queryByTestId('new-project-menu')).toBeNull();
  });

  it('closes on Escape and on a click outside', () => {
    render(<Sidebar {...defaultProps} onImportProjects={vi.fn()} />);
    fireEvent.click(screen.getByTestId('new-project-more'));
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.queryByTestId('new-project-menu')).toBeNull();

    fireEvent.click(screen.getByTestId('new-project-more'));
    fireEvent.pointerDown(document.body);
    expect(screen.queryByTestId('new-project-menu')).toBeNull();
  });
});

// Batch 1123 follow-up: the first-run import runs in the background.
describe('Sidebar — background import', () => {
  it('shows nothing extra when no import runs', () => {
    render(<Sidebar {...defaultProps} />);
    expect(screen.queryByTestId('sidebar-import-spinner')).toBeNull();
    expect(screen.queryByTestId('sidebar-import-failed')).toBeNull();
  });

  it('while it runs: a spinner beside the count, no sentence', () => {
    render(<Sidebar {...defaultProps} importing />);
    const spinner = screen.getByTestId('sidebar-import-spinner');
    expect(spinner.getAttribute('aria-label')).toBe('Importing projects');
    // the count stays beside it
    expect(spinner.parentElement?.textContent).toBe('1');
    expect(screen.queryByTestId('sidebar-import-failed')).toBeNull();
  });

  it('part of it failed: the notice says how many', () => {
    const { rerender } = render(<Sidebar {...defaultProps} importFailed importLeft={1} />);
    expect(within(screen.getByTestId('sidebar-import-failed')).getByText("Couldn't import 1 project")).toBeInTheDocument();
    rerender(<Sidebar {...defaultProps} importFailed importLeft={3} />);
    expect(within(screen.getByTestId('sidebar-import-failed')).getByText("Couldn't import 3 projects")).toBeInTheDocument();
  });

  it('failed: a notice with Try again and a dismiss', () => {
    const onRetryImport = vi.fn();
    const onDismissImportFailure = vi.fn();
    render(
      <Sidebar
        {...defaultProps}
        importFailed
        onRetryImport={onRetryImport}
        onDismissImportFailure={onDismissImportFailure}
      />,
    );
    const notice = screen.getByTestId('sidebar-import-failed');
    expect(within(notice).getByText("Couldn't import projects")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('sidebar-import-retry'));
    expect(onRetryImport).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByTestId('sidebar-import-dismiss'));
    expect(onDismissImportFailure).toHaveBeenCalledTimes(1);
    expect(screen.queryByTestId('sidebar-import-spinner')).toBeNull();
  });
});

// 2026-11-18 (restored 2026-11-30 with the edge strip): docked beside the
// edge strip, the list's header carries the column's collapse chevron (same
// look as the session column's). It exists only where collapsing does
// something: App passes onCollapse only then.
describe('Sidebar — the collapse chevron', () => {
  it('is absent without onCollapse (Workbench, Settings, phone)', () => {
    render(<Sidebar {...defaultProps} />);
    expect(screen.queryByTestId('sidebar-collapse')).toBeNull();
  });

  it('sits in the wordmark row, outside every project row, and collapses the list', () => {
    const onCollapse = vi.fn();
    const onSelectProject = vi.fn();
    render(<Sidebar {...defaultProps} onSelectProject={onSelectProject} narrow onCollapse={onCollapse} />);
    const button = screen.getByRole('button', { name: 'Collapse projects' });
    expect(button).toHaveAttribute('data-testid', 'sidebar-collapse');
    // Hover label with its key (2026-12-19), never a native title.
    expect(button).toHaveAttribute('data-tip', 'Collapse projects');
    expect(button).toHaveAttribute('data-tip-keys', 'mod+b');
    expect(button).not.toHaveAttribute('title');
    expect(button).toHaveAttribute('aria-expanded', 'true');
    const svg = button.querySelector('svg');
    expect(svg).not.toBeNull();
    // 2026-12-17: redrawn in the compose icon's thin line; 2026-12-21: the
    // app's one icon weight, 1px drawn (24/16 on the grid).
    expect(svg).toHaveAttribute('width', '16');
    expect(Number(svg!.getAttribute('stroke-width')) * 16 / 24).toBeCloseTo(1, 5);
    expect(button).toHaveClass('thin-ic');
    expect(button.closest('nav')).toBeNull();
    expect(button.parentElement?.parentElement?.textContent).toContain('Orbital');
    fireEvent.click(button);
    expect(onCollapse).toHaveBeenCalledTimes(1);
    expect(onSelectProject).not.toHaveBeenCalled();
  });

  it('beside the edge strip the list is 248px wide; elsewhere the full 260', () => {
    const { container, rerender } = render(<Sidebar {...defaultProps} />);
    expect(container.querySelector('aside')).toHaveClass('w-[260px]');
    rerender(<Sidebar {...defaultProps} narrow />);
    expect(container.querySelector('aside')).toHaveClass('w-[248px]');
  });
});

// 2026-11-29: on desktop the scratch project is no row; its sessions show
// under 工作台, which reads as current while one of them is open.
describe('Sidebar — sessions with no project (hideScratch)', () => {
  const scratch: Project = { ...mockProject, project_id: 'scratch-1', name: 'Quick Tasks', is_scratch: true };

  it('shows no row for the scratch project', () => {
    render(<Sidebar {...defaultProps} projects={[scratch, mockProject]} hideScratch />);
    expect(screen.queryByText('No project')).toBeNull();
    expect(screen.queryByTestId('pinned-projects')).toBeNull();
    expect(screen.getByText(mockProject.name)).toBeInTheDocument();
  });

  it('2026-12-17: nothing in the list is current while a session with no project is open', () => {
    const { container } = render(
      <Sidebar {...defaultProps} projects={[scratch, mockProject]} hideScratch
        route={{ name: 'project', projectId: 'scratch-1', sessionId: 's1' }} />,
    );
    expect(screen.getByTestId('sidebar-workbench')).not.toHaveAttribute('aria-current');
    expect(container.querySelector('.bg-nav-selected')).toBeNull();
  });

  it('the phone (no hideScratch) keeps the pinned row', () => {
    render(<Sidebar {...defaultProps} projects={[scratch, mockProject]} />);
    expect(screen.getByTestId('pinned-projects')).toHaveTextContent('No project');
  });
});

describe('Sidebar — To-do and Artifacts rows (spec 225)', () => {
  it('sit under 工作台 in the Workspace zone and open their pages', () => {
    const onSelectTodo = vi.fn();
    const onSelectArtifacts = vi.fn();
    render(<Sidebar {...defaultProps} onSelectTodo={onSelectTodo} onSelectArtifacts={onSelectArtifacts} todoCount={3} />);
    const wb = screen.getByTestId('sidebar-workbench');
    const todo = screen.getByTestId('sidebar-todo');
    const art = screen.getByTestId('sidebar-artifacts');
    expect(wb.parentElement).toBe(todo.parentElement);
    expect([...wb.parentElement!.children]).toEqual([wb, todo, art]);
    expect(todo).toHaveTextContent('To-do');
    expect(art).toHaveTextContent('Artifacts');
    expect(within(todo).getByTestId('sidebar-todo-count')).toHaveTextContent('3');
    fireEvent.click(todo);
    fireEvent.click(art);
    expect(onSelectTodo).toHaveBeenCalledTimes(1);
    expect(onSelectArtifacts).toHaveBeenCalledTimes(1);
  });

  it('no count at zero; the current page reads as current', () => {
    render(<Sidebar {...defaultProps} route={{ name: 'todo' }} onSelectTodo={vi.fn()} onSelectArtifacts={vi.fn()} todoCount={0} />);
    expect(screen.queryByTestId('sidebar-todo-count')).toBeNull();
    expect(screen.getByTestId('sidebar-todo')).toHaveAttribute('aria-current', 'page');
    expect(screen.getByTestId('sidebar-artifacts')).not.toHaveAttribute('aria-current');
    expect(screen.getByTestId('sidebar-workbench')).not.toHaveAttribute('aria-current');
  });

  it('absent without their handlers (an owner that has no such pages)', () => {
    render(<Sidebar {...defaultProps} />);
    expect(screen.queryByTestId('sidebar-todo')).toBeNull();
    expect(screen.queryByTestId('sidebar-artifacts')).toBeNull();
  });
});
