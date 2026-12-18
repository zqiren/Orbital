// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

// The project list's session tree (2026-12-10): rows under the right project,
// a click opens that session, the project row still opens the project, and
// without a tree (the phone) nothing changes.

import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest';
import { render, screen, cleanup, fireEvent, within } from '@testing-library/react';
import type { Project } from '../types';
import type { SessionTree, TreeSession } from './sidebarSessionTree';

afterEach(() => cleanup());

const apiMock = vi.hoisted(() => vi.fn());
vi.mock('../config', () => ({ api: apiMock }));
vi.mock('./UpdatePill', () => ({ useUpdatePillShown: () => false }));

import Sidebar from './Sidebar';

function makeProject(id: string, name: string, extra: Partial<Project> = {}): Project {
  return {
    project_id: id, name, workspace: `/tmp/${id}`, model: '', api_key: '', base_url: null,
    autonomy: 'hands_off', instructions: '', ...extra,
  };
}

const alpha = makeProject('p-a', 'Alpha');
const beta = makeProject('p-b', 'Beta');
const gamma = makeProject('p-c', 'Gamma');

function s(projectId: string, sessionId: string, kind: TreeSession['kind'], over: Partial<TreeSession> = {}): TreeSession {
  return {
    key: `${projectId}\u0000${sessionId}`, projectId, sessionId, title: `Title ${sessionId}`,
    kind, status: kind === 'running' ? 'running' : null, marked: false, ...over,
  };
}

const TREE: SessionTree = {
  byProject: {
    'p-a': [s('p-a', 'a-need', 'need'), s('p-a', 'a-run', 'running')],
    'p-c': [s('p-c', 'c-new', 'unread'), s('p-c', 'c-err', 'running', { title: null, status: 'error' })],
  },
  carried: new Set(['p-a']),
  pill: { 'p-c': 2 },
};

type SelectFn = (id: string) => void;
type OpenFn = (session: TreeSession) => void;
let onSelectProject: ReturnType<typeof vi.fn<SelectFn>>;
let onOpenSession: ReturnType<typeof vi.fn<OpenFn>>;

function renderSidebar(extra: Partial<Parameters<typeof Sidebar>[0]> = {}) {
  return render(
    <Sidebar
      projects={[alpha, beta, gamma]}
      agentStatuses={{ 'p-a': 'running', 'p-c': 'running' }}
      statusSummaries={{}}
      pendingApprovals={{}}
      route={{ name: 'list' }}
      connectionState="connected"
      onSelectProject={onSelectProject}
      onSelectHome={vi.fn()}
      onNewProject={vi.fn()}
      onSettings={vi.fn()}
      onReorderProjects={vi.fn().mockResolvedValue([])}
      unreadCounts={{ 'p-c': 3, 'p-b': 1 }}
      {...extra}
    />,
  );
}

beforeEach(() => {
  apiMock.mockReset();
  apiMock.mockResolvedValue({ entries: [] });
  onSelectProject = vi.fn<SelectFn>();
  onOpenSession = vi.fn<OpenFn>();
});

/** The project row's status badge state ('idle' when there is no badge). */
function badgeOf(name: string): string {
  const button = screen.getByText(name).closest('button')!;
  const badge = button.querySelector('[data-testid^="project-badge-"]');
  return badge ? badge.getAttribute('data-state')! : 'idle';
}

describe('Sidebar — session rows under their projects', () => {
  it('draws each session under its own project, in the order given', () => {
    renderSidebar({ sessionTree: TREE, onOpenSession });
    const a = screen.getByTestId('project-sessions-p-a');
    expect(within(a).getAllByRole('button').map((b) => b.textContent)).toEqual([
      'Title a-need', 'Title a-run',
    ]);
    // Spec 222's marks: accent "?" for the need, the green spinner for the run.
    expect(within(a).getByTestId('sidebar-session-need')).toBeInTheDocument();
    expect(within(a).getByTestId('sidebar-session-working')).toBeInTheDocument();
    const c = screen.getByTestId('project-sessions-p-c');
    expect(within(c).getAllByRole('button').map((b) => b.dataset.testid)).toEqual([
      'sidebar-session-c-new', 'sidebar-session-c-err',
    ]);
    expect(screen.queryByTestId('project-sessions-p-b')).toBeNull();
    // The group follows its own project row in document order.
    const alphaRow = screen.getByText('Alpha').closest('button')!;
    expect(alphaRow.compareDocumentPosition(a) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(a.compareDocumentPosition(screen.getByText('Beta')) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it('every row carries a mark: the blue unread dot, or its state mark', () => {
    renderSidebar({ sessionTree: TREE, onOpenSession });
    const unreadRow = screen.getByTestId('sidebar-session-c-new');
    expect(within(unreadRow).getByTestId('sidebar-session-unread-dot').className).toContain('session-unread-dot');
    const erroredRow = screen.getByTestId('sidebar-session-c-err');
    expect(erroredRow.textContent).toBe('Untitled task');
    // Spec 222: a failure is the amber "!", not the ⚠ an approval also used.
    expect(within(erroredRow).getByTestId('sidebar-session-failed')).toBeInTheDocument();
  });

  it('names the project and the state in each row\'s label', () => {
    renderSidebar({ sessionTree: TREE, onOpenSession });
    expect(screen.getByRole('button', { name: 'Title a-need, waiting on you, in Alpha' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Title a-run, running, in Alpha' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Title c-new, unread reply, in Gamma' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Untitled task, error, in Gamma' })).toBeInTheDocument();
  });

  it('a click on a session row opens that session in its project, not the project', () => {
    renderSidebar({ sessionTree: TREE, onOpenSession });
    fireEvent.click(screen.getByTestId('sidebar-session-c-new'));
    expect(onOpenSession).toHaveBeenCalledTimes(1);
    expect(onOpenSession.mock.calls[0][0]).toEqual(expect.objectContaining({ projectId: 'p-c', sessionId: 'c-new' }));
    expect(onSelectProject).not.toHaveBeenCalled();
  });

  it('a session row is reachable by keyboard (a real button)', () => {
    renderSidebar({ sessionTree: TREE, onOpenSession });
    const row = screen.getByTestId('sidebar-session-a-run');
    expect(row.tagName).toBe('BUTTON');
    expect(row).toHaveAttribute('type', 'button');
  });

  it('a click on the project row still opens the project', () => {
    renderSidebar({ sessionTree: TREE, onOpenSession });
    fireEvent.click(screen.getByText('Alpha'));
    expect(onSelectProject).toHaveBeenCalledWith('p-a');
    expect(onOpenSession).not.toHaveBeenCalled();
  });

  it('drops the badge of a project its children carry, and keeps the others', () => {
    renderSidebar({ sessionTree: TREE, onOpenSession });
    expect(badgeOf('Alpha')).toBe('idle');
    expect(badgeOf('Gamma')).toBe('running');
  });

  it('the pill counts what the tree does not show, and hides at zero', () => {
    renderSidebar({ sessionTree: TREE, onOpenSession });
    expect(screen.getByTestId('project-unread-count-p-c').textContent).toBe('2');
    // Beta's unreadCounts says 1, but the tree's pill is the source now.
    expect(screen.queryByTestId('project-unread-count-p-b')).toBeNull();
  });

  it('without a tree (the phone) there are no session rows and the dot and pill read as before', () => {
    renderSidebar();
    expect(screen.queryByTestId('project-sessions-p-a')).toBeNull();
    expect(screen.queryAllByTestId(/^sidebar-session-/)).toHaveLength(0);
    expect(badgeOf('Alpha')).toBe('running');
    expect(screen.getByTestId('project-unread-count-p-c').textContent).toBe('3');
    expect(screen.getByTestId('project-unread-count-p-b').textContent).toBe('1');
  });
});
