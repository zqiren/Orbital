// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import type { Project } from '../types';

let lastSidebar: Record<string, unknown> = {};
let lastRail: Record<string, unknown> = {};
vi.mock('./SessionSidebar', () => ({
  SessionSidebar: (props: Record<string, unknown>) => { lastSidebar = props; return <div data-testid="session-sidebar" />; },
  SessionRail: (props: Record<string, unknown>) => {
    lastRail = props;
    return <button type="button" data-testid="session-rail-expand" onClick={props.onExpand as () => void}>expand</button>;
  },
}));

import HomeSessionColumn from './HomeSessionColumn';

const KEY = 'orbital:sessionSidebar.collapsed';

afterEach(() => {
  cleanup();
  localStorage.removeItem(KEY);
});

const scratch = { project_id: 'qt', name: 'Quick Tasks', workspace: '/w', is_scratch: true } as Project;

function renderColumn(onOpenSession = vi.fn()) {
  return render(<HomeSessionColumn scratch={scratch} onHome={vi.fn()} onOpenSession={onOpenSession} />);
}

describe('HomeSessionColumn', () => {
  it('lists the scratch project sessions under 工作台, with no project name', () => {
    renderColumn();
    fireEvent.click(screen.getByTestId('session-rail-expand'));
    expect(screen.getByTestId('home-column-name')).toHaveTextContent('Workbench');
    expect(screen.queryByText('Quick Tasks')).toBeNull();
    expect(lastSidebar.projectId).toBe('qt');
    expect(lastSidebar.selectedSessionId).toBeUndefined();
  });

  // 2026-11-30: on the Workbench page the column rests folded to its rail on
  // every arrival (from a project, a session, or a reload). The open state is
  // not remembered here, and the projects' own fold memory is never touched.
  it.each([['0'], ['1'], [null]])("arrives folded whatever the projects' fold says (%s)", (stored) => {
    if (stored === null) localStorage.removeItem(KEY);
    else localStorage.setItem(KEY, stored);
    renderColumn();
    expect(screen.getByTestId('session-rail')).toBeInTheDocument();
    expect(screen.queryByTestId('home-session-column')).toBeNull();
    expect(localStorage.getItem(KEY)).toBe(stored);
  });

  it('the chevron opens it and the handle folds it again, writing nothing; the next arrival is folded', () => {
    localStorage.setItem(KEY, '1');
    const first = renderColumn();
    fireEvent.click(screen.getByTestId('session-rail-expand'));
    expect(screen.getByTestId('home-session-column')).toBeInTheDocument();
    expect(localStorage.getItem(KEY)).toBe('1');
    fireEvent.click(screen.getByTestId('session-column-handle'));
    expect(screen.getByTestId('session-rail')).toBeInTheDocument();
    // Left open, it still comes back folded.
    fireEvent.click(screen.getByTestId('session-rail-expand'));
    first.unmount();
    expect(localStorage.getItem(KEY)).toBe('1');
    renderColumn();
    expect(screen.getByTestId('session-rail')).toBeInTheDocument();
  });

  // The Workbench composer is the one way to start a session with no project.
  it('opened, a row opens that session, and there is no New session', () => {
    const onOpenSession = vi.fn();
    renderColumn(onOpenSession);
    fireEvent.click(screen.getByTestId('session-rail-expand'));
    (lastSidebar.onSessionSelect as (id: string) => void)('s1');
    expect(onOpenSession).toHaveBeenCalledWith('s1');
    expect(lastSidebar.onNewSession).toBeUndefined();
    expect(lastSidebar.overview).toBeUndefined();
  });

  // 2026-11-30: the same hairline against the project list as a project's
  // column, open and folded; the folded rail carries only its chevron.
  it('draws the edge hairline folded and open, and the rail gets no New session', () => {
    renderColumn();
    const rail = screen.getByTestId('session-rail');
    expect(rail.querySelectorAll(':scope > [data-testid="session-column-edge"]')).toHaveLength(1);
    expect(lastRail.onNewSession).toBeUndefined();
    fireEvent.click(screen.getByTestId('session-rail-expand'));
    const column = screen.getByTestId('home-session-column');
    expect(column.querySelectorAll(':scope > [data-testid="session-column-edge"]')).toHaveLength(1);
    const handle = screen.getByTestId('session-column-handle');
    expect(handle).toHaveClass('right-0', 'h-7', 'w-5', 'rounded-md', 'text-secondary', 'hover:bg-chrome-hover');
    expect(handle).not.toHaveClass('border');
    expect(handle.querySelector('svg')).toHaveAttribute('width', '16');
  });
});
