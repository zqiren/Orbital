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
import { FOCUS_WORKBENCH_COMPOSER_EVENT } from '../utils/focusComposer';

afterEach(cleanup);

const scratch = { project_id: 'qt', name: 'Quick Tasks', workspace: '/w', is_scratch: true } as Project;

describe('HomeSessionColumn', () => {
  it('lists the scratch project sessions under 工作台, with no project name', () => {
    render(<HomeSessionColumn scratch={scratch} onHome={vi.fn()} onOpenSession={vi.fn()} />);
    expect(screen.getByTestId('home-column-name')).toHaveTextContent('Workbench');
    expect(screen.queryByText('Quick Tasks')).toBeNull();
    expect(lastSidebar.projectId).toBe('qt');
    expect(lastSidebar.selectedSessionId).toBeUndefined();
  });

  it('a row opens that session; the New session row (the only way to start one) focuses the Workbench composer', async () => {
    const onOpenSession = vi.fn();
    const focused = vi.fn();
    window.addEventListener(FOCUS_WORKBENCH_COMPOSER_EVENT, focused);
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => { cb(0); return 0; });
    render(<HomeSessionColumn scratch={scratch} onHome={vi.fn()} onOpenSession={onOpenSession} />);
    (lastSidebar.onSessionSelect as (id: string) => void)('s1');
    expect(onOpenSession).toHaveBeenCalledWith('s1');
    expect(screen.queryByTestId('home-column-new')).toBeNull();
    (lastSidebar.onNewSession as () => void)();
    expect(focused).toHaveBeenCalledTimes(1);
    expect(lastSidebar.overview).toBeUndefined();
    window.removeEventListener(FOCUS_WORKBENCH_COMPOSER_EVENT, focused);
    vi.unstubAllGlobals();
  });

  it('folds to the rail like a project\'s session column, and remembers it under the same key', () => {
    localStorage.removeItem('orbital:sessionSidebar.collapsed');
    const first = render(<HomeSessionColumn scratch={scratch} onHome={vi.fn()} onOpenSession={vi.fn()} />);
    fireEvent.click(screen.getByTestId('session-column-handle'));
    expect(screen.queryByTestId('home-session-column')).toBeNull();
    expect(screen.getByTestId('session-rail')).toBeInTheDocument();
    expect(localStorage.getItem('orbital:sessionSidebar.collapsed')).toBe('1');
    first.unmount();
    render(<HomeSessionColumn scratch={scratch} onHome={vi.fn()} onOpenSession={vi.fn()} />);
    expect(screen.getByTestId('session-rail')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('session-rail-expand'));
    expect(screen.getByTestId('home-session-column')).toBeInTheDocument();
    expect(localStorage.getItem('orbital:sessionSidebar.collapsed')).toBe('0');
  });

  // 2026-11-30: the same hairline against the project list as a project's
  // column, open and folded; the folded rail carries only its chevron.
  it('draws the edge hairline open and folded, and the rail gets no New session', () => {
    localStorage.setItem('orbital:sessionSidebar.collapsed', '0');
    const first = render(<HomeSessionColumn scratch={scratch} onHome={vi.fn()} onOpenSession={vi.fn()} />);
    const column = screen.getByTestId('home-session-column');
    expect(column.querySelectorAll(':scope > [data-testid="session-column-edge"]')).toHaveLength(1);
    const handle = screen.getByTestId('session-column-handle');
    expect(handle).toHaveClass('right-0', 'h-7', 'w-5', 'rounded-md', 'text-secondary', 'hover:bg-chrome-hover');
    expect(handle).not.toHaveClass('border');
    expect(handle.querySelector('svg')).toHaveAttribute('width', '16');
    first.unmount();
    localStorage.setItem('orbital:sessionSidebar.collapsed', '1');
    render(<HomeSessionColumn scratch={scratch} onHome={vi.fn()} onOpenSession={vi.fn()} />);
    const rail = screen.getByTestId('session-rail');
    expect(rail.querySelectorAll(':scope > [data-testid="session-column-edge"]')).toHaveLength(1);
    expect(lastRail.onNewSession).toBeUndefined();
    localStorage.removeItem('orbital:sessionSidebar.collapsed');
  });
});
