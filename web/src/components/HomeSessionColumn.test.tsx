// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import type { Project } from '../types';

let lastSidebar: Record<string, unknown> = {};
vi.mock('./SessionSidebar', () => ({
  SessionSidebar: (props: Record<string, unknown>) => { lastSidebar = props; return <div data-testid="session-sidebar" />; },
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

  it('a row opens that session; + focuses the Workbench composer', async () => {
    const onOpenSession = vi.fn();
    const focused = vi.fn();
    window.addEventListener(FOCUS_WORKBENCH_COMPOSER_EVENT, focused);
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => { cb(0); return 0; });
    render(<HomeSessionColumn scratch={scratch} onHome={vi.fn()} onOpenSession={onOpenSession} />);
    (lastSidebar.onSessionSelect as (id: string) => void)('s1');
    expect(onOpenSession).toHaveBeenCalledWith('s1');
    fireEvent.click(screen.getByTestId('home-column-new'));
    expect(focused).toHaveBeenCalledTimes(1);
    (lastSidebar.onNewSession as () => void)();
    expect(focused).toHaveBeenCalledTimes(2);
    window.removeEventListener(FOCUS_WORKBENCH_COMPOSER_EVENT, focused);
    vi.unstubAllGlobals();
  });
});
