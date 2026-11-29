// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import type { ComponentProps } from 'react';
import type { AgentRunStatus, Project } from '../types';
import ProjectPanel from './ProjectPanel';

afterEach(cleanup);

function makeProject(id: string): Project {
  return {
    project_id: id, name: id, workspace: `/tmp/${id}`, model: 'm', api_key: '', base_url: null,
    autonomy: 'hands_off', instructions: '',
  };
}
const projects = [makeProject('p1'), makeProject('p2')];

function renderPanel(over: Partial<ComponentProps<typeof ProjectPanel>> = {}) {
  const onToggle = vi.fn();
  const onClose = vi.fn();
  const props: ComponentProps<typeof ProjectPanel> = {
    projects, currentProjectId: 'p1', agentStatuses: {} as Record<string, AgentRunStatus>,
    pendingApprovals: {}, open: true, overlay: false, onToggle, onClose,
    onHome: vi.fn(),
    children: <div data-testid="list"><button type="button">Row</button></div>,
    ...over,
  };
  const view = render(<ProjectPanel {...props} />);
  return { onToggle, onClose, props, view };
}

describe('ProjectPanel', () => {
  it('docked: the list is a 260px column beside the session column', () => {
    renderPanel();
    const w = screen.getByTestId('edge-strip-wrapper');
    expect(w).toHaveClass('w-[260px]');
    expect(w).toHaveAttribute('data-pinned', 'true');
    expect(screen.getByTestId('list')).toBeInTheDocument();
    expect(screen.queryByTestId('strip-workbench')).toBeNull();
  });

  it('folded: a 44px strip with the Workbench glyph, no list', () => {
    renderPanel({ open: false });
    const w = screen.getByTestId('edge-strip-wrapper');
    expect(w).toHaveClass('w-[44px]');
    expect(w).toHaveAttribute('data-pinned', 'false');
    expect(screen.queryByTestId('list')).toBeNull();
    expect(screen.getByTestId('strip-workbench')).toBeInTheDocument();
  });

  it('has ONE toggle, in the same place open and folded', () => {
    const { view, props, onToggle } = renderPanel();
    const toggles = () => screen.getAllByTestId('project-panel-toggle');
    expect(toggles()).toHaveLength(1);
    const openClass = toggles()[0].className;
    expect(toggles()[0]).toHaveAttribute('aria-expanded', 'true');
    view.rerender(<ProjectPanel {...props} open={false} />);
    expect(toggles()).toHaveLength(1);
    expect(toggles()[0].className).toBe(openClass);
    expect(toggles()[0]).toHaveAttribute('aria-expanded', 'false');
    fireEvent.click(toggles()[0]);
    expect(onToggle).toHaveBeenCalledTimes(1);
  });

  it('hovering never opens anything', () => {
    renderPanel({ open: false });
    fireEvent.mouseEnter(screen.getByTestId('edge-strip-wrapper'));
    fireEvent.mouseEnter(screen.getByTestId('project-panel-toggle'));
    expect(screen.queryByTestId('list')).toBeNull();
  });

  it('overlay: open floats over the session column and takes no room', () => {
    renderPanel({ overlay: true, open: true });
    expect(screen.getByTestId('edge-strip-wrapper')).toHaveClass('w-[44px]');
    expect(screen.getByTestId('edge-strip-flyout')).toHaveClass('edge-flyout-floating');
  });

  it('overlay: a selection, Esc or a press outside closes it', () => {
    const { onClose } = renderPanel({ overlay: true, open: true });
    fireEvent.click(screen.getByText('Row'));
    expect(onClose).toHaveBeenCalledTimes(1);
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(onClose).toHaveBeenCalledTimes(2);
    fireEvent.pointerDown(document.body);
    expect(onClose).toHaveBeenCalledTimes(3);
  });

  it('docked: a selection does not close anything', () => {
    const { onClose } = renderPanel();
    fireEvent.click(screen.getByText('Row'));
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(onClose).not.toHaveBeenCalled();
  });

  it('folded: the aggregate dot names other projects that need the user', () => {
    renderPanel({ open: false, pendingApprovals: { p2: 1 } });
    expect(screen.getByTestId('strip-dot')).toHaveClass('bg-warning-text');
  });

  it('folded: the glyph goes home', () => {
    const onHome = vi.fn();
    renderPanel({ open: false, onHome });
    fireEvent.click(screen.getByTestId('strip-workbench'));
    expect(onHome).toHaveBeenCalledTimes(1);
  });

  it('folded: 设置 stays reachable as a glyph, current while Settings shows', () => {
    const onSettings = vi.fn();
    const { view, props } = renderPanel({ open: false, onSettings });
    const gear = screen.getByTestId('strip-settings');
    expect(gear).toHaveAccessibleName('Settings');
    expect(gear).not.toHaveAttribute('aria-current');
    fireEvent.click(gear);
    expect(onSettings).toHaveBeenCalledTimes(1);
    view.rerender(<ProjectPanel {...props} settingsActive />);
    expect(screen.getByTestId('strip-settings')).toHaveAttribute('aria-current', 'page');
  });

  it('open: the strip glyphs give way to the list', () => {
    renderPanel({ onSettings: vi.fn() });
    expect(screen.queryByTestId('strip-settings')).toBeNull();
  });
});
