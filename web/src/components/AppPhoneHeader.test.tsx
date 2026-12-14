// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import AppPhoneHeader from './AppPhoneHeader';
import { appPhoneHeaderShown } from '../utils/appPhoneHeader';

describe('appPhoneHeaderShown (batch 1214)', () => {
  it('shows on the phone content pane for the Workbench, settings and other routes', () => {
    expect(appPhoneHeaderShown(true, 'content', { name: 'list' }, false)).toBe(true);
    expect(appPhoneHeaderShown(true, 'content', { name: 'settings' }, false)).toBe(true);
    expect(appPhoneHeaderShown(true, 'content', { name: 'create' }, false)).toBe(true);
  });

  it('hides over an open project (chat and pages): the project draws its own row', () => {
    expect(
      appPhoneHeaderShown(true, 'content', { name: 'project', projectId: 'p', sessionId: 's' }, true),
    ).toBe(false);
    expect(
      appPhoneHeaderShown(true, 'content', { name: 'project', projectId: 'p', page: 'settings' }, true),
    ).toBe(false);
  });

  it('keeps showing while a project route has no project loaded yet', () => {
    expect(appPhoneHeaderShown(true, 'content', { name: 'project', projectId: 'p' }, false)).toBe(true);
  });

  it('never shows on desktop or on the phone project list', () => {
    expect(appPhoneHeaderShown(false, 'content', { name: 'list' }, false)).toBe(false);
    expect(appPhoneHeaderShown(true, 'sidebar', { name: 'list' }, false)).toBe(false);
  });
});

describe('AppPhoneHeader — the Workbench phone header is unchanged', () => {
  it('mark + wordmark go home, the project-list button opens the list', () => {
    const onHome = vi.fn();
    const onProjects = vi.fn();
    render(<AppPhoneHeader wash onHome={onHome} onProjects={onProjects} />);
    const header = screen.getByTestId('mobile-header');
    expect(header.className).toContain('wb-wash-top');
    const home = screen.getByTestId('mobile-home');
    expect(home).toHaveAttribute('aria-label', 'Workbench');
    expect(home).toHaveTextContent('Orbital');
    expect(home.querySelector('img')).not.toBeNull();
    fireEvent.click(home);
    expect(onHome).toHaveBeenCalledTimes(1);
    const projects = screen.getByTestId('mobile-projects');
    expect(projects).toHaveAttribute('aria-label', 'Projects');
    fireEvent.click(projects);
    expect(onProjects).toHaveBeenCalledTimes(1);
  });

  it('no wash off the Workbench', () => {
    render(<AppPhoneHeader wash={false} onHome={vi.fn()} onProjects={vi.fn()} />);
    expect(screen.getByTestId('mobile-header').className).not.toContain('wb-wash-top');
  });
});
