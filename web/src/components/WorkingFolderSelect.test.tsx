// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * Session worktree (2026-12-03): the composer's working-folder control for a
 * session that has not started, and the branch mark of one that has.
 */

import { render, screen, cleanup, fireEvent } from '@testing-library/react';
import { describe, it, expect, vi, afterEach } from 'vitest';

import WorkingFolderSelect, { BranchMark, checkoutName, choiceToInject, hasFolderChoices } from './WorkingFolderSelect';
import { LocaleProvider } from '../i18n/LocaleContext';
import { withFilesSession } from '../hooks/useFiles';
import { worktreeSessionId } from '../hooks/filesSession';
import type { SessionListEntry, WorktreeOptions } from '../types';

afterEach(() => {
  cleanup();
  localStorage.removeItem('orbital.locale');
});

const OPTS: WorktreeOptions = {
  available: true,
  can_create: true,
  worktrees: [{ path: '/repo-feature', branch: 'feature/login', main: false }],
};
const trigger = () => screen.getByTestId('composer-folder');

describe('WorkingFolderSelect', () => {
  it('shows nothing outside a git repository, or before the answer', () => {
    const { container, rerender } = render(
      <WorkingFolderSelect options={{ available: false }} value={{ kind: 'project' }} onChange={vi.fn()} />);
    expect(container.innerHTML).toBe('');
    rerender(<WorkingFolderSelect options={null} value={{ kind: 'project' }} onChange={vi.fn()} />);
    expect(container.innerHTML).toBe('');
    // A repository with no commit and no other checkout: nothing to choose.
    rerender(<WorkingFolderSelect options={{ available: true, can_create: false, worktrees: [] }}
      value={{ kind: 'project' }} onChange={vi.fn()} />);
    expect(container.innerHTML).toBe('');
  });

  it('rests on the project folder, label collapsing on a narrow composer', () => {
    render(<WorkingFolderSelect options={OPTS} value={{ kind: 'project' }} onChange={vi.fn()} />);
    expect(trigger().textContent).toContain('Current folder');
    expect(trigger().getAttribute('data-kind')).toBe('project');
    expect(screen.getByTestId('composer-folder-label').className).toContain('@max-[440px]/composer:hidden');
  });

  it('lists the folder, each other checkout and a new worktree, and reports the pick', () => {
    const onChange = vi.fn();
    render(<WorkingFolderSelect options={OPTS} value={{ kind: 'project' }} onChange={onChange} />);
    fireEvent.click(trigger());
    const items = screen.getAllByRole('menuitemradio');
    expect(items.map((i) => i.textContent)).toEqual(['Current folder', 'feature/login', 'New worktree']);
    expect(items.map((i) => i.getAttribute('aria-checked'))).toEqual(['true', 'false', 'false']);
    expect(items[1].getAttribute('title')).toBe('/repo-feature');
    fireEvent.click(items[2]);
    expect(onChange).toHaveBeenCalledWith({ kind: 'new' });
    fireEvent.click(trigger());
    fireEvent.click(screen.getAllByRole('menuitemradio')[1]);
    expect(onChange).toHaveBeenLastCalledWith({ kind: 'existing', path: '/repo-feature', branch: 'feature/login' });
  });

  it('offers no new worktree in a repository without a commit', () => {
    render(<WorkingFolderSelect options={{ ...OPTS, can_create: false }} value={{ kind: 'project' }} onChange={vi.fn()} />);
    fireEvent.click(trigger());
    expect(screen.queryByTestId('composer-folder-new')).toBeNull();
    expect(screen.getAllByTestId('composer-folder-worktree')).toHaveLength(1);
  });

  it('a chosen checkout that disappeared reads as the project folder', () => {
    render(<WorkingFolderSelect options={OPTS} value={{ kind: 'existing', path: '/gone', branch: 'x' }} onChange={vi.fn()} />);
    expect(trigger().getAttribute('data-kind')).toBe('project');
  });

  it('speaks Chinese', () => {
    localStorage.setItem('orbital.locale', 'zh');
    render(<LocaleProvider><WorkingFolderSelect options={OPTS} value={{ kind: 'new' }} onChange={vi.fn()} /></LocaleProvider>);
    expect(trigger().textContent).toContain('新建 worktree');
    fireEvent.click(trigger());
    expect(screen.getAllByRole('menuitemradio')[0].textContent).toBe('当前文件夹');
  });
});

describe('BranchMark', () => {
  it('shows the branch with the full name and path on hover; compact is the icon only', () => {
    const { rerender } = render(<BranchMark worktree={{ path: '/wt/a', branch: 'orbital/a-very-long-branch-name-for-a-narrow-row' }} />);
    const mark = screen.getByTestId('composer-branch-mark');
    expect(mark.textContent).toBe('orbital/a-very-long-branch-name-for-a-narrow-row');
    expect(mark.getAttribute('title')).toContain('/wt/a');
    rerender(<BranchMark worktree={{ path: '/wt/a', branch: null }} compact />);
    const compact = screen.getByTestId('session-branch-mark');
    expect(compact.textContent).toBe('');
    expect(compact.getAttribute('aria-label')).toContain('a');
  });
});

describe('helpers', () => {
  it('names a detached checkout by its folder', () => {
    expect(checkoutName('/x/y/wt-3/', null)).toBe('wt-3');
    expect(checkoutName('C:\\x\\wt', null)).toBe('wt');
    expect(checkoutName('/x', 'main')).toBe('main');
  });

  it('sends nothing for the project folder', () => {
    expect(choiceToInject({ kind: 'project' })).toBeUndefined();
    expect(choiceToInject({ kind: 'new' })).toEqual({ new: true });
    expect(choiceToInject({ kind: 'existing', path: '/p', branch: 'b' })).toEqual({ path: '/p' });
    expect(hasFolderChoices({ available: false })).toBe(false);
  });

  it('scopes file URLs to a worktree session only', () => {
    const rows = [
      { session_id: 'a', session_uuid: 'a', worktree: { path: '/wt', branch: 'b' } },
      { session_id: 'b', session_uuid: 'b' },
    ] as unknown as SessionListEntry[];
    expect(worktreeSessionId(rows, 'a')).toBe('a');
    expect(worktreeSessionId(rows, 'b')).toBeUndefined();
    expect(worktreeSessionId(rows, undefined)).toBeUndefined();
    expect(withFilesSession('/f?path=x', undefined)).toBe('/f?path=x');
    expect(withFilesSession('/f?path=x', 'a b')).toBe('/f?path=x&session_id=a%20b');
    expect(withFilesSession('/f', 'a')).toBe('/f?session_id=a');
  });
});
