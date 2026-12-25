// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * Session worktree (2026-12-03, toggle 2026-12-16): the composer's
 * new-worktree toggle for a session that has not started, and the branch
 * mark of one that has.
 */

import { render, screen, cleanup, fireEvent } from '@testing-library/react';
import { describe, it, expect, vi, afterEach } from 'vitest';

import WorktreeToggle, {
  BranchMark, canCreateWorktree, checkoutName, readNewWorktree, writeNewWorktree,
} from './WorktreeToggle';
import { LocaleProvider } from '../i18n/LocaleContext';
import { withFilesSession } from '../hooks/useFiles';
import { worktreeSessionId } from '../hooks/filesSession';
import type { SessionListEntry, WorktreeOptions } from '../types';

afterEach(() => {
  cleanup();
  localStorage.removeItem('orbital.locale');
  for (const k of Object.keys(localStorage)) {
    if (k.startsWith('orbital.newWorktree.')) localStorage.removeItem(k);
  }
});

const OPTS: WorktreeOptions = { available: true, can_create: true };
const toggle = () => screen.getByTestId('composer-folder');

describe('WorktreeToggle', () => {
  it('shows nothing outside git, before the answer, or when no worktree can be made', () => {
    const { container, rerender } = render(
      <WorktreeToggle options={{ available: false }} on={false} onChange={vi.fn()} />);
    expect(container.innerHTML).toBe('');
    rerender(<WorktreeToggle options={null} on={false} onChange={vi.fn()} />);
    expect(container.innerHTML).toBe('');
    // A repository with no commit: no new worktree, so no toggle (even on).
    rerender(<WorktreeToggle options={{ available: true, can_create: false }} on onChange={vi.fn()} />);
    expect(container.innerHTML).toBe('');
  });

  it('is an off toggle by default, a button with no menu, label collapsing on a narrow composer', () => {
    render(<WorktreeToggle options={OPTS} on={false} onChange={vi.fn()} />);
    expect(toggle().tagName).toBe('BUTTON');
    expect(toggle().getAttribute('aria-pressed')).toBe('false');
    expect(toggle().getAttribute('data-on')).toBe('false');
    expect(toggle().getAttribute('aria-haspopup')).toBeNull();
    expect(toggle().textContent).toBe('Worktree');
    expect(toggle().getAttribute('aria-label')).toBe('Worktree');
    expect(screen.getByTestId('composer-folder-label').className).toContain('@max-[640px]/composer:hidden');
    // What it does is on hover only.
    expect(toggle().getAttribute('data-tip-note')).toContain('own Git branch');
  });

  it('flips on click, and is the highlighted icon alone when on', () => {
    const onChange = vi.fn();
    const { rerender } = render(<WorktreeToggle options={OPTS} on={false} onChange={onChange} />);
    const offClass = toggle().className;
    fireEvent.click(toggle());
    expect(onChange).toHaveBeenLastCalledWith(true);
    rerender(<WorktreeToggle options={OPTS} on onChange={onChange} />);
    expect(toggle().getAttribute('aria-pressed')).toBe('true');
    expect(toggle().getAttribute('data-on')).toBe('true');
    expect(toggle().className).toContain('text-accent-text');
    expect(toggle().className).not.toBe(offClass);
    expect(toggle().textContent).toBe('');
    expect(toggle().getAttribute('data-tip')).toBe('Worktree');
    fireEvent.click(toggle());
    expect(onChange).toHaveBeenLastCalledWith(false);
  });

  it('speaks Chinese', () => {
    localStorage.setItem('orbital.locale', 'zh');
    render(<LocaleProvider><WorktreeToggle options={OPTS} on={false} onChange={vi.fn()} /></LocaleProvider>);
    expect(toggle().textContent).toBe('Worktree');
    expect(toggle().getAttribute('data-tip-note')).toContain('单独的 Git 分支');
  });
});

describe('BranchMark', () => {
  it('is an icon, with the branch and path on hover', () => {
    const { rerender } = render(<BranchMark worktree={{ path: '/wt/a', branch: 'orbital/a-very-long-branch-name-for-a-narrow-row' }} />);
    const mark = screen.getByTestId('composer-branch-mark');
    expect(mark.textContent).toBe('');
    expect(mark.getAttribute('data-tip')).toBe('orbital/a-very-long-branch-name-for-a-narrow-row');
    expect(mark.getAttribute('data-tip-note')).toBe('/wt/a');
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

  it('offers a new worktree only when the daemon can make one', () => {
    expect(canCreateWorktree(null)).toBe(false);
    expect(canCreateWorktree({ available: false })).toBe(false);
    expect(canCreateWorktree({ available: true, can_create: false })).toBe(false);
    expect(canCreateWorktree(OPTS)).toBe(true);
  });

  it('remembers the position per project, off by default', () => {
    expect(readNewWorktree('p1')).toBe(false);
    writeNewWorktree('p1', true);
    expect(readNewWorktree('p1')).toBe(true);
    expect(readNewWorktree('p2')).toBe(false);
    expect(localStorage.getItem('orbital.newWorktree.p1')).toBe('1');
    writeNewWorktree('p1', false);
    expect(readNewWorktree('p1')).toBe(false);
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
