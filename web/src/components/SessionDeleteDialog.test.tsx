// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest';
import { render, screen, cleanup, waitFor, act } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import type { SessionListEntry, SessionWorktreeState } from '../types';
import { translate } from '../i18n/useT';
import type { StringKey } from '../i18n/strings';
import type { TVars } from '../i18n/useT';
import { LocaleProvider } from '../i18n/LocaleContext';

const apiMock = vi.fn();
vi.mock('../config', () => ({
  api: (...args: unknown[]) => apiMock(...args),
}));

import { SessionDeleteDialog, worktreeLine } from './SessionDeleteDialog';
import { SessionListItem } from './SessionListItem';

const en = (k: StringKey, v?: TVars) => translate('en', k, v);
const zh = (k: StringKey, v?: TVars) => translate('zh', k, v);
const WT = { path: '/wt/fix-login', branch: 'orbital/fix-login' };
const state = (uncommitted: number, unmerged: number, removable = false): SessionWorktreeState =>
  ({ branch: 'orbital/fix-login', uncommitted, unmerged, removable });

beforeEach(() => { apiMock.mockReset(); });
afterEach(() => { cleanup(); localStorage.clear(); });

describe('worktreeLine', () => {
  it('names only the non-zero parts, with plurals', () => {
    expect(worktreeLine(state(2, 3), en)).toBe('2 uncommitted files and 3 unmerged commits on orbital/fix-login');
    expect(worktreeLine(state(1, 1), en)).toBe('1 uncommitted file and 1 unmerged commit on orbital/fix-login');
    expect(worktreeLine(state(1, 0), en)).toBe('1 uncommitted file on orbital/fix-login');
    expect(worktreeLine(state(4, 0), en)).toBe('4 uncommitted files on orbital/fix-login');
    expect(worktreeLine(state(0, 1), en)).toBe('1 unmerged commit on orbital/fix-login');
    expect(worktreeLine(state(0, 3), en)).toBe('3 unmerged commits on orbital/fix-login');
  });

  it('writes natural Chinese', () => {
    expect(worktreeLine(state(2, 3), zh)).toBe('orbital/fix-login 上有 2 个未提交的文件和 3 个未合并的提交');
    expect(worktreeLine(state(1, 0), zh)).toBe('orbital/fix-login 上有 1 个未提交的文件');
    expect(worktreeLine(state(0, 3), zh)).toBe('orbital/fix-login 上有 3 个未合并的提交');
  });

  it('says nothing for a removable, empty or absent state', () => {
    expect(worktreeLine(state(0, 0, true), en)).toBeNull();
    expect(worktreeLine(state(2, 0, true), en)).toBeNull();
    expect(worktreeLine(state(0, 0), en)).toBeNull();
    expect(worktreeLine(null, en)).toBeNull();
  });
});

function dialog(props: Partial<Parameters<typeof SessionDeleteDialog>[0]> = {}) {
  const onConfirm = vi.fn();
  const onCancel = vi.fn();
  render(
    <SessionDeleteDialog projectId="p1" sessionId="s1" worktree={WT}
      onConfirm={onConfirm} onCancel={onCancel} {...props} />,
  );
  return { onConfirm, onCancel };
}

describe('SessionDeleteDialog', () => {
  it('asks nothing for a session without a worktree (the plain dialog)', async () => {
    const { onConfirm } = dialog({ worktree: undefined });
    expect(apiMock).not.toHaveBeenCalled();
    expect(screen.queryByTestId('session-delete-worktree')).toBeNull();
    await userEvent.click(screen.getByTestId('session-delete-confirm-button'));
    expect(onConfirm).toHaveBeenCalledWith(false);
  });

  it('no line for a clean worktree that goes anyway, or one Orbital did not make', async () => {
    apiMock.mockResolvedValueOnce({ worktree: state(0, 0, true) });
    dialog();
    await waitFor(() => expect(apiMock).toHaveBeenCalledWith('/api/v2/agents/p1/sessions/s1/worktree'));
    await act(async () => {});
    expect(screen.queryByTestId('session-delete-worktree')).toBeNull();
    cleanup();
    apiMock.mockResolvedValueOnce({ worktree: null });
    dialog();
    await act(async () => {});
    expect(screen.queryByTestId('session-delete-worktree')).toBeNull();
  });

  it('no line when the fetch fails (an older daemon)', async () => {
    apiMock.mockRejectedValueOnce(new Error('404'));
    const { onConfirm } = dialog();
    await act(async () => {});
    expect(screen.queryByTestId('session-delete-worktree')).toBeNull();
    await userEvent.click(screen.getByTestId('session-delete-confirm-button'));
    expect(onConfirm).toHaveBeenCalledWith(false);
  });

  it('Delete works while the answer is still on its way', async () => {
    apiMock.mockReturnValueOnce(new Promise(() => {}));
    const { onConfirm } = dialog();
    await userEvent.click(screen.getByTestId('session-delete-confirm-button'));
    expect(onConfirm).toHaveBeenCalledWith(false);
  });

  it('unfinished work: one line and an unchecked checkbox; unchecked Delete keeps it', async () => {
    apiMock.mockResolvedValueOnce({ worktree: state(2, 3) });
    const { onConfirm } = dialog();
    const line = await screen.findByTestId('session-delete-worktree-line');
    expect(line.textContent).toBe('2 uncommitted files and 3 unmerged commits on orbital/fix-login');
    const box = screen.getByTestId('session-delete-worktree-checkbox') as HTMLInputElement;
    expect(box.checked).toBe(false);
    expect(screen.getByText('Also delete this worktree')).toBeInTheDocument();
    await userEvent.click(screen.getByTestId('session-delete-confirm-button'));
    expect(onConfirm).toHaveBeenCalledWith(false);
  });

  it('checked Delete asks for the worktree to go', async () => {
    apiMock.mockResolvedValueOnce({ worktree: state(1, 0) });
    const { onConfirm } = dialog();
    await screen.findByTestId('session-delete-worktree-line');
    await userEvent.click(screen.getByText('Also delete this worktree'));
    expect((screen.getByTestId('session-delete-worktree-checkbox') as HTMLInputElement).checked).toBe(true);
    await userEvent.click(screen.getByTestId('session-delete-confirm-button'));
    expect(onConfirm).toHaveBeenCalledWith(true);
  });

  it('speaks Chinese', async () => {
    localStorage.setItem('orbital.locale', 'zh');
    apiMock.mockResolvedValueOnce({ worktree: state(2, 3) });
    render(
      <LocaleProvider>
        <SessionDeleteDialog projectId="p1" sessionId="s1" worktree={WT} onConfirm={vi.fn()} onCancel={vi.fn()} />
      </LocaleProvider>,
    );
    const line = await screen.findByTestId('session-delete-worktree-line');
    expect(line.textContent).toBe('orbital/fix-login 上有 2 个未提交的文件和 3 个未合并的提交');
    expect(screen.getByText('同时删除这个 worktree')).toBeInTheDocument();
  });
});

describe('SessionListItem — delete with the worktree option', () => {
  const session: SessionListEntry = {
    session_id: 'sess-wt', status: 'idle', session_uuid: 'u', last_terminal_event: null,
    last_activity_at: null, worktree: WT,
  };

  async function openDialog(onDelete: (id: string, opts?: { removeWorktree?: boolean }) => void) {
    render(<SessionListItem session={session} selected={false} onSelect={vi.fn()}
      onDelete={onDelete} projectId="p1" />);
    await userEvent.click(screen.getByTestId('session-three-dot-trigger'));
    await userEvent.click(screen.getByTestId('session-action-delete'));
  }

  it('unchecked: onDelete with the id only', async () => {
    apiMock.mockResolvedValueOnce({ worktree: state(0, 2) });
    const onDelete = vi.fn();
    await openDialog(onDelete);
    await screen.findByTestId('session-delete-worktree-line');
    await userEvent.click(screen.getByTestId('session-delete-confirm-button'));
    expect(onDelete).toHaveBeenCalledWith('sess-wt');
  });

  it('checked: onDelete with removeWorktree', async () => {
    apiMock.mockResolvedValueOnce({ worktree: state(0, 2) });
    const onDelete = vi.fn();
    await openDialog(onDelete);
    await screen.findByTestId('session-delete-worktree-line');
    await userEvent.click(screen.getByTestId('session-delete-worktree-checkbox'));
    await userEvent.click(screen.getByTestId('session-delete-confirm-button'));
    expect(onDelete).toHaveBeenCalledWith('sess-wt', { removeWorktree: true });
    expect(screen.queryByTestId('session-delete-confirm')).toBeNull();
  });
});
