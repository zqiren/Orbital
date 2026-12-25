// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/** The card that merges other agents' notes on a click, and asks once which
 *  of them are the user's rules. */

import { act, render, screen, cleanup, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

const apiMock = vi.hoisted(() => vi.fn());
vi.mock('../config', () => ({ api: apiMock }));

import AgentNotesCard from './AgentNotesCard';
import { LocaleProvider } from '../i18n/LocaleContext';

const folder = (more: object = {}) => ({
  owner: 'claude', agent: 'Claude Code', count: 30, total: 31, left: 31, tokens: 12345, state: 'found', ...more,
});
const answerWith = (more: object = {}) => ({ active: true, runs_on: '', folders: [folder()], rules: [], ...more });

let get: unknown;
let post: unknown;
let posts: [string, unknown][];
beforeEach(() => {
  posts = [];
  apiMock.mockReset();
  apiMock.mockImplementation(async (path: string, init?: { method?: string; body?: string }) => {
    if (init?.method === 'POST') {
      posts.push([path, JSON.parse(init.body ?? '{}')]);
      if (post instanceof Error) throw post;
      return post;
    }
    if (path.includes('/agent-notes')) {
      if (get instanceof Error) throw get;
      return get;
    }
    return {};
  });
});
afterEach(() => {
  vi.useRealTimers();
  cleanup();
  localStorage.removeItem('orbital.locale');
});

function show(pinned: string | null = null, zh = false) {
  if (zh) localStorage.setItem('orbital.locale', 'zh');
  return render(
    <LocaleProvider>
      <AgentNotesCard projectId="p1" pinned={pinned}
        agents={[{ slug: 'claude-code', name: 'Claude Code' }]} fallback={<p>as before</p>} />
    </LocaleProvider>,
  );
}

describe('AgentNotesCard', () => {
  it('says whose notes there are and merges them only on the click', async () => {
    get = answerWith({ folders: [folder(), folder({ agent: 'Codex', count: 2 })] });
    post = answerWith({ folders: [folder({ state: 'merging', left: 20 })] });
    show('codex');
    const card = await screen.findByTestId('agent-notes-card');
    expect(card.textContent).toContain('Claude Code, Codex kept 32 notes about this project.');
    expect(posts).toEqual([]);
    fireEvent.click(screen.getByText('Merge into project memory'));
    expect((await screen.findByTestId('agent-notes-merging')).textContent)
      .toBe('Merging notes into project memory: 11 of 31');
    expect(posts).toEqual([['/api/v2/projects/p1/agent-notes/merge', { agent: 'codex' }]]);
  });

  it('is in Chinese for a Chinese screen, and names who pays in the hint', async () => {
    get = answerWith({ runs_on: 'claude-code' });
    show('claude-code', true);
    expect((await screen.findByTestId('agent-notes-card')).textContent).toContain('Claude Code 对这个项目有 30 条笔记。');
    fireEvent.click(screen.getByLabelText('关于合并这些笔记'));
    expect(screen.getByText('约 12,345 token，用量计入你的 Claude Code 套餐。原文件不会改动。')).toBeTruthy();
  });

  it('shows nothing when no agent here can merge, or when all is merged', async () => {
    get = answerWith({ runs_on: null });
    const { container, unmount } = show('gemini');
    await waitFor(() => expect(apiMock).toHaveBeenCalled());
    await act(async () => {});
    expect(container.textContent).toBe('');
    unmount();
    get = answerWith({ folders: [folder({ state: 'merged', left: 0 })] });
    const again = show();
    await act(async () => {});
    expect(again.container.textContent).toBe('');
  });

  it('keeps the button after a click that failed', async () => {
    get = answerWith();
    post = new Error('offline');
    show();
    fireEvent.click(await screen.findByText('Merge into project memory'));
    await waitFor(() => expect(posts.length).toBe(1));
    await waitFor(() => expect((screen.getByText('Merge into project memory') as HTMLButtonElement).disabled).toBe(false));
  });

  it('follows a running merge and then asks once which notes are rules', async () => {
    vi.useFakeTimers();
    get = answerWith({ folders: [folder({ state: 'merging', left: 1 })] });
    show();
    await act(async () => {});
    expect(screen.getByTestId('agent-notes-merging').textContent).toContain('30 of 31');
    get = answerWith({
      folders: [folder({ state: 'merged', left: 0 })],
      rules: [{ id: 'a1', text: 'Never deploy on Friday' }, { id: 'b2', text: 'Use pnpm' }],
    });
    post = { kept: 1 };
    await act(async () => { await vi.advanceTimersByTimeAsync(4100); });
    const save = screen.getByText('Save') as HTMLButtonElement;
    expect(save.disabled).toBe(true);
    fireEvent.click(screen.getByLabelText('Never deploy on Friday'));
    await act(async () => { fireEvent.click(save); });
    expect(posts).toEqual([['/api/v2/projects/p1/agent-notes/rules', { ids: ['a1'] }]]);
    expect(screen.queryByTestId('agent-notes-rules')).toBeNull();
  });

  it('shows what was there before where memory is not in topic files', async () => {
    get = { active: false, runs_on: null, folders: [], rules: [] };
    show();
    expect(await screen.findByText('as before')).toBeTruthy();
  });

  it('does the same when the daemon has no such route', async () => {
    get = new Error('404');
    show();
    expect(await screen.findByText('as before')).toBeTruthy();
  });
});
