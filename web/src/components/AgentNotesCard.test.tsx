// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/** The card that merges other agents' notes on a click. */

import { act, render, screen, cleanup, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

const apiMock = vi.hoisted(() => vi.fn());
vi.mock('../config', () => ({ api: apiMock }));

import AgentNotesCard from './AgentNotesCard';
import { LocaleProvider } from '../i18n/LocaleContext';

const folder = (more: object = {}) => ({
  owner: 'claude', agent: 'Claude Code', count: 30, left: 30, tokens: 12345, state: 'found', ...more,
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
      .toBe('Merging notes into project memory: 10 of 30');
    expect(posts).toEqual([['/api/v2/projects/p1/agent-notes/merge', { agent: 'codex' }]]);
  });

  it('is in Chinese for a Chinese screen, and names who pays in the hint', async () => {
    get = answerWith({ runs_on: 'claude-code' });
    show('claude-code', true);
    expect((await screen.findByTestId('agent-notes-card')).textContent).toContain('Claude Code 对这个项目有 30 条笔记。');
    fireEvent.click(screen.getByLabelText('关于合并这些笔记'));
    expect(screen.getByText('笔记约 12,345 token（估算），实际计费的输入会更多。用量计入你为 Claude Code 设置的账号。不包括：Agent 关于你所有项目的记忆，以及它保存在线上的记忆。')).toBeTruthy();
  });

  it.each([
    ['claude-code', 'the account Claude Code is set up with'],
    ['', 'your Orbital model key'],
  ])('says the number is an estimate, the bill is higher, and who pays (%s)', async (runs_on, payer) => {
    get = answerWith({ runs_on });
    show(runs_on || null);
    fireEvent.click(await screen.findByLabelText('About merging these notes'));
    expect(screen.getByText(
      `About 12,345 tokens of notes, estimated. The billed input is higher. Uses ${payer}.`, { exact: false },
    )).toBeTruthy();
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

  it('follows a running merge and is gone after it, also when an older daemon still offers rules', async () => {
    vi.useFakeTimers();
    get = answerWith({ folders: [folder({ state: 'merging', left: 1 })] });
    const { container } = show();
    await act(async () => {});
    expect(screen.getByTestId('agent-notes-merging').textContent).toContain('29 of 30');
    get = answerWith({
      folders: [folder({ state: 'merged', left: 0 })],
      rules: [{ id: 'a1', text: 'Never deploy on Friday' }],
    });
    await act(async () => { await vi.advanceTimersByTimeAsync(4100); });
    expect(container.textContent).toBe('');
    expect(posts).toEqual([]);
  });

  it('counts notes the same way before and during a merge', async () => {
    get = answerWith({ folders: [folder({ count: 12, left: 12 })] });
    post = answerWith({ folders: [folder({ count: 12, left: 12, state: 'merging' })] });
    show();
    expect((await screen.findByTestId('agent-notes-card')).textContent).toContain('kept 12 notes');
    fireEvent.click(screen.getByText('Merge into project memory'));
    expect((await screen.findByTestId('agent-notes-merging')).textContent).toContain('0 of 12');
  });

  it('counts the older notes while they are sorted first, then the merge, in a quiet line', async () => {
    vi.useFakeTimers();
    const merging = (left: number) => [folder({ count: 192, left, state: 'merging' })];
    get = answerWith({ folders: merging(192), sorting: true, sort_left: 505 });
    show();
    await act(async () => {});
    const line = () => screen.getByTestId('agent-notes-merging');
    expect(line().textContent).toBe('Sorting older memory first: 505 notes left');
    expect(line().querySelector('.animate-spin')).toBeTruthy();
    // One line and nothing else: no card around it, no second word on the sorting.
    expect(screen.queryByTestId('agent-notes')).toBeNull();
    expect(screen.queryByTestId('agent-notes-sorting')).toBeNull();
    get = answerWith({ folders: merging(192), sorting: true, sort_left: 1 });
    await act(async () => { await vi.advanceTimersByTimeAsync(4100); });
    expect(line().textContent).toBe('Sorting older memory first: 1 note left');
    get = answerWith({ folders: merging(180), sort_left: 0 });
    await act(async () => { await vi.advanceTimersByTimeAsync(4100); });
    expect(line().textContent).toBe('Merging notes into project memory: 12 of 192');
  });

  it('counts the older notes in Chinese', async () => {
    get = answerWith({ folders: [folder({ state: 'merging' })], sort_left: 505 });
    show(null, true);
    expect((await screen.findByTestId('agent-notes-merging')).textContent).toBe('先整理旧记忆：还剩 505 条');
  });

  it('says that a merge stopped and goes on with it on a click', async () => {
    get = answerWith({ folders: [folder({ state: 'stopped', left: 12 })] });
    post = answerWith({ folders: [folder({ state: 'merging', left: 12 })] });
    show('claude-code');
    expect((await screen.findByTestId('agent-notes-stopped')).textContent).toContain('Merging stopped at 18 of 30 notes');
    expect(screen.getByTestId('agent-notes').contains(screen.getByTestId('agent-notes-stopped'))).toBe(true);
    expect(screen.queryByTestId('agent-notes-merging')).toBeNull();
    fireEvent.click(screen.getByText('Try again'));
    await screen.findByTestId('agent-notes-merging');
    expect(posts).toEqual([['/api/v2/projects/p1/agent-notes/merge', { agent: 'claude-code' }]]);
  });

  it('names the files that were left out until they were seen', async () => {
    get = answerWith({ folders: [folder({ state: 'merging', left: 1 })], left_out: [{ name: 'keys.md', reason: 'secret' }, { name: 'wifi.md', reason: 'secret' }] });
    show(null, true);
    const line = await screen.findByTestId('agent-notes-left-out');
    expect(line.textContent).toContain('有 2 个文件没有合并，因为看起来含有密码或密钥：keys.md、wifi.md');
    post = answerWith({ folders: [folder({ state: 'merged', left: 0 })] });
    fireEvent.click(screen.getByText('知道了'));
    await waitFor(() => expect(screen.queryByTestId('agent-notes')).toBeNull());
    expect(posts[0][0]).toBe('/api/v2/projects/p1/agent-notes/left-out-seen');
  });

  it('says the true reason for each file that was left out, one line per reason', async () => {
    const left_out = [{ name: 'dump.md', reason: 'too_large' }, { name: 'keys.md', reason: 'secret' }, { name: 'log.md', reason: 'too_large' }];
    get = answerWith({ folders: [folder({ state: 'merged', left: 0 })], left_out });
    const first = show();
    const lines = async () => [...(await screen.findByTestId('agent-notes-left-out')).firstElementChild!.children].map((x) => x.textContent);
    expect(await lines()).toEqual([
      '1 file was not merged because it looks like it holds a password or key: keys.md',
      '2 files were not merged because they are too large to be notes: dump.md, log.md',
    ]);
    expect(screen.getAllByText('Got it').length).toBe(1);
    first.unmount();
    const second = show(null, true);
    expect(await lines()).toEqual([
      '有 1 个文件没有合并，因为看起来含有密码或密钥：keys.md',
      '有 2 个文件没有合并，因为太大，不能当作笔记：dump.md、log.md',
    ]);
    second.unmount();
    localStorage.removeItem('orbital.locale');
    get = answerWith({ folders: [], left_out: left_out.slice(0, 1) });
    show();
    expect(await lines()).toEqual(['1 file was not merged because it is too large to be a note: dump.md']);
  });

  it('takes a plain name from an older daemon as a file with a password or key', async () => {
    get = answerWith({ folders: [], left_out: ['keys.md'] });
    show();
    expect((await screen.findByTestId('agent-notes-left-out')).textContent)
      .toContain('1 file was not merged because it looks like it holds a password or key: keys.md');
  });

  it('keeps the way to sort the old notes after "not now"', async () => {
    get = answerWith({ folders: [], unsorted: 120000 });
    post = answerWith({ folders: [], sorting: true });
    show('claude-code');
    expect((await screen.findByTestId('agent-notes-unsorted')).textContent).toContain('About 120,000 tokens of older memory');
    fireEvent.click(screen.getByText('Sort them'));
    await screen.findByTestId('agent-notes-sorting');
    expect(posts).toEqual([['/api/v2/projects/p1/agent-notes/sort', { agent: 'claude-code' }]]);
  });

  describe('the user\'s own rules', () => {
    const own = (more: object) => answerWith({ folders: [], own_rules: { state: 'hint', tokens: 5230, moved: [], repeats: 0, ...more } });

    it('offers a clean-up that starts on the click only, and says what moved', async () => {
      get = own({});
      post = own({ state: 'done', moved: [{ topic: 'Making videos', count: 2 }, { topic: 'Releasing', count: 1 }], repeats: 1 });
      show('claude-code');
      expect((await screen.findByTestId('agent-notes-long-rules')).textContent).toContain('about 5,230 tokens');
      expect(posts).toEqual([]);
      fireEvent.click(screen.getByText('Clean up'));
      expect((await screen.findByTestId('agent-notes-cleaned')).textContent).toContain(
        '2 rules moved to Making videos. 1 rule moved to Releasing. 1 repeated rule was removed; the newer one stays.');
      expect(posts).toEqual([['/api/v2/projects/p1/agent-notes/clean-rules', { agent: 'claude-code' }]]);
      post = answerWith({ folders: [] });
      fireEvent.click(screen.getByText('Got it'));
      await waitFor(() => expect(screen.queryByTestId('agent-notes-cleaned')).toBeNull());
      expect(posts[1][0]).toBe('/api/v2/projects/p1/agent-notes/clean-rules-seen');
    });

    it('can be closed', async () => {
      get = own({});
      post = answerWith({ folders: [] });
      show(null, true);
      expect((await screen.findByTestId('agent-notes-long-rules')).textContent).toContain('整理规则');
      fireEvent.click(screen.getByLabelText('关闭'));
      await waitFor(() => expect(screen.queryByTestId('agent-notes-long-rules')).toBeNull());
      expect(posts[0][0]).toBe('/api/v2/projects/p1/agent-notes/clean-rules-seen');
    });

    it('is not offered when nobody can do it, and says when nothing moved or it failed', async () => {
      get = { ...own({}), runs_on: null };
      const first = show('gemini');
      await waitFor(() => expect(apiMock).toHaveBeenCalled());
      await act(async () => {});
      expect(first.container.textContent).toBe('');
      first.unmount();
      get = own({ state: 'done' });
      const second = show();
      expect((await screen.findByTestId('agent-notes-cleaned')).textContent).toContain('No rule could be moved');
      second.unmount();
      get = own({ state: 'failed' });
      show();
      expect((await screen.findByTestId('agent-notes-long-rules')).textContent).toContain('Your rules are unchanged.');
      expect(screen.getByText('Try again')).toBeTruthy();
    });

    it('follows a running clean-up', async () => {
      vi.useFakeTimers();
      get = own({ state: 'cleaning' });
      show();
      await act(async () => {});
      expect(screen.getByTestId('agent-notes-cleaning')).toBeTruthy();
      get = own({ state: 'done' });
      await act(async () => { await vi.advanceTimersByTimeAsync(4100); });
      expect(screen.getByTestId('agent-notes-cleaned')).toBeTruthy();
    });
  });

  describe('what is kept, said at the button', () => {
    const rules = (more: object = {}) => ({ state: 'hint', tokens: 5230, moved: [], repeats: 0, ...more });
    const offers = [
      ['Merge into project memory', 'The original files stay unchanged.'],
      ['Sort them', 'All note text is kept.'],
      ['Clean up', 'Rules are kept, word for word.'],
    ] as const;
    /** The Tab key first: the DOM tells keyboard focus from the rest by it. */
    const tabTo = (button: HTMLElement) => act(() => { fireEvent.keyDown(document.body, { key: 'Tab' }); button.focus(); });
    const tip = () => screen.queryByRole('tooltip')?.textContent;

    it.each(offers)('%s: opens on hover and keyboard focus, closes on leave, blur and Escape', async (label, words) => {
      get = answerWith({ unsorted: 120000, own_rules: rules() });
      show();
      const button = await screen.findByText(label);
      vi.useFakeTimers();
      expect(document.getElementById(button.getAttribute('aria-describedby')!)?.textContent).toBe(words);
      expect(tip()).toBeUndefined();

      fireEvent.pointerEnter(button, { pointerType: 'mouse' });
      expect(tip()).toBe(words);
      fireEvent.pointerLeave(button, { pointerType: 'mouse' });
      act(() => { vi.advanceTimersByTime(250); });
      expect(tip()).toBeUndefined();

      fireEvent.pointerEnter(button, { pointerType: 'mouse' });
      fireEvent.keyDown(document, { key: 'Escape' });
      expect(tip()).toBeUndefined();

      tabTo(button);
      expect(tip()).toBe(words);
      fireEvent.keyDown(button, { key: 'Escape' });
      expect(tip()).toBeUndefined();
      act(() => button.blur());
      tabTo(button);
      expect(tip()).toBe(words);
      act(() => button.blur());
      expect(tip()).toBeUndefined();

      fireEvent.pointerEnter(button, { pointerType: 'touch' });
      expect(tip()).toBeUndefined();
    });

    it('goes away on the click, which acts at once, and does not come back when it failed', async () => {
      get = answerWith();
      post = new Error('offline');
      show();
      const button = await screen.findByText('Merge into project memory') as HTMLButtonElement;
      fireEvent.pointerEnter(button, { pointerType: 'mouse' });
      fireEvent.click(button);
      expect(posts.length).toBe(1);
      expect(tip()).toBeUndefined();
      await waitFor(() => expect(button.disabled).toBe(false));
      expect(tip()).toBeUndefined();
    });

    it('is not on Try again, Got it or the X', async () => {
      const silent = (button: HTMLElement) => {
        fireEvent.pointerEnter(button, { pointerType: 'mouse' });
        tabTo(button);
        expect(tip()).toBeUndefined();
        expect(button.hasAttribute('aria-describedby')).toBe(false);
      };
      get = answerWith({
        folders: [folder({ state: 'stopped', left: 12 })], left_out: ['keys.md'], own_rules: rules({ state: 'failed' }),
      });
      show();
      const retries = await screen.findAllByText('Try again');
      expect(retries.length).toBe(2);
      [...retries, screen.getByText('Got it'), screen.getByLabelText('Dismiss')].forEach(silent);
      expect(screen.queryByTestId('keep-caption')).toBeNull();
    });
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
