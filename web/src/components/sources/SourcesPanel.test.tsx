// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * Task sources panel against a mocked daemon (the contract's shapes): the
 * guide while nothing is connected, the connect list from the catalogue, a
 * form whose check fails on a field, a source's switch / catch-up / failure.
 */

import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const apiMock = vi.hoisted(() => vi.fn());
vi.mock('../../config', async (orig) => {
  const actual = await orig<typeof import('../../config')>();
  return { ...actual, api: apiMock, isRemotePhone: false, BASE_URL: '' };
});
vi.mock('../../hooks/useWebSocket', () => ({
  useWebSocket: () => ({ on: vi.fn(), off: vi.fn(), connectionState: 'connected', subscribe: vi.fn() }),
}));

import SourcesPanel from './SourcesPanel';
import { __resetSources, refreshSources } from './sourcesStore';
import { ApiError } from '../../config';
import { CALENDAR, COMMAND, EMAIL, FEISHU, GITHUB, TELEGRAM, WEBSITE, detail, item, summary } from './testFixtures';
import type { Project } from '../../types';

type Handler = (init?: { method?: string; body?: string }) => unknown;
let routes: Record<string, Handler> = {};
const calls: Array<{ key: string; body: unknown }> = [];

function setApi(r: Record<string, Handler>) {
  routes = r;
  apiMock.mockImplementation((path: string, init?: { method?: string; body?: string }) => {
    const key = `${init?.method ?? 'GET'} ${path}`;
    calls.push({ key, body: init?.body ? JSON.parse(init.body) : undefined });
    const h = routes[key];
    if (!h) return Promise.resolve({});
    try { return Promise.resolve(h(init)); } catch (e) { return Promise.reject(e); }
  });
}

const CATALOG = {
  platform: 'darwin',
  types: [GITHUB, { ...GITHUB, type: 'gitlab', connect: { ...GITHUB.connect, cli: 'glab', host: 'gitlab.com' } }, EMAIL, CALENDAR, TELEGRAM,
    { ...TELEGRAM, type: 'slack', available: false, unavailable_reason: 'not_built' }, FEISHU, WEBSITE, COMMAND],
};
const SIGNED_IN = { type: 'github', cli: 'gh', state: 'signed_in', accounts: [{ login: 'mira', host: 'github.com', active: true }], sign_in_command: 'gh auth login', install_command: 'brew install gh' };
const SIGNED_OUT = { ...SIGNED_IN, type: 'gitlab', cli: 'glab', state: 'signed_out', accounts: [] };
const PROJECTS = [{ project_id: 'p1', name: 'client-portal', workspace: '/w' } as Project];

async function renderPanel(sources: ReturnType<typeof summary>[], extra: Record<string, Handler> = {}) {
  setApi({
    'GET /api/v2/sources/catalog': () => CATALOG,
    'GET /api/v2/sources': () => ({ sources, waiting: 0 }),
    'GET /api/v2/sources/accounts?type=github': () => SIGNED_IN,
    'GET /api/v2/sources/accounts?type=gitlab': () => SIGNED_OUT,
    ...extra,
  });
  await act(async () => { await refreshSources(); });
  const onOpenSession = vi.fn();
  const onClose = vi.fn();
  await act(async () => {
    render(<SourcesPanel phone={false} projects={PROJECTS} focus={null} onClose={onClose} onOpenSession={onOpenSession} />);
  });
  return { onOpenSession, onClose };
}

beforeEach(() => { apiMock.mockReset(); calls.length = 0; __resetSources(); });
afterEach(() => cleanup());

describe('the guide (nothing connected)', () => {
  it('three beats, then what starts with nothing filled in: a signed-in CLI and Calendar; not a signed-out one', async () => {
    await renderPanel([]);
    const guide = await screen.findByTestId('src-guide');
    expect(guide).toHaveTextContent('Something new in a tool');
    expect(guide).toHaveTextContent('It becomes a Workbench task');
    await waitFor(() => expect(within(guide).getAllByTestId('src-kind-row').map((r) => r.dataset.type)).toEqual(['github', 'calendar']));
    expect(within(guide).getAllByTestId('src-kind-row')[0]).toHaveTextContent('mira');
    expect(screen.queryByTestId('src-plus')).toBeNull();
    fireEvent.click(screen.getByTestId('src-guide-more'));
    expect(screen.getByTestId('src-add')).toBeInTheDocument();
  });
});

describe('the connect list', () => {
  it('groups my accounts, my bots and the website check; a type this daemon cannot run is not listed', async () => {
    await renderPanel([summary({ id: 'a' })]);
    fireEvent.click(screen.getByTestId('src-plus'));
    const rows = screen.getAllByTestId('src-kind-row');
    expect(rows.map((r) => r.dataset.type)).toEqual(['github', 'gitlab', 'email', 'calendar', 'telegram', 'feishu', 'website', 'command']);
    expect(screen.queryByText('Coming soon')).toBeNull();
    await waitFor(() => expect(rows.find((r) => r.dataset.type === 'gitlab')).toHaveTextContent('Not signed in'));
  });
});

describe('a custom source (自定义)', () => {
  const openCustom = async () => {
    fireEvent.click(screen.getByTestId('src-plus'));
    const add = screen.getByTestId('src-add');
    const row = within(add).getAllByTestId('src-kind-row').find((r) => r.dataset.type === 'command')!;
    return { add, row };
  };

  it('is the last row, in its own group Other after the website check, named Custom with a hover hint', async () => {
    await renderPanel([summary({ id: 'a' })]);
    const { add, row } = await openCustom();
    const labels = Array.from(add.querySelectorAll('.kg')).map((x) => x.textContent);
    expect(labels).toEqual(['My accounts', 'My bots', 'Other']);
    // the group follows the website check's own card
    const cards = Array.from(add.querySelectorAll('.kc'));
    expect(cards[cards.length - 2].querySelector('[data-type="website"]')).not.toBeNull();
    expect(cards[cards.length - 1].querySelectorAll('[data-testid="src-kind-row"]')).toHaveLength(1);
    expect(cards[cards.length - 1]).toContainElement(row);
    expect(row).toHaveTextContent('Custom');
    expect(row.querySelector('.src-hint')).toHaveAttribute('aria-label', 'When something happens, an agent acts on it\nA script does the checking, no model is called');
  });

  it('opens a pane holding only the agent prompt, open, with four examples; no form, no divider, no add button', async () => {
    await renderPanel([summary({ id: 'a' })]);
    const { row } = await openCustom();
    fireEvent.click(row);
    const pane = screen.getByTestId('src-custom');
    expect(within(pane).getByTestId('src-title')).toHaveTextContent('Custom');
    expect(within(pane).getByTestId('src-agent-prompt').textContent).toBe(COMMAND.agent_prompt!.en);
    expect(within(pane).queryByTestId('src-fields')).toBeNull();
    expect(within(pane).queryByTestId('src-submit')).toBeNull();
    expect(within(pane).queryByText('or fill it in')).toBeNull();
    expect(pane.querySelector('input')).toBeNull();
    const egs = within(pane).getByTestId('src-custom-egs');
    expect(egs.querySelector('.kg')).toHaveTextContent('For example');
    expect(Array.from(egs.querySelectorAll('.ceg')).map((x) => x.textContent)).toEqual([
      'When Claude Code ships a release, write me a brief of what changed',
      "When a competitor's pricing page changes, tell me what changed",
      'When someone mentions my product on Hacker News, draft a reply',
      'When my app gets a new review, list what needs fixing',
    ]);
    // the examples are not part of the prompt
    expect(within(pane).getByTestId('src-agent-prompt').textContent).not.toContain('Hacker News');
    // View / Hide still works
    fireEvent.click(within(pane).getByTestId('src-agent-peek'));
    expect(within(pane).queryByTestId('src-agent-prompt')).toBeNull();
    fireEvent.click(within(pane).getByTestId('src-agent-peek'));
    expect(within(pane).getByTestId('src-agent-prompt')).toBeInTheDocument();
    // back returns to the connect list
    fireEvent.click(within(pane).getByTestId('src-back'));
    expect(screen.getByTestId('src-add')).toBeInTheDocument();
  });

  it('Copy prompt puts the exact prompt on the clipboard; without a clipboard there is no Copy', async () => {
    const writeText = vi.fn(() => Promise.resolve());
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });
    try {
      await renderPanel([summary({ id: 'a' })]);
      fireEvent.click((await openCustom()).row);
      await act(async () => { fireEvent.click(screen.getByTestId('src-agent-copy')); });
      expect(writeText).toHaveBeenCalledWith(COMMAND.agent_prompt!.en);
      expect(screen.getByTestId('src-agent-copy')).toHaveTextContent('Copied');
    } finally {
      Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true });
    }
    cleanup();
    await renderPanel([summary({ id: 'a' })]);
    fireEvent.click((await openCustom()).row);
    expect(screen.getByTestId('src-agent-prompt')).toBeInTheDocument();
    expect(screen.queryByTestId('src-agent-copy')).toBeNull();
  });

  it('in Chinese: 其他 / 自定义, the zh prompt and the zh examples', async () => {
    window.localStorage.setItem('orbital.locale', 'zh');
    try {
      const { LocaleProvider } = await import('../../i18n/LocaleContext');
      setApi({
        'GET /api/v2/sources/catalog': () => CATALOG,
        'GET /api/v2/sources': () => ({ sources: [summary({ id: 'a' })], waiting: 0 }),
      });
      await act(async () => { await refreshSources(); });
      await act(async () => {
        render(<LocaleProvider><SourcesPanel phone focus={null} projects={PROJECTS} onClose={vi.fn()} onOpenSession={vi.fn()} /></LocaleProvider>);
      });
      const { add, row } = await openCustom();
      expect(Array.from(add.querySelectorAll('.kg')).map((x) => x.textContent)).toContain('其他');
      expect(row).toHaveTextContent('自定义');
      expect(row.querySelector('.src-hint')).toHaveAttribute('aria-label', '某件事发生时，让 Agent 去做一件事\n检查由脚本完成，不调用模型');
      fireEvent.click(row);
      const pane = screen.getByTestId('src-custom');
      expect(within(pane).getByTestId('src-title')).toHaveTextContent('自定义');
      expect(within(pane).getByTestId('src-agent-prompt').textContent).toBe(COMMAND.agent_prompt!.zh);
      const egs = within(pane).getByTestId('src-custom-egs');
      expect(egs.querySelector('.kg')).toHaveTextContent('例如');
      expect(Array.from(egs.querySelectorAll('.ceg')).map((x) => x.textContent)).toEqual([
        '当 Claude Code 发新版本时，帮我写一份更新简报',
        '当竞品的定价页有改动时，告诉我改了什么',
        '当 Hacker News 上有人提到我的产品时，帮我起草回复',
        '当我的 App 收到新评论时，整理出要修的问题',
      ]);
    } finally {
      window.localStorage.removeItem('orbital.locale');
    }
  });
});

describe('a connect form', () => {
  it('Calendar without full access says where to set Orbital to Full Access, with the settings button (en + zh)', async () => {
    const refuse = { 'POST /api/v2/sources': () => { throw new ApiError(400, JSON.stringify({ code: 'verify_failed', field: null, reason: 'permission', message: 'x' })); } };
    const open = async () => {
      fireEvent.click(screen.getByTestId('src-plus'));
      // the calendar list is read first (the mock answers with none)
      await act(async () => { fireEvent.click(screen.getAllByTestId('src-kind-row').find((r) => r.dataset.type === 'calendar')!); });
      const form = screen.getByTestId('src-connect');
      await act(async () => { fireEvent.click(within(form).getByTestId('src-submit')); });
      return form;
    };
    await renderPanel([summary({ id: 'a' })], refuse);
    let form = await open();
    expect(within(form).getByTestId('src-form-error')).toHaveTextContent('In System Settings › Privacy & Security › Calendars, set Orbital to Full Access');
    expect(within(form).getByTestId('src-form-settings')).toBeInTheDocument();
    cleanup();
    window.localStorage.setItem('orbital.locale', 'zh');
    try {
      const { LocaleProvider } = await import('../../i18n/LocaleContext');
      setApi({
        'GET /api/v2/sources/catalog': () => CATALOG,
        'GET /api/v2/sources': () => ({ sources: [summary({ id: 'a' })], waiting: 0 }),
        'GET /api/v2/sources/accounts?type=github': () => SIGNED_IN,
        'GET /api/v2/sources/accounts?type=gitlab': () => SIGNED_OUT,
        ...refuse,
      });
      await act(async () => { await refreshSources(); });
      await act(async () => {
        render(<LocaleProvider><SourcesPanel phone={false} projects={PROJECTS} focus={null} onClose={vi.fn()} onOpenSession={vi.fn()} /></LocaleProvider>);
      });
      form = await open();
      // 日历 is the settings pane's name here: its spacing stays
      expect(within(form).getByTestId('src-form-error').firstChild?.textContent).toBe('在系统设置 › 隐私与安全性 › 日历 中，把 Orbital 设为“完全访问”');
    } finally {
      window.localStorage.removeItem('orbital.locale');
    }
  });

  const CALS = { items: [
    { value: 'ic-home', label: 'Home', group: 'iCloud' },
    { value: 'ex-team', label: 'Team', group: 'Exchange' },
    { value: 'ic-kids', label: 'Kids', group: 'iCloud' },
  ] };
  const openCalendar = async () => {
    fireEvent.click(screen.getByTestId('src-plus'));
    await act(async () => { fireEvent.click(screen.getAllByTestId('src-kind-row').find((r) => r.dataset.type === 'calendar')!); });
    return screen.getByTestId('src-connect');
  };

  it('Calendar lists the calendars by account, all ticked; all ticked connects with calendars: null', async () => {
    const created = detail({ id: 'src_c', type: 'calendar', label: null, kinds: { before: { minutes: 30 } } });
    await renderPanel([summary({ id: 'a' })], {
      'POST /api/v2/sources/choices': () => CALS,
      'POST /api/v2/sources': () => created,
      'GET /api/v2/sources/src_c': () => created,
    });
    const form = await openCalendar();
    expect(calls.find((c) => c.key === 'POST /api/v2/sources/choices')!.body).toMatchObject({ type: 'calendar', list: 'calendars' });
    const groups = within(form).getAllByTestId('src-pick-group');
    expect(groups.map((g) => g.textContent)).toEqual(['iCloudHomeKids', 'ExchangeTeam']);
    const items = within(form).getAllByTestId('src-pick-item');
    expect(items.map((i) => i.getAttribute('aria-pressed'))).toEqual(['true', 'true', 'true']);
    await act(async () => { fireEvent.click(within(form).getByTestId('src-submit')); });
    const body = calls.find((c) => c.key === 'POST /api/v2/sources')!.body as { config: Record<string, unknown> };
    expect(body.config).toEqual({ calendars: null });
  });

  it('Calendar: unticking narrows to the exact ids; none ticked cannot connect', async () => {
    await renderPanel([summary({ id: 'a' })], {
      'POST /api/v2/sources/choices': () => CALS,
      'POST /api/v2/sources': () => detail({ id: 'src_c', type: 'calendar' }),
    });
    const form = await openCalendar();
    const item = (v: string) => within(form).getAllByTestId('src-pick-item').find((i) => i.dataset.value === v)!;
    fireEvent.click(item('ic-home'));
    fireEvent.click(item('ic-kids'));
    expect(within(form).getByTestId('src-submit')).toBeEnabled();
    fireEvent.click(item('ex-team'));
    expect(within(form).getByTestId('src-submit')).toBeDisabled();
    fireEvent.click(item('ic-kids'));
    await act(async () => { fireEvent.click(within(form).getByTestId('src-submit')); });
    expect((calls.find((c) => c.key === 'POST /api/v2/sources')!.body as { config: unknown }).config).toEqual({ calendars: ['ic-kids'] });
  });

  it('Calendar: a list it cannot read shows the Full Access line, and connect still asks', async () => {
    const refuse = () => { throw new ApiError(400, JSON.stringify({ code: 'verify_failed', field: null, reason: 'permission', message: 'x' })); };
    await renderPanel([summary({ id: 'a' })], { 'POST /api/v2/sources/choices': refuse, 'POST /api/v2/sources': refuse });
    const form = await openCalendar();
    expect(within(form).queryByTestId('src-pick-item')).toBeNull();
    expect(within(form).getByTestId('src-form-error')).toHaveTextContent('set Orbital to Full Access');
    expect(within(form).getByTestId('src-form-settings')).toBeInTheDocument();
    expect(within(form).getByTestId('src-submit')).toBeEnabled();
    await act(async () => { fireEvent.click(within(form).getByTestId('src-submit')); });
    expect((calls.find((c) => c.key === 'POST /api/v2/sources')!.body as { config: unknown }).config).toEqual({ calendars: null });
  });

  it('Calendar detail: the same list; a narrowed one is a list, all re-ticked is null, the last stays', async () => {
    let d = detail({ id: 'c', type: 'calendar', label: null, account: null, kinds: { before: { minutes: 30 } }, config: {} });
    await renderPanel([d], {
      'GET /api/v2/sources/c': () => d,
      'POST /api/v2/sources/choices': () => CALS,
      'PATCH /api/v2/sources/c': (init) => {
        const cfg = JSON.parse(init!.body!).config as Record<string, unknown>;
        const config = { ...d.config, ...cfg };
        if (cfg.calendars === null) delete config.calendars;
        d = { ...d, config };
        return d;
      },
    });
    await act(async () => { fireEvent.click(screen.getByTestId('src-row')); });
    const det = await screen.findByTestId('src-detail');
    await waitFor(() => expect(within(det).getAllByTestId('src-pick-item')).toHaveLength(3));
    expect(calls.find((c) => c.key === 'POST /api/v2/sources/choices')!.body).toMatchObject({ source_id: 'c', list: 'calendars' });
    const item = (v: string) => within(screen.getByTestId('src-detail')).getAllByTestId('src-pick-item').find((i) => i.dataset.value === v)!;
    expect(item('ex-team')).toHaveAttribute('aria-pressed', 'true'); // no key: every one ticked
    await act(async () => { fireEvent.click(item('ex-team')); });
    const patches = () => calls.filter((c) => c.key === 'PATCH /api/v2/sources/c').map((c) => c.body);
    expect(patches()).toEqual([{ config: { calendars: ['ic-home', 'ic-kids'] } }]);
    expect(item('ex-team')).toHaveAttribute('aria-pressed', 'false');
    await act(async () => { fireEvent.click(item('ex-team')); });
    expect(patches()[1]).toEqual({ config: { calendars: null } });
    await act(async () => { fireEvent.click(item('ic-home')); });
    await act(async () => { fireEvent.click(item('ic-kids')); });
    await act(async () => { fireEvent.click(item('ex-team')); }); // the last one: stays
    expect(patches()).toHaveLength(4);
    expect(item('ex-team')).toHaveAttribute('aria-pressed', 'true');
  });

  it('a refused token marks its field; nothing is created; fixing it and pressing again creates the source', async () => {
    let attempt = 0;
    const created = detail({ id: 'src_t', type: 'telegram', family: 'bot', label: '@mira_bot', kinds: { dm: {}, at: {} } });
    await renderPanel([summary({ id: 'a' })], {
      'POST /api/v2/sources': () => {
        attempt += 1;
        if (attempt === 1) throw new ApiError(400, JSON.stringify({ code: 'verify_failed', field: 'token', reason: 'rejected', message: 'x' }));
        return created;
      },
    });
    fireEvent.click(screen.getByTestId('src-plus'));
    fireEvent.click(screen.getAllByTestId('src-kind-row').find((r) => r.dataset.type === 'telegram')!);
    const form = screen.getByTestId('src-connect');
    expect(within(form).getByTestId('src-agent-card')).toBeInTheDocument();
    expect(within(form).getByTestId('src-setup-link')).toHaveAttribute('href', 'https://t.me/BotFather');
    const submit = within(form).getByTestId('src-submit');
    expect(submit).toBeDisabled();
    const token = within(form).getByTestId('src-field-token');
    expect(token).toHaveAttribute('type', 'password');
    fireEvent.change(token, { target: { value: 'bad' } });
    await act(async () => { fireEvent.click(submit); });
    expect(within(form).getByTestId('src-field-error')).toHaveTextContent('Telegram rejected this token');
    expect(calls.filter((c) => c.key === 'POST /api/v2/sources')[0].body).toMatchObject({ type: 'telegram', secrets: { token: 'bad' }, kinds: { dm: {}, at: {} } });
    fireEvent.change(token, { target: { value: 'good' } });
    expect(within(form).queryByTestId('src-field-error')).toBeNull();
    await act(async () => { fireEvent.click(submit); });
    // Back on the list, the new source first.
    await waitFor(() => expect(screen.getByTestId('src-list')).toBeInTheDocument());
    expect(screen.getAllByTestId('src-row')[0]).toHaveAttribute('data-id', 'src_t');
  });

  it('a CLI form takes the active account; the website check needs only an address', async () => {
    await renderPanel([summary({ id: 'a' })], { 'POST /api/v2/sources': () => detail({ id: 'n' }) });
    fireEvent.click(screen.getByTestId('src-plus'));
    fireEvent.click(screen.getAllByTestId('src-kind-row').find((r) => r.dataset.type === 'website')!);
    const form = screen.getByTestId('src-connect');
    expect(within(form).queryByTestId('src-kinds')).toBeNull();
    expect(within(form).queryByTestId('src-agent-card')).toBeNull();
    fireEvent.change(within(form).getByTestId('src-field-url'), { target: { value: 'shop.acme.com' } });
    expect(within(form).getByTestId('src-submit')).toBeEnabled();
    fireEvent.click(within(form).getByTestId('src-back'));
    fireEvent.click(screen.getAllByTestId('src-kind-row').find((r) => r.dataset.type === 'github')!);
    await waitFor(() => expect(screen.getByTestId('src-account-row')).toHaveTextContent('mira'));
    await waitFor(() => expect(screen.getByTestId('src-submit')).toBeEnabled());
    await act(async () => { fireEvent.click(screen.getByTestId('src-submit')); });
    expect(calls.find((c) => c.key === 'POST /api/v2/sources')!.body).toMatchObject({ type: 'github', account: 'mira', kinds: { assigned: {} } });
  });
});

describe('a source', () => {
  it('history: titles open sessions, the queue is one row, held items wait for one catch-up', async () => {
    const d = detail({
      id: 'a', catch_up: { count: 1 },
      history: [
        item({ id: 'h', state: 'held', title: 'while paused', arrived_at: '2026-11-16T08:00:00Z' }),
        item({ id: 'w', state: 'waiting', title: 'next', arrived_at: '2026-11-16T07:30:00Z' }),
        item({ id: 'r', state: 'routed', title: 'done one', arrived_at: '2026-11-16T07:00:00Z', count: 3,
          updates: [{ title: 'u1', sender: null, at: '2026-11-16T07:00:00Z' }] }),
      ],
    });
    const { onOpenSession } = await renderPanel([summary({ id: 'a', catch_up: { count: 1 } })], {
      'GET /api/v2/sources/a': () => d,
      'POST /api/v2/sources/a/catch-up': () => ({ ...d, catch_up: null }),
    });
    await act(async () => { fireEvent.click(screen.getByTestId('src-row')); });
    const hist = await screen.findByTestId('src-history');
    expect(within(hist).getByTestId('src-wait')).toHaveTextContent('1 waiting');
    const routed = within(hist).getAllByTestId('src-arv').find((r) => r.dataset.id === 'r')!;
    fireEvent.click(within(routed).getByTestId('src-arv-title'));
    expect(onOpenSession).toHaveBeenCalledWith('p1', 's1');
    expect(within(routed).getByTestId('src-arv-state')).toHaveTextContent('Running');
    fireEvent.click(within(routed).getByTestId('src-arv-updates'));
    expect(routed).toHaveTextContent('u1');
    await act(async () => { fireEvent.click(within(hist).getByText('Catch up')); });
    expect(calls.some((c) => c.key === 'POST /api/v2/sources/a/catch-up')).toBe(true);
  });

  it('a failure shows only the actions the daemon offers; 再检查 runs the check', async () => {
    const failed = detail({ id: 'a', status: 'failed', failure: { code: 'repo_not_found', params: { repo: 'acme/old' }, at: null, actions: ['check_again', 'remove'] } });
    await renderPanel([failed], { 'GET /api/v2/sources/a': () => failed, 'POST /api/v2/sources/a/check': () => detail({ id: 'a' }) });
    await act(async () => { fireEvent.click(screen.getByTestId('src-row')); });
    const fail = await screen.findByTestId('src-fail');
    expect(fail).toHaveTextContent("Can't find acme/old");
    expect(within(fail).queryByTestId('src-fail-reconnect')).toBeNull();
    await act(async () => { fireEvent.click(within(fail).getByTestId('src-fail-check')); });
    await waitFor(() => expect(screen.queryByTestId('src-fail')).toBeNull());
  });

  it('the switch pauses; ⋯ → 删除 asks once, then removes and returns to the list', async () => {
    const d = detail({ id: 'a' });
    await renderPanel([d, summary({ id: 'b' })], {
      'GET /api/v2/sources/a': () => d,
      'PATCH /api/v2/sources/a': (init) => ({ ...d, ...JSON.parse(init!.body!) }),
      'DELETE /api/v2/sources/a': () => ({ status: 'deleted', id: 'a' }),
    });
    await act(async () => { fireEvent.click(screen.getAllByTestId('src-row')[0]); });
    await screen.findByTestId('src-detail');
    await act(async () => { fireEvent.click(screen.getByTestId('src-detail-switch')); });
    expect(calls.find((c) => c.key === 'PATCH /api/v2/sources/a')!.body).toEqual({ on: false });
    fireEvent.click(screen.getByTestId('src-more'));
    fireEvent.click(screen.getByTestId('src-menu-delete'));
    await act(async () => { fireEvent.click(screen.getByTestId('src-delete-yes')); });
    expect(screen.getAllByTestId('src-row').map((r) => r.dataset.id)).toEqual(['b']);
  });

  it('a source an agent registered arrives off with 新 and where it came from', async () => {
    await renderPanel([summary({
      id: 'x', type: 'command', family: 'external', name: 'HN mentions', on: false, is_new: true, label: null,
      registered_by: { by: 'agent', agent: 'claude-code', project_id: 'p1', project_name: 'client-portal', session_id: null, at: null },
    })]);
    const r = screen.getByTestId('src-row');
    expect(r).toHaveTextContent('HN mentions');
    expect(r).toHaveTextContent('client-portal');
    expect(within(r).getByTestId('src-row-new')).toHaveTextContent('New');
    expect(within(r).getByTestId('src-row-switch')).toHaveAttribute('aria-checked', 'false');
  });
});

describe('a check command: what runs stays read-only, how often it checks is editable (1217)', () => {
  const cmd = () => detail({
    id: 'c', type: 'command', family: 'external', name: 'HN', label: null, kinds: { item: {} },
    command: { run: 'python3 check.py', cwd: null, interval_s: 900 },
  });

  it('shows the interval in minutes; a new value is saved as seconds on blur, nothing else in the command', async () => {
    const d = cmd();
    await renderPanel([d], {
      'GET /api/v2/sources/c': () => d,
      'PATCH /api/v2/sources/c': (init) => {
        const b = JSON.parse(init!.body!);
        return { ...d, command: { ...d.command!, ...b.command } };
      },
    });
    await act(async () => { fireEvent.click(screen.getByTestId('src-row')); });
    const card = await screen.findByTestId('src-command');
    expect(card).toHaveTextContent('python3 check.py');
    expect(card.querySelector('code input, code textarea')).toBeNull();
    const field = within(card).getByTestId('src-interval') as HTMLInputElement;
    expect(field.value).toBe('15');
    expect(card).toHaveTextContent('Checks');
    expect(card).toHaveTextContent('every');
    expect(card).toHaveTextContent('min');
    expect(card).not.toHaveTextContent('Every');
    fireEvent.change(field, { target: { value: '30' } });
    await act(async () => { fireEvent.blur(field); });
    const patches = calls.filter((c) => c.key === 'PATCH /api/v2/sources/c');
    expect(patches.map((c) => c.body)).toEqual([{ command: { interval_s: 1800 } }]);
    await waitFor(() => expect((screen.getByTestId('src-interval') as HTMLInputElement).value).toBe('30'));
  });

  it('an empty, unchanged or non-number value saves nothing and shows the stored one again; out of range is held to a minute..a day', async () => {
    const d = cmd();
    await renderPanel([d], { 'GET /api/v2/sources/c': () => d, 'PATCH /api/v2/sources/c': () => d });
    await act(async () => { fireEvent.click(screen.getByTestId('src-row')); });
    const field = (await screen.findByTestId('src-interval')) as HTMLInputElement;
    for (const v of ['', '15', 'abc']) {
      fireEvent.change(field, { target: { value: v } });
      await act(async () => { fireEvent.blur(field); });
      expect(field.value).toBe('15');
    }
    expect(calls.some((c) => c.key === 'PATCH /api/v2/sources/c')).toBe(false);
    fireEvent.change(field, { target: { value: '0' } });
    await act(async () => { fireEvent.blur(field); });
    expect(calls.filter((c) => c.key === 'PATCH /api/v2/sources/c').pop()!.body).toEqual({ command: { interval_s: 60 } });
  });

  it('an off source that is not new reads as off from its row: greyed, its switch off', async () => {
    await renderPanel([summary({ id: 'off', on: false, is_new: false }), summary({ id: 'on' })]);
    const [off, on] = screen.getAllByTestId('src-row');
    expect(off.className).toContain('is-off');
    expect(within(off).getByTestId('src-row-switch')).toHaveAttribute('aria-checked', 'false');
    expect(within(off).queryByTestId('src-row-new')).toBeNull();
    expect(on.className).not.toContain('is-off');
    expect(within(on).getByTestId('src-row-switch')).toHaveAttribute('aria-checked', 'true');
  });
});

describe('new sources waiting to be switched on (1217)', () => {
  const fresh = (id: string, name: string) => summary({ id, type: 'command', family: 'external', name, on: false, is_new: true, label: null });

  it('listed first; with two or more, one Turn on all sends the row switch\'s PATCH per source; rows stay in place once on', async () => {
    const list = [summary({ id: 'a' }), fresh('n1', 'HN'), fresh('n2', 'Pricing')];
    await renderPanel(list, {
      'PATCH /api/v2/sources/n1': () => detail({ ...list[1], on: true, is_new: false }),
      'PATCH /api/v2/sources/n2': () => detail({ ...list[2], on: true, is_new: false }),
    });
    expect(screen.getAllByTestId('src-row').map((r) => r.dataset.id)).toEqual(['n1', 'n2', 'a']);
    await act(async () => { fireEvent.click(screen.getByTestId('src-turn-on-all')); });
    expect(calls.filter((c) => c.key.startsWith('PATCH')).map((c) => [c.key, c.body])).toEqual([
      ['PATCH /api/v2/sources/n1', { on: true }], ['PATCH /api/v2/sources/n2', { on: true }],
    ]);
    await waitFor(() => expect(screen.queryByTestId('src-turn-on-all')).toBeNull());
    expect(screen.getAllByTestId('src-row').map((r) => r.dataset.id)).toEqual(['n1', 'n2', 'a']);
    expect(within(screen.getAllByTestId('src-row')[0]).getByTestId('src-row-switch')).toHaveAttribute('aria-checked', 'true');
  });

  it('a source that fails to turn on is named in the toast; the others still turn on', async () => {
    const list = [fresh('n1', 'HN'), fresh('n2', 'Pricing')];
    await renderPanel(list, {
      'PATCH /api/v2/sources/n1': () => detail({ ...list[0], on: true, is_new: false }),
      'PATCH /api/v2/sources/n2': () => { throw new ApiError(403, 'origin_refused'); },
    });
    await act(async () => { fireEvent.click(screen.getByTestId('src-turn-on-all')); });
    expect(await screen.findByRole('status')).toHaveTextContent("Couldn't turn on: Pricing");
  });

  it('a single new source: no Turn on all (its own switch is there)', async () => {
    await renderPanel([summary({ id: 'a' }), fresh('n1', 'HN')]);
    expect(screen.queryByTestId('src-turn-on-all')).toBeNull();
    expect(screen.getAllByTestId('src-row').map((r) => r.dataset.id)).toEqual(['n1', 'a']);
  });
});

describe('focus from the Workbench stage (1217)', () => {
  it('a source focus opens its detail; a list focus opens the list', async () => {
    const d = detail({ id: 'a' });
    setApi({
      'GET /api/v2/sources/catalog': () => CATALOG,
      'GET /api/v2/sources': () => ({ sources: [d], waiting: 0 }),
      'GET /api/v2/sources/a': () => d,
    });
    await act(async () => { await refreshSources(); });
    const props = { phone: false, projects: PROJECTS, onClose: vi.fn(), onOpenSession: vi.fn() };
    const { rerender } = render(<SourcesPanel {...props} focus={{ sourceId: 'a', arrivalId: null, nonce: 1 }} />);
    await screen.findByTestId('src-detail');
    rerender(<SourcesPanel {...props} focus={{ list: true, nonce: 2 }} />);
    await waitFor(() => expect(screen.getByTestId('src-panel')).toHaveAttribute('data-view', 'list'));
    expect(screen.getByTestId('src-list')).toBeInTheDocument();
  });
});
