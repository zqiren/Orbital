// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * Spec 154 — the Workbench as home: composer on top, two groups (等你 then
 * 进行中) with one summary line, cards that open, confirm and take a reply,
 * and the send flow (route on 自动 → mint → the chat's own inject). The api
 * client is mocked; the feed store is the real module store.
 */

import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const apiMock = vi.hoisted(() => vi.fn());
vi.mock('../config', () => ({ api: apiMock, isRemotePhone: false, BASE_URL: '' }));

// The reading pane embeds the real ChatView and FilePreview; here they are
// stubs (the daemon smoke drives the real ones). The ChatView stub opens a
// document through the pane's OpenPathContext and reports a send.
const chatView = vi.hoisted(() => ({ last: null as Record<string, unknown> | null, mounts: 0 }));
vi.mock('./ChatView', async () => {
  const React = await import('react');
  const { OpenPathContext } = await import('./filePreviewContext');
  function ChatViewStub(props: Record<string, unknown>) {
    React.useEffect(() => { chatView.mounts += 1; }, []);
    chatView.last = props;
    const open = React.useContext(OpenPathContext);
    return (
      <div data-testid="chatview-stub" data-session={String(props.sessionId)}>
        <button type="button" data-testid="stub-open-doc" onClick={() => open?.('docs/a.md')}>doc</button>
        <button type="button" data-testid="stub-send" onClick={() => (props.onUserSend as (() => void) | undefined)?.()}>send</button>
        <button type="button" data-testid="stub-send-moved" onClick={() => (props.onUserSend as ((r: unknown) => void) | undefined)?.({ status: 'started', project_id: 'proj-b' })}>send moved</button>
        <button type="button" data-testid="stub-send-recorded" onClick={() => (props.onUserSend as ((r: unknown) => void) | undefined)?.({ status: 'recorded', session_id: String(props.sessionId) })}>send recorded</button>
      </div>
    );
  }
  return { default: ChatViewStub };
});
vi.mock('./FilePreview', () => ({
  default: (props: { selectedPath: string | null; panelHeader?: { onBack: () => void; backLabel?: string }; headerExtras?: unknown }) => (
    <div data-testid="file-preview-stub">
      <button type="button" data-testid="stub-doc-back" aria-label={props.panelHeader?.backLabel} onClick={props.panelHeader?.onBack}>back</button>
      <span>{props.selectedPath}</span>
      {props.headerExtras as never}
    </div>
  ),
}));

const uploadMock = vi.hoisted(() => vi.fn());
vi.mock('../lib/attachment-upload', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/attachment-upload')>();
  return { ...actual, uploadFile: uploadMock };
});

import WorkbenchPage from './WorkbenchPage';
import { __resetWorkbenchFeed, refreshFeed } from '../hooks/useWorkbenchFeed';
import { __resetSources } from './sources/sourcesStore';
import { __resetCheckedMarks } from '../hooks/useSeenReplies';
import { getWindowCovered } from '../hooks/useWindowCover';
import { DRAFT_KEY } from './workbench/sendTask';
import { __resetAgentAvailability, setAgentAvailability } from '../hooks/useAgentAvailability';
import type { Project, WorkbenchFeedRow } from '../types';

const NOW = Date.now();
const iso = (minsAgo: number) => new Date(NOW - minsAgo * 60_000).toISOString();

const PROJECTS: Project[] = [
  { project_id: 'proj-a', name: 'Marketing', workspace: '/ws/a' } as Project,
  { project_id: 'proj-b', name: 'Ops', workspace: '/ws/b' } as Project,
  { project_id: 'proj-x', name: 'Private', workspace: '/ws/x', workbench_exclude_global: true } as Project,
];
const AGENTS = [{ slug: 'codex', name: 'Codex' }, { slug: 'claude-code', name: 'Claude Code' }];

function row(over: Partial<WorkbenchFeedRow>): WorkbenchFeedRow {
  return {
    project_id: 'proj-a', session_id: 's1', session_uuid: 's1', name: 'Fix the cwd', agent: null,
    status: 'idle', worker_running: false, last_user_at: iso(30), last_reply_at: iso(20),
    checked_reply_at: null, ask: null, result_line: null, stop: null, ...over,
  };
}

const FEED: WorkbenchFeedRow[] = [
  row({ session_id: 'done', session_uuid: 'done', name: 'Hero copy', agent: 'codex', result_line: 'Changed 3 places' }),
  row({ session_id: 'asked', session_uuid: 'asked', name: 'Sync OSS', ask: { id: 'a1b2c3', text: 'Sync the notes too?', due: null, created: '2026-11-04', overdue: false, options: [], detail: '' }, last_reply_at: iso(5) }),
  row({ session_id: 'limit', session_uuid: 'limit', name: 'Windows smoke', agent: 'codex', stop: { cause: 'usage_limit', resets_at: null }, last_user_at: iso(125), last_reply_at: iso(120) }),
  row({ project_id: 'proj-b', session_id: 'run', session_uuid: 'run', name: 'Weekly report', status: 'running', last_reply_at: null, last_user_at: iso(1) }),
  row({ project_id: 'proj-b', session_id: 'appr', session_uuid: 'appr', name: 'Deploy', status: 'pending_approval', last_reply_at: null }),
  row({ session_id: null, session_uuid: null, name: null, last_user_at: null, last_reply_at: null, ask: { id: 'e5e5e5', text: 'Renew the domain', due: '2026-11-02', created: '2026-11-01', overdue: true, options: [], detail: '' } }),
];

let routes: Record<string, (init?: { method?: string; body?: string }) => unknown>;

function setApi(map: typeof routes) {
  routes = map;
  apiMock.mockImplementation((path: string, init?: { method?: string; body?: string }) => {
    const key = `${init?.method ?? 'GET'} ${path}`;
    const handler = routes[key];
    if (!handler) return Promise.resolve({});
    try {
      return Promise.resolve(handler(init));
    } catch (e) {
      return Promise.reject(e);
    }
  });
}

async function renderPage(feed: WorkbenchFeedRow[] = FEED, extra: typeof routes = {}, phone = false) {
  setApi({ 'GET /api/v2/workbench/feed': () => ({ rows: feed, window_days: 14 }), ...extra });
  await act(async () => { await refreshFeed(); });
  const setRoute = vi.fn();
  render(<WorkbenchPage setRoute={setRoute} projects={PROJECTS} agents={AGENTS} phone={phone} />);
  return { setRoute };
}

function cards() {
  return screen.queryAllByTestId('wb-card');
}

function cardWith(text: string) {
  const el = cards().find((c) => c.textContent?.includes(text));
  if (!el) throw new Error(`no card with ${text}`);
  return el;
}

afterEach(cleanup);
beforeEach(() => {
  apiMock.mockReset();
  __resetWorkbenchFeed();
  __resetCheckedMarks();
  localStorage.clear();
  __resetSources();
});

describe('Workbench — list', () => {
  it('one list by recency, whatever the group, with one summary line and no headers', async () => {
    await renderPage();
    expect(screen.getByTestId('workbench-summary')).toHaveTextContent('5 waiting on you · 1 running');
    const order = cards().map((c) => c.getAttribute('data-dot'));
    // Newest first, whatever the dot (2026-11-05): the run started a minute
    // ago, the 5-minute-old ask, the 20-minute reply, the 2-hour stop, the
    // overdue ask from Nov 1; the approval (no time) last. Spec 222: the
    // stop the user must fix is amber 'fail'; asks and approvals 'need'.
    expect(order).toEqual(['run', 'need', 'new', 'fail', 'need', 'need']);
    expect(cards()[0]).toHaveTextContent('Weekly report');
    expect(cards()[1]).toHaveTextContent('Sync the notes too?');
    expect(cards()[4]).toHaveTextContent('Renew the domain');
  });

  it('a task just sent is the first card, above every 等你 card', async () => {
    await renderPage(FEED, {
      'POST /api/v2/workbench/route': () => new Promise(() => {}), // still routing
    });
    fireEvent.change(screen.getByTestId('wb-composer-input'), { target: { value: 'Brand new task' } });
    fireEvent.click(screen.getByTestId('wb-composer-send'));
    expect(cards()[0]).toHaveTextContent('Brand new task');
    // Still routing (spec 180): the project's place reads 自动.
    expect(within(cards()[0]).getByTestId('wb-card-project')).toHaveTextContent('Auto');
  });

  it('desktop: the headline heads the composer, the cards follow straight under it (batch 1123)', async () => {
    await renderPage();
    const greeting = screen.getByTestId('workbench-greeting');
    expect(greeting.textContent).toBe('What are we doing today?');
    const kids = [...greeting.parentElement!.children].map((el) => el.getAttribute('data-testid') ?? el.className);
    expect(kids[0]).toBe('workbench-greeting');
    // The head of the list (summary + 任务来源), then the cards.
    expect(kids.indexOf('workbench-cards')).toBe(kids.indexOf('workbench-bar') + 1);
    expect(within(screen.getByTestId('workbench-bar')).getByTestId('workbench-summary')).toBeInTheDocument();
    expect(screen.queryByTestId('workbench-mark')).toBeNull();
  });

  it('the empty page shows the same greeting above the composer', async () => {
    await renderPage([]);
    expect(screen.getByTestId('workbench-greeting').textContent).toBeTruthy();
    expect(screen.queryAllByTestId('wb-card')).toHaveLength(0);
  });

  it('phone: no greeting and no golden spacer; the composer sits under the header', async () => {
    await renderPage(FEED, {}, true);
    expect(screen.queryByTestId('workbench-greeting')).toBeNull();
    expect(screen.getByTestId('workbench-scroller').querySelector('.wb-golden')).toBeNull();
  });

  it('a card reads logo · project · detail', async () => {
    await renderPage();
    const done = cardWith('Hero copy');
    expect(within(done).getByTestId('wb-card-meta')).toHaveTextContent('Marketing · Changed 3 places');
    expect(within(done).getByTitle('Codex')).toBeInTheDocument();
    expect(within(cardWith('Windows smoke')).getByTestId('wb-card-meta')).toHaveTextContent('Usage limit');
    expect(within(cardWith('Deploy')).getByTestId('wb-card-meta')).toHaveTextContent('Needs approval');
    // An ask: the question quoted as the title, the task in the muted line.
    const asked = cardWith('Sync the notes too?');
    expect(within(asked).getByTestId('wb-card-title')).toHaveTextContent('“Sync the notes too?”');
    expect(within(asked).getByTestId('wb-card-meta')).toHaveTextContent('Sync OSS');
  });

  it('no card has an open-session icon: ✓ is the only icon, on waiting cards only', async () => {
    await renderPage();
    expect(screen.queryAllByTestId('wb-card-open')).toHaveLength(0);
    for (const name of ['Weekly report', 'Deploy']) {
      const c = cardWith(name);
      expect(within(c).queryByTestId('wb-card-confirm')).toBeNull();
      expect(within(c).queryByTestId('wb-card-reply')).toBeNull();
      // The title, and the project name (spec 180: it opens the picker).
      expect(within(c).queryAllByRole('button').map((b) => b.getAttribute('data-testid'))).toEqual(['wb-card-title', 'wb-card-project']);
    }
    const done = cardWith('Hero copy');
    expect(within(done).getByTestId('wb-card-confirm')).toBeInTheDocument();
    expect(within(done).getByTestId('wb-card-reply')).toBeInTheDocument();
  });

  it('a finished automation run reads "<automation> · <the run\'s first line>", the logo is the agent that ran it', async () => {
    await renderPage([
      row({
        session_id: 'run1', session_uuid: 'run1', trigger_type: 'file_watch', agent: 'codex',
        name: "[Triggered by file_watch '整理收件箱']\n\nChanged files:…",
        result_line: 'PONG',
      }),
    ]);
    const c = cardWith('整理收件箱');
    expect(within(c).getByTestId('wb-card-title')).toHaveTextContent(/^整理收件箱 · PONG$/);
    // The first line is in the title, so the muted line does not repeat it.
    expect(within(c).getByTestId('wb-card-meta')).toHaveTextContent(/^Marketing$/);
    expect(within(c).getByTitle('Codex')).toBeInTheDocument();
    expect(c.getAttribute('data-dot')).toBe('new');
  });

  it('a running automation run is in 进行中 under the automation\'s name', async () => {
    await renderPage([
      row({
        session_id: 'run2', session_uuid: 'run2', trigger_type: 'schedule', status: 'running',
        name: "[Triggered by schedule 'Daily digest' (every day at 9)]…", last_reply_at: null,
      }),
    ]);
    const c = cardWith('Daily digest');
    expect(within(c).getByTestId('wb-card-title')).toHaveTextContent(/^Daily digest$/);
    expect(c.getAttribute('data-dot')).toBe('run');
    expect(screen.getByTestId('workbench-summary')).toHaveTextContent('1 running');
  });

  it('an automation run with no first line yet shows the stop in the muted line', async () => {
    await renderPage([
      row({
        session_id: 'run3', session_uuid: 'run3', trigger_type: 'schedule',
        name: "[Triggered by schedule 'Nightly build'…", stop: { cause: 'usage_limit', resets_at: null },
      }),
    ]);
    const c = cardWith('Nightly build');
    expect(within(c).getByTestId('wb-card-title')).toHaveTextContent(/^Nightly build$/);
    expect(within(c).getByTestId('wb-card-meta')).toHaveTextContent('Usage limit');
  });

  it('empty: the composer alone, with no placeholder (the headline says it)', async () => {
    await renderPage([]);
    expect(screen.queryByTestId('workbench-summary')).toBeNull();
    // 任务来源 stays: it is where tasks come from.
    expect(screen.getByTestId('workbench-sources')).toHaveTextContent('Task sources');
    expect(cards()).toHaveLength(0);
    expect(screen.getByTestId('wb-composer-input')).not.toHaveAttribute('placeholder');
  });

  it('non-empty: still no placeholder; the box keeps its accessible name', async () => {
    await renderPage();
    const input = screen.getByTestId('wb-composer-input');
    expect(input).not.toHaveAttribute('placeholder');
    expect(input).toHaveAttribute('aria-label', 'What do you want done?');
  });
});

describe('Workbench — card actions', () => {
  it('the title opens the session', async () => {
    const { setRoute } = await renderPage();
    fireEvent.click(within(cardWith('Hero copy')).getByTestId('wb-card-title'));
    expect(setRoute).toHaveBeenCalledWith({ name: 'project', projectId: 'proj-a', sessionId: 'done' });
  });

  it('✓ on a finished card checks its reply in the daemon and the card leaves', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      await renderPage();
      fireEvent.click(within(cardWith('Hero copy')).getByTestId('wb-card-confirm'));
      await act(async () => { vi.advanceTimersByTime(300); });
      const call = apiMock.mock.calls.find((c) => c[0] === '/api/v2/workbench/checked');
      expect(call).toBeTruthy();
      expect(JSON.parse(call![1].body)).toMatchObject({ project_id: 'proj-a', session_id: 'done' });
      await waitFor(() => expect(cards().some((c) => c.textContent?.includes('Hero copy'))).toBe(false));
    } finally {
      vi.useRealTimers();
    }
  });

  it('✓ on an ask closes it by:user through the exit route', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      await renderPage();
      fireEvent.click(within(cardWith('Sync the notes too?')).getByTestId('wb-card-confirm'));
      await act(async () => { vi.advanceTimersByTime(300); });
      expect(apiMock).toHaveBeenCalledWith('/api/v2/workbench/proj-a/entries/a1b2c3/exit', {
        method: 'POST', body: JSON.stringify({ kind: 'fulfilled' }),
      });
      await waitFor(() => expect(cards().some((c) => c.textContent?.includes('Sync the notes too?'))).toBe(false));
    } finally {
      vi.useRealTimers();
    }
  });

  it('a reply to an ask goes into that session in the chat\'s exact wording', async () => {
    await renderPage();
    const asked = cardWith('Sync the notes too?');
    fireEvent.change(within(asked).getByTestId('wb-card-reply'), { target: { value: 'yes please' } });
    fireEvent.keyDown(within(asked).getByTestId('wb-card-reply'), { key: 'Enter' });
    await waitFor(() => expect(apiMock.mock.calls.some((c) => c[0] === '/api/v2/agents/proj-a/inject')).toBe(true));
    const body = JSON.parse(apiMock.mock.calls.find((c) => c[0] === '/api/v2/agents/proj-a/inject')![1].body);
    expect(body).toMatchObject({
      content: '[Answer to ask a1b2c3, already closed: "Sync the notes too?"]\nyes please',
      session_id: 'asked', ask_id: 'a1b2c3', ask_answer: 'yes please',
    });
    // 2026-11-04 (supersedes "keeps its place in 等你"): the card moves to
    // 进行中 at once.
    expect(cardWith('Sync OSS').getAttribute('data-dot')).toBe('run');
  });

  it('an ask with detail: the question is the title, the detail renders as markdown, the muted line names the session', async () => {
    const detailed = row({
      session_id: 'acct', session_uuid: 'acct', name: 'Q3 books',
      ask: { id: 'beef01', text: 'Which account first?', due: null, created: '2026-11-04', overdue: false, options: [],
        detail: 'The **Chase** statement covers `Jul–Sep`.\n\nSecond paragraph.' },
      last_reply_at: iso(2),
    });
    await renderPage([detailed, ...FEED]);
    const card = cardWith('Which account first?');
    expect(within(card).getByTestId('wb-card-title')).toHaveTextContent('“Which account first?”');
    const detail = within(card).getByTestId('wb-card-askdetail');
    expect(detail.querySelector('strong')).toHaveTextContent('Chase');
    expect(detail).toHaveTextContent('Second paragraph.');
    const meta = within(card).getByTestId('wb-card-meta');
    expect(meta).toHaveTextContent('Marketing · Q3 books');
    expect(meta.textContent).not.toContain('Chase');
  });

  it('an ask with options offers them on its card; a tap answers with that option (item 160)', async () => {
    const choice = row({
      session_id: 'venue', session_uuid: 'venue', name: 'Offsite',
      ask: { id: 'c0ffee', text: 'Which venue?', due: null, created: '2026-11-04', overdue: false, options: ['Rooftop', 'Hall'], detail: '' },
      last_reply_at: iso(2),
    });
    await renderPage([choice, ...FEED]);
    const card = cardWith('Which venue?');
    expect(within(card).getAllByTestId('wb-card-option').map((b) => b.textContent)).toEqual(['Rooftop', 'Hall']);
    expect(within(cardWith('Sync the notes too?')).queryAllByTestId('wb-card-option')).toHaveLength(0);
    fireEvent.click(within(card).getByRole('button', { name: 'Hall' }));
    await waitFor(() => expect(apiMock.mock.calls.some((c) => c[0] === '/api/v2/agents/proj-a/inject')).toBe(true));
    const body = JSON.parse(apiMock.mock.calls.find((c) => c[0] === '/api/v2/agents/proj-a/inject')![1].body);
    expect(body).toMatchObject({
      content: '[Answer to ask c0ffee, already closed: "Which venue?"]\nHall',
      session_id: 'venue', ask_id: 'c0ffee', ask_answer: 'Hall',
    });
  });

  it('spec 160 round 4: a 对 the daemon recorded (no turn) does not leave the card held in 进行中', async () => {
    const scan = row({
      session_id: 'scan', session_uuid: 'scan', name: '项目梳理',
      ask: { id: 'a1b2c3', text: '这样理解对吗？', due: null, created: '2026-11-07', overdue: false, options: ['对', '需要改'], detail: '' },
      last_reply_at: iso(2),
    });
    await renderPage([scan, ...FEED], {
      'POST /api/v2/agents/proj-a/inject': () => ({ status: 'recorded', session_id: 'scan' }),
    });
    fireEvent.click(within(cardWith('这样理解对吗？')).getByRole('button', { name: '对' }));
    await waitFor(() => expect(apiMock.mock.calls.some((c) => c[0] === '/api/v2/agents/proj-a/inject')).toBe(true));
    // The feed answers without the card (its ask closed, the user spoke last).
    routes['GET /api/v2/workbench/feed'] = () => ({ rows: FEED, window_days: 14 });
    await act(async () => { await refreshFeed(); });
    // Not drawn from a held snapshot in 进行中 either.
    expect(cards().some((c) => (c.textContent ?? '').includes('这样理解对吗'))).toBe(false);
  });

  it('spec 180: a reply delivered into the project the session just moved to: one card, released when that run ends', async () => {
    await renderPage(FEED, {
      'POST /api/v2/agents/proj-a/inject': () => ({ status: 'started', project_id: 'proj-b' }),
    });
    // The feed already lists the session in its new project.
    const movedIdle = row({ project_id: 'proj-b', session_id: 'done', session_uuid: 'done', name: 'Hero copy', agent: 'codex' });
    routes['GET /api/v2/workbench/feed'] = () => ({ rows: [movedIdle], window_days: 14 });
    const done = cardWith('Hero copy');
    fireEvent.change(within(done).getByTestId('wb-card-reply'), { target: { value: 'one more pass' } });
    fireEvent.keyDown(within(done).getByTestId('wb-card-reply'), { key: 'Enter' });
    await waitFor(() => expect(apiMock.mock.calls.some((c) => c[0] === '/api/v2/agents/proj-a/inject')).toBe(true));
    await act(async () => { await refreshFeed(); });
    // One card, not a ghost in the old project beside the real one.
    expect(cards().filter((c) => (c.textContent ?? '').includes('Hero copy'))).toHaveLength(1);
    // The run in the new project, then its end: back to 等你 (no 2-minute wait).
    const running = { ...movedIdle, status: 'running' as const, last_user_at: iso(0) };
    routes['GET /api/v2/workbench/feed'] = () => ({ rows: [running], window_days: 14 });
    await act(async () => { await refreshFeed(); });
    expect(cardWith('Hero copy').getAttribute('data-dot')).toBe('run');
    const finished = { ...movedIdle, last_user_at: iso(1), last_reply_at: new Date().toISOString() };
    routes['GET /api/v2/workbench/feed'] = () => ({ rows: [finished], window_days: 14 });
    await act(async () => { await refreshFeed(); });
    expect(cardWith('Hero copy').getAttribute('data-dot')).toBe('new');
    expect(cards().filter((c) => (c.textContent ?? '').includes('Hero copy'))).toHaveLength(1);
  });

  it('spec 169 B: a reply from the field that fails lets the card go at once (not held in 进行中)', async () => {
    await renderPage(FEED, {
      'POST /api/v2/agents/proj-a/inject': () => { throw new Error('500'); },
    });
    const done = cardWith('Hero copy');
    fireEvent.change(within(done).getByTestId('wb-card-reply'), { target: { value: 'one more pass' } });
    fireEvent.keyDown(within(done).getByTestId('wb-card-reply'), { key: 'Enter' });
    await screen.findByTestId('workbench-open-error');
    expect(cardWith('Hero copy').getAttribute('data-dot')).not.toBe('run');
  });

  it('a card answered from its field sits in 进行中 until the turn ends, then comes back to 等你 unchecked', async () => {
    await renderPage();
    const done = cardWith('Hero copy');
    fireEvent.change(within(done).getByTestId('wb-card-reply'), { target: { value: 'one more pass' } });
    fireEvent.keyDown(within(done).getByTestId('wb-card-reply'), { key: 'Enter' });
    await waitFor(() => expect(cardWith('Hero copy').getAttribute('data-dot')).toBe('run'));
    expect(screen.getByTestId('workbench-summary')).toHaveTextContent('2 running');
    // The turn runs…
    const running = row({ session_id: 'done', session_uuid: 'done', name: 'Hero copy', agent: 'codex',
      status: 'running', last_user_at: iso(0), last_reply_at: iso(20) });
    routes['GET /api/v2/workbench/feed'] = () => ({ rows: [running], window_days: 14 });
    await act(async () => { await refreshFeed(); });
    expect(cardWith('Hero copy').getAttribute('data-dot')).toBe('run');
    // …and ends with a new reply: back to 等你, blue (finished, unchecked).
    const finished = row({ session_id: 'done', session_uuid: 'done', name: 'Hero copy', agent: 'codex',
      result_line: 'Second pass done', last_user_at: iso(1), last_reply_at: new Date().toISOString() });
    routes['GET /api/v2/workbench/feed'] = () => ({ rows: [finished], window_days: 14 });
    await act(async () => { await refreshFeed(); });
    expect(cardWith('Hero copy').getAttribute('data-dot')).toBe('new');
    expect(screen.getByTestId('workbench-summary')).toHaveTextContent('1 waiting on you');
  });

  it('a session-less ask opens through the old doorway (mint + ask quoted)', async () => {
    const { setRoute } = await renderPage(FEED, {
      'POST /api/v2/agents/proj-a/new-session': () => ({ session_id: 'minted-1' }),
    });
    fireEvent.click(within(cardWith('Renew the domain')).getByTestId('wb-card-title'));
    await waitFor(() => expect(setRoute).toHaveBeenCalledWith({
      name: 'project', projectId: 'proj-a', sessionId: 'minted-1',
      askReply: { id: 'e5e5e5', text: 'Renew the domain' },
    }));
  });
});

describe('Workbench — send', () => {
  it('自动: routes, mints, injects to the minted pin; the card appears and the chips reset', async () => {
    let injected: Record<string, unknown> | null = null;
    await renderPage([], {
      'POST /api/v2/workbench/route': () => ({ project_id: 'proj-b', by: 'model' }),
      'POST /api/v2/agents/proj-b/new-session': () => ({ session_id: 'new-1', pinned_target: 'codex' }),
      'POST /api/v2/agents/proj-b/inject': (init) => { injected = JSON.parse(init!.body!); return { status: 'started' }; },
    });
    const input = screen.getByTestId('wb-composer-input');
    fireEvent.change(input, { target: { value: 'Write the weekly report' } });
    fireEvent.click(screen.getByTestId('wb-composer-send'));
    // The pending card shows at once; while Orbital picks, the project's
    // place reads 自动 (spec 180) and there is no 正在开始… yet.
    const pending = cardWith('Write the weekly report');
    expect(within(pending).getByTestId('wb-card-project')).toHaveTextContent('Auto');
    expect(pending).not.toHaveTextContent('Starting…');
    await waitFor(() => expect(injected).not.toBeNull());
    // Orbital chose the project: the session is stamped for the card's ✦.
    expect(injected).toMatchObject({ content: 'Write the weekly report', target: 'codex', session_id: 'new-1', pinned: true, routed_by: 'model' });
    expect(input).toHaveValue('');
    expect(screen.getByTestId('wb-chip-project')).toHaveTextContent('Auto');
    expect(localStorage.getItem(DRAFT_KEY)).toBeNull();
  });

  it('a picked project and Orbital skip the route and send to the manager', async () => {
    let injected: Record<string, unknown> | null = null;
    await renderPage([], {
      'POST /api/v2/agents/proj-a/new-session': () => ({ session_id: 'new-2', pinned_target: 'codex' }),
      'POST /api/v2/agents/proj-a/inject': (init) => { injected = JSON.parse(init!.body!); return { status: 'started' }; },
    });
    fireEvent.click(screen.getByTestId('wb-chip-project'));
    const pop = screen.getByTestId('wb-pop-project');
    // Excluded projects are not on the Workbench at all.
    expect(within(pop).queryByText('Private')).toBeNull();
    fireEvent.click(within(pop).getByText('Marketing'));
    fireEvent.click(screen.getByTestId('wb-chip-agent'));
    fireEvent.click(within(screen.getByTestId('wb-pop-agent')).getByText('Orbital'));
    fireEvent.change(screen.getByTestId('wb-composer-input'), { target: { value: 'hello' } });
    fireEvent.click(screen.getByTestId('wb-composer-send'));
    await waitFor(() => expect(injected).not.toBeNull());
    expect(apiMock.mock.calls.some((c) => c[0] === '/api/v2/workbench/route')).toBe(false);
    expect(injected).toMatchObject({ content: 'hello', session_id: 'new-2' });
    expect(injected).not.toHaveProperty('target');
  });

  it('the agent picker ends with a row that opens Global Settings at user memory', async () => {
    await renderPage([]);
    const seen: Array<unknown> = [];
    const onOpen = (e: Event) => seen.push((e as CustomEvent).detail);
    window.addEventListener('open-global-settings', onOpen);
    fireEvent.click(screen.getByTestId('wb-chip-agent'));
    const row = within(screen.getByTestId('wb-pop-agent')).getByTestId('wb-agent-prefs');
    expect(row).toHaveTextContent('Tell Orbital who does what');
    fireEvent.click(row);
    window.removeEventListener('open-global-settings', onOpen);
    expect(seen).toEqual([{ section: 'user-memory' }]);
    expect(screen.queryByTestId('wb-pop-agent')).toBeNull();
  });

  it('a failed mint puts the text back and shows the open error', async () => {
    await renderPage([], {
      'POST /api/v2/workbench/route': () => ({ project_id: 'proj-b', by: 'fallback' }),
      'POST /api/v2/agents/proj-b/new-session': () => { throw new Error('boom'); },
    });
    fireEvent.change(screen.getByTestId('wb-composer-input'), { target: { value: 'keep me' } });
    fireEvent.click(screen.getByTestId('wb-composer-send'));
    await waitFor(() => expect(screen.getByTestId('workbench-open-error')).toBeInTheDocument());
    await waitFor(() => expect(screen.getByTestId('wb-composer-input')).toHaveValue('keep me'));
    expect(cards()).toHaveLength(0);
  });

  it('routing failed (2026-11-07): no session, the text is back, one error line on the composer, the picker open', async () => {
    await renderPage([], {
      'POST /api/v2/workbench/route': () => ({ project_id: null, by: 'failed', reason: 'timeout', attempts: 2 }),
    });
    fireEvent.change(screen.getByTestId('wb-composer-input'), { target: { value: '记一个问题' } });
    fireEvent.click(screen.getByTestId('wb-composer-send'));
    await waitFor(() => expect(screen.getByTestId('wb-route-error')).toBeInTheDocument());
    expect(screen.getByTestId('wb-route-error')).toHaveTextContent("Couldn't pick a project. Choose one and send again.");
    await waitFor(() => expect(screen.getByTestId('wb-composer-input')).toHaveValue('记一个问题'));
    expect(screen.getByTestId('wb-pop-project')).toBeInTheDocument();
    // One error line only: not the page's open-error banner as well.
    expect(screen.queryByTestId('workbench-open-error')).toBeNull();
    expect(apiMock.mock.calls.some((c) => String(c[0]).endsWith('/new-session'))).toBe(false);
    expect(cards()).toHaveLength(0);
    // The error sits at the top of the composer box, above the text.
    const box = screen.getByTestId('wb-composer-box');
    expect(box.firstElementChild).toBe(screen.getByTestId('wb-route-error'));
  });

  it('routing failed: picking a project clears the error, and that send goes to the pick', async () => {
    let injected: Record<string, unknown> | null = null;
    await renderPage([], {
      'POST /api/v2/workbench/route': () => ({ project_id: null, by: 'failed', reason: 'call_failed', attempts: 2 }),
      'POST /api/v2/agents/proj-a/new-session': () => ({ session_id: 'new-7', pinned_target: null }),
      'POST /api/v2/agents/proj-a/inject': (init) => { injected = JSON.parse(init!.body!); return { status: 'started' }; },
    });
    fireEvent.change(screen.getByTestId('wb-composer-input'), { target: { value: 'file this' } });
    fireEvent.click(screen.getByTestId('wb-composer-send'));
    await waitFor(() => expect(screen.getByTestId('wb-pop-project')).toBeInTheDocument());
    fireEvent.click(within(screen.getByTestId('wb-pop-project')).getByText('Marketing'));
    expect(screen.queryByTestId('wb-route-error')).toBeNull();
    fireEvent.click(screen.getByTestId('wb-composer-send'));
    await waitFor(() => expect(injected).not.toBeNull());
    expect(injected).toMatchObject({ content: 'file this', session_id: 'new-7' });
  });

  it('routing failed: the next send clears the error', async () => {
    let calls = 0;
    await renderPage([], {
      'POST /api/v2/workbench/route': () => {
        calls += 1;
        return calls === 1
          ? { project_id: null, by: 'failed', reason: 'timeout', attempts: 2 }
          : new Promise(() => {}); // the second send is still routing
      },
    });
    fireEvent.change(screen.getByTestId('wb-composer-input'), { target: { value: 'again' } });
    fireEvent.click(screen.getByTestId('wb-composer-send'));
    await waitFor(() => expect(screen.getByTestId('wb-route-error')).toBeInTheDocument());
    await waitFor(() => expect(screen.getByTestId('wb-composer-input')).toHaveValue('again'));
    fireEvent.keyDown(window, { key: 'Escape' });
    fireEvent.click(screen.getByTestId('wb-composer-send'));
    expect(screen.queryByTestId('wb-route-error')).toBeNull();
  });

  it('routing failed: staged attachments stay in the composer and nothing uploaded', async () => {
    uploadMock.mockReset();
    await renderPage([], {
      'POST /api/v2/workbench/route': () => ({ project_id: null, by: 'failed', reason: 'timeout', attempts: 1 }),
    });
    fireEvent.change(screen.getByTestId('wb-attach-input'), {
      target: { files: [new File(['hi'], 'spec.txt', { type: 'text/plain' })] },
    });
    fireEvent.change(screen.getByTestId('wb-composer-input'), { target: { value: 'with a file' } });
    fireEvent.click(screen.getByTestId('wb-composer-send'));
    await waitFor(() => expect(screen.getByTestId('wb-route-error')).toBeInTheDocument());
    expect(within(screen.getByTestId('wb-chip-strip')).getByText('spec.txt')).toBeInTheDocument();
    expect(uploadMock).not.toHaveBeenCalled();
  });

  it('an unsent draft from the last page load comes back into the composer', async () => {
    localStorage.setItem(DRAFT_KEY, JSON.stringify({ text: 'half sent', nonce: 'n', project_id: null, session_id: null }));
    await renderPage([]);
    await waitFor(() => expect(screen.getByTestId('wb-composer-input')).toHaveValue('half sent'));
  });

  it('a draft whose session exists is dropped (the text is already there)', async () => {
    localStorage.setItem(DRAFT_KEY, JSON.stringify({ text: 'sent', nonce: 'n', project_id: 'proj-a', session_id: 's9' }));
    await renderPage([], {
      'GET /api/v2/projects/proj-a/sessions': () => ({ sessions: [{ session_id: 's9', session_uuid: 's9' }] }),
    });
    await waitFor(() => expect(localStorage.getItem(DRAFT_KEY)).toBeNull());
    expect(screen.getByTestId('wb-composer-input')).toHaveValue('');
  });
});

// "0 s ago" must not sit on a card for half a minute: under a minute the
// card's relative time refreshes at least every 10 s.
describe('Workbench — attachments (stage in the composer, upload at send)', () => {
  function stage(...names: string[]) {
    const files = names.map((n) => new File(['hello'], n, { type: 'text/plain' }));
    fireEvent.change(screen.getByTestId('wb-attach-input'), { target: { files } });
  }

  beforeEach(() => {
    uploadMock.mockReset();
    uploadMock.mockImplementation(async ({ file }: { file: File }) => ({ path: `uploads/${file.name}`, size: file.size }));
  });

  it('a picked file is a chip and nothing uploads before the send', async () => {
    await renderPage([]);
    expect(screen.getByTestId('wb-attach')).toHaveAccessibleName('Attach files');
    stage('notes.txt');
    expect(within(screen.getByTestId('wb-chip-strip')).getByText('notes.txt')).toBeInTheDocument();
    await new Promise((r) => setTimeout(r, 5));
    expect(uploadMock).not.toHaveBeenCalled();
    // Attachment-only is sendable, as in the chat.
    expect(screen.getByTestId('wb-composer-send')).toBeEnabled();
  });

  it('自动: the route sees the filenames, the files upload into the routed project, the inject carries them', async () => {
    let routed: Record<string, unknown> | null = null;
    let injected: Record<string, unknown> | null = null;
    const order: string[] = [];
    uploadMock.mockImplementation(async ({ file, projectId }: { file: File; projectId: string }) => {
      order.push(`upload ${projectId}`);
      return { path: `uploads/${file.name}`, size: file.size };
    });
    await renderPage([], {
      'POST /api/v2/workbench/route': (init) => { order.push('route'); routed = JSON.parse(init!.body!); return { project_id: 'proj-b', by: 'model' }; },
      'POST /api/v2/agents/proj-b/new-session': () => { order.push('mint'); return { session_id: 'new-9', pinned_target: null }; },
      'POST /api/v2/agents/proj-b/inject': (init) => { order.push('inject'); injected = JSON.parse(init!.body!); return { status: 'started' }; },
    });
    stage('a.txt', 'b.txt');
    fireEvent.change(screen.getByTestId('wb-composer-input'), { target: { value: 'Summarise these' } });
    fireEvent.click(screen.getByTestId('wb-composer-send'));
    expect(within(cardWith('Summarise these')).getByTestId('wb-card-project')).toHaveTextContent('Auto');
    await waitFor(() => expect(injected).not.toBeNull());
    expect(routed).toEqual({ text: 'Summarise these\n\n<attached_files>\n- a.txt\n- b.txt\n</attached_files>' });
    expect(order).toEqual(['route', 'upload proj-b', 'upload proj-b', 'mint', 'inject']);
    // The daemon writes the <attached_files> prefix from the payload, as for the chat.
    expect(injected).toMatchObject({
      content: 'Summarise these',
      session_id: 'new-9',
      attachments: [
        { path: 'uploads/a.txt', mime: 'text/plain', size: 5 },
        { path: 'uploads/b.txt', mime: 'text/plain', size: 5 },
      ],
    });
    await waitFor(() => expect(screen.queryByTestId('wb-chip-strip')).toBeNull());
  });

  it('a picked project still uploads at send, into that project', async () => {
    let injected: Record<string, unknown> | null = null;
    await renderPage([], {
      'POST /api/v2/agents/proj-a/new-session': () => ({ session_id: 'new-3', pinned_target: null }),
      'POST /api/v2/agents/proj-a/inject': (init) => { injected = JSON.parse(init!.body!); return { status: 'started' }; },
    });
    fireEvent.click(screen.getByTestId('wb-chip-project'));
    fireEvent.click(within(screen.getByTestId('wb-pop-project')).getByText('Marketing'));
    stage('only.txt');
    fireEvent.click(screen.getByTestId('wb-composer-send'));
    await waitFor(() => expect(injected).not.toBeNull());
    expect(uploadMock.mock.calls[0][0].projectId).toBe('proj-a');
    expect(apiMock.mock.calls.some((c) => c[0] === '/api/v2/workbench/route')).toBe(false);
    // Attachment-only: empty text, the files carry the task.
    expect(injected).toMatchObject({ content: '', attachments: [{ path: 'uploads/only.txt' }] });
  });

  it('desktop app: the attach button picks by local path, nothing uploads, the inject carries the path (no size cap)', async () => {
    const big = 50 * 1024 * 1024;
    const pick = vi.fn(async () => [
      { path: '/Users/me/Downloads/report.pdf', name: 'report.pdf', size: big, mime: 'application/pdf' },
    ]);
    (window as unknown as { pywebview: unknown }).pywebview = { api: { pick_folder: vi.fn(), pick_files: pick } };
    try {
      let injected: Record<string, unknown> | null = null;
      await renderPage([], {
        'POST /api/v2/workbench/route': () => ({ project_id: 'proj-b', by: 'model' }),
        'POST /api/v2/agents/proj-b/new-session': () => ({ session_id: 'new-7', pinned_target: null }),
        'POST /api/v2/agents/proj-b/inject': (init) => { injected = JSON.parse(init!.body!); return { status: 'started' }; },
      });
      fireEvent.click(screen.getByTestId('wb-attach'));
      await waitFor(() => expect(screen.getByTestId('wb-chip-strip')).toBeInTheDocument());
      const chip = within(screen.getByTestId('wb-chip-strip')).getByTestId('attachment-chip');
      expect(chip).toHaveAttribute('data-local', 'true');
      expect(chip).toHaveAttribute('title', '/Users/me/Downloads/report.pdf');
      expect(chip).toHaveTextContent('report.pdf');
      expect(chip).toHaveTextContent('50.0 MB');
      fireEvent.change(screen.getByTestId('wb-composer-input'), { target: { value: 'size?' } });
      fireEvent.click(screen.getByTestId('wb-composer-send'));
      await waitFor(() => expect(injected).not.toBeNull());
      expect(uploadMock).not.toHaveBeenCalled();
      expect(pick).toHaveBeenCalledTimes(1);
      expect(injected).toMatchObject({
        content: 'size?',
        attachments: [{ path: '/Users/me/Downloads/report.pdf', mime: 'application/pdf', size: big, local: true }],
      });
    } finally {
      delete (window as unknown as { pywebview?: unknown }).pywebview;
    }
  });

  it('not the desktop app: the attach button opens the file input and uploads at send', async () => {
    await renderPage([]);
    const input = screen.getByTestId('wb-attach-input') as HTMLInputElement;
    const click = vi.spyOn(input, 'click');
    fireEvent.click(screen.getByTestId('wb-attach'));
    await waitFor(() => expect(click).toHaveBeenCalled());
  });

  it('a failed upload: no session, the text comes back and the chips stay (the failed one offers retry)', async () => {
    uploadMock.mockRejectedValue(new Error('upload refused'));
    await renderPage([], {
      'POST /api/v2/workbench/route': () => ({ project_id: 'proj-b', by: 'model' }),
    });
    stage('a.txt');
    fireEvent.change(screen.getByTestId('wb-composer-input'), { target: { value: 'keep me too' } });
    fireEvent.click(screen.getByTestId('wb-composer-send'));
    await waitFor(() => expect(screen.getByTestId('workbench-open-error')).toBeInTheDocument());
    await waitFor(() => expect(screen.getByTestId('wb-composer-input')).toHaveValue('keep me too'));
    expect(apiMock.mock.calls.some((c) => String(c[0]).endsWith('/new-session'))).toBe(false);
    const strip = screen.getByTestId('wb-chip-strip');
    expect(within(strip).getByText('a.txt')).toBeInTheDocument();
    expect(within(strip).getByRole('button', { name: 'Retry upload' })).toBeInTheDocument();
    expect(cards()).toHaveLength(0);
  });
});

describe('Workbench — relative time ticks', () => {
  it('a card a few seconds old moves on without a feed refresh', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: false, toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] });
    try {
      const start = new Date('2026-11-04T10:00:00Z').getTime();
      vi.setSystemTime(start);
      const fresh = row({
        project_id: 'proj-b', session_id: 'run', session_uuid: 'run', name: 'Weekly report', status: 'running',
        last_reply_at: null, last_user_at: new Date(start).toISOString(),
      });
      await renderPage([fresh]);
      const time = () => cardWith('Weekly report').querySelector('.wb-time')?.textContent;
      expect(time()).toBe('0s ago');
      await act(async () => { vi.advanceTimersByTime(10_000); });
      expect(time()).toBe('10s ago');
      await act(async () => { vi.advanceTimersByTime(10_000); });
      expect(time()).toBe('20s ago');
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('Workbench — reading pane (2026-11-04)', () => {
  beforeEach(() => {
    chatView.last = null;
    chatView.mounts = 0;
  });

  const pane = () => screen.queryByTestId('wb-pane');

  it('nothing selected: no pane, the page is unchanged', async () => {
    await renderPage();
    expect(pane()).toBeNull();
    expect(screen.queryByTestId('chatview-stub')).toBeNull();
    expect(cards().some((c) => c.getAttribute('data-selected') === 'true')).toBe(false);
  });

  it('a click on a card body selects it and opens that session\'s chat in the pane', async () => {
    await renderPage();
    fireEvent.click(cardWith('Hero copy'));
    expect(cardWith('Hero copy').getAttribute('data-selected')).toBe('true');
    const p = pane()!;
    expect(p).not.toBeNull();
    expect(within(p).getByTestId('wb-pane-title')).toHaveTextContent('Hero copy');
    expect(within(p).getByTestId('chatview-stub').getAttribute('data-session')).toBe('done');
    expect(chatView.last).toMatchObject({ projectId: 'proj-a', sessionId: 'done', checksOnView: false });
    expect(within(p).getByTestId('wb-pane-open')).toHaveTextContent('Open session');
    expect(within(p).getByTestId('wb-pane-close')).toBeInTheDocument();
  });

  it('the title, ✓ and the reply field do not select', async () => {
    const { setRoute } = await renderPage();
    const done = cardWith('Hero copy');
    fireEvent.click(within(done).getByTestId('wb-card-reply'));
    expect(pane()).toBeNull();
    fireEvent.click(within(done).getByTestId('wb-card-title'));
    expect(pane()).toBeNull();
    expect(setRoute).toHaveBeenCalledWith({ name: 'project', projectId: 'proj-a', sessionId: 'done' });
  });

  it('a second click on the selected card closes the pane, and so does ×', async () => {
    await renderPage();
    fireEvent.click(cardWith('Hero copy'));
    expect(pane()).not.toBeNull();
    fireEvent.click(cardWith('Hero copy'));
    expect(pane()).toBeNull();
    fireEvent.click(cardWith('Weekly report'));
    expect(within(pane()!).getByTestId('wb-pane-title')).toHaveTextContent('Weekly report');
    fireEvent.click(screen.getByTestId('wb-pane-close'));
    expect(pane()).toBeNull();
  });

  it('打开会话 goes to the full session', async () => {
    const { setRoute } = await renderPage();
    fireEvent.click(cardWith('Hero copy'));
    fireEvent.click(screen.getByTestId('wb-pane-open'));
    expect(setRoute).toHaveBeenCalledWith({ name: 'project', projectId: 'proj-a', sessionId: 'done' });
  });

  it('a session-less ask has no session to show, so it does not select', async () => {
    await renderPage();
    fireEvent.click(cardWith('Renew the domain'));
    expect(pane()).toBeNull();
  });

  it('a send from the pane moves the card to 进行中 at once', async () => {
    await renderPage();
    fireEvent.click(cardWith('Hero copy'));
    expect(cardWith('Hero copy').getAttribute('data-dot')).toBe('new');
    fireEvent.click(screen.getByTestId('stub-send'));
    expect(cardWith('Hero copy').getAttribute('data-dot')).toBe('run');
    // Still selected, pane still open.
    expect(cardWith('Hero copy').getAttribute('data-selected')).toBe('true');
    expect(pane()).not.toBeNull();
  });

  it('spec 169 B: a 对 sent from the pane that the daemon recorded (no turn) does not leave the card in 进行中', async () => {
    await renderPage();
    fireEvent.click(cardWith('Hero copy'));
    expect(cardWith('Hero copy').getAttribute('data-dot')).toBe('new');
    fireEvent.click(screen.getByTestId('stub-send-recorded'));
    expect(cardWith('Hero copy').getAttribute('data-dot')).not.toBe('run');
    expect(screen.getByTestId('workbench-summary')).not.toHaveTextContent('2 running');
  });

  it('spec 180: a send from the pane delivered into the project the session moved to releases when that run ends', async () => {
    await renderPage();
    fireEvent.click(cardWith('Hero copy'));
    const movedIdle = row({ project_id: 'proj-b', session_id: 'done', session_uuid: 'done', name: 'Hero copy', agent: 'codex' });
    routes['GET /api/v2/workbench/feed'] = () => ({ rows: [movedIdle], window_days: 14 });
    fireEvent.click(screen.getByTestId('stub-send-moved'));
    await act(async () => { await refreshFeed(); });
    expect(cards().filter((c) => (c.textContent ?? '').includes('Hero copy'))).toHaveLength(1);
    routes['GET /api/v2/workbench/feed'] = () => ({ rows: [{ ...movedIdle, status: 'running' }], window_days: 14 });
    await act(async () => { await refreshFeed(); });
    routes['GET /api/v2/workbench/feed'] = () => ({ rows: [{ ...movedIdle, last_user_at: iso(1), last_reply_at: new Date().toISOString() }], window_days: 14 });
    await act(async () => { await refreshFeed(); });
    expect(cardWith('Hero copy').getAttribute('data-dot')).toBe('new');
    // The pane stays on the session, now in its new project.
    expect(screen.getByTestId('chatview-stub')).toHaveAttribute('data-session', 'done');
    expect(chatView.last?.projectId).toBe('proj-b');
  });

  it('a document opens OVER the pane with a back chevron; back returns to the same chat', async () => {
    await renderPage(FEED, {
      'GET /api/v2/projects/proj-a/files/content?path=docs%2Fa.md&document_preview=1': () => ({
        path: 'docs/a.md', content: '# A', size: 3, mime: 'text/markdown', truncated: false,
      }),
    });
    fireEvent.click(cardWith('Hero copy'));
    fireEvent.click(screen.getByTestId('stub-open-doc'));
    const doc = await screen.findByTestId('wb-pane-doc');
    expect(within(doc).getByTestId('file-preview-stub')).toHaveTextContent('docs/a.md');
    // The back goes to the chat in the pane: just "Back" (返回), not "Back to files".
    expect(within(doc).getByTestId('stub-doc-back')).toHaveAttribute('aria-label', 'Back');
    // Over the pane, not a second panel: inside it, and the chat stays mounted.
    expect(pane()!.contains(doc)).toBe(true);
    expect(screen.getAllByTestId('chatview-stub')).toHaveLength(1);
    fireEvent.click(within(doc).getByTestId('stub-doc-back'));
    expect(screen.queryByTestId('wb-pane-doc')).toBeNull();
    expect(chatView.mounts).toBe(1);
  });

  it('maximize: the document covers the window except the edge strip; again restores it', async () => {
    await renderPage(FEED, {
      'GET /api/v2/projects/proj-a/files/content?path=docs%2Fa.md&document_preview=1': () => ({
        path: 'docs/a.md', content: '# A', size: 3, mime: 'text/markdown', truncated: false,
      }),
    });
    fireEvent.click(cardWith('Hero copy'));
    fireEvent.click(screen.getByTestId('stub-open-doc'));
    const doc = await screen.findByTestId('wb-pane-doc');
    expect(doc.className).not.toContain('panel-max-window');
    fireEvent.click(within(doc).getByTestId('wb-pane-doc-maximize'));
    expect(screen.getByTestId('wb-pane-doc').className).toContain('panel-max-window');
    // A pinned project list collapses to the strip while this covers the window.
    expect(getWindowCovered()).toBe(true);
    fireEvent.click(within(screen.getByTestId('wb-pane-doc')).getByTestId('wb-pane-doc-maximize'));
    expect(screen.getByTestId('wb-pane-doc').className).not.toContain('panel-max-window');
    expect(getWindowCovered()).toBe(false);
  });

  it('✓ on the selected card closes the pane with it', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      await renderPage();
      fireEvent.click(cardWith('Hero copy'));
      fireEvent.click(within(cardWith('Hero copy')).getByTestId('wb-card-confirm'));
      await act(async () => { vi.advanceTimersByTime(300); });
      await waitFor(() => expect(pane()).toBeNull());
    } finally {
      vi.useRealTimers();
    }
  });

  it('phone: the pane is a bottom sheet over a scrim; the scrim closes it', async () => {
    await renderPage(FEED, {}, true);
    fireEvent.click(cardWith('Hero copy'));
    const sheet = pane()!;
    expect(sheet.getAttribute('data-variant')).toBe('sheet');
    expect(within(sheet).queryByTestId('wb-pane-doc-maximize')).toBeNull();
    fireEvent.click(screen.getByTestId('wb-pane-scrim'));
    expect(pane()).toBeNull();
  });
});

describe('Workbench — keyless (no API key: Quick Tasks is not manager_ready)', () => {
  const LAST_KEY = 'orbital.wbLastProject';
  const keyless: Project[] = [
    { project_id: 'proj-q', name: 'Quick Tasks', workspace: '/ws/q', is_scratch: true, manager_ready: false } as Project,
    { project_id: 'proj-a', name: 'Marketing', workspace: '/ws/a', manager_ready: false } as Project,
    { project_id: 'proj-b', name: 'Ops', workspace: '/ws/b', manager_ready: false } as Project,
  ];
  const keyed: Project[] = keyless.map((p) => ({ ...p, manager_ready: true }));

  async function renderWith(projects: Project[], extra: typeof routes = {}) {
    setApi({ 'GET /api/v2/workbench/feed': () => ({ rows: [], window_days: 14 }), ...extra });
    await act(async () => { await refreshFeed(); });
    return render(<WorkbenchPage setRoute={vi.fn()} projects={projects} agents={AGENTS} phone={false} />);
  }

  it('no router agent: the project chip starts on Quick Tasks, never 自动; the headline shows as always', async () => {
    await renderWith(keyless);
    expect(screen.getByTestId('wb-chip-project')).toHaveTextContent('No project');
    expect(screen.getByTestId('workbench-greeting').textContent).toBe('What are we doing today?');
    expect(screen.getByTestId('workbench-scroller').querySelector('.wb-golden')).not.toBeNull();
  });

  it('a ready Claude Code or Codex routes keyless: the chip stays on 自动, Orbital still needs the key', async () => {
    setAgentAvailability([{ slug: 'codex', name: 'Codex', installed: true, ready: true }]);
    try {
      await renderWith(keyless);
      expect(screen.getByTestId('wb-chip-project')).toHaveTextContent('Auto');
      fireEvent.click(screen.getByTestId('wb-chip-agent'));
      expect(screen.getByTestId('wb-opt-orbital')).toHaveAttribute('aria-disabled', 'true');
    } finally {
      __resetAgentAvailability();
    }
  });

  it('a signed-out router agent does not count', async () => {
    setAgentAvailability([{ slug: 'claude-code', name: 'Claude Code', installed: true, ready: false }]);
    try {
      await renderWith(keyless);
      expect(screen.getByTestId('wb-chip-project')).toHaveTextContent('No project');
    } finally {
      __resetAgentAvailability();
    }
  });

  it('the chip starts on the last project sent to from this browser; a gone one falls back to Quick Tasks', async () => {
    localStorage.setItem(LAST_KEY, 'proj-b');
    const { unmount } = await renderWith(keyless);
    expect(screen.getByTestId('wb-chip-project')).toHaveTextContent('Ops');
    unmount();
    localStorage.setItem(LAST_KEY, 'proj-gone');
    await renderWith(keyless);
    expect(screen.getByTestId('wb-chip-project')).toHaveTextContent('No project');
  });

  it('自动 stays in the picker but is not selectable: muted, no check, a note; a click opens the model settings', async () => {
    const opened: unknown[] = [];
    const onOpen = (e: Event) => opened.push((e as CustomEvent).detail);
    window.addEventListener('open-global-settings', onOpen);
    try {
      await renderWith(keyless);
      fireEvent.click(screen.getByTestId('wb-chip-project'));
      const auto = screen.getByTestId('wb-opt-auto');
      expect(auto).toHaveAttribute('aria-disabled', 'true');
      expect(auto).toHaveAttribute('aria-selected', 'false');
      expect(auto.querySelector('.wb-ck svg')).toBeNull();
      expect(auto).toHaveTextContent('Needs an API key');
      fireEvent.click(auto);
      expect(opened).toEqual([{ section: 'llm' }]);
      expect(screen.getByTestId('wb-chip-project')).toHaveTextContent('No project');
    } finally {
      window.removeEventListener('open-global-settings', onOpen);
    }
  });

  it('a keyless send goes to the shown project without routing, and is remembered', async () => {
    localStorage.setItem(LAST_KEY, 'proj-b');
    let injected: Record<string, unknown> | null = null;
    await renderWith(keyless, {
      'POST /api/v2/agents/proj-a/new-session': () => ({ session_id: 'k-1', pinned_target: 'codex' }),
      'POST /api/v2/agents/proj-a/inject': (init) => { injected = JSON.parse(init!.body!); return { status: 'started' }; },
    });
    fireEvent.click(screen.getByTestId('wb-chip-project'));
    fireEvent.click(within(screen.getByTestId('wb-pop-project')).getByText('Marketing'));
    fireEvent.change(screen.getByTestId('wb-composer-input'), { target: { value: 'tidy the brief' } });
    fireEvent.click(screen.getByTestId('wb-composer-send'));
    await waitFor(() => expect(injected).not.toBeNull());
    expect(apiMock.mock.calls.some((c) => c[0] === '/api/v2/workbench/route')).toBe(false);
    expect(localStorage.getItem(LAST_KEY)).toBe('proj-a');
    expect(screen.getByTestId('wb-chip-project')).toHaveTextContent('Marketing');
  });

  it('keyed: nothing changes — 自动 chip, selectable 自动 row with no note, greeting shown', async () => {
    localStorage.setItem(LAST_KEY, 'proj-b');
    await renderWith(keyed);
    expect(screen.getByTestId('wb-chip-project')).toHaveTextContent('Auto');
    expect(screen.getByTestId('workbench-greeting')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('wb-chip-project'));
    const auto = screen.getByTestId('wb-opt-auto');
    expect(auto).not.toHaveAttribute('aria-disabled');
    expect(auto).toHaveAttribute('aria-selected', 'true');
    expect(auto).not.toHaveTextContent('Needs an API key');
  });
});

describe('Workbench — spec 180: where a task goes, and moving it', () => {
  function deferred<T>() {
    let resolve!: (v: T) => void;
    const promise = new Promise<T>((r) => { resolve = r; });
    return { promise, resolve };
  }
  const calls = (suffix: string) => apiMock.mock.calls.filter((c) => String(c[0]).endsWith(suffix));
  const project = (card: HTMLElement) => within(card).getByTestId('wb-card-project');
  const mark = (card: HTMLElement) => within(card).getByTestId('wb-card-mark');
  const cardPicker = () => screen.queryByTestId('wb-pop-card-project');

  async function sendOnAuto(text: string, extra: typeof routes) {
    await renderPage([], extra);
    fireEvent.change(screen.getByTestId('wb-composer-input'), { target: { value: text } });
    fireEvent.click(screen.getByTestId('wb-composer-send'));
    return cardWith(text);
  }

  it('while Orbital picks: a shimmering 自动 with ✦ and a chevron, no detail, ✕ to unsend', async () => {
    const route = deferred<unknown>();
    const card = await sendOnAuto('Draft the budget', { 'POST /api/v2/workbench/route': () => route.promise });
    expect(project(card)).toHaveTextContent('Auto');
    expect(project(card).querySelector('.wb-shim')).not.toBeNull();
    expect(project(card).querySelector('.wb-cv')).not.toBeNull();
    expect(project(card)).toHaveAttribute('aria-label', 'Project: Auto');
    expect(mark(card)).toHaveAttribute('data-on', 'true');
    expect(card).not.toHaveTextContent('Starting…');
    expect(within(card).getByTestId('wb-card-unsend')).toHaveAttribute('aria-label', 'Unsend');
    expect(within(card).queryByTestId('wb-card-confirm')).toBeNull();
  });

  it('the picker on a picking card: 自动 ticked on top, then the Workbench projects; a project sends there, unmarked', async () => {
    const route = deferred<unknown>();
    let injected: Record<string, unknown> | null = null;
    const card = await sendOnAuto('Draft the budget', {
      'POST /api/v2/workbench/route': () => route.promise,
      'POST /api/v2/agents/proj-a/new-session': () => ({ session_id: 'n-a', pinned_target: null }),
      'POST /api/v2/agents/proj-a/inject': (init) => { injected = JSON.parse(init!.body!); return { status: 'started' }; },
    });
    fireEvent.click(project(card));
    const pop = cardPicker()!;
    expect(within(pop).getByTestId('wb-opt-auto')).toHaveAttribute('aria-selected', 'true');
    expect(within(pop).queryByText('Private')).toBeNull();
    fireEvent.click(within(pop).getByText('Marketing'));
    await waitFor(() => expect(injected).not.toBeNull());
    expect(injected).toMatchObject({ content: 'Draft the budget', session_id: 'n-a' });
    expect(injected).not.toHaveProperty('routed_by');
    // The route answering later changes nothing.
    await act(async () => { route.resolve({ project_id: 'proj-b', by: 'model' }); });
    expect(calls('/agents/proj-b/new-session')).toHaveLength(0);
  });

  it('✕ while picking: the card leaves, the text is back in the composer, nothing minted, no error line', async () => {
    const route = deferred<unknown>();
    const card = await sendOnAuto('Never mind', { 'POST /api/v2/workbench/route': () => route.promise });
    fireEvent.click(within(card).getByTestId('wb-card-unsend'));
    await waitFor(() => expect(screen.getByTestId('wb-composer-input')).toHaveValue('Never mind'));
    await waitFor(() => expect(cards()).toHaveLength(0));
    await act(async () => { route.resolve({ project_id: 'proj-b', by: 'model' }); });
    expect(calls('/new-session')).toHaveLength(0);
    expect(screen.queryByTestId('wb-route-error')).toBeNull();
    expect(screen.queryByTestId('workbench-open-error')).toBeNull();
    expect(localStorage.getItem(DRAFT_KEY)).toBeNull();
  });

  it('a route answer while the card\'s picker is open waits; closing without a pick applies it', async () => {
    const route = deferred<unknown>();
    let injected: Record<string, unknown> | null = null;
    const card = await sendOnAuto('Weekly numbers', {
      'POST /api/v2/workbench/route': () => route.promise,
      'POST /api/v2/agents/proj-b/new-session': () => ({ session_id: 'n-b', pinned_target: null }),
      'POST /api/v2/agents/proj-b/inject': (init) => { injected = JSON.parse(init!.body!); return { status: 'started' }; },
    });
    fireEvent.click(project(card));
    await act(async () => { route.resolve({ project_id: 'proj-b', by: 'model' }); });
    // Held: still picking, the picker still open.
    expect(cardPicker()).not.toBeNull();
    expect(project(card)).toHaveTextContent('Auto');
    expect(calls('/new-session')).toHaveLength(0);
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(cardPicker()).toBeNull();
    await waitFor(() => expect(injected).not.toBeNull());
    expect(injected).toMatchObject({ session_id: 'n-b', routed_by: 'model' });
  });

  it('routed: the name lands with ✦; the pending card\'s name does not open a picker until the session exists', async () => {
    const mint = deferred<unknown>();
    const card = await sendOnAuto('Plan the offsite', {
      'POST /api/v2/workbench/route': () => ({ project_id: 'proj-b', by: 'fallback' }),
      'POST /api/v2/agents/proj-b/new-session': () => mint.promise,
    });
    await waitFor(() => expect(project(card)).toHaveTextContent('Ops'));
    expect(mark(card)).toHaveAttribute('data-on', 'true');
    expect(mark(card)).toHaveAttribute('title', 'Picked automatically');
    expect(card).toHaveTextContent('Starting…');
    expect(within(card).queryByTestId('wb-card-unsend')).toBeNull();
    fireEvent.click(project(card));
    expect(cardPicker()).toBeNull();
  });

  it('could not pick a project: unchanged (text back, one error line, the composer picker open)', async () => {
    await sendOnAuto('记一个问题', {
      'POST /api/v2/workbench/route': () => ({ project_id: null, by: 'failed', reason: 'timeout' }),
    });
    await waitFor(() => expect(screen.getByTestId('wb-route-error')).toBeInTheDocument());
    expect(screen.getByTestId('wb-composer-input')).toHaveValue('记一个问题');
    expect(screen.getByTestId('wb-pop-project')).toBeInTheDocument();
    expect(cards()).toHaveLength(0);
  });

  it('✦ shows on a card Orbital routed; opening it (title) clears it here and for every device', async () => {
    let patched: unknown = null;
    await renderPage([row({ session_id: 'r1', session_uuid: 'r1', name: 'Routed one', routed_by: 'model' })], {
      'PATCH /api/v2/agents/proj-a/sessions/r1': (init) => { patched = JSON.parse(init!.body!); return { status: 'patched' }; },
    });
    expect(mark(cardWith('Routed one'))).toHaveAttribute('data-on', 'true');
    fireEvent.click(within(cardWith('Routed one')).getByTestId('wb-card-title'));
    expect(mark(cardWith('Routed one'))).toHaveAttribute('data-on', 'false');
    expect(patched).toEqual({ routed_by: null });
  });

  it('✦ also folds away when the card is opened in the reading pane; a card the user picked has none', async () => {
    let patched = 0;
    await renderPage([
      row({ session_id: 'r1', session_uuid: 'r1', name: 'Routed one', routed_by: 'fallback' }),
      row({ session_id: 'u1', session_uuid: 'u1', name: 'Picked one', last_reply_at: iso(25) }),
    ], {
      'PATCH /api/v2/agents/proj-a/sessions/r1': () => { patched += 1; return { status: 'patched' }; },
    });
    expect(mark(cardWith('Picked one'))).toHaveAttribute('data-on', 'false');
    fireEvent.click(cardWith('Routed one'));
    expect(mark(cardWith('Routed one'))).toHaveAttribute('data-on', 'false');
    expect(patched).toBe(1);
    // A feed that still carries the mark (the PATCH not landed yet) keeps it hidden.
    await act(async () => { await refreshFeed(); });
    expect(mark(cardWith('Routed one'))).toHaveAttribute('data-on', 'false');
  });

  it('after routing the picker has no 自动, the current project ticked; another project moves the session and the card stays put', async () => {
    let moved: unknown = null;
    const feed = [
      row({ session_id: 'm1', session_uuid: 'm1', name: 'Move me', routed_by: 'model', last_reply_at: iso(3) }),
      row({ session_id: 'other', session_uuid: 'other', name: 'Older', last_reply_at: iso(40) }),
    ];
    const { setRoute } = await renderPage(feed, {
      'POST /api/v2/agents/proj-a/sessions/m1/move': (init) => {
        moved = JSON.parse(init!.body!);
        return { project_id: 'proj-b', session_id: 'm1', woke: false };
      },
    });
    const before = cards().map((c) => c.textContent);
    const card = cardWith('Move me');
    fireEvent.click(project(card));
    const pop = cardPicker()!;
    expect(within(pop).queryByTestId('wb-opt-auto')).toBeNull();
    expect(within(pop).getByTestId('wb-opt-project-proj-a')).toHaveAttribute('aria-selected', 'true');
    expect(within(pop).queryByText('Private')).toBeNull();
    // The pick does not select the card or open the session under it.
    fireEvent.click(within(pop).getByText('Ops'));
    expect(setRoute).not.toHaveBeenCalled();
    expect(screen.queryByTestId('wb-pane')).toBeNull();
    await waitFor(() => expect(project(cardWith('Move me'))).toHaveTextContent('Ops'));
    expect(moved).toEqual({ to_project_id: 'proj-b' });
    // Same card (keyed by its session), same place, ✦ gone.
    expect(cardWith('Move me')).toBe(card);
    expect(cards()[0]).toBe(card);
    expect(cards()).toHaveLength(before.length);
    expect(mark(card)).toHaveAttribute('data-on', 'false');
  });

  it('picking the current project only closes the picker', async () => {
    await renderPage([row({ session_id: 'm1', session_uuid: 'm1', name: 'Stay' })]);
    fireEvent.click(project(cardWith('Stay')));
    fireEvent.click(within(cardPicker()!).getByText('Marketing'));
    expect(cardPicker()).toBeNull();
    expect(calls('/move')).toHaveLength(0);
  });

  it('a running card: the dot rests while it moves, then the work continues in the new project', async () => {
    const move = deferred<unknown>();
    await renderPage([row({ project_id: 'proj-a', session_id: 'run1', session_uuid: 'run1', name: 'Long job', status: 'running', last_reply_at: null, last_user_at: iso(1) })], {
      'POST /api/v2/agents/proj-a/sessions/run1/move': () => move.promise,
    });
    const card = cardWith('Long job');
    fireEvent.click(project(card));
    fireEvent.click(within(cardPicker()!).getByText('Ops'));
    expect(card.querySelector('.wb-dot')!.className).toContain('is-idle');
    expect(project(card)).toHaveTextContent('Marketing');
    expect(project(card)).toHaveAttribute('aria-disabled', 'true');
    setApi({
      ...routes,
      'GET /api/v2/workbench/feed': () => ({ rows: [row({ project_id: 'proj-b', session_id: 'run1', session_uuid: 'run1', name: 'Long job', status: 'idle', last_reply_at: null, last_user_at: iso(1) })] }),
    });
    await act(async () => { move.resolve({ project_id: 'proj-b', session_id: 'run1', woke: true }); });
    await waitFor(() => expect(project(card)).toHaveTextContent('Ops'));
    expect(card).toHaveTextContent('Starting…');
  });

  it('a running card moved below a newer one keeps its place (the restart is not an answer)', async () => {
    await renderPage([
      row({ project_id: 'proj-b', session_id: 'newer', session_uuid: 'newer', name: 'Newer job', status: 'running', last_reply_at: null, last_user_at: iso(1) }),
      row({ project_id: 'proj-a', session_id: 'older', session_uuid: 'older', name: 'Older job', status: 'running', last_reply_at: null, last_user_at: iso(10) }),
    ], {
      'POST /api/v2/agents/proj-a/sessions/older/move': () => ({ project_id: 'proj-b', session_id: 'older', woke: true }),
    });
    expect(cards().map((c) => c.textContent?.includes('Newer job'))).toEqual([true, false]);
    fireEvent.click(project(cardWith('Older job')));
    fireEvent.click(within(cardPicker()!).getByText('Ops'));
    await waitFor(() => expect(project(cardWith('Older job'))).toHaveTextContent('Ops'));
    expect(cards().map((c) => c.textContent?.includes('Newer job'))).toEqual([true, false]);
    expect(cardWith('Older job')).toHaveTextContent('Starting…');
  });

  it('moving the selected card keeps the reading pane on it', async () => {
    await renderPage([row({ session_id: 'm1', session_uuid: 'm1', name: 'Selected one' })], {
      'POST /api/v2/agents/proj-a/sessions/m1/move': () => ({ project_id: 'proj-b', session_id: 'm1', woke: false }),
    });
    fireEvent.click(cardWith('Selected one'));
    expect(screen.getByTestId('wb-pane')).toBeInTheDocument();
    fireEvent.click(project(cardWith('Selected one')));
    fireEvent.click(within(cardPicker()!).getByText('Ops'));
    await waitFor(() => expect(project(cardWith('Selected one'))).toHaveTextContent('Ops'));
    expect(cardWith('Selected one').getAttribute('data-selected')).toBe('true');
    expect(screen.getByTestId('wb-pane')).toBeInTheDocument();
    expect(chatView.last).toMatchObject({ projectId: 'proj-b', sessionId: 'm1' });
  });

  it('a move that fails: the old name stays and the page\'s error line shows', async () => {
    await renderPage([row({ session_id: 'm1', session_uuid: 'm1', name: 'Stuck' })], {
      'POST /api/v2/agents/proj-a/sessions/m1/move': () => { throw new Error('409 moving'); },
    });
    fireEvent.click(project(cardWith('Stuck')));
    fireEvent.click(within(cardPicker()!).getByText('Ops'));
    await waitFor(() => expect(screen.getByTestId('workbench-open-error')).toBeInTheDocument());
    expect(project(cardWith('Stuck'))).toHaveTextContent('Marketing');
    expect(cardWith('Stuck').querySelector('.wb-dot')!.className).not.toContain('is-idle');
  });
});

describe('Workbench — task sources', () => {
  const SRC_DETAIL = {
    id: 'src_1', type: 'github', family: 'account', name: '', display_name: 'GitHub', label: 'mira', on: true,
    is_new: false, registered_by: null, status: 'ok', failure: null, last_check_at: iso(1), waiting: 0, held: 0,
    catch_up: null, created_at: iso(60), kinds: { assigned: {} }, account: 'mira', config: {}, secrets: {}, command: null,
    instruction: '', history_more: false,
    history: [{
      id: 'arr_1', kind: 'item', state: 'routed', title: 'Cart total is wrong', sender: null, place: null, url: null,
      arrived_at: iso(20), count: 1, updates: [], project_id: 'proj-a', project_name: 'Marketing', routed_by: 'model',
      session_id: 's1', session_state: 'running', recovered_at: null, reason: null,
    }],
  };

  it('任务来源 sits at the head of the list and opens the panel in the docked pane; a second press closes it', async () => {
    await renderPage(FEED, { 'GET /api/v2/sources': () => ({ sources: [], waiting: 0 }) });
    const entry = screen.getByTestId('workbench-sources');
    expect(within(screen.getByTestId('workbench-bar')).getByTestId('workbench-sources')).toBe(entry);
    expect(entry).toHaveAttribute('aria-expanded', 'false');
    fireEvent.click(entry);
    expect(screen.getByTestId('wb-sources-pane')).toHaveAttribute('data-variant', 'dock');
    expect(entry).toHaveAttribute('aria-expanded', 'true');
    fireEvent.click(entry);
    expect(screen.queryByTestId('wb-sources-pane')).toBeNull();
  });

  it('a card that came from a source carries its mark; the mark opens the panel at that source and entry', async () => {
    const feed = [row({ session_id: 's1', name: 'Cart total is wrong', source: { source_id: 'src_1', type: 'github', name: 'GitHub', arrival_id: 'arr_1' } })];
    const { setRoute } = await renderPage(feed, {
      'GET /api/v2/sources/src_1': () => SRC_DETAIL,
      'GET /api/v2/sources': () => ({ sources: [SRC_DETAIL], waiting: 0 }),
    });
    const mark = within(cards()[0]).getByTestId('wb-card-source');
    expect(mark).toHaveTextContent('GitHub');
    await act(async () => { fireEvent.click(mark); });
    const detail = await screen.findByTestId('src-detail');
    expect(detail).toHaveAttribute('data-id', 'src_1');
    const entry = within(detail).getByTestId('src-arv');
    expect(entry.className).toContain('hl');
    // The title is the one link to the session.
    fireEvent.click(within(entry).getByTestId('src-arv-title'));
    expect(setRoute).toHaveBeenCalledWith({ name: 'project', projectId: 'proj-a', sessionId: 's1' });
  });

  it('opening a card in the reading pane closes the sources panel (one pane at a time)', async () => {
    await renderPage(FEED, { 'GET /api/v2/sources': () => ({ sources: [], waiting: 0 }) });
    fireEvent.click(screen.getByTestId('workbench-sources'));
    expect(screen.getByTestId('wb-sources-pane')).toBeInTheDocument();
    const selectable = cards().find((c) => c.className.includes('is-selectable'))!;
    fireEvent.click(selectable);
    expect(screen.queryByTestId('wb-sources-pane')).toBeNull();
    expect(screen.getByTestId('wb-pane')).toBeInTheDocument();
  });
});

describe('Workbench — 最近 / Recent (batch 1123)', () => {
  const REC = [
    { project_id: 'proj-a', project_name: 'Marketing', session_id: 'r1', title: 'Fix the pricing table', agent: 'claude-code', updated_at: '2026-11-04T09:00:00Z' },
    { project_id: 'proj-b', project_name: 'Ops', session_id: 'r2', title: null, agent: null, updated_at: '2026-11-03T09:00:00Z' },
  ];

  it('first landing: nothing live, 最近 sits under the bar; a row opens its session', async () => {
    const { setRoute } = await renderPage([], {
      'GET /api/v2/workbench/feed': () => ({ rows: [], window_days: 14, recent: REC }),
    });
    const section = screen.getByTestId('workbench-recent');
    expect(section).toHaveTextContent('Recent');
    expect(section.className).not.toContain('is-after');
    const row = screen.getByTestId('workbench-recent-r1');
    expect(row).toHaveTextContent('Fix the pricing table');
    expect(screen.getByTestId('workbench-recent-r2')).toHaveTextContent('Untitled task');
    // flat: no dot, no status, never "unfinished"
    expect(section.querySelector('.wb-dot')).toBeNull();
    expect(section.textContent).not.toMatch(/unfinished|didn.t finish/i);
    fireEvent.click(row);
    expect(setRoute).toHaveBeenCalledWith({ name: 'project', projectId: 'proj-a', sessionId: 'r1' });
    expect(screen.queryByTestId('workbench-examples')).toBeNull();
  });

  it('with live cards, 最近 comes after them', async () => {
    await renderPage(FEED, {
      'GET /api/v2/workbench/feed': () => ({ rows: FEED, window_days: 14, recent: REC }),
    });
    const section = screen.getByTestId('workbench-recent');
    expect(section.className).toContain('is-after');
    const order = [...section.parentElement!.children].map((el) => el.getAttribute('data-testid') ?? '');
    expect(order.indexOf('workbench-recent')).toBeGreaterThan(order.indexOf('workbench-cards'));
  });

  it('no project of their own and no history: the example prompts fill the composer, nothing is sent', async () => {
    setApi({ 'GET /api/v2/workbench/feed': () => ({ rows: [], window_days: 14, recent: [] }) });
    await act(async () => { await refreshFeed(); });
    const only: Project[] = [{ project_id: 'proj-q', name: 'Quick Tasks', workspace: '/ws/q', is_scratch: true } as Project];
    render(<WorkbenchPage setRoute={vi.fn()} projects={only} agents={AGENTS} phone={false} />);
    const examples = screen.getByTestId('workbench-examples');
    expect(examples.querySelectorAll('button')).toHaveLength(3);
    expect(screen.queryByTestId('workbench-recent')).toBeNull();
    fireEvent.click(within(examples).getByText("Look through this folder and tell me what's here"));
    await waitFor(() => expect(screen.getByTestId('wb-composer-input')).toHaveValue("Look through this folder and tell me what's here"));
  });
});
