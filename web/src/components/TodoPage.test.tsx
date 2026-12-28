// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * Spec 225 — the To-do page over the feed: groups (no project first), a card
 * opens its session, the ring ticks with Undo, the Done fold unticks, the add
 * line with its 自动 chip, and the hand-off arrow on a session-less to-do.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';

const apiMock = vi.hoisted(() => vi.fn());
vi.mock('../config', async (orig) => {
  const real = await orig<typeof import('../config')>();
  return { ...real, api: apiMock };
});

import TodoPage from './TodoPage';
import { __resetWorkbenchFeed, refreshFeed, type TodoEntry } from '../hooks/useWorkbenchFeed';
import { ApiError } from '../config';
import type { Project, WorkbenchFeedRow } from '../types';

const PROJECTS: Project[] = [
  { project_id: 'scratch', name: 'Quick Tasks', workspace: '/ws/q', is_scratch: true } as Project,
  { project_id: 'proj-a', name: 'Marketing', workspace: '/ws/a' } as Project,
];

function todo(over: Partial<TodoEntry> & Pick<TodoEntry, 'project_id' | 'id'>): TodoEntry {
  return {
    text: `to-do ${over.id}`, detail: '', due: null, opened: '2026-12-15', options: [], order: 0,
    session_id: null, session_uuid: null, session_name: null, agent: null,
    answered: false, closed_by: null, closed_at: null, ...over,
  };
}

const TODOS = [
  todo({ project_id: 'scratch', id: 'aaaaa1', text: 'Renew the domain' }),
  todo({ project_id: 'proj-a', id: 'bbbbb1', text: 'Pick the cover', session_id: 'S1', session_name: 'Cover redo', agent: 'codex' }),
];
const ROWS: WorkbenchFeedRow[] = [{
  project_id: 'proj-a', session_id: 'S2', session_uuid: 'S2', name: 'Deploy', agent: 'claude-code',
  status: 'idle', worker_running: false, last_user_at: null, last_reply_at: null, checked_reply_at: null,
  ask: null, result_line: null, stop: null,
  needs_you: { kind: 'approval', text: 'Allow Bash: npm publish', source: 'claude-code' },
}];

let routes: Record<string, (init?: { method?: string; body?: string }) => unknown>;

function setApi(map: typeof routes) {
  routes = map;
  apiMock.mockImplementation((path: string, init?: { method?: string; body?: string }) => {
    const handler = routes[`${init?.method ?? 'GET'} ${path}`];
    if (!handler) return Promise.resolve({});
    try {
      return Promise.resolve(handler(init));
    } catch (e) {
      return Promise.reject(e);
    }
  });
}

async function renderPage(extra: typeof routes = {}, body = { rows: ROWS, todos: TODOS, ticked: [] as TodoEntry[] }) {
  setApi({ 'GET /api/v2/workbench/feed': () => ({ ...body, window_days: 14 }), ...extra });
  await act(async () => { await refreshFeed(); });
  const setRoute = vi.fn();
  render(<TodoPage setRoute={setRoute} projects={PROJECTS} />);
  return { setRoute };
}

const cards = () => screen.queryAllByTestId('todo-card');
const cardWith = (text: string) => {
  const c = cards().find((x) => x.textContent?.includes(text));
  if (!c) throw new Error(`no card with ${text}`);
  return c;
};

afterEach(cleanup);
beforeEach(() => {
  apiMock.mockReset();
  __resetWorkbenchFeed();
  localStorage.clear();
});

describe('To-do page', () => {
  it('groups no project first (no label), then each project under a light label', async () => {
    await renderPage();
    const groups = screen.getAllByTestId('todo-group');
    expect(groups.map((g) => g.getAttribute('data-project'))).toEqual(['scratch', 'proj-a']);
    expect(groups[0].querySelector('.td-glabel')).toBeNull();
    expect(within(groups[1]).getByText('Marketing')).toBeInTheDocument();
    // A session waiting on a permission: a card with no ring.
    const perm = cardWith('Allow Bash: npm publish');
    expect(within(perm).queryByTestId('todo-check')).toBeNull();
    expect(within(perm).getByTestId('todo-card-session')).toHaveTextContent('Deploy');
  });

  it('a card with a session opens it; a session-less one does not navigate', async () => {
    const { setRoute } = await renderPage();
    fireEvent.click(cardWith('Pick the cover'));
    expect(setRoute).toHaveBeenCalledWith({ name: 'project', projectId: 'proj-a', sessionId: 'S1' });
    setRoute.mockClear();
    fireEvent.click(cardWith('Renew the domain'));
    expect(setRoute).not.toHaveBeenCalled();
  });

  it('the ring ticks through the ✓ route; Undo reopens', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      await renderPage();
      fireEvent.click(within(cardWith('Pick the cover')).getByTestId('todo-check'));
      expect(apiMock).toHaveBeenCalledWith('/api/v2/workbench/proj-a/entries/bbbbb1/exit', {
        method: 'POST', body: JSON.stringify({ kind: 'fulfilled' }),
      });
      expect(screen.getByTestId('todo-toast')).toHaveTextContent('Done');
      await act(async () => { vi.advanceTimersByTime(400); });
      await waitFor(() => expect(cards().some((c) => c.textContent?.includes('Pick the cover'))).toBe(false));
      fireEvent.click(screen.getByTestId('todo-undo'));
      expect(apiMock).toHaveBeenCalledWith('/api/v2/workbench/proj-a/asks/bbbbb1/reopen', { method: 'POST' });
      await waitFor(() => expect(cards().some((c) => c.textContent?.includes('Pick the cover'))).toBe(true));
    } finally {
      vi.useRealTimers();
    }
  });

  it('the Done fold lists ticked to-dos; a ring there unticks', async () => {
    await renderPage({}, {
      rows: [], todos: [],
      ticked: [todo({ project_id: 'proj-a', id: 'ccccc1', text: 'Sent the deck', closed_by: 'user', closed_at: '2026-12-16' })],
    });
    const toggle = screen.getByTestId('todo-done-toggle');
    expect(toggle).toHaveTextContent('Done1');
    expect(screen.queryByTestId('todo-done-list')).toBeNull();
    fireEvent.click(toggle);
    const done = within(screen.getByTestId('todo-done-list')).getByTestId('todo-card');
    fireEvent.click(within(done).getByTestId('todo-check'));
    expect(apiMock).toHaveBeenCalledWith('/api/v2/workbench/proj-a/asks/ccccc1/reopen', { method: 'POST' });
  });

  it('the add line: the chip shows only while typing, Enter adds on 自动, the field clears', async () => {
    let posted: unknown = null;
    await renderPage({
      'POST /api/v2/workbench/todos': (init) => { posted = JSON.parse(init!.body!); return { project_id: 'proj-a', id: 'ddddd1' }; },
    });
    const input = screen.getByTestId('todo-input');
    expect(screen.getByTestId('todo-add').className).not.toContain('is-typing');
    fireEvent.change(input, { target: { value: 'Call the accountant' } });
    expect(screen.getByTestId('todo-add').className).toContain('is-typing');
    expect(screen.getByTestId('todo-chip')).toHaveTextContent('Auto');
    fireEvent.keyDown(input, { key: 'Enter' });
    await waitFor(() => expect(posted).toEqual({ text: 'Call the accountant', auto: true }));
    await waitFor(() => expect(input).toHaveValue(''));
  });

  it('Shift+Enter and an IME commit do not add', async () => {
    await renderPage();
    const input = screen.getByTestId('todo-input');
    fireEvent.change(input, { target: { value: 'Two' } });
    fireEvent.keyDown(input, { key: 'Enter', shiftKey: true });
    fireEvent.keyDown(input, { key: 'Enter', keyCode: 229 });
    expect(apiMock.mock.calls.some((c) => c[0] === '/api/v2/workbench/todos')).toBe(false);
  });

  it('No project from the chip adds to Quick Tasks; 自动 that cannot route opens the picker', async () => {
    let posted: unknown = null;
    await renderPage({
      'POST /api/v2/workbench/todos': (init) => {
        posted = JSON.parse(init!.body!);
        if ((posted as { auto?: boolean }).auto) throw new ApiError(409, 'no project');
        return { project_id: 'scratch', id: 'eeeee1' };
      },
    });
    const input = screen.getByTestId('todo-input');
    fireEvent.change(input, { target: { value: 'Water the plants' } });
    fireEvent.keyDown(input, { key: 'Enter' });
    await screen.findByTestId('todo-pop-project');
    expect(input).toHaveValue('Water the plants');
    fireEvent.click(screen.getByTestId('wb-opt-none'));
    expect(screen.getByTestId('todo-chip')).toHaveTextContent('No project');
    fireEvent.keyDown(input, { key: 'Enter' });
    await waitFor(() => expect(posted).toEqual({ text: 'Water the plants', project_id: null }));
  });

  it('the arrow on a session-less to-do hands it to an agent as a new session, with its id; the page stays', async () => {
    let injected: Record<string, unknown> | null = null;
    const { setRoute } = await renderPage({
      'POST /api/v2/agents/scratch/new-session': () => ({ session_id: 'NEW1', pinned_target: null }),
      'POST /api/v2/agents/scratch/inject': (init) => { injected = JSON.parse(init!.body!); return { status: 'started' }; },
    });
    expect(within(cardWith('Pick the cover')).queryByTestId('todo-handoff')).toBeNull();
    fireEvent.click(within(cardWith('Renew the domain')).getByTestId('todo-handoff'));
    await waitFor(() => expect(injected).not.toBeNull());
    expect(injected).toMatchObject({ content: 'Renew the domain', session_id: 'NEW1', todo_id: 'aaaaa1' });
    await screen.findByText('Started');
    expect(setRoute).not.toHaveBeenCalled();
    fireEvent.click(screen.getByTestId('todo-open-started'));
    expect(setRoute).toHaveBeenCalledWith({ name: 'project', projectId: 'scratch', sessionId: 'NEW1' });
  });

  describe('the question card', () => {
    const ASKS = [
      todo({ project_id: 'proj-a', id: 'c00001', text: 'Buy the slot?', options: ['buy', 'skip'], order: 4, session_id: 'S1', session_name: 'Outreach', agent: 'codex' }),
      todo({ project_id: 'proj-a', id: 'c00002', text: 'Which cover?', order: 3, session_id: 'S1', session_name: 'Outreach', agent: 'codex' }),
      todo({ project_id: 'proj-a', id: 'c00003', text: 'Resume the pause?', order: 2, session_id: 'S9', session_name: 'Daily run' }),
      todo({ project_id: 'proj-a', id: 'c00004', text: 'Sort the old notes?', detail: 'A full copy is kept.', options: ['Sort them', 'Leave them'], order: 1 }),
      todo({ project_id: 'scratch', id: 'aaaaa1', text: 'Renew the domain' }),
    ];
    const BODY = { rows: [] as WorkbenchFeedRow[], todos: ASKS, ticked: [] as TodoEntry[] };
    const q = () => screen.getByTestId('todo-question');
    const shows = (text: string) => expect(within(q()).getByText(text)).toBeInTheDocument();
    const field = () => within(q()).getByTestId('todo-field');
    const options = () => within(q()).queryAllByTestId('todo-option');
    const count = () => screen.getByTestId('todo-question-count').textContent;
    const next = () => fireEvent.click(screen.getByTestId('todo-question-next'));

    it('shows one question at a time, with who asked; a plain to-do is not a question; the cards carry no field', async () => {
      const { setRoute } = await renderPage({}, BODY);
      shows('Buy the slot?');
      expect(count()).toBe('1 / 4');
      expect(options().map((o) => o.textContent)).toEqual(['buy', 'skip']);
      expect(within(q()).queryByText('Which cover?')).toBeNull();
      expect(screen.queryByTestId('todo-send')).toBeNull();
      expect(cards()).toHaveLength(5);
      expect(cards().some((c) => within(c).queryByTestId('todo-field'))).toBe(false);
      fireEvent.click(screen.getByTestId('todo-question-session'));
      expect(setRoute).toHaveBeenCalledWith({ name: 'project', projectId: 'proj-a', sessionId: 'S1' });
    });

    it('a tap on a choice selects it and goes to the next question; Back returns to it selected; a second tap clears it', async () => {
      await renderPage({}, BODY);
      fireEvent.click(options()[1]);
      shows('Which cover?');
      expect(count()).toBe('2 / 4');
      expect(apiMock.mock.calls.some(([, init]) => init?.method === 'POST')).toBe(false);
      expect(screen.getByTestId('todo-send')).toHaveTextContent('Send answer');
      fireEvent.click(screen.getByTestId('todo-question-back'));
      shows('Buy the slot?');
      expect(options()[1]).toHaveAttribute('aria-pressed', 'true');
      fireEvent.click(options()[1]);
      shows('Buy the slot?');
      expect(screen.queryByTestId('todo-send')).toBeNull();
    });

    it('one Send delivers every answer: one message per conversation, the session-less ask to its own route; skipped ones stay', async () => {
      const injects: Record<string, unknown>[] = [];
      let answered: unknown = null;
      await renderPage({
        'POST /api/v2/agents/proj-a/inject': (init) => { injects.push(JSON.parse(init!.body!)); return { status: 'started' }; },
        'POST /api/v2/workbench/proj-a/asks/c00004/answer': (init) => { answered = JSON.parse(init!.body!); return { status: 'ok', closed: true }; },
      }, BODY);
      fireEvent.click(options()[1]);                                   // Buy the slot? -> skip
      fireEvent.change(field(), { target: { value: 'the blue one' } }); // Which cover?
      fireEvent.keyDown(field(), { key: 'Enter' });
      shows('Resume the pause?');
      next();                                                          // left blank
      shows('Sort the old notes?');
      shows('A full copy is kept.');
      expect(screen.getByTestId('todo-question-next')).toBeDisabled();
      fireEvent.click(options()[0]);                                   // the last one: stays
      shows('Sort the old notes?');
      // Enter with a question still blank shows it and sends nothing.
      fireEvent.keyDown(field(), { key: 'Enter' });
      shows('Resume the pause?');
      expect(injects).toHaveLength(0);
      expect(screen.getByTestId('todo-send')).toHaveTextContent('Send 3 answers');
      fireEvent.click(screen.getByTestId('todo-send'));
      await screen.findByText('Sent');
      expect(injects).toHaveLength(1);
      expect(injects[0]).toMatchObject({
        session_id: 'S1', target: 'codex', pinned: true,
        content: '[Answer to ask c00001, already closed: "Buy the slot?"]\nskip\n\n'
          + '[Answer to ask c00002, already closed: "Which cover?"]\nthe blue one',
        ask_answers: [{ id: 'c00001', answer: 'skip' }, { id: 'c00002', answer: 'the blue one' }],
      });
      expect(answered).toEqual({ answer: 'Sort them' });
      // The answered ones are off the list; the skipped one is the question left.
      await waitFor(() => expect(cards().map((c) => c.getAttribute('data-key'))).toEqual(['scratch/aaaaa1', 'proj-a/c00003']));
      shows('Resume the pause?');
      expect(count()).toBe('');
      expect(screen.queryByTestId('todo-send')).toBeNull();
    });

    it("Enter on the last question sends; to Orbital's own conversation it carries no target; an IME commit does neither", async () => {
      const injects: Record<string, unknown>[] = [];
      await renderPage({
        'POST /api/v2/agents/proj-a/inject': (init) => { injects.push(JSON.parse(init!.body!)); return { status: 'started' }; },
      }, { ...BODY, todos: [ASKS[2]] });
      fireEvent.change(field(), { target: { value: 'okay' } });
      fireEvent.keyDown(field(), { key: 'Enter', keyCode: 229 });
      fireEvent.keyDown(field(), { key: 'Enter', shiftKey: true });
      expect(injects).toHaveLength(0);
      fireEvent.keyDown(field(), { key: 'Enter' });
      await screen.findByText('Sent');
      expect(injects).toHaveLength(1);
      expect(injects[0]).toMatchObject({ session_id: 'S9', ask_id: 'c00003', ask_answer: 'okay' });
      expect(injects[0]).not.toHaveProperty('target');
      expect(injects[0]).not.toHaveProperty('ask_answers');
      await waitFor(() => expect(screen.queryByTestId('todo-question')).toBeNull());
    });

    it('an answer that could not be sent stays in the card', async () => {
      await renderPage({
        'POST /api/v2/agents/proj-a/inject': () => { throw new Error('offline'); },
      }, { ...BODY, todos: [ASKS[1]] });
      fireEvent.change(field(), { target: { value: 'the blue one' } });
      fireEvent.click(screen.getByTestId('todo-send'));
      await screen.findByText('Failed to send message. Please try again.');
      expect(field()).toHaveValue('the blue one');
      expect(screen.getByTestId('todo-send')).toBeEnabled();
    });

    it('a page with no question has no card', async () => {
      await renderPage();
      // "Pick the cover" has a session, so it is a question; the plain one alone is not.
      expect(screen.getByTestId('todo-question')).toBeInTheDocument();
      cleanup();
      await renderPage({}, { rows: [], todos: [TODOS[0]], ticked: [] });
      expect(screen.queryByTestId('todo-question')).toBeNull();
    });
  });

  it('an empty page is the add line alone', async () => {
    await renderPage({}, { rows: [], todos: [], ticked: [] });
    expect(screen.getByTestId('todo-add')).toBeInTheDocument();
    expect(cards()).toHaveLength(0);
    expect(screen.queryByTestId('todo-done-toggle')).toBeNull();
  });
});
