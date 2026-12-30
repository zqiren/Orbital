// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useState } from 'react';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';

const apiMock = vi.hoisted(() => vi.fn());
const ws = vi.hoisted(() => ({
  handlers: new Map<string, Set<() => void>>(),
  connectionState: 'connected',
  on(type: string, fn: () => void) {
    if (!this.handlers.has(type)) this.handlers.set(type, new Set());
    this.handlers.get(type)!.add(fn);
  },
  off(type: string, fn: () => void) { this.handlers.get(type)?.delete(fn); },
}));
vi.mock('../config', () => ({ api: apiMock }));
vi.mock('../hooks/useWebSocket', () => ({ useWebSocket: () => ws }));
vi.mock('./UpdatePill', () => ({ useUpdatePillShown: () => true, useUpdatePillSlot: () => () => {} }));

import AgentUpdateCard, { AgentUpdateCount } from './AgentUpdateCard';
import { DesktopFootLine } from './sidebar/SidebarParts';
import { HELD_KEY, QUIET_DAYS, useAgentUpdates, type AgentUpdateRow } from '../hooks/useAgentUpdates';
import { LocaleProvider } from '../i18n/LocaleContext';

const claude: AgentUpdateRow = {
  slug: 'claude-code', name: 'Claude Code', from: '2.1.354', to: '2.1.358', state: 'idle', kind: 'auto',
};
const codex: AgentUpdateRow = {
  slug: 'codex', name: 'Codex', from: '0.175.0', to: '0.180.0', state: 'idle', kind: 'auto',
};
const NOW = Date.parse('2026-12-28T10:00:00Z');
const DAY = 24 * 3600 * 1000;

let server: AgentUpdateRow[];
let posts: [string, unknown][];

function Harness({ chat = false }: { chat?: boolean }) {
  const updates = useAgentUpdates(true);
  const [corner, setCorner] = useState<HTMLElement | null>(null);
  return (
    <>
      {chat && <div ref={setCorner} data-testid="slot" />}
      <AgentUpdateCard updates={updates} corner={corner} />
      <DesktopFootLine connectionState="connected" trailing={<AgentUpdateCount updates={updates} tip />} />
    </>
  );
}

const flush = () => act(async () => { await vi.advanceTimersByTimeAsync(0); });
async function show(rows: AgentUpdateRow[]) {
  server = rows;
  render(<LocaleProvider><Harness /></LocaleProvider>);
  await flush();
}
async function change(rows: AgentUpdateRow[]) {
  server = rows;
  act(() => ws.handlers.get('agent_updates.changed')?.forEach((fn) => fn()));
  await flush();
}
const pass = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });
const card = () => screen.queryByTestId('agent-update-card');
const press = async (id: string) => { fireEvent.click(screen.getByTestId(id)); await flush(); };
const held = () => Date.parse(localStorage.getItem(HELD_KEY) ?? '');

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(NOW);
  localStorage.clear();
  ws.handlers.clear();
  posts = [];
  apiMock.mockReset().mockImplementation(async (path: string, init?: { body: string }) => {
    if (init) posts.push([path.split('/').pop()!, JSON.parse(init.body)]);
    return server;
  });
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe('the offer', () => {
  it('is nothing without a newer version', async () => {
    await show([]);
    expect(card()).toBeNull();
  });

  it('is folded; the title opens the list with both versions', async () => {
    await show([claude, codex]);
    expect(card()).toHaveTextContent(/^2 agent updatesUpdate$/);
    await press('agent-update-title');
    expect(screen.getByTestId('agent-update-row-claude-code')).toHaveTextContent('Claude Code2.1.3542.1.358');
  });

  it('stands in the open chat’s slot, and on the page itself once the chat has gone', async () => {
    server = [claude];
    const { rerender } = render(<LocaleProvider><Harness chat /></LocaleProvider>);
    await flush();
    expect(screen.getByTestId('slot')).toContainElement(card());
    rerender(<LocaleProvider><Harness /></LocaleProvider>);
    expect(card()).toHaveTextContent('1 agent update');
    expect(screen.getAllByTestId('agent-update-card')).toHaveLength(1);
  });

  it('closed, stays away for seven days, also after a reload', async () => {
    await show([claude]);
    await press('agent-update-close');
    expect(card()).toBeNull();
    expect(held()).toBe(NOW + QUIET_DAYS * DAY);
    cleanup();
    await show([claude]);
    expect(card()).toBeNull();
    vi.setSystemTime(NOW + 7 * DAY + 1);
    await change([claude]);
    expect(card()).toHaveTextContent('1 agent update');
  });

  it('has no Update for an agent only the user can update', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal('navigator', { ...navigator, clipboard: { writeText } });
    await show([{ ...codex, kind: 'manual', command: 'brew upgrade --cask codex' }]);
    expect(screen.queryByTestId('agent-update-start')).toBeNull();
    await press('agent-update-title');
    await press('agent-update-copy-codex');
    expect(writeText).toHaveBeenCalledWith('brew upgrade --cask codex');
    expect(screen.getByTestId('agent-update-copy-codex')).toHaveTextContent('Copied');
    vi.unstubAllGlobals();
  });
});

describe('a run', () => {
  const running = [{ ...claude, state: 'running' as const }, { ...codex, state: 'waiting' as const }];
  const waiting = [{ ...claude, state: 'done' as const }, { ...codex, state: 'waiting' as const }];
  const done = [{ ...claude, state: 'done' as const }, { ...codex, state: 'done' as const }];
  const failed = [{ ...claude, state: 'done' as const }, { ...codex, state: 'failed' as const, error: 'npm error code EACCES' }];

  async function started() {
    await show([claude, codex]);
    server = running;
    await press('agent-update-start');
  }

  it('starts every offered agent and opens the list; the click is not the quiet date', async () => {
    await started();
    expect(posts).toEqual([['start', { slugs: ['claude-code', 'codex'] }]]);
    expect(card()).toHaveTextContent('Updating 1 of 2');
    expect(screen.getByTestId('agent-update-row-codex')).toHaveTextContent('CodexWhen idle');
    expect(localStorage.getItem(HELD_KEY)).toBeNull();
  });

  it('has no spinner and says When idle while it only waits', async () => {
    await started();
    await change(waiting);
    expect(card()).toHaveTextContent('1 agent update');
    await press('agent-update-title');
    expect(card()).toHaveTextContent('When idle');
    expect(card()!.querySelector('.session-spin')).toBeNull();
  });

  it('ends with a tick, leaves after 4 s, and starts the seven days', async () => {
    await started();
    await change(done);
    expect(card()).toHaveTextContent(/^2 agents updated$/);
    expect(held()).toBe(NOW + 7 * DAY);
    await pass(3900);
    expect(card()).not.toBeNull();
    await pass(500);
    expect(card()).toBeNull();
  });

  it('reads that arrive meanwhile do not keep the finished card up', async () => {
    await started();
    await change(done);
    await pass(3000);
    await change(done);
    await pass(1500);
    expect(card()).toBeNull();
  });

  it('can be closed at its end with the ×', async () => {
    await started();
    await change(done);
    await press('agent-update-close');
    expect(card()).toBeNull();
  });

  it('keeps an agent that was not part of the run on offer', async () => {
    await show([{ ...claude, state: 'running' }, codex]);
    await change([{ ...claude, state: 'done' }, codex]);
    expect(localStorage.getItem(HELD_KEY)).toBeNull();
    await pass(4500);
    expect(card()).toHaveTextContent('1 agent update');
  });

  it('closed, leaves the run in words beside Orbital’s own pill, and they bring it back', async () => {
    await started();
    await press('agent-update-close');
    expect(card()).toBeNull();
    expect(screen.getByTestId('sidebar-connection')).toHaveAttribute('data-state', 'update');
    const count = screen.getByTestId('agent-update-count');
    expect(count).toHaveTextContent('Updating agents 1/2');
    expect(count).toHaveAccessibleName('Updating agents 1/2');
    expect(count).toHaveAttribute('data-tip', 'Updating agents 1/2'); // it may be cut short there
    await change([{ ...claude, state: 'waiting' }]);
    expect(count).toHaveTextContent('1 agent update waiting');
    await press('agent-update-count');
    expect(card()).toHaveTextContent('1 agent update');
    expect(screen.queryByTestId('agent-update-count')).toBeNull();
  });

  it('the waiting words count the agents that wait, not the run', () => {
    const updates = {
      rows: [{ ...claude, state: 'done' as const }, { ...codex, state: 'waiting' as const },
        { ...codex, slug: 'pi', name: 'Pi', state: 'waiting' as const }],
      heldUntil: 0, quiet: false, ran: true, hidden: true, open: false, view: 'waiting' as const,
      start: vi.fn(), toggle: vi.fn(), close: vi.fn(), reopen: vi.fn(),
    };
    render(<LocaleProvider><AgentUpdateCount updates={updates} /></LocaleProvider>);
    const count = screen.getByTestId('agent-update-count');
    expect(count).toHaveTextContent('2 agent updates waiting');
    expect(count).not.toHaveAttribute('data-tip');
    fireEvent.click(count);
    expect(updates.reopen).toHaveBeenCalledTimes(1);
  });

  it('closed, ends in silence when all went well', async () => {
    await started();
    await press('agent-update-close');
    await change(done);
    expect(card()).toBeNull();
    expect(screen.queryByTestId('agent-update-count')).toBeNull();
    expect(held()).toBe(NOW + 7 * DAY);
  });

  it('closed, comes back when one fails', async () => {
    await started();
    await press('agent-update-close');
    await change(failed);
    expect(card()).toHaveTextContent('1 update failed');
    expect(screen.getByTestId('agent-update-row-codex')).toBeInTheDocument();
  });

  it('shows the installer’s words behind the mark, and retries only what failed', async () => {
    await show(failed);
    await press('agent-update-error-codex');
    expect(screen.getByTestId('agent-update-error')).toHaveTextContent('npm error code EACCES');
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByTestId('agent-update-error')).toBeNull();
    await press('agent-update-retry');
    expect(posts).toEqual([['start', { slugs: ['codex'] }]]);
  });

  it('names the command when the CLI is gone, and the reason when it could not be stopped', async () => {
    await show([{ ...codex, state: 'failed', error: 'npm error', command: 'npm install -g @openai/codex@latest' }]);
    await press('agent-update-error-codex');
    expect(screen.getByTestId('agent-update-error').textContent)
      .toBe('npm error\n\nnpm install -g @openai/codex@latest');
    await change([{ ...codex, state: 'failed', reason: 'could_not_stop', error: '' }]);
    expect(screen.getByTestId('agent-update-error'))
      .toHaveTextContent('Orbital could not stop Codex, so it was not updated.');
  });

  it('a closed failure is forgotten and does not come back as an offer', async () => {
    await show(failed);
    server = [codex];
    await press('agent-update-close');
    expect(posts).toEqual([['dismiss', {}]]);
    expect(card()).toBeNull();
    expect(held()).toBe(NOW + 7 * DAY);
  });
});
