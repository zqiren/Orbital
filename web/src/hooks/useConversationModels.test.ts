// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * 1125 — the pin menu's model picks, with and without a session.
 *
 * A fresh install lands in Quick Tasks with no session (no route session
 * id). The picks then read and write the project's own (item 158), which the
 * first send's new session starts on; inside a session they stay that
 * conversation's.
 */

import { act, renderHook, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const apiMock = vi.hoisted(() => vi.fn());
vi.mock('../config', () => ({ api: apiMock }));

import { __resetConversationModels, useConversationModels } from './useConversationModels';
import { __resetAgentAvailability, noteAccountsUpdated } from './useAgentAvailability';
import { shownWorkerMode } from '../utils/workerMode';

const ENTRIES = [{
  slug: 'claude-code',
  config: {},
  param_schema: {
    model: { allowed: ['sonnet', 'opus'], labels: { sonnet: 'Sonnet', opus: 'Opus' }, default: 'opus' },
    effort: { allowed: ['low', 'high'] },
  },
}];

let projectParams: Record<string, { model?: string; effort?: string }> = {};

beforeEach(() => {
  projectParams = {};
  apiMock.mockReset();
  apiMock.mockImplementation(async (path: string, init?: { method?: string; body?: string }) => {
    if (path === '/api/v2/settings/sub-agents') return ENTRIES;
    if (path === '/api/v2/settings') return { credential_cards: [], default_card_id: null };
    if (path === '/api/v2/agents/p1/sub-agent-params') {
      if (init?.method === 'PATCH') {
        const { slug, ...patch } = JSON.parse(init.body ?? '{}');
        const next = { ...(projectParams[slug] ?? {}) } as Record<string, string>;
        for (const [k, v] of Object.entries(patch)) {
          if (v) next[k] = v as string; else delete next[k];
        }
        projectParams = { ...projectParams, [slug]: next };
        return { slug, params: next };
      }
      return { params: projectParams };
    }
    if (path.startsWith('/api/v2/agents/p1/sessions/s1/sub-agent-params')) {
      if (init?.method === 'PATCH') return { params: { model: 'sonnet' } };
      return { params: {} };
    }
    throw new Error(`unexpected ${path}`);
  });
});

afterEach(() => __resetConversationModels());

describe('useConversationModels', () => {
  it('with no session, reads and writes the project pick', async () => {
    projectParams = { 'claude-code': { effort: 'high' } };
    const { result } = renderHook(() => useConversationModels('p1', undefined));
    act(() => result.current.refresh());
    await waitFor(() => expect(result.current.workers['claude-code']?.effort).toBe('high'));
    expect(result.current.workers['claude-code'].settingsModel).toBe('opus');

    let ok = false;
    await act(async () => {
      ok = await result.current.setWorkerParams('claude-code', { model: 'sonnet' });
    });
    expect(ok).toBe(true);
    expect(apiMock).toHaveBeenCalledWith('/api/v2/agents/p1/sub-agent-params', {
      method: 'PATCH', body: JSON.stringify({ slug: 'claude-code', model: 'sonnet' }),
    });
    expect(result.current.workers['claude-code']).toMatchObject({ model: 'sonnet', effort: 'high' });
  });

  it('inside a session, the conversation route as before', async () => {
    const { result } = renderHook(() => useConversationModels('p1', 's1'));
    act(() => result.current.refresh());
    await waitFor(() => expect(result.current.workers['claude-code']).toBeTruthy());
    await act(async () => {
      await result.current.setWorkerParams('claude-code', { model: 'sonnet' });
    });
    expect(apiMock).toHaveBeenCalledWith('/api/v2/agents/p1/sessions/s1/sub-agent-params', {
      method: 'PATCH', body: JSON.stringify({ slug: 'claude-code', model: 'sonnet' }),
    });
    expect(apiMock).not.toHaveBeenCalledWith('/api/v2/agents/p1/sub-agent-params', expect.anything());
    expect(result.current.workers['claude-code'].model).toBe('sonnet');
  });
});

describe('useConversationModels — a session opened from the project pick (2026-12-02)', () => {
  /** Session routes answer when released; everything else as in the suite. */
  function holdSessionParams(answers: Record<string, Record<string, { model?: string; effort?: string }>>) {
    const release: Record<string, () => void> = {};
    const base = apiMock.getMockImplementation()!;
    apiMock.mockImplementation(async (path: string, init?: { method?: string; body?: string }) => {
      const m = /^\/api\/v2\/agents\/p1\/sessions\/([^/]+)\/sub-agent-params$/.exec(path);
      if (m && !init?.method) {
        await new Promise<void>((resolve) => { release[m[1]] = resolve; });
        return { params: answers[m[1]] ?? {} };
      }
      return base(path, init);
    });
    return release;
  }

  it('the first send keeps the project pick on screen until the new session answers: no frame without it', async () => {
    projectParams = { 'claude-code': { effort: 'high' } };
    const release = holdSessionParams({ s9: { 'claude-code': { effort: 'high' } } });
    const seen: Array<string | null | undefined> = [];
    const { result, rerender } = renderHook(
      ({ sid }: { sid: string | undefined }) => {
        const models = useConversationModels('p1', sid);
        seen.push(models.workers['claude-code']?.effort);
        return models;
      },
      { initialProps: { sid: undefined as string | undefined } },
    );
    await waitFor(() => expect(result.current.workers['claude-code']?.effort).toBe('high'));
    seen.length = 0;
    rerender({ sid: 's9' });
    await waitFor(() => expect(release.s9).toBeTruthy());
    expect(seen.length).toBeGreaterThan(0);
    expect(seen.every((e) => e === 'high')).toBe(true);
    await act(async () => { release.s9(); });
    expect(result.current.workers['claude-code'].effort).toBe('high');
    expect(seen.every((e) => e === 'high')).toBe(true);
  });

  it('the session’s own answer then replaces the seed', async () => {
    projectParams = { 'claude-code': { effort: 'high' } };
    const release = holdSessionParams({ s9: { 'claude-code': { effort: 'low' } } });
    const { result, rerender } = renderHook(
      ({ sid }: { sid: string | undefined }) => useConversationModels('p1', sid),
      { initialProps: { sid: undefined as string | undefined } },
    );
    await waitFor(() => expect(result.current.workers['claude-code']?.effort).toBe('high'));
    rerender({ sid: 's9' });
    await waitFor(() => expect(release.s9).toBeTruthy());
    await act(async () => { release.s9(); });
    await waitFor(() => expect(result.current.workers['claude-code'].effort).toBe('low'));
  });

  it('another session never shows the previous session’s pick while its own loads', async () => {
    const release = holdSessionParams({
      sA: { 'claude-code': { effort: 'high', model: 'sonnet' } },
      sB: {},
    });
    const seen: Array<string | null | undefined> = [];
    const { result, rerender } = renderHook(
      ({ sid }: { sid: string | undefined }) => {
        const models = useConversationModels('p1', sid);
        seen.push(models.workers['claude-code']?.effort);
        return models;
      },
      { initialProps: { sid: 'sA' as string | undefined } },
    );
    act(() => result.current.refresh());
    await waitFor(() => expect(release.sA).toBeTruthy());
    await act(async () => { release.sA(); });
    await waitFor(() => expect(result.current.workers['claude-code']?.effort).toBe('high'));
    seen.length = 0;
    rerender({ sid: 'sB' });
    await waitFor(() => expect(release.sB).toBeTruthy());
    expect(seen.length).toBeGreaterThan(0);
    expect(seen.every((e) => e === null)).toBe(true);
    expect(result.current.workers['claude-code'].model).toBeNull();
    await act(async () => { release.sB(); });
    expect(result.current.workers['claude-code'].effort).toBeNull();
  });
});

// Spec 212: the params GET also says which account each agent with two or
// more accounts is on in this conversation. The switcher shows that and
// sends that; nothing is worked out on the client.
describe('useConversationModels — accounts (spec 212)', () => {
  afterEach(() => act(() => __resetAgentAvailability()));

  function sessionAccounts(answer: () => Record<string, string>) {
    const base = apiMock.getMockImplementation()!;
    apiMock.mockImplementation(async (path: string, init?: { method?: string; body?: string }) => {
      if (path === '/api/v2/agents/p1/sessions/s1/sub-agent-params' && !init?.method) {
        return { params: {}, accounts: answer() };
      }
      if (path === '/api/v2/agents/available') return [];
      return base(path, init);
    });
  }

  it('reads `accounts` from the session params', async () => {
    sessionAccounts(() => ({ 'claude-code': 'b' }));
    const { result } = renderHook(() => useConversationModels('p1', 's1'));
    act(() => result.current.refresh());
    await waitFor(() => expect(result.current.accounts).toEqual({ 'claude-code': 'b' }));
  });

  it('an older daemon (no field) reads as no answer', async () => {
    const { result } = renderHook(() => useConversationModels('p1', 's1'));
    act(() => result.current.refresh());
    await waitFor(() => expect(result.current.workers['claude-code']).toBeTruthy());
    expect(result.current.accounts).toEqual({});
  });

  it('re-reads after agent.accounts_updated', async () => {
    let answer: Record<string, string> = { 'claude-code': 'home' };
    sessionAccounts(() => answer);
    const { result } = renderHook(() => useConversationModels('p1', 's1'));
    act(() => result.current.refresh());
    await waitFor(() => expect(result.current.accounts).toEqual({ 'claude-code': 'home' }));
    answer = { 'claude-code': 'b' };
    await act(async () => { noteAccountsUpdated(); });
    await waitFor(() => expect(result.current.accounts).toEqual({ 'claude-code': 'b' }));
  });

  it('a session opened while the agent list is still loading still reads its own params', async () => {
    let releaseEntries: () => void = () => {};
    const base = apiMock.getMockImplementation()!;
    apiMock.mockImplementation(async (path: string, init?: { method?: string; body?: string }) => {
      if (path === '/api/v2/settings/sub-agents') {
        await new Promise<void>((r) => { releaseEntries = r; });
        return ENTRIES;
      }
      if (path === '/api/v2/agents/p1/sessions/s1/sub-agent-params' && !init?.method) {
        return { params: {}, accounts: { 'claude-code': 'b' } };
      }
      return base(path, init);
    });
    const { result, rerender } = renderHook(
      ({ sid }: { sid: string | undefined }) => useConversationModels('p1', sid),
      { initialProps: { sid: undefined as string | undefined } },
    );
    rerender({ sid: 's1' });
    await act(async () => { releaseEntries(); });
    await waitFor(() => expect(result.current.accounts).toEqual({ 'claude-code': 'b' }));
  });

  it('a pick shows at once (optimistic) until the next read', async () => {
    sessionAccounts(() => ({ 'claude-code': 'home' }));
    const { result } = renderHook(() => useConversationModels('p1', 's1'));
    act(() => result.current.refresh());
    await waitFor(() => expect(result.current.accounts).toEqual({ 'claude-code': 'home' }));
    act(() => result.current.setSessionAccount('claude-code', 'b'));
    expect(result.current.accounts).toEqual({ 'claude-code': 'b' });
  });
});

describe('useConversationModels — where a new worker starts in this project', () => {
  const CODEX = {
    slug: 'codex',
    permission_modes: {
      modes: [{ id: 'workspace', name: 'Default' }, { id: 'auto-review', name: 'Approve for me' }],
      default: 'workspace',
    },
  };

  /** The params GETs answer `extra` beside their params. */
  function answer(extra: Record<string, unknown>, params: Record<string, unknown> = {}) {
    apiMock.mockImplementation(async (path: string, init?: { method?: string; body?: string }) => {
      if (path === '/api/v2/settings/sub-agents') return [CODEX];
      if (path === '/api/v2/settings') return { credential_cards: [], default_card_id: null };
      if (init?.method === 'PATCH') return { params: { model: 'm' } };
      return { params, ...extra };
    });
  }

  it.each([undefined, 's1'])('the folder answer replaces the agent-wide default (session %s)', async (sid) => {
    answer({ start_modes: { codex: 'auto-review' } });
    const { result } = renderHook(() => useConversationModels('p1', sid));
    await waitFor(() => expect(result.current.modes.codex?.info.default).toBe('auto-review'));
    expect(result.current.modes.codex.pick).toBeNull();

    // Another pick keeps it, and it is never sent back.
    await act(async () => { await result.current.setWorkerParams('codex', { model: 'm' }); });
    expect(result.current.modes.codex.info.default).toBe('auto-review');
    const sent = apiMock.mock.calls.filter(([, init]) => init?.method === 'PATCH');
    expect(sent.map(([, init]) => JSON.parse(init.body))).toEqual([{ slug: 'codex', model: 'm' }]);
  });

  it.each([{}, { start_modes: null }, { start_modes: { codex: 3 } }])(
    'without a usable field, the agent-wide default (%j)', async (extra) => {
      answer(extra);
      const { result } = renderHook(() => useConversationModels('p1', 's1'));
      await waitFor(() => expect(result.current.modes.codex).toBeTruthy());
      await act(async () => {});
      expect(result.current.modes.codex.info.default).toBe('workspace');
    });

  it('the conversation pick still wins', async () => {
    answer({ start_modes: { codex: 'auto-review' } }, { codex: { mode: 'workspace' } });
    const { result } = renderHook(() => useConversationModels('p1', 's1'));
    await waitFor(() => expect(result.current.modes.codex?.pick).toBe('workspace'));
    expect(shownWorkerMode(result.current.modes.codex.info, result.current.modes.codex.pick, null)?.id)
      .toBe('workspace');
  });

  it('another conversation does not inherit it', async () => {
    const base = { params: {} };
    answer({});
    const settle = apiMock.getMockImplementation()!;
    apiMock.mockImplementation(async (path: string, init?: { method?: string; body?: string }) => (
      path.includes('/sessions/s1/') ? { ...base, start_modes: { codex: 'auto-review' } }
        : settle(path, init)));
    const { result, rerender } = renderHook(
      ({ sid }: { sid: string }) => useConversationModels('p1', sid), { initialProps: { sid: 's1' } });
    await waitFor(() => expect(result.current.modes.codex?.info.default).toBe('auto-review'));
    rerender({ sid: 's2' });
    expect(result.current.modes.codex.info.default).toBe('workspace');
  });

  it('a params answer that beat the first agent sweep is read again once it lands', async () => {
    let swept = false;
    answer({});
    const base = apiMock.getMockImplementation()!;
    apiMock.mockImplementation(async (path: string, init?: { method?: string; body?: string }) => {
      if (path === '/api/v2/settings/sub-agents') {
        await new Promise((resolve) => { setTimeout(resolve, 5); });
        swept = true;
      }
      if (path.endsWith('/sub-agent-params') && swept) {
        return { params: {}, start_modes: { codex: 'auto-review' } };
      }
      return base(path, init);
    });
    const { result } = renderHook(() => useConversationModels('p1', 's1'));
    await waitFor(() => expect(result.current.modes.codex?.info.default).toBe('auto-review'));
  });
});
