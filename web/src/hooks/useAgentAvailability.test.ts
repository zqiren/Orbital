// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { act, renderHook } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

const { apiMock } = vi.hoisted(() => ({ apiMock: vi.fn() }));
vi.mock('../config', () => ({ api: apiMock }));

import {
  __resetAgentAvailability,
  applyQuotaUpdate,
  fetchAgentAvailability,
  noteAccountsUpdated,
  setAgentAvailability,
  settleInstalledAgents,
  useAccountsGeneration,
  useAgentAvailability,
  useInstalledAgents,
} from './useAgentAvailability';
import type { AvailableAccount, QuotaSnapshot } from '../types';

afterEach(() => {
  apiMock.mockReset();
  act(() => __resetAgentAvailability());
});

const codex = { slug: 'codex', name: 'Codex', installed: true };
const claude = { slug: 'claude-code', name: 'Claude Code', installed: true };

describe('useInstalledAgents', () => {
  it('is null until the first answer, then leaves out built-in and absent agents', () => {
    const { result } = renderHook(() => useInstalledAgents());
    expect(result.current).toBeNull();
    act(() => setAgentAvailability([
      { slug: 'built-in', name: 'Orbital', installed: true },
      claude,
      { ...codex, installed: false },
    ]));
    expect(result.current).toEqual([{ slug: 'claude-code', name: 'Claude Code' }]);
  });

  it('carries beta into the pin menu rows only when the daemon says true', () => {
    const { result } = renderHook(() => useInstalledAgents());
    act(() => setAgentAvailability([
      { ...claude, beta: false },
      { slug: 'grok', name: 'Grok Build', installed: true, beta: true },
    ]));
    expect(result.current).toEqual([
      { slug: 'claude-code', name: 'Claude Code' },
      { slug: 'grok', name: 'Grok Build', beta: true },
    ]);
  });

  it('picks up an agent that appears on a later fetch, without a reload', async () => {
    // The report: Codex located in Settings never reached the pin menu.
    const { result } = renderHook(() => useInstalledAgents());
    apiMock.mockResolvedValueOnce([claude, { ...codex, installed: false }]);
    await act(async () => { await fetchAgentAvailability(); });
    expect(result.current?.map((a) => a.slug)).toEqual(['claude-code']);

    apiMock.mockResolvedValueOnce([claude, codex]);
    await act(async () => { await fetchAgentAvailability(); });
    expect(result.current?.map((a) => a.slug)).toEqual(['claude-code', 'codex']);
  });

  it('keeps the same array when the set is unchanged, so quota pushes cost no re-render', () => {
    const { result } = renderHook(() => useInstalledAgents());
    act(() => setAgentAvailability([codex]));
    const first = result.current;
    act(() => setAgentAvailability([codex]));
    act(() => applyQuotaUpdate('codex', null));
    expect(result.current).toBe(first);
  });

  it('settles a failed first load on empty, and a failed refetch keeps the list', () => {
    const { result } = renderHook(() => useInstalledAgents());
    act(() => settleInstalledAgents());
    expect(result.current).toEqual([]);
    act(() => setAgentAvailability([codex]));
    act(() => settleInstalledAgents());
    expect(result.current).toEqual([{ slug: 'codex', name: 'Codex' }]);
  });
});

// Spec 212: usage per account. `quota` on the entry stays the default
// account's (old clients); each account carries its own.
describe('accounts (spec 212)', () => {
  const q = (observed: string, used = 10): QuotaSnapshot => ({
    agent: 'claude-code', observed_at: observed, plan: 'max', limited: false,
    windows: [{ kind: 'five_hour', used_pct: used, resets_at: null }],
  });
  const acct = (id: string, o: Partial<AvailableAccount> = {}): AvailableAccount => ({
    id, label: null, email: null, is_default: false, signed_in: true, avoided: false, quota: null, ...o,
  });

  it("a push for an added account updates that account, not the agent's quota", () => {
    const { result } = renderHook(() => useAgentAvailability());
    const homeQ = q('2026-12-09T10:00:00Z');
    act(() => setAgentAvailability([{ ...claude, quota: homeQ, accounts: [acct('home', { is_default: true, quota: homeQ }), acct('b')] }]));
    const bQ = q('2026-12-09T11:00:00Z', 50);
    act(() => applyQuotaUpdate('claude-code', bQ, 'b'));
    const info = result.current['claude-code'];
    expect(info.quota).toBe(homeQ);
    expect(info.accounts?.find((a) => a.id === 'b')?.quota).toBe(bQ);
  });

  it('a push without an account is home: its account, and the agent quota while home is the default', () => {
    const { result } = renderHook(() => useAgentAvailability());
    act(() => setAgentAvailability([{ ...claude, accounts: [acct('home', { is_default: true }), acct('b')] }]));
    const homeQ = q('2026-12-09T11:00:00Z');
    act(() => applyQuotaUpdate('claude-code', homeQ));
    expect(result.current['claude-code'].quota).toBe(homeQ);
    expect(result.current['claude-code'].accounts?.[0].quota).toBe(homeQ);
  });

  it("a push for the default account also moves the agent's quota", () => {
    const { result } = renderHook(() => useAgentAvailability());
    act(() => setAgentAvailability([{ ...claude, accounts: [acct('home'), acct('b', { is_default: true })] }]));
    const bQ = q('2026-12-09T11:00:00Z');
    act(() => applyQuotaUpdate('claude-code', bQ, 'b'));
    expect(result.current['claude-code'].quota).toBe(bQ);
  });

  it("a refetch keeps an account's pushed reading when it is newer than the response's", () => {
    const { result } = renderHook(() => useAgentAvailability());
    const list = [acct('home', { is_default: true }), acct('b', { quota: q('2026-12-09T09:00:00Z') })];
    act(() => setAgentAvailability([{ ...claude, accounts: list }]));
    const pushed = q('2026-12-09T12:00:00Z', 70);
    act(() => applyQuotaUpdate('claude-code', pushed, 'b'));
    act(() => setAgentAvailability([{ ...claude, accounts: list }]));
    expect(result.current['claude-code'].accounts?.[1].quota).toBe(pushed);
  });

  it('accounts_updated bumps the generation and refetches the list', async () => {
    apiMock.mockResolvedValue([claude]);
    const { result } = renderHook(() => useAccountsGeneration());
    const before = result.current;
    await act(async () => { noteAccountsUpdated(); });
    expect(result.current).toBe(before + 1);
    expect(apiMock).toHaveBeenCalledWith('/api/v2/agents/available');
  });
});
