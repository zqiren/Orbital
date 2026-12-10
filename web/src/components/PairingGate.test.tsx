// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, waitFor, act } from '@testing-library/react';
import PairingGate, { _resetPairingBoot } from './PairingGate';
import { notifyNotPaired } from '../pairing';

const SAFARI = 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1';
const WECHAT = 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148 MicroMessenger/8.0.50';

function answer(status: number, body: unknown = {}) {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
}

let calls: { url: string; method: string; body?: string }[];
let mePaired = true;

function mockDaemon(me: number) {
  calls = [];
  mePaired = me === 200;
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    calls.push({ url: String(url), method: init?.method ?? 'GET', body: init?.body as string | undefined });
    if (String(url).endsWith('/api/v2/pairing/redeem')) return answer(200, { phone_id: 'ph_1' });
    if (String(url).endsWith('/api/v2/pairing/me')) {
      return mePaired ? answer(200, { caller: 'phone' }) : answer(401, { detail: { code: 'not_paired' } });
    }
    return answer(404);
  }));
}

function setUserAgent(ua: string) {
  Object.defineProperty(window.navigator, 'userAgent', { value: ua, configurable: true });
}

describe('PairingGate', () => {
  beforeEach(() => {
    _resetPairingBoot();
    setUserAgent(SAFARI);
    window.history.replaceState(null, '', '/');
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('opens the app for this computer or a paired phone', async () => {
    mockDaemon(200);
    render(<PairingGate><div>the app</div></PairingGate>);
    expect(await screen.findByText('the app')).toBeTruthy();
    expect(calls.map((c) => c.method + ' ' + new URL(c.url).pathname)).toEqual(['GET /api/v2/pairing/me']);
  });

  it('shows only the scan screen to a device that is not paired', async () => {
    mockDaemon(401);
    render(<PairingGate><div>the app</div></PairingGate>);
    expect(await screen.findByTestId('pairing-screen')).toBeTruthy();
    expect(screen.queryByText('the app')).toBeNull();
    expect(screen.getByText(/Settings → Phone Pairing/)).toBeTruthy();
  });

  it('redeems the grant once, then removes it from the address', async () => {
    mockDaemon(200);
    window.history.replaceState(null, '', '/#pair=grant_123');
    render(<PairingGate><div>the app</div></PairingGate>);
    expect(await screen.findByText('the app')).toBeTruthy();
    const redeems = calls.filter((c) => c.url.endsWith('/api/v2/pairing/redeem'));
    expect(redeems).toHaveLength(1);
    expect(JSON.parse(redeems[0].body!)).toEqual({ grant: 'grant_123' });
    expect(window.location.hash).toBe('');
  });

  it('does not use the grant up inside WeChat and keeps it in the address', async () => {
    mockDaemon(401);
    setUserAgent(WECHAT);
    window.history.replaceState(null, '', '/#pair=grant_123');
    render(<PairingGate><div>the app</div></PairingGate>);
    expect(await screen.findByText('Open in your browser')).toBeTruthy();
    expect(calls).toHaveLength(0);
    expect(window.location.hash).toBe('#pair=grant_123');
  });

  it('drops to the scan screen when the phone is removed', async () => {
    mockDaemon(200);
    render(<PairingGate><div>the app</div></PairingGate>);
    expect(await screen.findByText('the app')).toBeTruthy();
    mePaired = false;                      // removed on the computer
    act(() => notifyNotPaired());
    await waitFor(() => expect(screen.queryByText('the app')).toBeNull());
    expect(screen.getByTestId('pairing-screen')).toBeTruthy();
  });

  it('a stale 401 from before the redeem does not hide the app', async () => {
    mockDaemon(200);
    window.history.replaceState(null, '', '/#pair=grant_123');
    render(<PairingGate><div>the app</div></PairingGate>);
    act(() => notifyNotPaired());          // an early call answered before the cookie existed
    expect(await screen.findByText('the app')).toBeTruthy();
    act(() => notifyNotPaired());          // late answer of that same early call
    await new Promise((r) => setTimeout(r, 20));
    expect(screen.getByText('the app')).toBeTruthy();
  });
});
