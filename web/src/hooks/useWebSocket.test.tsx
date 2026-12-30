// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// 1214 B1: the phone's socket recovers when the page comes back.
//
// iOS freezes a backgrounded page; when it is shown again its socket may be
// gone, closing late, or half-open (still OPEN, nothing arriving). The
// provider keeps the time of the last frame (the server pings every 30 s)
// and, on visible / pageshow / online, replaces a socket that cannot have
// survived at once with the backoff reset. While the page is visible a
// watchdog replaces a socket silent for 45 s. One attempt is in flight at a
// time, and a hidden page runs no watchdog.

import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { ReactNode } from 'react';

vi.mock('../config', () => ({
  BASE_URL: 'http://localhost:8000',
  WS_URL: 'ws://localhost:8000/ws',
  isRelayMode: false,
}));
const notPaired = vi.fn();
vi.mock('../pairing', () => ({
  CLOSE_REMOVED: 4401,
  notifyNotPaired: () => notPaired(),
}));

import {
  WebSocketProvider,
  useWebSocket,
  WS_RESUME_STALE_MS,
  WS_WATCHDOG_STALE_MS,
  WS_CONNECT_TIMEOUT_MS,
} from './useWebSocket';

class FakeWS {
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSING = 2;
  static CLOSED = 3;
  static all: FakeWS[] = [];
  readyState = FakeWS.CONNECTING;
  onopen: (() => void) | null = null;
  onmessage: ((e: { data: string }) => void) | null = null;
  onclose: ((e: { code: number }) => void) | null = null;
  onerror: (() => void) | null = null;
  sent: string[] = [];
  closeCalls = 0;
  constructor(public url: string) { FakeWS.all.push(this); }
  send(data: string) { this.sent.push(data); }
  close() {
    this.closeCalls += 1;
    this.readyState = FakeWS.CLOSED;
  }
  // Test drivers.
  open() { this.readyState = FakeWS.OPEN; this.onopen?.(); }
  frame(obj: unknown) { this.onmessage?.({ data: JSON.stringify(obj) }); }
  drop(code = 1006) { this.readyState = FakeWS.CLOSED; this.onclose?.({ code }); }
}

let visibility: DocumentVisibilityState = 'visible';
function setVisibility(v: DocumentVisibilityState) {
  visibility = v;
  document.dispatchEvent(new Event('visibilitychange'));
}

function wrapper({ children }: { children: ReactNode }) {
  return <WebSocketProvider>{children}</WebSocketProvider>;
}

function latest() {
  return FakeWS.all[FakeWS.all.length - 1];
}

async function advance(ms: number) {
  await act(async () => { await vi.advanceTimersByTimeAsync(ms); });
}

describe('useWebSocket: recovery when the page comes back (1214 B1)', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    FakeWS.all = [];
    notPaired.mockReset();
    visibility = 'visible';
    vi.stubGlobal('WebSocket', FakeWS);
    vi.stubGlobal('fetch', vi.fn(async () => ({ status: 200 })));
    Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => visibility });
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  function mountOpen() {
    const hook = renderHook(() => useWebSocket(), { wrapper });
    expect(FakeWS.all).toHaveLength(1);
    act(() => latest().open());
    expect(hook.result.current.connectionState).toBe('connected');
    return hook;
  }

  it('starts as connecting, not as a drop: disconnected is only ever a socket that closed', () => {
    const seen: string[] = [];
    const hook = renderHook(() => { const ws = useWebSocket(); seen.push(ws.connectionState); return ws; }, { wrapper });
    expect(seen).not.toContain('disconnected');
    expect(hook.result.current.connectionState).toBe('connecting');
    act(() => latest().drop());
    expect(hook.result.current.connectionState).toBe('disconnected');
  });

  it('a socket silent past 35 s is replaced the moment the page is shown, with no wait', async () => {
    const hook = mountOpen();
    const first = latest();
    setVisibility('hidden');
    // Frozen: nothing arrives, no close is reported (half-open).
    await advance(90_000);
    expect(FakeWS.all).toHaveLength(1); // a hidden page runs no watchdog
    act(() => setVisibility('visible'));
    expect(FakeWS.all).toHaveLength(2);
    expect(first.closeCalls).toBe(1);
    expect(hook.result.current.connectionState).toBe('connecting');
    act(() => latest().open());
    expect(hook.result.current.connectionState).toBe('connected');
  });

  it('a socket that received the server ping recently is kept on resume', async () => {
    mountOpen();
    setVisibility('hidden');
    await advance(30_000);
    act(() => latest().frame({ type: 'ping' }));
    expect(latest().sent).toContain(JSON.stringify({ type: 'pong' }));
    await advance(WS_RESUME_STALE_MS - 5_000);
    act(() => setVisibility('visible'));
    act(() => { window.dispatchEvent(new Event('pageshow')); });
    act(() => { window.dispatchEvent(new Event('online')); });
    expect(FakeWS.all).toHaveLength(1);
  });

  it('watchdog: a visible page whose socket is silent for 45 s reconnects; frames keep it alive', async () => {
    mountOpen();
    // Pings every 30 s: never stale.
    for (let i = 0; i < 4; i++) {
      await advance(30_000);
      act(() => latest().frame({ type: 'ping' }));
    }
    expect(FakeWS.all).toHaveLength(1);
    // The pings stop (half-open while visible).
    await advance(WS_WATCHDOG_STALE_MS + 6_000);
    expect(FakeWS.all).toHaveLength(2);
    // One replacement, not one per tick, while the new attempt connects.
    await advance(WS_CONNECT_TIMEOUT_MS - 1_000);
    expect(FakeWS.all).toHaveLength(2);
  });

  it('pageshow and online check too', async () => {
    mountOpen();
    setVisibility('hidden');
    await advance(WS_RESUME_STALE_MS + 1_000);
    act(() => { window.dispatchEvent(new Event('online')); });
    expect(FakeWS.all).toHaveLength(2);
    act(() => latest().open());
    setVisibility('hidden');
    await advance(WS_RESUME_STALE_MS + 1_000);
    act(() => { window.dispatchEvent(new Event('pageshow')); });
    expect(FakeWS.all).toHaveLength(3);
  });

  it('no storm: resume events while an attempt is connecting start no second one', async () => {
    mountOpen();
    setVisibility('hidden');
    await advance(60_000);
    act(() => setVisibility('visible'));
    expect(FakeWS.all).toHaveLength(2);
    for (let i = 0; i < 5; i++) {
      act(() => setVisibility('hidden'));
      act(() => setVisibility('visible'));
      act(() => { window.dispatchEvent(new Event('online')); });
      act(() => { window.dispatchEvent(new Event('pageshow')); });
    }
    expect(FakeWS.all).toHaveLength(2);
  });

  it('a socket that closed while hidden reconnects on resume instead of waiting out its backoff', async () => {
    mountOpen();
    // The daemon is unreachable for a while: the backoff climbs to 16 s.
    act(() => latest().drop());
    for (const delay of [1000, 2000, 4000, 8000]) {
      await advance(delay);
      act(() => latest().drop());
    }
    const count = FakeWS.all.length;
    setVisibility('hidden');
    await advance(3_000);
    expect(FakeWS.all).toHaveLength(count); // the 16 s retry is still pending
    act(() => setVisibility('visible'));
    expect(FakeWS.all).toHaveLength(count + 1);
    // The backoff was reset: a failure now retries after 1 s.
    act(() => latest().drop());
    await advance(1_000);
    expect(FakeWS.all).toHaveLength(count + 2);
  });

  it('the watchdog leaves a scheduled retry to its backoff', async () => {
    mountOpen();
    act(() => latest().drop());
    for (const delay of [1000, 2000, 4000, 8000]) {
      await advance(delay);
      act(() => latest().drop());
    }
    const count = FakeWS.all.length;
    await advance(15_000); // several watchdog ticks while the 16 s retry waits
    expect(FakeWS.all).toHaveLength(count);
    await advance(1_000);
    expect(FakeWS.all).toHaveLength(count + 1);
  });

  it('a removed phone is never reconnected', async () => {
    mountOpen();
    act(() => latest().drop(4401));
    expect(notPaired).toHaveBeenCalled();
    act(() => setVisibility('hidden'));
    act(() => setVisibility('visible'));
    act(() => { window.dispatchEvent(new Event('online')); });
    await advance(120_000);
    expect(FakeWS.all).toHaveLength(1);
  });
});
