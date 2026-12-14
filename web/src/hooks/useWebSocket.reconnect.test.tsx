// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, act } from '@testing-library/react';
import { WebSocketProvider } from './useWebSocket';

class FakeWS {
  static instances: FakeWS[] = [];
  static OPEN = 1;
  readyState = 0;
  onopen: (() => void) | null = null;
  onmessage: ((e: { data: string }) => void) | null = null;
  onclose: ((e: { code: number }) => void) | null = null;
  onerror: (() => void) | null = null;
  constructor(public url: string) {
    FakeWS.instances.push(this);
  }
  send() {}
  close() {}
  drop() {
    this.onclose?.({ code: 1006 });
  }
}

// Spec 211: a phone whose computer was away reconnects as soon as it is back
// on the network or on screen, not after the backoff (up to 30 s).
describe('event stream reconnect', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    FakeWS.instances = [];
    (globalThis as unknown as { WebSocket: unknown }).WebSocket = FakeWS;
    vi.stubGlobal('fetch', vi.fn(async () => new Response('{}', { status: 200 })));
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it('retries at once on "online" while waiting out the backoff', () => {
    render(<WebSocketProvider><div /></WebSocketProvider>);
    expect(FakeWS.instances).toHaveLength(1);
    act(() => FakeWS.instances[0].drop());
    expect(FakeWS.instances).toHaveLength(1);
    act(() => {
      window.dispatchEvent(new Event('online'));
    });
    expect(FakeWS.instances).toHaveLength(2);
  });

  it('does nothing extra while connected', () => {
    render(<WebSocketProvider><div /></WebSocketProvider>);
    act(() => {
      window.dispatchEvent(new Event('online'));
      document.dispatchEvent(new Event('visibilitychange'));
    });
    expect(FakeWS.instances).toHaveLength(1);
  });
});
