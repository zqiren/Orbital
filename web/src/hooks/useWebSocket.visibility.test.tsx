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
  sent: unknown[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((e: { data: string }) => void) | null = null;
  onclose: ((e: { code: number }) => void) | null = null;
  onerror: (() => void) | null = null;
  constructor(public url: string) {
    FakeWS.instances.push(this);
  }
  send(data: string) {
    this.sent.push(JSON.parse(data));
  }
  close() {}
  open() {
    this.readyState = 1;
    this.onopen?.();
  }
}

function setVisibility(state: 'visible' | 'hidden') {
  Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => state });
  document.dispatchEvent(new Event('visibilitychange'));
}

// The computer skips a phone notification only while the page is on screen:
// the page says when it is hidden or visible again, and answers pings.
describe('event stream tells the computer whether the page is on screen', () => {
  beforeEach(() => {
    FakeWS.instances = [];
    (globalThis as unknown as { WebSocket: unknown }).WebSocket = FakeWS;
    Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => 'visible' });
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('says visible on open, hidden on lock, visible on return', () => {
    render(<WebSocketProvider><div /></WebSocketProvider>);
    const ws = FakeWS.instances[0];
    act(() => ws.open());
    expect(ws.sent).toEqual([{ type: 'visibility', hidden: false }]);
    act(() => setVisibility('hidden'));
    act(() => setVisibility('visible'));
    expect(ws.sent.slice(1)).toEqual([
      { type: 'visibility', hidden: true },
      { type: 'visibility', hidden: false },
    ]);
  });

  it('answers ping with pong', () => {
    render(<WebSocketProvider><div /></WebSocketProvider>);
    const ws = FakeWS.instances[0];
    act(() => ws.open());
    act(() => ws.onmessage?.({ data: JSON.stringify({ type: 'ping' }) }));
    expect(ws.sent).toContainEqual({ type: 'pong' });
  });

  it('sends nothing before the socket is open', () => {
    render(<WebSocketProvider><div /></WebSocketProvider>);
    act(() => setVisibility('hidden'));
    expect(FakeWS.instances[0].sent).toEqual([]);
  });
});
