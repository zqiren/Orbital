// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, waitFor, fireEvent, act } from '@testing-library/react';

const { apiMock, listeners } = vi.hoisted(() => ({
  apiMock: vi.fn(),
  listeners: new Map<string, Set<(e: unknown) => void>>(),
}));

vi.mock('../config', async (orig) => ({
  ...(await orig<typeof import('../config')>()),
  api: apiMock,
  isRemotePhone: false,
}));

vi.mock('../hooks/useWebSocket', () => ({
  useWebSocket: () => ({
    on: (type: string, fn: (e: unknown) => void) => {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type)!.add(fn);
    },
    off: (type: string, fn: (e: unknown) => void) => listeners.get(type)?.delete(fn),
    connectionState: 'connected',
    subscribe: () => {},
  }),
}));

import PairPhone from './PairPhone';

type Anywhere = Record<string, unknown>;

const OFF: Anywhere = {
  available: true, enabled: false, state: 'off', reason: null, detail: null,
  host: 'k7q2.orbphone.net', address: 'https://k7q2.orbphone.net', relay_connected: false,
  certificate: null, renew_error: null, unknown_certificate: null,
};
const ON: Anywhere = { ...OFF, enabled: true, state: 'on', relay_connected: true };

interface Daemon {
  caller: 'computer' | 'phone';
  via?: string;
  anywhere: Anywhere | 'missing';
  devices?: unknown[];
}

let calls: { path: string; method: string; body?: string }[] = [];

function daemon(d: Daemon) {
  calls = [];
  apiMock.mockImplementation(async (path: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET';
    calls.push({ path, method, body: init?.body as string | undefined });
    if (path === '/api/v2/pairing/me') return { caller: d.caller, via: d.via };
    if (path === '/api/v2/pairing/devices') return d.devices ?? [];
    if (path === '/api/v2/pairing/wifi-grant') return { grant: 'wifigrant', expires_in: 300, ip: '192.168.1.9' };
    if (path === '/api/v2/phone/anywhere' && method === 'GET') {
      if (d.anywhere === 'missing') throw new Error('404');
      return d.anywhere;
    }
    if (path === '/api/v2/phone/anywhere' && method === 'POST') {
      const enabled = JSON.parse(String(init?.body)).enabled;
      return enabled ? { ...OFF, enabled: true, state: 'turning_on' } : OFF;
    }
    if (path === '/api/v2/phone/anywhere/grant') {
      return { grant: 'g1', expires_in: 300, url: 'https://k7q2.orbphone.net/#pair=g1' };
    }
    if (path === '/api/v2/phone/anywhere/move') {
      return { url: 'https://k7q2.orbphone.net/#pair=moved', expires_in: 300 };
    }
    throw new Error('unexpected ' + path);
  });
}

function emit(type: string, e: unknown) {
  act(() => listeners.get(type)?.forEach((fn) => fn(e)));
}

beforeEach(() => {
  listeners.clear();
  apiMock.mockReset();
});

afterEach(() => {
  vi.useRealTimers();
});

describe('Settings → Phone on the computer (spec 211)', () => {
  it('no relay configured: no switch, the Wi-Fi QR as before', async () => {
    daemon({ caller: 'computer', anywhere: { available: false, state: 'off', reason: 'not_configured' } });
    render(<PairPhone />);
    const qr = await screen.findByTestId('pair-qr');
    expect(qr.getAttribute('data-url')).toMatch(/^http:\/\/192\.168\.1\.9(:\d+)?\/#pair=wifigrant$/);
    expect(screen.queryByTestId('anywhere-switch')).toBeNull();
  });

  it('an older daemon without the route: same as no relay', async () => {
    daemon({ caller: 'computer', anywhere: 'missing' });
    render(<PairPhone />);
    await screen.findByTestId('pair-qr');
    expect(screen.queryByTestId('anywhere-switch')).toBeNull();
  });

  it('switch off: the switch shows unchecked over the Wi-Fi QR', async () => {
    daemon({ caller: 'computer', anywhere: OFF });
    render(<PairPhone />);
    const sw = await screen.findByTestId('anywhere-switch');
    expect(sw.getAttribute('aria-checked')).toBe('false');
    expect((await screen.findByTestId('pair-qr')).getAttribute('data-url')).toContain('#pair=wifigrant');
    // The privacy line hides behind the sign.
    expect(screen.queryByText(/Encrypted end to end/)).toBeNull();
    fireEvent.click(screen.getByTestId('anywhere-hint'));
    expect(screen.getByText(/Encrypted end to end/)).toBeTruthy();
  });

  it('switch on: ONE QR, the anywhere address, never the Wi-Fi grant', async () => {
    daemon({ caller: 'computer', anywhere: ON });
    render(<PairPhone />);
    const qr = await screen.findByTestId('pair-qr');
    expect(qr.getAttribute('data-url')).toBe('https://k7q2.orbphone.net/#pair=g1');
    expect(calls.some((c) => c.path === '/api/v2/pairing/wifi-grant')).toBe(false);
    expect(screen.getByTestId('anywhere-switch').getAttribute('aria-checked')).toBe('true');
  });

  it('turning it on: posts, waits without a QR, then shows the anywhere QR on the event', async () => {
    daemon({ caller: 'computer', anywhere: OFF });
    render(<PairPhone />);
    fireEvent.click(await screen.findByTestId('anywhere-switch'));
    await screen.findByTestId('anywhere-turning-on');
    expect(calls.find((c) => c.path === '/api/v2/phone/anywhere' && c.method === 'POST')?.body).toBe(
      JSON.stringify({ enabled: true }),
    );
    expect(screen.queryByTestId('pair-qr')).toBeNull();
    emit('phone.anywhere.changed', { type: 'phone.anywhere.changed', state: ON });
    await waitFor(() =>
      expect(screen.getByTestId('pair-qr').getAttribute('data-url')).toBe('https://k7q2.orbphone.net/#pair=g1'),
    );
  });

  it('could not turn on: says so with the reason, and the Wi-Fi QR stays', async () => {
    daemon({ caller: 'computer', anywhere: { ...OFF, state: 'failed', reason: 'ca_unreachable' } });
    render(<PairPhone />);
    const line = await screen.findByTestId('anywhere-failed');
    expect(line.textContent).toBe("Couldn't turn on: Can't reach the certificate authority");
    expect(screen.getByTestId('anywhere-switch').getAttribute('aria-checked')).toBe('false');
    expect((await screen.findByTestId('pair-qr')).getAttribute('data-url')).toContain('#pair=wifigrant');
  });

  it('on with the relay link down: marked, QR kept', async () => {
    daemon({ caller: 'computer', anywhere: { ...ON, relay_connected: false } });
    render(<PairPhone />);
    expect((await screen.findByTestId('anywhere-offline')).textContent).toBe("Can't reach Orbital's server");
    expect((await screen.findByTestId('pair-qr')).getAttribute('data-url')).toContain('orbphone.net');
  });

  it('a certificate it did not ask for: warns', async () => {
    daemon({
      caller: 'computer',
      anywhere: { ...ON, unknown_certificate: { serial: '1', issuer: 'X', not_before: '', logged_at: '' } },
    });
    render(<PairPhone />);
    await screen.findByTestId('anywhere-unknown-cert');
  });

  it('turning it off: back to the Wi-Fi QR', async () => {
    daemon({ caller: 'computer', anywhere: ON });
    render(<PairPhone />);
    await screen.findByTestId('pair-qr');
    fireEvent.click(screen.getByTestId('anywhere-switch'));
    await waitFor(() =>
      expect(screen.getByTestId('pair-qr').getAttribute('data-url')).toContain('#pair=wifigrant'),
    );
  });
});

describe('Settings → Phone on a phone (spec 211)', () => {
  let hrefSet: string | null;
  const realLocation = window.location;
  beforeEach(() => {
    hrefSet = null;
    Object.defineProperty(window, 'location', {
      configurable: true,
      value: {
        ...realLocation,
        protocol: 'http:',
        port: '8000',
        set href(v: string) {
          hrefSet = v;
        },
        get href() {
          return 'http://192.168.1.9:8000/';
        },
      },
    });
  });
  afterEach(() => {
    Object.defineProperty(window, 'location', { configurable: true, value: realLocation });
  });

  it('paired on Wi-Fi with the switch on: one tap moves it over, no scan', async () => {
    daemon({ caller: 'phone', via: 'wifi', anywhere: ON });
    render(<PairPhone />);
    fireEvent.click(await screen.findByTestId('phone-move'));
    await waitFor(() => expect(hrefSet).toBe('https://k7q2.orbphone.net/#pair=moved'));
    expect(calls.some((c) => c.path === '/api/v2/phone/anywhere/move' && c.method === 'POST')).toBe(true);
    // A phone never gets a QR or the switch.
    expect(screen.queryByTestId('anywhere-switch')).toBeNull();
    expect(screen.queryByTestId('pair-qr')).toBeNull();
  });

  it('already on the anywhere address: no move offered', async () => {
    daemon({ caller: 'phone', via: 'anywhere', anywhere: ON });
    render(<PairPhone />);
    await waitFor(() => expect(calls.some((c) => c.path === '/api/v2/phone/anywhere')).toBe(true));
    expect(screen.queryByTestId('phone-move')).toBeNull();
  });

  it('switch off: no move offered', async () => {
    daemon({ caller: 'phone', via: 'wifi', anywhere: OFF });
    render(<PairPhone />);
    await waitFor(() => expect(calls.some((c) => c.path === '/api/v2/phone/anywhere')).toBe(true));
    expect(screen.queryByTestId('phone-move')).toBeNull();
  });
});
