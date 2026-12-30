// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, waitFor, fireEvent, act } from '@testing-library/react';

const { apiMock, listeners, ws } = vi.hoisted(() => ({
  apiMock: vi.fn(),
  listeners: new Map<string, Set<(e: unknown) => void>>(),
  ws: { connectionState: 'connected' as 'connected' | 'connecting' | 'disconnected' },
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
    connectionState: ws.connectionState,
    subscribe: () => {},
  }),
}));

import { ApiError } from '../config';
import PairPhone from './PairPhone';

type Anywhere = Record<string, unknown>;

const OFF: Anywhere = {
  available: true, enabled: false, state: 'off', reason: null, detail: null,
  host: 'k7q2.orbphone.net', address: 'https://k7q2.orbphone.net', relay_connected: false,
  certificate: null, renew_error: null, unknown_certificate: null,
};
const ON: Anywhere = { ...OFF, enabled: true, state: 'on', relay_connected: true };

const WIFI_PHONE = { phone_id: 'w1', paired_at: '2026-12-01T00:00:00Z', name: 'Old iPhone', kind: 'wifi' };
const ANY_PHONE = { phone_id: 'a1', paired_at: '2026-12-02T00:00:00Z', name: 'iPhone', kind: 'anywhere' };

const GRANT = '/api/v2/phone/anywhere/grant';
const WIFI_GRANT = '/api/v2/pairing/wifi-grant';

interface Daemon {
  caller: 'computer' | 'phone';
  via?: string;
  /** 'missing': an older daemon (404). 'down': the request fails (no answer). */
  anywhere: Anywhere | 'missing' | 'down';
  devices?: unknown[];
  /** What the code route answers; default a code. A function is called per request. */
  grant?: () => Promise<unknown> | unknown;
  /** What the Wi-Fi code route answers; default a code. */
  wifi?: () => Promise<unknown> | unknown;
}

let calls: { path: string; method: string; body?: string }[] = [];
let d: Daemon;

function daemon(next: Daemon) {
  d = next;
  calls = [];
  let n = 0;
  apiMock.mockImplementation(async (path: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET';
    calls.push({ path, method, body: init?.body as string | undefined });
    if (path === '/api/v2/pairing/me') return { caller: d.caller, via: d.via };
    if (path === '/api/v2/pairing/devices') return d.devices ?? [];
    if (path.startsWith('/api/v2/pairing/devices/') && method === 'DELETE') return undefined;
    if (path === WIFI_GRANT) return d.wifi ? d.wifi() : { grant: 'wifigrant', expires_in: 300, ip: '192.168.1.9' };
    if (path === '/api/v2/phone/anywhere' && method === 'GET') {
      if (d.anywhere === 'missing') throw new ApiError(404, 'Not Found');
      if (d.anywhere === 'down') throw new TypeError('Failed to fetch');
      return d.anywhere;
    }
    if (path === GRANT && method === 'POST') {
      if (d.grant) return d.grant();
      n += 1;
      return { grant: `g${n}`, expires_in: 300, url: `https://k7q2.orbphone.net/#pair=g${n}` };
    }
    if (path === '/api/v2/phone/anywhere/move') {
      return { url: 'https://k7q2.orbphone.net/#pair=moved', expires_in: 300 };
    }
    throw new Error('unexpected ' + method + ' ' + path);
  });
}

/** The refusal of spec 240 §5.2, as `api` throws it. */
function refused(reason?: string) {
  return new ApiError(409, JSON.stringify(reason ? { code: 'anywhere_failed', reason } : { code: 'anywhere_failed' }));
}

function posts(path: string) {
  return calls.filter((c) => c.path === path && c.method === 'POST').length;
}

function emit(type: string, e: unknown = { type }) {
  act(() => listeners.get(type)?.forEach((fn) => fn(e)));
}

/** The card on the computer, settled on its resting button. */
async function resting() {
  const button = await screen.findByTestId('connect-phone');
  expect(screen.getByTestId('pair-card').getAttribute('data-view')).toBe('resting');
  return button;
}

/** The any-network QR. The Wi-Fi one shows first, while it is prepared. */
async function anyNetworkQr() {
  await waitFor(() => expect(screen.getByTestId('pair-card').getAttribute('data-view')).toBe('code'));
  return screen.getByTestId('pair-qr');
}

async function flush() {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
}

beforeEach(() => {
  listeners.clear();
  apiMock.mockReset();
  ws.connectionState = 'connected';
});

afterEach(() => {
  vi.useRealTimers();
});

describe('Settings → Phone on the computer, no relay configured (spec 210 behaviour kept)', () => {
  it('the Wi-Fi QR on mount, no button', async () => {
    daemon({ caller: 'computer', anywhere: { available: false, state: 'off', reason: 'not_configured' } });
    render(<PairPhone />);
    const qr = await screen.findByTestId('pair-qr');
    expect(qr.getAttribute('data-url')).toMatch(/^http:\/\/192\.168\.1\.9(:\d+)?\/#pair=wifigrant$/);
    expect(screen.queryByTestId('connect-phone')).toBeNull();
    expect(posts(GRANT)).toBe(0);
  });

  it('an older daemon without the route: same as no relay', async () => {
    daemon({ caller: 'computer', anywhere: 'missing' });
    render(<PairPhone />);
    await screen.findByTestId('pair-qr');
    expect(screen.queryByTestId('connect-phone')).toBeNull();
  });

  it('a pairing makes a fresh Wi-Fi QR, as before', async () => {
    daemon({ caller: 'computer', anywhere: { available: false } });
    render(<PairPhone />);
    await screen.findByTestId('pair-qr');
    expect(posts(WIFI_GRANT)).toBe(1);
    emit('pairing.changed');
    await waitFor(() => expect(posts(WIFI_GRANT)).toBe(2));
  });
});

describe('Settings → Phone on the computer: Connect a phone (spec 240)', () => {
  it('mounting asks for no code of either kind, and shows the button', async () => {
    daemon({ caller: 'computer', anywhere: OFF });
    render(<PairPhone />);
    const button = await resting();
    expect(button.textContent).toBe('Connect a phone');
    await flush();
    expect(calls.filter((c) => c.method !== 'GET')).toEqual([]);
    expect(screen.queryByTestId('pair-qr')).toBeNull();
    expect(screen.queryByRole('switch')).toBeNull();
  });

  it('the same with phones already paired and access already on', async () => {
    daemon({ caller: 'computer', anywhere: ON, devices: [WIFI_PHONE, ANY_PHONE] });
    render(<PairPhone />);
    await resting();
    expect(await screen.findAllByTestId('paired-phone')).toHaveLength(2);
    await flush();
    expect(calls.filter((c) => c.method !== 'GET')).toEqual([]);
    expect(screen.queryByTestId('pair-qr')).toBeNull();
  });

  it('the resting card says what the button gives, with the privacy line behind the sign', async () => {
    daemon({ caller: 'computer', anywhere: OFF });
    render(<PairPhone />);
    await resting();
    const card = screen.getByTestId('pair-card');
    expect(card.textContent).toContain('Scan to open Orbital on your phone');
    expect(card.textContent).toContain('Any network');
    expect(screen.queryByText(/Encrypted end to end/)).toBeNull();
    expect(screen.getByTestId('anywhere-hint')).toHaveAccessibleName('About the connection');
    fireEvent.click(screen.getByTestId('anywhere-hint'));
    expect(screen.getByText(/Encrypted end to end/)).toBeTruthy();
  });

  it('press: the Wi-Fi QR at once with a line, then the any-network QR from the call\'s own answer', async () => {
    let answer!: (v: unknown) => void;
    daemon({ caller: 'computer', anywhere: OFF, grant: () => new Promise((r) => (answer = r)) });
    render(<PairPhone />);
    fireEvent.click(await resting());
    expect((await screen.findByTestId('anywhere-preparing')).textContent).toBe(
      'Still preparing the any-network code. This code works on the same Wi-Fi only',
    );
    expect(screen.getByTestId('pair-qr').getAttribute('data-url')).toContain('#pair=wifigrant');
    expect(screen.getByTestId('pair-card').textContent).toContain('Connect your phone to the same Wi-Fi network');
    expect(screen.queryByTestId('connect-retry')).toBeNull();
    expect(screen.queryByTestId('connect-phone')).toBeNull();
    expect(posts(GRANT)).toBe(1);

    await act(async () => answer({ grant: 'g1', expires_in: 300, url: 'https://k7q2.orbphone.net/#pair=g1' }));
    const qr = await anyNetworkQr();
    expect(qr.getAttribute('data-url')).toBe('https://k7q2.orbphone.net/#pair=g1');
    expect(screen.getAllByTestId('pair-qr')).toHaveLength(1);
    expect(screen.queryByTestId('anywhere-preparing')).toBeNull();
    expect(screen.getByTestId('pair-card').textContent).toContain('Any network');
    expect(posts(WIFI_GRANT)).toBe(1);
    expect(posts(GRANT)).toBe(1);
  });

  it('a Wi-Fi code that arrives after the any-network one does not replace it', async () => {
    let wifi!: (v: unknown) => void;
    daemon({ caller: 'computer', anywhere: OFF, wifi: () => new Promise((r) => (wifi = r)) });
    render(<PairPhone />);
    fireEvent.click(await resting());
    await anyNetworkQr();
    await act(async () => wifi({ grant: 'wifigrant', expires_in: 300, ip: '192.168.1.9' }));
    expect(screen.getByTestId('pair-qr').getAttribute('data-url')).toBe('https://k7q2.orbphone.net/#pair=g1');
  });

  it('no LAN address: "Preparing the code…" while it waits', async () => {
    daemon({
      caller: 'computer', anywhere: OFF,
      grant: () => new Promise(() => {}),
      wifi: () => ({ grant: 'wifigrant', expires_in: 300, ip: null }),
    });
    render(<PairPhone />);
    fireEvent.click(await resting());
    await flush();
    expect(screen.getByTestId('connect-working').textContent).toBe('Preparing the code…');
    expect(screen.queryByTestId('pair-qr')).toBeNull();
  });

  it('a phone that scans the Wi-Fi QR first: back to the button, and the late any-network code is dropped', async () => {
    let answer!: (v: unknown) => void;
    daemon({ caller: 'computer', anywhere: OFF, grant: () => new Promise((r) => (answer = r)) });
    render(<PairPhone />);
    fireEvent.click(await resting());
    await screen.findByTestId('anywhere-preparing');
    d.devices = [WIFI_PHONE];
    emit('pairing.changed');
    await resting();
    await act(async () => answer({ grant: 'g1', expires_in: 300, url: 'https://k7q2.orbphone.net/#pair=g1' }));
    expect(screen.getByTestId('connect-phone')).toBeTruthy();
    expect(screen.queryByTestId('pair-qr')).toBeNull();
  });

  it('the Wi-Fi code\'s five minutes run from when it was made, not from the failure', async () => {
    let fail!: (e: unknown) => void;
    daemon({ caller: 'computer', anywhere: OFF, grant: () => new Promise((_, r) => (fail = r)) });
    render(<PairPhone />);
    await resting();
    vi.useFakeTimers();
    fireEvent.click(screen.getByTestId('connect-phone'));
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    await act(async () => { await vi.advanceTimersByTimeAsync(100_000); });
    await act(async () => { fail(refused('ca_unreachable')); await vi.advanceTimersByTimeAsync(0); });
    expect(screen.getByTestId('anywhere-fallback')).toBeTruthy();
    await act(async () => { await vi.advanceTimersByTimeAsync(199_000); });
    expect(screen.getByTestId('pair-qr')).toBeTruthy();
    await act(async () => { await vi.advanceTimersByTimeAsync(1_000); });
    expect(screen.getByTestId('connect-phone')).toBeTruthy();
  });

  it('Retry keeps a QR on the card while it asks again', async () => {
    let n = 0;
    daemon({
      caller: 'computer', anywhere: OFF,
      grant: () => { if (n++ === 0) throw refused('relay_unreachable'); return new Promise(() => {}); },
      wifi: () => (n < 2 ? { grant: 'wifigrant', expires_in: 300, ip: '192.168.1.9' } : new Promise(() => {})),
    });
    render(<PairPhone />);
    fireEvent.click(await resting());
    fireEvent.click(await screen.findByTestId('connect-retry'));
    expect(screen.getByTestId('anywhere-preparing')).toBeTruthy();
    expect(screen.getByTestId('pair-qr')).toBeTruthy();
  });

  it('it failed: the Wi-Fi QR, the reason with "same Wi-Fi only", and Retry asks again', async () => {
    let fail = true;
    daemon({
      caller: 'computer',
      anywhere: OFF,
      grant: () => {
        if (fail) throw refused('relay_unreachable');
        return { grant: 'g2', expires_in: 300, url: 'https://k7q2.orbphone.net/#pair=g2' };
      },
    });
    render(<PairPhone />);
    fireEvent.click(await resting());
    const line = await screen.findByTestId('anywhere-fallback');
    expect(line.textContent).toBe("Can't reach Orbital's server. This code works on the same Wi-Fi only");
    expect(screen.getByTestId('pair-qr').getAttribute('data-url')).toContain('#pair=wifigrant');
    expect(screen.getByTestId('pair-card').getAttribute('data-view')).toBe('fallback');
    expect(posts(WIFI_GRANT)).toBe(1);

    fail = false;
    fireEvent.click(screen.getByTestId('connect-retry'));
    await waitFor(() =>
      expect(screen.getByTestId('pair-qr').getAttribute('data-url')).toBe('https://k7q2.orbphone.net/#pair=g2'),
    );
    expect(screen.queryByTestId('anywhere-fallback')).toBeNull();
    expect(posts(GRANT)).toBe(2);
  });

  it('a failure with no reason it knows: the plain line', async () => {
    daemon({ caller: 'computer', anywhere: OFF, grant: () => { throw refused('internal'); } });
    render(<PairPhone />);
    fireEvent.click(await resting());
    expect((await screen.findByTestId('anywhere-fallback')).textContent).toBe(
      "Phones can't use other networks right now. This code works on the same Wi-Fi only",
    );
    expect(screen.getByTestId('connect-retry')).toBeTruthy();
  });

  it('the daemon went away: "Couldn\'t make the code" with Retry', async () => {
    daemon({ caller: 'computer', anywhere: OFF, grant: () => { throw new TypeError('Failed to fetch'); } });
    render(<PairPhone />);
    fireEvent.click(await resting());
    expect((await screen.findByTestId('connect-error')).textContent).toContain("Couldn't make the code");
    expect(screen.queryByTestId('pair-qr')).toBeNull();
    d.grant = undefined;
    fireEvent.click(screen.getByTestId('connect-retry'));
    await anyNetworkQr();
  });

  it('a new phone in the list returns the card to the button, with no new request', async () => {
    daemon({ caller: 'computer', anywhere: OFF });
    render(<PairPhone />);
    fireEvent.click(await resting());
    await anyNetworkQr();
    d.devices = [ANY_PHONE];
    emit('pairing.changed');
    await resting();
    expect(await screen.findAllByTestId('paired-phone')).toHaveLength(1);
    await flush();
    expect(posts(GRANT)).toBe(1);
    expect(posts(WIFI_GRANT)).toBe(1);
  });

  it('removing a phone returns the card to the button: its codes are gone', async () => {
    daemon({ caller: 'computer', anywhere: ON, devices: [WIFI_PHONE, ANY_PHONE] });
    render(<PairPhone />);
    fireEvent.click(await resting());
    await anyNetworkQr();
    fireEvent.click(screen.getAllByText('Remove')[0]);
    await waitFor(() => expect(calls.some((c) => c.method === 'DELETE')).toBe(true));
    d.devices = [ANY_PHONE];
    emit('pairing.changed'); // what the daemon sends after a removal
    await resting();
    await flush();
    expect(posts(GRANT)).toBe(1);
  });

  it('the code expires: back to the button, no renewal', async () => {
    daemon({ caller: 'computer', anywhere: OFF });
    render(<PairPhone />);
    await resting();
    vi.useFakeTimers();
    fireEvent.click(screen.getByTestId('connect-phone'));
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(screen.getByTestId('pair-qr')).toBeTruthy();
    await act(async () => { await vi.advanceTimersByTimeAsync(299_000); });
    expect(screen.getByTestId('pair-qr')).toBeTruthy();
    await act(async () => { await vi.advanceTimersByTimeAsync(1_000); });
    expect(screen.queryByTestId('pair-qr')).toBeNull();
    expect(screen.getByTestId('connect-phone')).toBeTruthy();
    await act(async () => { await vi.advanceTimersByTimeAsync(600_000); });
    expect(posts(GRANT)).toBe(1);
    expect(posts(WIFI_GRANT)).toBe(1);
  });

  it('the link to the daemon comes back after a drop: back to the button', async () => {
    daemon({ caller: 'computer', anywhere: OFF });
    const view = render(<PairPhone />);
    fireEvent.click(await resting());
    await anyNetworkQr();

    ws.connectionState = 'disconnected';
    view.rerender(<PairPhone />);
    expect(screen.getByTestId('pair-qr')).toBeTruthy();
    ws.connectionState = 'connecting';
    view.rerender(<PairPhone />);
    expect(screen.getByTestId('pair-qr')).toBeTruthy();

    ws.connectionState = 'connected';
    view.rerender(<PairPhone />);
    await resting();
    await flush();
    expect(posts(GRANT)).toBe(1);
  });

  it('the first connection of the page is not "coming back"', async () => {
    ws.connectionState = 'connecting';
    daemon({ caller: 'computer', anywhere: OFF });
    const view = render(<PairPhone />);
    fireEvent.click(await resting());
    await anyNetworkQr();
    ws.connectionState = 'connected';
    view.rerender(<PairPhone />);
    await flush();
    expect(screen.getByTestId('pair-qr')).toBeTruthy();
  });

  it('an answer that arrives after the card went back to the button is dropped', async () => {
    let answer!: (v: unknown) => void;
    daemon({ caller: 'computer', anywhere: OFF, grant: () => new Promise((r) => (answer = r)) });
    render(<PairPhone />);
    fireEvent.click(await resting());
    await screen.findByTestId('anywhere-preparing');
    emit('pairing.changed'); // a removal in another window: the daemon discards the codes
    await resting();
    await act(async () => answer({ grant: 'g1', expires_in: 300, url: 'https://k7q2.orbphone.net/#pair=g1' }));
    expect(screen.queryByTestId('pair-qr')).toBeNull();
    expect(screen.getByTestId('connect-phone')).toBeTruthy();
  });

  it('a certificate it did not ask for: says to remove the paired phones', async () => {
    daemon({
      caller: 'computer',
      anywhere: { ...ON, unknown_certificate: { serial: '1', issuer: 'X', not_before: '', logged_at: '' } },
    });
    render(<PairPhone />);
    const warn = await screen.findByTestId('anywhere-unknown-cert');
    expect(warn.textContent).toBe(
      "A certificate this computer didn't request was issued for its address. Remove the paired phones, then send feedback from Settings",
    );
    expect(warn.textContent).not.toMatch(/off and on/);
  });

  it('any-network phones paired and the tunnel down: the reason shows; with none paired it does not', async () => {
    daemon({ caller: 'computer', anywhere: { ...ON, relay_connected: false }, devices: [ANY_PHONE] });
    const view = render(<PairPhone />);
    expect((await screen.findByTestId('anywhere-offline')).textContent).toBe("Can't reach Orbital's server");
    view.unmount();

    daemon({ caller: 'computer', anywhere: { ...ON, relay_connected: false }, devices: [WIFI_PHONE] });
    render(<PairPhone />);
    await resting();
    await screen.findByTestId('paired-phone');
    expect(screen.queryByTestId('anywhere-offline')).toBeNull();
  });

  it('any-network phones paired and access failed: the daemon\'s reason', async () => {
    daemon({ caller: 'computer', anywhere: { ...OFF, state: 'failed', reason: 'ca_unreachable' }, devices: [ANY_PHONE] });
    render(<PairPhone />);
    expect((await screen.findByTestId('anywhere-offline')).textContent).toBe("Can't reach the certificate authority");
  });
});

describe('a failed state request is not "no relay configured"', () => {
  it('the first request fails: no card and no code of either kind; the card is chosen when the link returns', async () => {
    ws.connectionState = 'disconnected';
    daemon({ caller: 'computer', anywhere: 'down' });
    const view = render(<PairPhone />);
    await waitFor(() => expect(calls.some((c) => c.path === '/api/v2/pairing/me')).toBe(true));
    await flush();
    expect(screen.queryByTestId('pair-card')).toBeNull();
    expect(posts(WIFI_GRANT)).toBe(0);
    expect(posts(GRANT)).toBe(0);

    d.anywhere = OFF;
    ws.connectionState = 'connected';
    view.rerender(<PairPhone />);
    await resting();
    expect(posts(WIFI_GRANT)).toBe(0);
  });

  it('the first request fails with the link up: asked again shortly, then the card', async () => {
    vi.useFakeTimers();
    daemon({ caller: 'computer', anywhere: 'down' });
    render(<PairPhone />);
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(screen.queryByTestId('pair-card')).toBeNull();
    d.anywhere = OFF;
    await act(async () => { await vi.advanceTimersByTimeAsync(1600); });
    expect(screen.getByTestId('connect-phone')).toBeTruthy();
    expect(posts(WIFI_GRANT)).toBe(0);
  });

  it('a poll fails while the code is prepared: the card stays, the answer still lands, no second Wi-Fi code', async () => {
    let answer!: (v: unknown) => void;
    daemon({ caller: 'computer', anywhere: OFF, grant: () => new Promise((r) => (answer = r)) });
    render(<PairPhone />);
    await resting();
    vi.useFakeTimers();
    fireEvent.click(screen.getByTestId('connect-phone'));
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(screen.getByTestId('anywhere-preparing')).toBeTruthy();
    // The daemon says it is turning on; the page polls; the poll fails.
    emit('phone.anywhere.changed', { type: 'phone.anywhere.changed', state: { ...OFF, state: 'turning_on' } });
    d.anywhere = 'down';
    const before = calls.filter((c) => c.path === '/api/v2/phone/anywhere').length;
    await act(async () => { await vi.advanceTimersByTimeAsync(3200); });
    expect(calls.filter((c) => c.path === '/api/v2/phone/anywhere').length).toBeGreaterThan(before);
    expect(screen.getByTestId('anywhere-preparing')).toBeTruthy();
    expect(posts(WIFI_GRANT)).toBe(1);

    await act(async () => {
      answer({ grant: 'g1', expires_in: 300, url: 'https://k7q2.orbphone.net/#pair=g1' });
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(screen.getByTestId('pair-qr').getAttribute('data-url')).toBe('https://k7q2.orbphone.net/#pair=g1');
    expect(posts(GRANT)).toBe(1);
  });

  it('the state is asked again when the link returns after a drop', async () => {
    daemon({ caller: 'computer', anywhere: OFF, devices: [ANY_PHONE] });
    const view = render(<PairPhone />);
    await resting();
    expect(screen.queryByTestId('anywhere-offline')).toBeNull();
    ws.connectionState = 'disconnected';
    view.rerender(<PairPhone />);
    d.anywhere = { ...ON, relay_connected: false }; // changed while the page could not hear it
    ws.connectionState = 'connected';
    view.rerender(<PairPhone />);
    expect((await screen.findByTestId('anywhere-offline')).textContent).toBe("Can't reach Orbital's server");
  });
});

describe('the sidebar phone button counts as pressing Connect a phone (spec 240 §6)', () => {
  it('a card that is mounted again with the same request does not connect by itself', async () => {
    daemon({ caller: 'computer', anywhere: OFF });
    render(<PairPhone connectRequest={1} />);
    await anyNetworkQr();
    expect(posts(GRANT)).toBe(1);
    // The card goes away and comes back (the daemon's state flips).
    emit('phone.anywhere.changed', { type: 'phone.anywhere.changed', state: { available: false } });
    await screen.findByText('Local network');
    emit('phone.anywhere.changed', { type: 'phone.anywhere.changed', state: OFF });
    await resting();
    await flush();
    expect(posts(GRANT)).toBe(1);
  });

  it('a request that found no relay configured is not kept for later', async () => {
    daemon({ caller: 'computer', anywhere: { available: false } });
    render(<PairPhone connectRequest={1} />);
    await screen.findByTestId('pair-qr');
    emit('phone.anywhere.changed', { type: 'phone.anywhere.changed', state: OFF });
    await resting();
    await flush();
    expect(posts(GRANT)).toBe(0);
  });

  it('a request waiting at mount starts the connect, once', async () => {
    daemon({ caller: 'computer', anywhere: OFF });
    const view = render(<PairPhone connectRequest={1} />);
    const qr = await anyNetworkQr();
    expect(qr.getAttribute('data-url')).toBe('https://k7q2.orbphone.net/#pair=g1');
    // Re-renders with the same request ask for nothing more.
    view.rerender(<PairPhone connectRequest={1} />);
    await flush();
    expect(posts(GRANT)).toBe(1);
  });

  it('a second press while the QR is showing keeps it: no second code', async () => {
    daemon({ caller: 'computer', anywhere: OFF });
    const view = render(<PairPhone connectRequest={1} />);
    await anyNetworkQr();
    view.rerender(<PairPhone connectRequest={2} />);
    await flush();
    expect(screen.getByTestId('pair-qr').getAttribute('data-url')).toBe('https://k7q2.orbphone.net/#pair=g1');
    expect(posts(GRANT)).toBe(1);
  });

  it('a press while the first request is still running does not ask twice', async () => {
    let answer!: (v: unknown) => void;
    daemon({ caller: 'computer', anywhere: OFF, grant: () => new Promise((r) => (answer = r)) });
    const view = render(<PairPhone connectRequest={1} />);
    await screen.findByTestId('anywhere-preparing');
    view.rerender(<PairPhone connectRequest={2} />);
    await flush();
    expect(posts(GRANT)).toBe(1);
    await act(async () => answer({ grant: 'g1', expires_in: 300, url: 'https://k7q2.orbphone.net/#pair=g1' }));
    await anyNetworkQr();
  });

  it('a new press after the card went back to the button asks again', async () => {
    daemon({ caller: 'computer', anywhere: OFF });
    const view = render(<PairPhone connectRequest={1} />);
    await anyNetworkQr();
    emit('pairing.changed');
    await resting();
    view.rerender(<PairPhone connectRequest={2} />);
    await waitFor(() =>
      expect(screen.getByTestId('pair-qr').getAttribute('data-url')).toBe('https://k7q2.orbphone.net/#pair=g2'),
    );
    expect(posts(GRANT)).toBe(2);
  });

  it('Settings opened any other way (no request, or 0) asks for nothing', async () => {
    daemon({ caller: 'computer', anywhere: OFF });
    const view = render(<PairPhone />);
    await resting();
    view.rerender(<PairPhone connectRequest={0} />);
    await flush();
    expect(posts(GRANT)).toBe(0);
    expect(screen.getByTestId('connect-phone')).toBeTruthy();
  });

  it('with no relay configured the request changes nothing: the Wi-Fi QR', async () => {
    daemon({ caller: 'computer', anywhere: { available: false } });
    render(<PairPhone connectRequest={1} />);
    expect((await screen.findByTestId('pair-qr')).getAttribute('data-url')).toContain('#pair=wifigrant');
    expect(posts(GRANT)).toBe(0);
  });

  it('on a phone the request is ignored', async () => {
    daemon({ caller: 'phone', via: 'anywhere', anywhere: ON });
    render(<PairPhone connectRequest={1} />);
    await waitFor(() => expect(calls.some((c) => c.path === '/api/v2/phone/anywhere')).toBe(true));
    await flush();
    expect(posts(GRANT)).toBe(0);
    expect(screen.queryByTestId('pair-card')).toBeNull();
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

  it('paired on Wi-Fi while the computer has any-network access on: one tap moves it over, no scan', async () => {
    daemon({ caller: 'phone', via: 'wifi', anywhere: ON });
    render(<PairPhone />);
    fireEvent.click(await screen.findByTestId('phone-move'));
    await waitFor(() => expect(hrefSet).toBe('https://k7q2.orbphone.net/#pair=moved'));
    expect(calls.some((c) => c.path === '/api/v2/phone/anywhere/move' && c.method === 'POST')).toBe(true);
    // A phone never gets a QR or the button.
    expect(screen.queryByTestId('connect-phone')).toBeNull();
    expect(screen.queryByTestId('pair-qr')).toBeNull();
  });

  it('already on the anywhere address: no move offered', async () => {
    daemon({ caller: 'phone', via: 'anywhere', anywhere: ON });
    render(<PairPhone />);
    await waitFor(() => expect(calls.some((c) => c.path === '/api/v2/phone/anywhere')).toBe(true));
    expect(screen.queryByTestId('phone-move')).toBeNull();
  });

  it('any-network access off: no move offered', async () => {
    daemon({ caller: 'phone', via: 'wifi', anywhere: OFF });
    render(<PairPhone />);
    await waitFor(() => expect(calls.some((c) => c.path === '/api/v2/phone/anywhere')).toBe(true));
    await flush();
    expect(screen.queryByTestId('phone-move')).toBeNull();
  });

  it('on, but the computer\'s tunnel is down: no move offered', async () => {
    daemon({ caller: 'phone', via: 'wifi', anywhere: { ...ON, relay_connected: false } });
    render(<PairPhone />);
    await waitFor(() => expect(calls.some((c) => c.path === '/api/v2/phone/anywhere')).toBe(true));
    await flush();
    expect(screen.queryByTestId('phone-move')).toBeNull();
  });
});
