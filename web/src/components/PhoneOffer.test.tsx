// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';

const { apiMock, env } = vi.hoisted(() => ({
  apiMock: vi.fn(),
  env: { remote: true, anywhere: true, iPhone: true, standalone: false, push: false },
}));

vi.mock('../config', async (orig) => ({
  ...(await orig<typeof import('../config')>()),
  api: apiMock,
  get isRemotePhone() {
    return env.remote;
  },
}));

vi.mock('../hooks/useWebSocket', () => ({
  useWebSocket: () => ({ on: () => {}, off: () => {}, connectionState: 'connected', subscribe: () => {} }),
}));

vi.mock('../phone/phonePush', async (orig) => {
  const actual = await orig<typeof import('../phone/phonePush')>();
  return {
    ...actual,
    get isAnywherePage() {
      return env.anywhere;
    },
    isIPhone: () => env.iPhone,
    isStandalone: () => env.standalone,
    pushCapable: () => env.push,
    notificationPermission: () => 'default' as NotificationPermission,
    registerServiceWorker: vi.fn(async () => null),
    syncSubscription: vi.fn(async () => true),
    enableNotifications: vi.fn(async () => 'on' as const),
  };
});

import PhoneOffer from './PhoneOffer';

function daemon(via: string, anywhereOn: boolean, relayConnected = true) {
  apiMock.mockImplementation(async (path: string) => {
    if (path === '/api/v2/pairing/me') return { caller: 'phone', via };
    if (path === '/api/v2/phone/anywhere') {
      return { available: true, enabled: anywhereOn, state: anywhereOn ? 'on' : 'off', relay_connected: relayConnected };
    }
    throw new Error(path);
  });
}

describe('one-time offers on a phone (spec 211)', () => {
  beforeEach(() => {
    localStorage.clear();
    apiMock.mockReset();
    Object.assign(env, { remote: true, anywhere: true, iPhone: true, standalone: false, push: false });
  });

  it('iPhone in Safari: "Add to Home Screen to get notifications", dismissed for good', async () => {
    daemon('anywhere', true);
    const { unmount } = render(<PhoneOffer />);
    const offer = await screen.findByTestId('phone-offer');
    expect(offer.getAttribute('data-offer')).toBe('home-screen');
    expect(offer.textContent).toContain('Add to Home Screen to get notifications');
    // The how-to hides behind the sign.
    expect(screen.queryByText(/Tap Share/)).toBeNull();
    fireEvent.click(screen.getByTestId('phone-offer-dismiss'));
    expect(screen.queryByTestId('phone-offer')).toBeNull();
    unmount();
    render(<PhoneOffer />);
    await waitFor(() => expect(apiMock).toHaveBeenCalled());
    expect(screen.queryByTestId('phone-offer')).toBeNull();
  });

  it('from the Home Screen icon: permission is asked only from the tap', async () => {
    env.standalone = true;
    env.push = true;
    daemon('anywhere', true);
    const push = await import('../phone/phonePush');
    render(<PhoneOffer />);
    const offer = await screen.findByTestId('phone-offer');
    expect(offer.getAttribute('data-offer')).toBe('notifications');
    expect(push.enableNotifications).not.toHaveBeenCalled();
    fireEvent.click(screen.getByTestId('phone-offer-action'));
    await waitFor(() => expect(push.enableNotifications).toHaveBeenCalledTimes(1));
  });

  it('a Wi-Fi phone is offered the move while the computer has any-network access on', async () => {
    env.anywhere = false;
    daemon('wifi', true);
    render(<PhoneOffer />);
    await waitFor(() => expect(screen.getByTestId('phone-offer').getAttribute('data-offer')).toBe('move'));
  });

  it('no move offered while the computer\'s tunnel is down', async () => {
    env.anywhere = false;
    daemon('wifi', true, false);
    render(<PhoneOffer />);
    await waitFor(() => expect(apiMock).toHaveBeenCalledWith('/api/v2/phone/anywhere'));
    await act(async () => { await Promise.resolve(); await Promise.resolve(); });
    expect(screen.queryByTestId('phone-offer')).toBeNull();
  });

  it('nothing on the computer', async () => {
    env.remote = false;
    daemon('wifi', true);
    render(<PhoneOffer />);
    expect(screen.queryByTestId('phone-offer')).toBeNull();
    expect(apiMock).not.toHaveBeenCalled();
  });
});
