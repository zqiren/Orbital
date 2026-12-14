// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect } from 'vitest';
import {
  ANYWHERE_UNAVAILABLE,
  canMoveOver,
  normalizeAnywhere,
  qrKind,
  switchChecked,
  switchView,
  type AnywhereState,
} from './anywhere';

function st(over: Partial<AnywhereState>): AnywhereState {
  return { ...ANYWHERE_UNAVAILABLE, available: true, reason: null, ...over };
}

describe('the anywhere switch (spec 211)', () => {
  it('is hidden with no relay configured, and the Wi-Fi QR stays', () => {
    const s = normalizeAnywhere({ available: false, state: 'off', reason: 'not_configured' });
    expect(switchView(s)).toBe('hidden');
    expect(qrKind(s)).toBe('wifi');
  });

  it('reads an old daemon or junk as unavailable', () => {
    expect(normalizeAnywhere(undefined)).toEqual(ANYWHERE_UNAVAILABLE);
    expect(normalizeAnywhere({ detail: 'Not Found' })).toEqual(ANYWHERE_UNAVAILABLE);
    expect(normalizeAnywhere({ available: true, state: 'weird' }).state).toBe('off');
  });

  it('off: the switch shows, unchecked, over the Wi-Fi QR', () => {
    const s = st({ state: 'off' });
    expect(switchView(s)).toBe('off');
    expect(switchChecked(s)).toBe(false);
    expect(qrKind(s)).toBe('wifi');
  });

  it('turning on: checked, and no QR until the address is ready', () => {
    const s = st({ state: 'turning_on', enabled: true });
    expect(switchView(s)).toBe('turning-on');
    expect(switchChecked(s)).toBe(true);
    expect(qrKind(s)).toBe('wait');
  });

  it('on: one QR, the anywhere one', () => {
    const s = st({ state: 'on', enabled: true, relay_connected: true });
    expect(switchView(s)).toBe('on');
    expect(qrKind(s)).toBe('anywhere');
  });

  it('on but the relay link is down: still the anywhere QR, marked offline', () => {
    const s = st({ state: 'on', enabled: true, relay_connected: false });
    expect(switchView(s)).toBe('on-offline');
    expect(qrKind(s)).toBe('anywhere');
  });

  it('failed: unchecked, Wi-Fi QR back, never a weaker connection', () => {
    const s = st({ state: 'failed', enabled: false, reason: 'ca_unreachable' });
    expect(switchView(s)).toBe('failed');
    expect(switchChecked(s)).toBe(false);
    expect(qrKind(s)).toBe('wifi');
  });

  it('a Wi-Fi phone may move over only while the switch is on', () => {
    expect(canMoveOver('wifi', st({ state: 'on', relay_connected: true }))).toBe(true);
    expect(canMoveOver('wifi', st({ state: 'turning_on' }))).toBe(false);
    expect(canMoveOver('anywhere', st({ state: 'on' }))).toBe(false);
    expect(canMoveOver(null, st({ state: 'on' }))).toBe(false);
    expect(canMoveOver('wifi', ANYWHERE_UNAVAILABLE)).toBe(false);
  });
});
