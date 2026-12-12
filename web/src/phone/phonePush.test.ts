// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect, beforeEach } from 'vitest';
import {
  dismissOffer,
  isIPhone,
  phoneOffer,
  readDismissed,
  readNotificationTarget,
  urlBase64ToBytes,
  withoutNotificationTarget,
  type OfferInput,
} from './phonePush';

const IPHONE = 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1';
const IPAD_DESKTOP_UA = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15';
const ANDROID = 'Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Mobile Safari/537.36';

function input(over: Partial<OfferInput>): OfferInput {
  return {
    remote: true,
    anywherePage: true,
    iPhone: false,
    standalone: false,
    pushCapable: true,
    permission: 'default',
    canMove: false,
    dismissed: new Set(),
    ...over,
  };
}

describe('what a phone is offered (spec 211)', () => {
  it('never anything on the computer', () => {
    expect(phoneOffer(input({ remote: false, canMove: true }))).toBeNull();
  });

  it('a Wi-Fi phone is offered the move first', () => {
    expect(
      phoneOffer(input({ anywherePage: false, pushCapable: false, canMove: true })),
    ).toBe('move');
  });

  it('an iPhone in Safari on the anywhere address: Add to Home Screen', () => {
    expect(phoneOffer(input({ iPhone: true, standalone: false, pushCapable: false }))).toBe('home-screen');
  });

  it('an iPhone from the Home Screen icon: turn on notifications', () => {
    expect(phoneOffer(input({ iPhone: true, standalone: true }))).toBe('notifications');
  });

  it('Android on the anywhere address: notifications straight away', () => {
    expect(phoneOffer(input({}))).toBe('notifications');
  });

  it('nothing once asked (granted or denied)', () => {
    expect(phoneOffer(input({ permission: 'granted' }))).toBeNull();
    expect(phoneOffer(input({ permission: 'denied' }))).toBeNull();
  });

  it('nothing on the Wi-Fi page apart from the move (no push over plain http)', () => {
    expect(phoneOffer(input({ anywherePage: false, pushCapable: false, iPhone: true }))).toBeNull();
  });

  it('each offer is dismissed for good, and the next one shows', () => {
    const d = new Set(['move']);
    expect(phoneOffer(input({ canMove: true, iPhone: true, dismissed: d }))).toBe('home-screen');
    d.add('home-screen');
    expect(phoneOffer(input({ canMove: true, iPhone: true, dismissed: d }))).toBeNull();
    expect(phoneOffer(input({ dismissed: new Set(['notifications']) }))).toBeNull();
  });
});

describe('dismissals persist', () => {
  beforeEach(() => localStorage.clear());
  it('survive a reload', () => {
    expect(readDismissed().size).toBe(0);
    dismissOffer('home-screen');
    dismissOffer('move');
    expect([...readDismissed()].sort()).toEqual(['home-screen', 'move']);
  });
  it('a damaged value reads as none', () => {
    localStorage.setItem('orbital.phoneOffers.dismissed', '{oops');
    expect(readDismissed().size).toBe(0);
  });
});

describe('iPhone detection', () => {
  it('iPhone, iPad as Mac with touch; not Android or a real Mac', () => {
    expect(isIPhone({ userAgent: IPHONE })).toBe(true);
    expect(isIPhone({ userAgent: IPAD_DESKTOP_UA, maxTouchPoints: 5 })).toBe(true);
    expect(isIPhone({ userAgent: IPAD_DESKTOP_UA, maxTouchPoints: 0 })).toBe(false);
    expect(isIPhone({ userAgent: ANDROID })).toBe(false);
  });
});

describe('a notification tap', () => {
  it('reads the project and session from the address', () => {
    expect(readNotificationTarget('?project=p1&session=s2')).toEqual({ projectId: 'p1', sessionId: 's2' });
    expect(readNotificationTarget('?project=p1')).toEqual({ projectId: 'p1', sessionId: undefined });
    expect(readNotificationTarget('?chrome=mac-inline')).toBeNull();
  });
  it('takes them out of the address, keeping anything else', () => {
    expect(withoutNotificationTarget('https://a.example/?project=p1&session=s2')).toBe('/');
    expect(withoutNotificationTarget('https://a.example/?project=p1&i18n=off#x')).toBe('/?i18n=off#x');
  });
});

describe('the VAPID key', () => {
  it('decodes base64url to the 65-byte P-256 point', () => {
    const key = 'BCVxsr7N_eNgVRqvHtD0zTZsEc6-VV-JvLexhqUzORcxaOzi6-AYWXvTBHm4bjyPjs7Vd8pZGH6SRpkNtoIAiw4';
    const bytes = urlBase64ToBytes(key);
    expect(bytes.length).toBe(65);
    expect(bytes[0]).toBe(4);
  });
});
