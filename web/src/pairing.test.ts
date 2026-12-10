// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect, vi } from 'vitest';
import {
  isInAppBrowser,
  readPairGrant,
  withoutPairFragment,
  isNotPairedBody,
  pairingUrl,
  notifyNotPaired,
  NOT_PAIRED_EVENT,
} from './pairing';

describe('isInAppBrowser', () => {
  it('spots WeChat and other in-app browsers', () => {
    expect(isInAppBrowser('Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148 MicroMessenger/8.0.50(0x1800323c) NetType/WIFI Language/zh_CN')).toBe(true);
    expect(isInAppBrowser('Mozilla/5.0 (Linux; Android 14; Pixel 7 Build/UQ1A; wv) AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/120.0 Mobile Safari/537.36')).toBe(true);
    expect(isInAppBrowser('Mozilla/5.0 (iPhone) AppleWebKit/605.1.15 Mobile/15E148 DingTalk/7.0')).toBe(true);
    expect(isInAppBrowser('Mozilla/5.0 (iPhone) AppleWebKit Mobile/15E148 [FBAN/FBIOS;FBAV/400.0]')).toBe(true);
  });

  it('lets real browsers pair', () => {
    expect(isInAppBrowser('Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1')).toBe(false);
    expect(isInAppBrowser('Mozilla/5.0 (Linux; Android 14; Pixel 7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Mobile Safari/537.36')).toBe(false);
    expect(isInAppBrowser('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko)')).toBe(false);
  });
});

describe('the #pair= fragment', () => {
  it('reads the grant', () => {
    expect(readPairGrant('#pair=abc_DEF-123')).toBe('abc_DEF-123');
    expect(readPairGrant('')).toBeNull();
    expect(readPairGrant('#other=1')).toBeNull();
    expect(readPairGrant('#pair=')).toBeNull();
  });

  it('is removed from the address, nothing else is', () => {
    expect(withoutPairFragment('http://10.0.0.2:8000/#pair=abc')).toBe('http://10.0.0.2:8000/');
    expect(withoutPairFragment('http://10.0.0.2:8000/projects/p1?x=1#pair=abc')).toBe('http://10.0.0.2:8000/projects/p1?x=1');
  });
});

describe('pairingUrl', () => {
  it('uses the page protocol and port so it works through Vite', () => {
    expect(pairingUrl({ protocol: 'http:', port: '5352' }, '192.168.1.10', 'g1')).toBe('http://192.168.1.10:5352/#pair=g1');
    expect(pairingUrl({ protocol: 'http:', port: '' }, '192.168.1.10', 'g1')).toBe('http://192.168.1.10/#pair=g1');
  });
});

describe('not paired', () => {
  it('recognises the daemon answer', () => {
    expect(isNotPairedBody(401, '{"detail":{"code":"not_paired"}}')).toBe(true);
    expect(isNotPairedBody(401, '{"detail":"Invalid API key"}')).toBe(false);
    expect(isNotPairedBody(403, '{"detail":{"code":"not_paired"}}')).toBe(false);
    expect(isNotPairedBody(401, 'not json')).toBe(false);
  });

  it('is announced once on the window', () => {
    const seen = vi.fn();
    window.addEventListener(NOT_PAIRED_EVENT, seen);
    notifyNotPaired();
    window.removeEventListener(NOT_PAIRED_EVENT, seen);
    expect(seen).toHaveBeenCalledTimes(1);
  });
});
