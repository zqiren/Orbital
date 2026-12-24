// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { afterEach, describe, expect, it, vi } from 'vitest';
import { askToNotify, pageNotifications } from './systemNotify';

afterEach(() => {
  vi.unstubAllGlobals();
  delete window.pywebview;
});

function shell(request_notifications?: () => Promise<void>) {
  window.pywebview = { api: { pick_folder: async () => null, request_notifications } };
}

describe('pageNotifications', () => {
  it('is null where the page has no Notification (WKWebView)', () => {
    expect('Notification' in window).toBe(false);
    expect(pageNotifications()).toBeNull();
  });

  it('is the browser API in a browser tab', () => {
    const api = vi.fn();
    vi.stubGlobal('Notification', api);
    expect(pageNotifications()).toBe(api);
  });

  it('is null in the desktop app, which shows its own (WebView2 has the API)', () => {
    vi.stubGlobal('Notification', vi.fn());
    shell(async () => {});
    expect(pageNotifications()).toBeNull();
  });
});

describe('askToNotify', () => {
  it('tells the desktop app', () => {
    const ask = vi.fn(async () => {});
    shell(ask);
    askToNotify();
    expect(ask).toHaveBeenCalledTimes(1);
  });

  it('does nothing in a browser or an older app, and swallows a failed bridge', () => {
    askToNotify();
    shell();
    askToNotify();
    shell(() => Promise.reject(new Error('gone')));
    askToNotify();
  });
});
