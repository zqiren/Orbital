// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect, vi, afterEach } from 'vitest';

// Spec 211: "remote phone" is the daemon's word, injected into the page it
// serves to a non-local caller; the old relay-mode guess (hostname, a JWT in
// storage) is gone.
describe('isRemotePhone', () => {
  afterEach(() => {
    delete window.__ORBITAL_REMOTE__;
    localStorage.clear();
    vi.resetModules();
  });

  it('is true only when the daemon set the flag', async () => {
    window.__ORBITAL_REMOTE__ = true;
    const { isRemotePhone } = await import('./config');
    expect(isRemotePhone).toBe(true);
  });

  it('is false on the computer, whatever is in storage', async () => {
    localStorage.setItem('relay_jwt', 'leftover');
    const { isRemotePhone } = await import('./config');
    expect(isRemotePhone).toBe(false);
  });

  it('api() sends no bearer token and no cache-busting parameter', async () => {
    window.__ORBITAL_REMOTE__ = true;
    localStorage.setItem('relay_jwt', 'leftover');
    const fetchMock = vi.fn(async () => new Response('{"ok":true}', { status: 200 }));
    vi.stubGlobal('fetch', fetchMock);
    const { api, BASE_URL } = await import('./config');
    await api('/api/v2/projects');
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe(BASE_URL + '/api/v2/projects');
    expect((init.headers as Record<string, string>).Authorization).toBeUndefined();
    vi.unstubAllGlobals();
  });
});
