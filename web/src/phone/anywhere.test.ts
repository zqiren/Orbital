// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect, vi, beforeEach } from 'vitest';

const { apiMock } = vi.hoisted(() => ({ apiMock: vi.fn() }));
vi.mock('../config', async (orig) => ({ ...(await orig<typeof import('../config')>()), api: apiMock }));

import { ApiError } from '../config';
import {
  ANYWHERE_UNAVAILABLE,
  canMoveOver,
  codeFailure,
  fetchAnywhere,
  normalizeAnywhere,
  requestAnywhereCode,
  type AnywhereState,
} from './anywhere';

function st(over: Partial<AnywhereState>): AnywhereState {
  return { ...ANYWHERE_UNAVAILABLE, available: true, reason: null, ...over };
}

describe('any-network access state (spec 211, 240)', () => {
  it('reads no relay configured as unavailable', () => {
    const s = normalizeAnywhere({ available: false, state: 'off', reason: 'not_configured' });
    expect(s).toEqual(ANYWHERE_UNAVAILABLE);
  });

  it('reads an old daemon or junk as unavailable', () => {
    expect(normalizeAnywhere(undefined)).toEqual(ANYWHERE_UNAVAILABLE);
    expect(normalizeAnywhere({ detail: 'Not Found' })).toEqual(ANYWHERE_UNAVAILABLE);
    expect(normalizeAnywhere({ available: true, state: 'weird' }).state).toBe('off');
  });

  it('a Wi-Fi phone may move over only while access is on and the tunnel is connected', () => {
    expect(canMoveOver('wifi', st({ state: 'on', relay_connected: true }))).toBe(true);
    // Not while the tunnel is down: the phone could not use the address.
    expect(canMoveOver('wifi', st({ state: 'on', relay_connected: false }))).toBe(false);
    expect(canMoveOver('wifi', st({ state: 'turning_on' }))).toBe(false);
    expect(canMoveOver('wifi', st({ state: 'failed', relay_connected: true }))).toBe(false);
    expect(canMoveOver('wifi', st({ state: 'off' }))).toBe(false);
    expect(canMoveOver('anywhere', st({ state: 'on', relay_connected: true }))).toBe(false);
    expect(canMoveOver(null, st({ state: 'on', relay_connected: true }))).toBe(false);
    expect(canMoveOver('wifi', ANYWHERE_UNAVAILABLE)).toBe(false);
  });
});

describe('reading the state: an error is not "no relay configured"', () => {
  beforeEach(() => {
    apiMock.mockReset();
  });

  it('answers the state the daemon gave', async () => {
    apiMock.mockResolvedValue({ available: true, state: 'on', relay_connected: true });
    expect((await fetchAnywhere())?.state).toBe('on');
    apiMock.mockResolvedValue({ available: false, state: 'off', reason: 'not_configured' });
    expect(await fetchAnywhere()).toEqual(ANYWHERE_UNAVAILABLE);
  });

  it('an older daemon without the route (404) is a real answer: unavailable', async () => {
    apiMock.mockImplementation(async () => { throw new ApiError(404, 'Not Found'); });
    expect(await fetchAnywhere()).toEqual(ANYWHERE_UNAVAILABLE);
  });

  it('no answer (the daemon gone, a 5xx) is null, never "unavailable"', async () => {
    apiMock.mockImplementation(async () => { throw new TypeError('Failed to fetch'); });
    expect(await fetchAnywhere()).toBeNull();
    apiMock.mockImplementation(async () => { throw new ApiError(502, 'Bad Gateway'); });
    expect(await fetchAnywhere()).toBeNull();
  });
});

describe('asking for an any-network code (spec 240 §5.2)', () => {
  // Braces: a function returned from beforeEach would be run as its cleanup.
  beforeEach(() => {
    apiMock.mockReset();
  });

  it('posts to the code route and answers the QR address and its lifetime', async () => {
    apiMock.mockResolvedValue({ grant: 'g1', expires_in: 300, url: 'https://k7q2.orbphone.net/#pair=g1' });
    expect(await requestAnywhereCode()).toEqual({
      ok: true, url: 'https://k7q2.orbphone.net/#pair=g1', expiresIn: 300,
    });
    expect(apiMock).toHaveBeenCalledTimes(1);
    expect(apiMock).toHaveBeenCalledWith('/api/v2/phone/anywhere/grant', { method: 'POST' });
  });

  it('a 409 is "could not be turned on", with the daemon\'s reason', async () => {
    // `api` puts the JSON of the body's `detail` in ApiError.detail.
    apiMock.mockImplementation(async () => {
      throw new ApiError(409, JSON.stringify({ code: 'anywhere_failed', reason: 'relay_unreachable' }));
    });
    expect(await requestAnywhereCode()).toEqual({ ok: false, why: 'anywhere', reason: 'relay_unreachable' });
  });

  it('reads the reason from a raw body too, and tolerates none', () => {
    const raw = JSON.stringify({ detail: { code: 'anywhere_failed', reason: 'rate_limited' } });
    expect(codeFailure(new ApiError(409, raw))).toEqual({ ok: false, why: 'anywhere', reason: 'rate_limited' });
    expect(codeFailure(new ApiError(409, JSON.stringify({ code: 'anywhere_off' })))).toEqual({
      ok: false, why: 'anywhere', reason: null,
    });
    expect(codeFailure(new ApiError(409, 'not json'))).toEqual({ ok: false, why: 'anywhere', reason: null });
  });

  it('anything else (the daemon gone, refused, a bad answer) is "could not make the code"', async () => {
    expect(codeFailure(new TypeError('Failed to fetch'))).toEqual({ ok: false, why: 'daemon' });
    expect(codeFailure(new ApiError(403, '{"code":"computer_only"}'))).toEqual({ ok: false, why: 'daemon' });
    expect(codeFailure(new ApiError(503, '{"code":"pairing_unavailable"}'))).toEqual({ ok: false, why: 'daemon' });
    apiMock.mockResolvedValue({ url: 'http://not-https/#pair=g' });
    expect(await requestAnywhereCode()).toEqual({ ok: false, why: 'daemon' });
  });
});
