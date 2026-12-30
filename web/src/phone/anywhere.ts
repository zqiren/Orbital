// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Any-network phone access (spec 211, amended by spec 240): the daemon's
 * state (`GET /api/v2/phone/anywhere`, pushed as `phone.anywhere.changed`)
 * and the calls the Phone page makes. There is no switch. The computer turns
 * access on by asking for a code (`requestAnywhereCode`, from the Connect a
 * phone button), and the daemon keeps it on while an any-network phone is
 * paired, a code is unexpired, or People has a person or an open invite. A phone already paired on Wi-Fi moves over
 * by one tap. With no relay configured (`available: false`) the page keeps
 * the Wi-Fi QR of spec 210.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { api, ApiError } from '../config';
import { useWebSocket } from '../hooks/useWebSocket';
import type { StringKey } from '../i18n/strings';
import type { WebSocketEvent } from '../types';

export type AnywhereReason =
  | 'relay_unreachable'
  | 'relay_refused'
  | 'ca_unreachable'
  | 'certificate_refused'
  | 'rate_limited'
  | 'not_configured'
  | 'internal';

/** The words for a reason; `internal` and `not_configured` have none. */
export const REASON_KEYS: Record<string, StringKey> = {
  relay_unreachable: 'pairPhone.anywhere.reason.relayUnreachable',
  relay_refused: 'pairPhone.anywhere.reason.relayRefused',
  ca_unreachable: 'pairPhone.anywhere.reason.caUnreachable',
  certificate_refused: 'pairPhone.anywhere.reason.certificateRefused',
  rate_limited: 'pairPhone.anywhere.reason.rateLimited',
};

export interface AnywhereState {
  available: boolean;
  enabled: boolean;
  state: 'off' | 'turning_on' | 'on' | 'failed';
  reason: AnywhereReason | string | null;
  detail: string | null;
  host: string | null;
  address: string | null;
  relay_connected: boolean;
  certificate: { not_after: string; renew_after: string } | null;
  renew_error: string | null;
  unknown_certificate: { serial: string; issuer: string; not_before: string; logged_at: string } | null;
}

/** What an old daemon, a refused call or no relay all read as. */
export const ANYWHERE_UNAVAILABLE: AnywhereState = {
  available: false,
  enabled: false,
  state: 'off',
  reason: 'not_configured',
  detail: null,
  host: null,
  address: null,
  relay_connected: false,
  certificate: null,
  renew_error: null,
  unknown_certificate: null,
};

export function normalizeAnywhere(raw: unknown): AnywhereState {
  if (!raw || typeof raw !== 'object') return ANYWHERE_UNAVAILABLE;
  const r = raw as Partial<AnywhereState>;
  if (r.available !== true) return ANYWHERE_UNAVAILABLE;
  const state = r.state === 'turning_on' || r.state === 'on' || r.state === 'failed' ? r.state : 'off';
  return { ...ANYWHERE_UNAVAILABLE, ...r, available: true, state } as AnywhereState;
}

/** The daemon's state, or null when it gave no answer (the daemon gone, a
 *  5xx). No answer is not "no relay configured": the caller keeps what it
 *  knew. Only a 404 (an older daemon without the route) reads as unavailable. */
export async function fetchAnywhere(): Promise<AnywhereState | null> {
  try {
    return normalizeAnywhere(await api('/api/v2/phone/anywhere'));
  } catch (e) {
    return e instanceof ApiError && e.status === 404 ? ANYWHERE_UNAVAILABLE : null;
  }
}

/** A Wi-Fi-paired phone may move to the any-network address: only while a
 *  phone could really use it, so access is on and the tunnel is connected. */
export function canMoveOver(via: string | null | undefined, s: AnywhereState): boolean {
  return via === 'wifi' && s.available && s.state === 'on' && s.relay_connected;
}

/**
 * The card on the computer (spec 240 §5.3). It rests on the button and never
 * asks for a code by itself.
 * - `working`: the button was pressed, the daemon is turning access on. The
 *   Wi-Fi QR meanwhile (`url`, null until it is there or with no LAN address).
 * - `code`: the any-network QR.
 * - `fallback`: access could not be turned on. The Wi-Fi QR (`url`, null with
 *   no LAN address) with the reason and Retry.
 * - `error`: the request did not reach the daemon. Retry.
 */
export type ConnectCard =
  | { view: 'resting' }
  | ({ view: 'working' } & WifiCode)
  | { view: 'code'; url: string; expiresIn: number }
  | ({ view: 'fallback'; reason: string | null } & WifiCode)
  | { view: 'error' };

/** The Wi-Fi QR; `url` is null with no LAN address. */
export interface WifiCode {
  url: string | null;
  expiresIn: number;
}

export type CodeResult =
  | { ok: true; url: string; expiresIn: number }
  /** The daemon answered that any-network access is not usable now. */
  | { ok: false; why: 'anywhere'; reason: string | null }
  /** The daemon did not answer, or answered something else. */
  | { ok: false; why: 'daemon' };

const DEFAULT_CODE_TTL_S = 300;

/** What a refused code request says: `409 {detail: {code, reason}}`. `api`
 *  puts the JSON of `detail` (or the raw body) in `ApiError.detail`. */
export function codeFailure(e: unknown): Extract<CodeResult, { ok: false }> {
  if (!(e instanceof ApiError) || e.status !== 409) return { ok: false, why: 'daemon' };
  let reason: string | null = null;
  try {
    const parsed = JSON.parse(e.detail) as { reason?: unknown; detail?: { reason?: unknown } } | null;
    const r = parsed?.reason ?? parsed?.detail?.reason;
    if (typeof r === 'string' && r) reason = r;
  } catch {
    // no reason given
  }
  return { ok: false, why: 'anywhere', reason };
}

/** Connect a phone: the one call that turns any-network access on. The
 *  daemon brings it up if needed, waits until a phone could use it, and
 *  answers with the code or the reason it failed. */
export async function requestAnywhereCode(): Promise<CodeResult> {
  try {
    const r = await api<{ url?: string; expires_in?: number }>('/api/v2/phone/anywhere/grant', {
      method: 'POST',
    });
    if (!r?.url || !/^https:\/\//.test(r.url)) return { ok: false, why: 'daemon' };
    const ttl = typeof r.expires_in === 'number' && r.expires_in > 0 ? r.expires_in : DEFAULT_CODE_TTL_S;
    return { ok: true, url: r.url, expiresIn: ttl };
  } catch (e) {
    return codeFailure(e);
  }
}

const POLL_MS = 1500;

/** The daemon's state, live. Asked on mount and each time the link to the
 *  daemon comes up (events sent during a drop were missed), updated by the
 *  daemon's event, and polled while there is no answer yet or while turning
 *  on (the event is enough; the poll covers a dropped socket). A request
 *  that fails changes nothing: `loaded` stays false until a real answer, and
 *  a known state is kept. Reading it never contacts the relay. */
export function useAnywhere(): {
  anywhere: AnywhereState;
  loaded: boolean;
} {
  const { on, off, connectionState } = useWebSocket();
  const [anywhere, setAnywhere] = useState<AnywhereState>(ANYWHERE_UNAVAILABLE);
  const [loaded, setLoaded] = useState(false);
  const live = useRef(true);
  useEffect(() => {
    live.current = true;
    return () => {
      live.current = false;
    };
  }, []);

  const refresh = useCallback(() => {
    void fetchAnywhere().then((s) => {
      if (!live.current || !s) return;
      setAnywhere(s);
      setLoaded(true);
    });
  }, []);

  const asked = useRef(false);
  useEffect(() => {
    if (asked.current && connectionState !== 'connected') return;
    asked.current = true;
    refresh();
  }, [connectionState, refresh]);

  useEffect(() => {
    const fn = (e: WebSocketEvent) => {
      if (e.type !== 'phone.anywhere.changed') return;
      setAnywhere(normalizeAnywhere(e.state));
      setLoaded(true);
    };
    on('phone.anywhere.changed', fn);
    return () => off('phone.anywhere.changed', fn);
  }, [on, off]);

  const poll = !loaded || anywhere.state === 'turning_on';
  useEffect(() => {
    if (!poll) return;
    const id = window.setInterval(refresh, POLL_MS);
    return () => window.clearInterval(id);
  }, [poll, refresh]);

  return { anywhere, loaded };
}

/** One tap on a Wi-Fi-paired phone: a fresh code for the any-network
 *  address, no second scan. The caller sends the page there. The daemon
 *  refuses unless access is on and the tunnel is connected. */
export async function moveToAnywhere(): Promise<string> {
  const r = await api<{ url: string }>('/api/v2/phone/anywhere/move', { method: 'POST' });
  if (!r?.url || !/^https:\/\//.test(r.url)) throw new ApiError(0, 'no anywhere address');
  return r.url;
}
