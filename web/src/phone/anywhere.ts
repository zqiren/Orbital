// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * "Reach this computer from anywhere" (spec 211): the switch's state from the
 * daemon (`GET /api/v2/phone/anywhere`, pushed as `phone.anywhere.changed`),
 * and the calls the Phone page makes. One icon, one pairing: once the switch
 * is on, the QR pairs on the anywhere address, and a phone already paired on
 * Wi-Fi moves over by one tap. With no relay configured the switch is never
 * shown.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { api, ApiError } from '../config';
import { useWebSocket } from '../hooks/useWebSocket';
import type { WebSocketEvent } from '../types';

export type AnywhereReason =
  | 'relay_unreachable'
  | 'relay_refused'
  | 'ca_unreachable'
  | 'certificate_refused'
  | 'rate_limited'
  | 'not_configured'
  | 'internal';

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

export async function fetchAnywhere(): Promise<AnywhereState> {
  try {
    return normalizeAnywhere(await api('/api/v2/phone/anywhere'));
  } catch {
    return ANYWHERE_UNAVAILABLE;
  }
}

export type SwitchView = 'hidden' | 'off' | 'turning-on' | 'on' | 'on-offline' | 'failed';

/** How the switch row reads. */
export function switchView(s: AnywhereState): SwitchView {
  if (!s.available) return 'hidden';
  if (s.state === 'turning_on') return 'turning-on';
  if (s.state === 'on') return s.relay_connected ? 'on' : 'on-offline';
  if (s.state === 'failed') return 'failed';
  return 'off';
}

/** Which QR the computer shows: one pairing, so never both. */
export function qrKind(s: AnywhereState): 'wifi' | 'anywhere' | 'wait' {
  if (!s.available) return 'wifi';
  if (s.state === 'on') return 'anywhere';
  if (s.state === 'turning_on') return 'wait';
  return 'wifi';
}

/** The switch looks on (the user's intent) while turning on or on. */
export function switchChecked(s: AnywhereState): boolean {
  return s.state === 'on' || s.state === 'turning_on';
}

/** A Wi-Fi-paired phone may move to the anywhere address. */
export function canMoveOver(via: string | null | undefined, s: AnywhereState): boolean {
  return via === 'wifi' && s.available && s.state === 'on';
}

const POLL_TURNING_ON_MS = 1500;

/** The switch state, live: fetched once, updated by the daemon's event and,
 *  while turning on, by a poll (the event is enough; the poll covers a
 *  dropped socket). */
export function useAnywhere(): {
  anywhere: AnywhereState;
  loaded: boolean;
  setEnabled: (enabled: boolean) => Promise<void>;
  busy: boolean;
} {
  const { on, off } = useWebSocket();
  const [anywhere, setAnywhere] = useState<AnywhereState>(ANYWHERE_UNAVAILABLE);
  const [loaded, setLoaded] = useState(false);
  const [busy, setBusy] = useState(false);
  const live = useRef(true);

  useEffect(() => {
    live.current = true;
    fetchAnywhere().then((s) => {
      if (!live.current) return;
      setAnywhere(s);
      setLoaded(true);
    });
    return () => {
      live.current = false;
    };
  }, []);

  useEffect(() => {
    const fn = (e: WebSocketEvent) => {
      if (e.type === 'phone.anywhere.changed') setAnywhere(normalizeAnywhere(e.state));
    };
    on('phone.anywhere.changed', fn);
    return () => off('phone.anywhere.changed', fn);
  }, [on, off]);

  useEffect(() => {
    if (anywhere.state !== 'turning_on') return;
    const id = window.setInterval(() => {
      fetchAnywhere().then((s) => {
        if (live.current) setAnywhere(s);
      });
    }, POLL_TURNING_ON_MS);
    return () => window.clearInterval(id);
  }, [anywhere.state]);

  const setEnabled = useCallback(async (enabled: boolean) => {
    setBusy(true);
    // The switch moves at once; the daemon's answer settles it.
    setAnywhere((s) => ({ ...s, enabled, state: enabled ? 'turning_on' : 'off', reason: null }));
    try {
      const s = await api('/api/v2/phone/anywhere', {
        method: 'POST',
        body: JSON.stringify({ enabled }),
      });
      if (live.current) setAnywhere(normalizeAnywhere(s));
    } catch {
      if (live.current) setAnywhere(await fetchAnywhere());
    } finally {
      if (live.current) setBusy(false);
    }
  }, []);

  return { anywhere, loaded, setEnabled, busy };
}

/** One tap on a Wi-Fi-paired phone: a fresh grant for the anywhere address,
 *  no second scan. The caller sends the page there. */
export async function moveToAnywhere(): Promise<string> {
  const r = await api<{ url: string }>('/api/v2/phone/anywhere/move', { method: 'POST' });
  if (!r?.url || !/^https:\/\//.test(r.url)) throw new ApiError(0, 'no anywhere address');
  return r.url;
}
