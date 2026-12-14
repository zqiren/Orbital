// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useEffect, useState } from 'react';
import { isRemotePhone } from '../config';
import { useT } from '../i18n/useT';
import type { ConnectionState } from '../hooks/useWebSocket';
import OrbitalMark from './OrbitalMark';

/** How long the event stream may be down before the phone says so: a
 *  Wi-Fi ↔ mobile data switch reconnects well inside it. */
export const AWAY_AFTER_MS = 3000;

/**
 * On a phone: "Your computer is not connected" while the computer cannot be
 * reached (asleep, offline, the switch off). The event stream keeps retrying
 * underneath and this goes away by itself on the first answer (spec 211).
 */
export default function ComputerAway({ connectionState }: { connectionState: ConnectionState }) {
  const away = useAway(isRemotePhone ? connectionState : 'connected');
  const t = useT();
  if (!away) return null;
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-background px-8"
      data-testid="computer-away"
      role="status"
    >
      <div className="max-w-xs flex flex-col items-center text-center gap-5">
        <OrbitalMark className="w-14 h-14 animate-pulse" />
        <p className="text-body text-primary">{t('phone.away')}</p>
      </div>
    </div>
  );
}

export function useAway(connectionState: ConnectionState, delayMs = AWAY_AFTER_MS): boolean {
  const [away, setAway] = useState(false);
  const connected = connectionState === 'connected';
  useEffect(() => {
    if (connected) {
      setAway(false);
      return;
    }
    const id = window.setTimeout(() => setAway(true), delayMs);
    return () => window.clearTimeout(id);
  }, [connected, delayMs]);
  return away;
}
