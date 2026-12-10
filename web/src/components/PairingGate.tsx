// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useEffect, useState, type ReactNode } from 'react';
import { BASE_URL, isRelayMode } from '../config';
import { useT } from '../i18n/useT';
import OrbitalMark from './OrbitalMark';
import {
  NOT_PAIRED_EVENT,
  isInAppBrowser,
  readPairGrant,
  withoutPairFragment,
} from '../pairing';

type GateState = 'checking' | 'open' | 'unpaired' | 'in-app';

/**
 * Once per page load: redeem a `#pair=` grant (not inside an in-app
 * browser), drop it from the address, then ask who we are. Module-level so
 * StrictMode's double effect cannot redeem the one-time grant twice.
 */
let boot: Promise<GateState> | null = null;

async function bootOnce(): Promise<GateState> {
  const grant = readPairGrant(window.location.hash);
  if (grant) {
    if (isInAppBrowser(navigator.userAgent)) return 'in-app';
    try {
      await fetch(`${BASE_URL}/api/v2/pairing/redeem`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ grant }),
        credentials: 'same-origin',
      });
    } catch {
      // the check below decides
    }
    window.history.replaceState(window.history.state, '', withoutPairFragment(window.location.href));
  }
  try {
    const r = await fetch(`${BASE_URL}/api/v2/pairing/me`, { cache: 'no-store', credentials: 'same-origin' });
    if (r.status === 401) return 'unpaired';
  } catch {
    // daemon unreachable: the app shows its own state for that
  }
  return 'open';
}

/** Resets the once-per-load boot (tests only). */
export function _resetPairingBoot(): void {
  boot = null;
}

export default function PairingGate({ children }: { children: ReactNode }) {
  const [state, setState] = useState<GateState>(isRelayMode ? 'open' : 'checking');

  useEffect(() => {
    if (isRelayMode) return;
    let live = true;
    let booted = false;
    // A 401 may answer a call sent before this page's grant was redeemed, so
    // it is a cue to ask again, not the answer: only a 401 from the check
    // itself shows the scan screen. During boot, boot decides.
    const onNotPaired = async () => {
      if (!booted) return;
      try {
        const r = await fetch(`${BASE_URL}/api/v2/pairing/me`, { cache: 'no-store', credentials: 'same-origin' });
        if (live && r.status === 401) setState((s) => (s === 'in-app' ? s : 'unpaired'));
      } catch {
        // daemon unreachable: not a pairing answer
      }
    };
    window.addEventListener(NOT_PAIRED_EVENT, onNotPaired);
    if (!boot) boot = bootOnce();
    boot.then((s) => {
      booted = true;
      if (live) setState(s);
    });
    return () => {
      live = false;
      window.removeEventListener(NOT_PAIRED_EVENT, onNotPaired);
    };
  }, []);

  if (state === 'open') return <>{children}</>;
  if (state === 'checking') return null;
  return <PairingScreen inApp={state === 'in-app'} />;
}

function PairingScreen({ inApp }: { inApp: boolean }) {
  const t = useT();
  return (
    <div className="min-h-screen flex items-center justify-center bg-background px-8">
      <div className="max-w-xs flex flex-col items-center text-center gap-5" data-testid="pairing-screen">
        <OrbitalMark className="w-14 h-14" />
        {inApp ? (
          <div className="flex flex-col gap-2">
            <p className="text-body font-semibold text-primary">{t('pairing.inApp.title')}</p>
            <p className="text-caption text-secondary">{t('pairing.inApp.hint')}</p>
          </div>
        ) : (
          <p className="text-body text-primary">{t('pairing.scan')}</p>
        )}
      </div>
    </div>
  );
}
