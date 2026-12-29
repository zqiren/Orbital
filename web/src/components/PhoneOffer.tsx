// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useEffect, useState } from 'react';
import { Bell, Globe, RefreshCw, Smartphone, X } from './icons';
import { api, isRemotePhone } from '../config';
import { useT } from '../i18n/useT';
import HintSign from './HintSign';
import { canMoveOver, moveToAnywhere, useAnywhere } from '../phone/anywhere';
import {
  dismissOffer,
  enableNotifications,
  isAnywherePage,
  isIPhone,
  isStandalone,
  notificationPermission,
  phoneOffer,
  pushCapable,
  readDismissed,
  registerServiceWorker,
  syncSubscription,
  type PhoneOffer as Offer,
} from '../phone/phonePush';

/**
 * On a phone, once each (spec 211): move a Wi-Fi-paired phone to the
 * any-network address (one tap, no second scan; offered only while the
 * computer has it on and its tunnel is connected), "Add to Home Screen to get
 * notifications" on an iPhone in Safari, then "turn on notifications" from a
 * tap. Each is dismissed for good with ×; Settings → Phone keeps the same
 * actions. Also starts the service worker and re-sends a granted
 * subscription on each load.
 */
export default function PhoneOffer() {
  if (!isRemotePhone) return null;
  return <PhoneOfferInner />;
}

function PhoneOfferInner() {
  const t = useT();
  const { anywhere } = useAnywhere();
  const [via, setVia] = useState<string | null>(null);
  const [dismissed, setDismissed] = useState(readDismissed);
  const [permission, setPermission] = useState(notificationPermission());
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api<{ caller: string; via?: string }>('/api/v2/pairing/me')
      .then((r) => setVia(r.via ?? null))
      .catch(() => setVia(null));
    if (isAnywherePage) {
      void registerServiceWorker().then(() => {
        if (notificationPermission() === 'granted') void syncSubscription();
      });
    }
  }, []);

  const offer = phoneOffer({
    remote: isRemotePhone,
    anywherePage: isAnywherePage,
    iPhone: isIPhone(navigator),
    standalone: isStandalone(),
    pushCapable: pushCapable(),
    permission,
    canMove: canMoveOver(via, anywhere),
    dismissed,
  });
  if (!offer) return null;

  function dismiss(o: Exclude<Offer, null>) {
    setDismissed(dismissOffer(o));
  }

  async function act() {
    if (offer === 'move') {
      setBusy(true);
      try {
        window.location.href = await moveToAnywhere();
      } catch {
        setBusy(false);
        dismiss('move');
      }
      return;
    }
    if (offer === 'notifications') {
      setBusy(true);
      await enableNotifications();
      setPermission(notificationPermission());
      setBusy(false);
    }
  }

  const Icon = offer === 'move' ? Globe : offer === 'home-screen' ? Smartphone : Bell;
  const text =
    offer === 'move'
      ? t('phone.move.title')
      : offer === 'home-screen'
        ? t('phone.notify.homeScreen')
        : t('phone.notify.prompt');
  const action =
    offer === 'move' ? t('phone.move.action') : offer === 'notifications' ? t('phone.notify.turnOnShort') : null;

  return (
    <div
      className="fixed inset-x-0 z-40 flex justify-center px-3 pointer-events-none"
      style={{ top: 'calc(env(safe-area-inset-top, 0px) + 8px)' }}
    >
      <div
        role="status"
        data-testid="phone-offer"
        data-offer={offer}
        className="pointer-events-auto flex w-full max-w-md items-center gap-2.5 rounded-[var(--r-card)] border border-border bg-sidebar px-3 py-2 shadow-lg"
      >
        <Icon size={16} className="h-4 w-4 shrink-0 text-accent" />
        <span className="min-w-0 flex-1 text-caption text-primary">{text}</span>
        {offer === 'home-screen' && (
          <HintSign label={t('phone.notify.homeScreenHintAria')} align="right">
            {t('phone.notify.homeScreenHint')}
          </HintSign>
        )}
        {action && (
          <button
            type="button"
            data-testid="phone-offer-action"
            onClick={act}
            disabled={busy}
            className="shrink-0 inline-flex items-center gap-1.5 rounded-lg bg-accent px-3 py-1.5 text-caption font-medium text-white hover:bg-accent/90 disabled:opacity-60 min-h-[36px]"
          >
            {busy && <RefreshCw size={12} className="h-3 w-3 animate-spin" />}
            {action}
          </button>
        )}
        <button
          type="button"
          aria-label={t('phone.offer.dismiss')}
          data-testid="phone-offer-dismiss"
          onClick={() => dismiss(offer)}
          className="shrink-0 rounded-lg p-2 -m-1 text-muted hover:text-primary min-h-[36px] min-w-[36px] inline-flex items-center justify-center"
        >
          <X size={16} className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
}
