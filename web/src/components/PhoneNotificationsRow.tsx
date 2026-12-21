// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useState } from 'react';
import { Bell, RefreshCw } from './icons';
import { useT } from '../i18n/useT';
import HintSign from './HintSign';
import {
  enableNotifications,
  isAnywherePage,
  isIPhone,
  isStandalone,
  notificationPermission,
  pushCapable,
} from '../phone/phonePush';

/**
 * Settings → Phone on the phone: this phone's notifications (spec 211).
 * Nothing on the Wi-Fi page (plain http has no push). On an iPhone outside
 * a Home Screen icon: "Add to Home Screen" (iOS pushes only to icons).
 */
export default function PhoneNotificationsRow() {
  const t = useT();
  const [permission, setPermission] = useState(notificationPermission());
  const [failed, setFailed] = useState(false);
  const [asking, setAsking] = useState(false);

  if (!isAnywherePage) return null;
  const needsHomeScreen = isIPhone(navigator) && !isStandalone();
  if (!needsHomeScreen && !pushCapable()) return null;

  async function turnOn() {
    setAsking(true);
    setFailed(false);
    const r = await enableNotifications();
    setPermission(notificationPermission());
    setFailed(r === 'failed');
    setAsking(false);
  }

  let value: React.ReactNode;
  if (needsHomeScreen) {
    value = (
      <span className="flex items-center gap-1.5 min-w-0 text-caption text-secondary">
        <span className="min-w-0">{t('phone.notify.homeScreen')}</span>
        <HintSign label={t('phone.notify.homeScreenHintAria')} align="right">
          {t('phone.notify.homeScreenHint')}
        </HintSign>
      </span>
    );
  } else if (permission === 'granted' && !failed) {
    value = <span className="text-caption text-secondary" data-testid="phone-notify-on">{t('phone.notify.on')}</span>;
  } else if (permission === 'denied') {
    value = <span className="text-caption text-secondary">{t('phone.notify.blocked')}</span>;
  } else {
    value = (
      <button
        type="button"
        data-testid="phone-notify-turn-on"
        onClick={turnOn}
        disabled={asking}
        className="shrink-0 inline-flex items-center gap-1.5 bg-accent text-white text-caption font-medium rounded-lg px-3 py-1.5 hover:bg-accent/90 disabled:opacity-60 min-h-[36px]"
      >
        {asking && <RefreshCw size={12} className="w-3 h-3 animate-spin" />}
        {failed ? t('pairPhone.retry') : t('phone.notify.turnOnShort')}
      </button>
    );
  }

  return (
    <div className="surface-float-static px-4 py-3" data-testid="phone-notify-row">
      <div className="flex items-center gap-3">
        <Bell size={16} className="w-4 h-4 text-secondary shrink-0" />
        <span className="text-body text-primary shrink-0">{t('phone.notify.label')}</span>
        <span className="ml-auto flex min-w-0 justify-end">{value}</span>
      </div>
      {failed && <p className="mt-2 pl-7 text-caption text-error">{t('phone.notify.failed')}</p>}
    </div>
  );
}
