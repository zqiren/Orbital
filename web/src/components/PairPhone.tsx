// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useState, useEffect, useCallback } from 'react';
import { QRCodeSVG } from 'qrcode.react';
import { api } from '../config';
import { useT } from '../i18n/useT';
import type { StringKey } from '../i18n/strings';
import { useWebSocket } from '../hooks/useWebSocket';
import { pairingUrl } from '../pairing';
import HintSign from './HintSign';
import {
  canMoveOver,
  moveToAnywhere,
  qrKind,
  switchChecked,
  switchView,
  useAnywhere,
  type AnywhereState,
} from '../phone/anywhere';
import PhoneNotificationsRow from './PhoneNotificationsRow';
import { Smartphone, RefreshCw, Trash2, Wifi, Globe } from 'lucide-react';

interface PairedDevice {
  phone_id: string;
  paired_at: string;
  name?: string;
  last_seen?: string;
  kind?: 'wifi' | 'anywhere' | 'relay';
  open_connections?: number;
}

/**
 * Settings → Phone. On the computer: the "Reach this computer from anywhere"
 * switch (spec 211; hidden when no relay is configured), ONE QR — the Wi-Fi
 * grant (spec 210) while the switch is off, the anywhere grant while it is on
 * — and the paired phones with Remove. On a paired phone: a one-tap move to
 * the anywhere address (when paired on Wi-Fi and the switch is on), its
 * notifications, and the list without Remove (only the computer pairs and
 * removes phones).
 */
export default function PairPhone() {
  const t = useT();
  const { on, off } = useWebSocket();
  const [who, setWho] = useState<'computer' | 'phone' | null>(null);
  const [via, setVia] = useState<string | null>(null);
  const [devices, setDevices] = useState<PairedDevice[]>([]);
  const [removingId, setRemovingId] = useState<string | null>(null);
  const [qrUrl, setQrUrl] = useState<string | null>(null);
  const [grantTtl, setGrantTtl] = useState(300);
  const [qrLoading, setQrLoading] = useState(false);
  const [qrError, setQrError] = useState<string | null>(null);
  const { anywhere, loaded: anywhereLoaded, setEnabled, busy } = useAnywhere();
  const kind = qrKind(anywhere);

  useEffect(() => {
    api<{ caller: string; via?: string }>('/api/v2/pairing/me')
      .then((r) => {
        setWho(r.caller === 'phone' ? 'phone' : 'computer');
        setVia(r.via ?? null);
      })
      .catch(() => setWho('computer'));
  }, []);

  const loadDevices = useCallback(async () => {
    try {
      setDevices(await api<PairedDevice[]>('/api/v2/pairing/devices'));
    } catch {
      setDevices([]);
    }
  }, []);

  const fetchGrant = useCallback(async () => {
    if (kind === 'wait') {
      setQrUrl(null);
      return;
    }
    setQrLoading(true);
    setQrError(null);
    try {
      if (kind === 'anywhere') {
        const r = await api<{ grant: string; expires_in: number; url: string }>(
          '/api/v2/phone/anywhere/grant',
          { method: 'POST' },
        );
        setQrUrl(r.url || null);
        setGrantTtl(r.expires_in || 300);
      } else {
        const r = await api<{ grant: string; expires_in: number; ip: string | null }>(
          '/api/v2/pairing/wifi-grant',
          { method: 'POST' },
        );
        setQrUrl(r.ip ? pairingUrl(window.location, r.ip, r.grant) : null);
        setGrantTtl(r.expires_in || 300);
      }
    } catch {
      setQrError(kind === 'anywhere' ? null : t('pairPhone.lan.detectFailed'));
      setQrUrl(null);
    } finally {
      setQrLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kind]);

  useEffect(() => {
    loadDevices();
  }, [loadDevices]);

  // The QR follows the switch: wait for the first answer about it, so a
  // computer with the switch on never pairs a phone on Wi-Fi by accident.
  useEffect(() => {
    if (who === 'computer' && anywhereLoaded) fetchGrant();
  }, [who, anywhereLoaded, fetchGrant]);

  // A fresh QR shortly before this one's grant expires.
  useEffect(() => {
    if (!qrUrl) return;
    const id = setTimeout(fetchGrant, Math.max(5, grantTtl - 5) * 1000);
    return () => clearTimeout(id);
  }, [qrUrl, grantTtl, fetchGrant]);

  // A phone paired (the grant is used up) or was removed.
  useEffect(() => {
    const fn = () => {
      loadDevices();
      if (who === 'computer' && anywhereLoaded) fetchGrant();
    };
    on('pairing.changed', fn);
    return () => off('pairing.changed', fn);
  }, [on, off, who, anywhereLoaded, loadDevices, fetchGrant]);

  async function removeDevice(phoneId: string) {
    setRemovingId(phoneId);
    try {
      await api(`/api/v2/pairing/devices/${encodeURIComponent(phoneId)}`, { method: 'DELETE' });
      setDevices((prev) => prev.filter((d) => d.phone_id !== phoneId));
    } catch {
      loadDevices();
    } finally {
      setRemovingId(null);
    }
  }

  return (
    <div>
      {/* ---- Section header ---- */}
      <div className="flex items-center gap-2.5 mb-5">
        <div className="w-8 h-8 rounded-lg bg-accent/10 flex items-center justify-center">
          <Smartphone className="w-4 h-4 text-accent" />
        </div>
        <div>
          <h3 className="text-body font-semibold text-primary ">
            {t('pairPhone.lan.header')}
          </h3>
          <p className="text-caption text-secondary">
            {t('pairPhone.lan.subhead')}
          </p>
        </div>
      </div>

      {who === 'computer' && (
        <AnywhereSwitch anywhere={anywhere} busy={busy} onChange={(v) => void setEnabled(v)} />
      )}

      {who === 'phone' && <PhoneSide via={via} anywhere={anywhere} />}

      {who === 'computer' && (
        <div className="surface-float-static overflow-hidden" data-testid="pair-card" data-qr-kind={kind}>
          {kind === 'wait' ? (
            <div className="p-6 flex items-center justify-center gap-3" data-testid="anywhere-turning-on">
              <RefreshCw className="w-4 h-4 text-secondary animate-spin" />
              <span className="text-body text-secondary">{t('pairPhone.anywhere.turningOn')}</span>
            </div>
          ) : qrLoading && !qrUrl ? (
            <div className="p-6 flex items-center justify-center gap-3">
              <RefreshCw className="w-4 h-4 text-secondary animate-spin" />
              <span className="text-body text-secondary">
                {kind === 'anywhere' ? t('pairPhone.anywhere.preparing') : t('pairPhone.lan.detecting')}
              </span>
            </div>
          ) : qrUrl ? (
            <div className="flex max-md:flex-col">
              {/* Left: instructions */}
              <div className="flex-1 min-w-0 p-6 flex flex-col justify-center">
                <h4 className="text-title font-semibold text-primary mb-4">
                  {t('pairPhone.lan.scanTitle')}
                </h4>
                <ol className="space-y-3">
                  {(kind === 'anywhere'
                    ? [t('pairPhone.lan.step2'), t('pairPhone.lan.step3')]
                    : [t('pairPhone.lan.step1'), t('pairPhone.lan.step2'), t('pairPhone.lan.step3')]
                  ).map((step, i) => (
                    <li key={i} className="flex items-start gap-3">
                      <span className="flex-shrink-0 w-5 h-5 rounded-full bg-accent/15 text-accent text-caption font-semibold flex items-center justify-center mt-0.5">
                        {i + 1}
                      </span>
                      <span className="text-body text-secondary ">
                        {step}
                      </span>
                    </li>
                  ))}
                </ol>

                <div className="flex items-center gap-3 mt-5 pt-4 border-t border-border">
                  {kind === 'anywhere' ? (
                    <Globe className="w-3.5 h-3.5 text-secondary" />
                  ) : (
                    <Wifi className="w-3.5 h-3.5 text-secondary" />
                  )}
                  <span className="text-caption text-secondary truncate">
                    {kind === 'anywhere' ? t('pairPhone.anywhere.network') : t('pairPhone.lan.localNetwork')}
                  </span>
                  <button
                    onClick={fetchGrant}
                    className="ml-auto flex shrink-0 items-center gap-1.5 text-caption text-accent hover:text-accent/80 transition-colors"
                  >
                    <RefreshCw className="w-3 h-3" />
                    {t('pairPhone.refresh')}
                  </button>
                </div>
              </div>

              {/* Right: QR code */}
              <div className="flex-shrink-0 p-6 flex flex-col items-center justify-center border-l border-border bg-[var(--bg-primary,#111)] max-md:border-l-0 max-md:border-t">
                <div className="bg-qr-surface p-3 rounded-[var(--r-card)] shadow-lg shadow-black/20 max-md:max-w-full">
                  <QRCodeSVG
                    value={qrUrl}
                    size={176}
                    level="M"
                    bgColor="#ffffff"
                    fgColor="#000000"
                    className="max-md:w-full max-md:h-auto"
                    data-testid="pair-qr"
                    data-url={qrUrl}
                  />
                </div>
              </div>
            </div>
          ) : kind === 'anywhere' ? (
            <div className="p-6 flex items-center gap-3">
              <span className="text-body text-secondary flex-1">{t('pairPhone.anywhere.qrFailed')}</span>
              <button
                onClick={fetchGrant}
                className="inline-flex shrink-0 items-center gap-2 bg-accent text-white text-caption font-medium rounded-lg px-4 py-2 hover:bg-accent/90 transition-all duration-150 max-md:min-h-[44px]"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                {t('pairPhone.retry')}
              </button>
            </div>
          ) : (
            /* No LAN / error state */
            <div className="p-6 flex items-center gap-5">
              <div className="flex-shrink-0 w-24 h-24 rounded-[var(--r-card)] bg-accent/5 border border-accent/10 flex flex-col items-center justify-center gap-1.5">
                <Wifi className="w-8 h-8 text-accent/40" />
                <span className="type-label text-secondary">
                  LAN
                </span>
              </div>

              <div className="flex-1 min-w-0">
                <h4 className="text-body font-semibold text-primary mb-1">
                  {t('pairPhone.lan.noNetworkTitle')}
                </h4>
                <p className="text-caption text-secondary mb-3">
                  {qrError || t('pairPhone.lan.noNetworkBody')}
                </p>

                <button
                  onClick={fetchGrant}
                  className="inline-flex items-center gap-2 bg-accent text-white text-caption font-medium rounded-lg px-4 py-2 hover:bg-accent/90 transition-all duration-150 max-md:w-full max-md:min-h-[44px] max-md:justify-center"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  {t('pairPhone.retry')}
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ---- Paired phones ---- */}
      {devices.length > 0 && (
        <div className="mt-6" data-testid="paired-phones">
          <h4 className="type-label text-secondary mb-3">{t('pairPhone.devices.heading')}</h4>
          <div className="space-y-1.5">
            {devices.map((device) => {
              const isRemoving = removingId === device.phone_id;
              const lastUsed = device.last_seen;
              const when = lastUsed ? new Date(lastUsed) : null;
              const Icon = device.kind === 'anywhere' ? Globe : Smartphone;
              return (
                <div
                  key={device.phone_id}
                  data-testid="paired-phone"
                  data-kind={device.kind ?? ''}
                  className={`group flex items-center gap-3 surface-float-static surface-float-nested px-4 py-3 transition-all duration-150 ${
                    isRemoving ? 'opacity-50' : 'hover:border-secondary/30'
                  }`}
                >
                  <div className="w-8 h-8 rounded-lg bg-accent/10 flex items-center justify-center flex-shrink-0">
                    <Icon className="w-4 h-4 text-accent" />
                  </div>
                  <div className="flex-1 min-w-0">
                    <p className="text-body text-primary font-medium truncate">
                      {device.name || t('pairPhone.devices.phone')}
                    </p>
                    {when && !Number.isNaN(when.getTime()) && (
                      <p className="text-caption text-secondary truncate">
                        {t('pairPhone.devices.lastUsed', {
                          date: when.toLocaleString(undefined, {
                            month: 'short',
                            day: 'numeric',
                            hour: '2-digit',
                            minute: '2-digit',
                          }),
                        })}
                      </p>
                    )}
                  </div>
                  {who === 'computer' && (
                    <button
                      onClick={() => removeDevice(device.phone_id)}
                      disabled={isRemoving}
                      className="flex items-center gap-1.5 text-caption text-secondary hover:text-error opacity-0 group-hover:opacity-100 max-md:opacity-100 transition-all duration-150 rounded-lg px-2.5 py-1.5 hover:bg-error/5 max-md:min-h-[44px] flex-shrink-0"
                    >
                      <Trash2 className="w-3 h-3" />
                      {t('pairPhone.devices.remove')}
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

const REASON_KEYS: Record<string, StringKey> = {
  relay_unreachable: 'pairPhone.anywhere.reason.relayUnreachable',
  relay_refused: 'pairPhone.anywhere.reason.relayRefused',
  ca_unreachable: 'pairPhone.anywhere.reason.caUnreachable',
  certificate_refused: 'pairPhone.anywhere.reason.certificateRefused',
  rate_limited: 'pairPhone.anywhere.reason.rateLimited',
};

/** The switch row on the computer. Hidden with no relay configured. */
function AnywhereSwitch({
  anywhere,
  busy,
  onChange,
}: {
  anywhere: AnywhereState;
  busy: boolean;
  onChange: (enabled: boolean) => void;
}) {
  const t = useT();
  const view = switchView(anywhere);
  if (view === 'hidden') return null;
  const checked = switchChecked(anywhere);
  const reasonKey = anywhere.reason ? REASON_KEYS[anywhere.reason] : undefined;

  return (
    <div className="surface-float-static px-4 py-3 mb-3" data-testid="anywhere-switch-row" data-view={view}>
      <div className="flex items-center gap-3">
        <Globe className="w-4 h-4 text-secondary shrink-0" />
        <span className="text-body text-primary min-w-0">{t('pairPhone.anywhere.switch')}</span>
        <HintSign label={t('pairPhone.anywhere.hintAria')} testId="anywhere-hint">
          {t('pairPhone.anywhere.hint')}
        </HintSign>
        <button
          type="button"
          role="switch"
          aria-checked={checked}
          aria-label={t('pairPhone.anywhere.switch')}
          data-testid="anywhere-switch"
          disabled={busy || view === 'turning-on'}
          onClick={() => onChange(!checked)}
          className={`ml-auto relative w-9 h-5 shrink-0 rounded-full transition-colors duration-150 disabled:opacity-60 ${
            checked ? 'bg-accent' : 'bg-border'
          }`}
        >
          <span
            aria-hidden="true"
            className={`absolute top-0.5 left-0.5 h-4 w-4 rounded-full bg-white transition-all duration-150 ${
              checked ? 'translate-x-4' : ''
            }`}
          />
        </button>
      </div>
      {view === 'failed' && (
        <p className="mt-2 pl-7 text-caption text-error" data-testid="anywhere-failed">
          {reasonKey
            ? t('pairPhone.anywhere.failedBecause', { reason: t(reasonKey) })
            : t('pairPhone.anywhere.failed')}
        </p>
      )}
      {view === 'on-offline' && (
        <p className="mt-2 pl-7 text-caption text-secondary" data-testid="anywhere-offline">
          {t('pairPhone.anywhere.reason.relayUnreachable')}
        </p>
      )}
      {anywhere.unknown_certificate && checked && (
        <p className="mt-2 pl-7 text-caption text-error" data-testid="anywhere-unknown-cert">
          {t('pairPhone.anywhere.unknownCert')}
        </p>
      )}
    </div>
  );
}

/** On a paired phone: move over to the anywhere address, and notifications. */
function PhoneSide({ via, anywhere }: { via: string | null; anywhere: AnywhereState }) {
  const t = useT();
  const [moving, setMoving] = useState(false);
  const [moveFailed, setMoveFailed] = useState(false);
  const canMove = canMoveOver(via, anywhere);

  async function move() {
    setMoving(true);
    setMoveFailed(false);
    try {
      const url = await moveToAnywhere();
      window.location.href = url;
    } catch {
      setMoveFailed(true);
      setMoving(false);
    }
  }

  return (
    <div className="space-y-3 mb-3">
      {canMove && (
        <div className="surface-float-static px-4 py-3" data-testid="phone-move-row">
          <div className="flex items-center gap-3">
            <Globe className="w-4 h-4 text-secondary shrink-0" />
            <span className="text-body text-primary min-w-0 flex-1">{t('phone.move.title')}</span>
            <button
              type="button"
              data-testid="phone-move"
              onClick={move}
              disabled={moving}
              className="shrink-0 inline-flex items-center gap-1.5 bg-accent text-white text-caption font-medium rounded-lg px-3 py-1.5 hover:bg-accent/90 disabled:opacity-60 min-h-[36px]"
            >
              {moving && <RefreshCw className="w-3 h-3 animate-spin" />}
              {t('phone.move.action')}
            </button>
          </div>
          {moveFailed && (
            <p className="mt-2 pl-7 text-caption text-error">{t('phone.move.failed')}</p>
          )}
        </div>
      )}
      <PhoneNotificationsRow />
    </div>
  );
}
