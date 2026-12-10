// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useState, useEffect, useCallback, useRef } from 'react';
import { QRCodeSVG } from 'qrcode.react';
import { api, isRelayMode, ApiError } from '../config';
import { useT } from '../i18n/useT';
import { useWebSocket } from '../hooks/useWebSocket';
import { pairingUrl } from '../pairing';
import {
  Smartphone,
  RefreshCw,
  Trash2,
  Scan,
  Laptop,
  LinkIcon,
  Clock,
  Wifi,
} from 'lucide-react';

interface PairedDevice {
  phone_id: string;
  paired_at: string;
  name?: string;
  last_seen?: string;
  kind?: 'wifi' | 'relay';
  open_connections?: number;
}

type PairState = 'idle' | 'loading' | 'active' | 'error' | 'no-relay';

export default function PairPhone() {
  return isRelayMode ? <RelayPairing /> : <WifiPairing />;
}

/**
 * Wi-Fi pairing (spec 210). On the computer: one QR that pairs a phone in one
 * scan (a one-time grant, refreshed before it expires and after each use),
 * and the paired phones with Remove. On a paired phone: the list only, since
 * only the computer pairs and removes phones.
 */
function WifiPairing() {
  const t = useT();
  const { on, off } = useWebSocket();
  const [who, setWho] = useState<'computer' | 'phone' | null>(null);
  const [devices, setDevices] = useState<PairedDevice[]>([]);
  const [removingId, setRemovingId] = useState<string | null>(null);
  const [lanUrl, setLanUrl] = useState<string | null>(null);
  const [grantTtl, setGrantTtl] = useState(300);
  const [lanLoading, setLanLoading] = useState(false);
  const [lanError, setLanError] = useState<string | null>(null);

  useEffect(() => {
    api<{ caller: string }>('/api/v2/pairing/me')
      .then((r) => setWho(r.caller === 'phone' ? 'phone' : 'computer'))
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
    setLanLoading(true);
    setLanError(null);
    try {
      const r = await api<{ grant: string; expires_in: number; ip: string | null }>(
        '/api/v2/pairing/wifi-grant',
        { method: 'POST' },
      );
      setLanUrl(r.ip ? pairingUrl(window.location, r.ip, r.grant) : null);
      setGrantTtl(r.expires_in || 300);
    } catch {
      setLanError(t('pairPhone.lan.detectFailed'));
      setLanUrl(null);
    } finally {
      setLanLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    loadDevices();
  }, [loadDevices]);

  useEffect(() => {
    if (who === 'computer') fetchGrant();
  }, [who, fetchGrant]);

  // A fresh QR shortly before this one's grant expires.
  useEffect(() => {
    if (!lanUrl) return;
    const id = setTimeout(fetchGrant, Math.max(5, grantTtl - 5) * 1000);
    return () => clearTimeout(id);
  }, [lanUrl, grantTtl, fetchGrant]);

  // A phone paired (the grant is used up) or was removed.
  useEffect(() => {
    const fn = () => {
      loadDevices();
      if (who === 'computer') fetchGrant();
    };
    on('pairing.changed', fn);
    return () => off('pairing.changed', fn);
  }, [on, off, who, loadDevices, fetchGrant]);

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
          <Wifi className="w-4 h-4 text-accent" />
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
        <div className="surface-float-static overflow-hidden">
          {lanLoading && !lanUrl ? (
            <div className="p-6 flex items-center justify-center gap-3">
              <RefreshCw className="w-4 h-4 text-secondary animate-spin" />
              <span className="text-body text-secondary">{t('pairPhone.lan.detecting')}</span>
            </div>
          ) : lanUrl ? (
            <div className="flex max-md:flex-col">
              {/* Left: instructions */}
              <div className="flex-1 p-6 flex flex-col justify-center">
                <h4 className="text-title font-semibold text-primary mb-4">
                  {t('pairPhone.lan.scanTitle')}
                </h4>
                <ol className="space-y-3">
                  {[
                    t('pairPhone.lan.step1'),
                    t('pairPhone.lan.step2'),
                    t('pairPhone.lan.step3'),
                  ].map((step, i) => (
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

                {/* Refresh button */}
                <div className="flex items-center gap-3 mt-5 pt-4 border-t border-border">
                  <Wifi className="w-3.5 h-3.5 text-secondary" />
                  <span className="text-caption text-secondary">{t('pairPhone.lan.localNetwork')}</span>
                  <button
                    onClick={fetchGrant}
                    className="ml-auto flex items-center gap-1.5 text-caption text-accent hover:text-accent/80 transition-colors"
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
                    value={lanUrl}
                    size={176}
                    level="M"
                    bgColor="#ffffff"
                    fgColor="#000000"
                    className="max-md:w-full max-md:h-auto"
                    data-testid="pair-qr"
                    data-url={lanUrl}
                  />
                </div>
              </div>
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
                  {lanError || t('pairPhone.lan.noNetworkBody')}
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
              return (
                <div
                  key={device.phone_id}
                  data-testid="paired-phone"
                  className={`group flex items-center gap-3 surface-float-static surface-float-nested px-4 py-3 transition-all duration-150 ${
                    isRemoving ? 'opacity-50' : 'hover:border-secondary/30'
                  }`}
                >
                  <div className="w-8 h-8 rounded-lg bg-accent/10 flex items-center justify-center flex-shrink-0">
                    <Smartphone className="w-4 h-4 text-accent" />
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

function RelayPairing() {
  const t = useT();
  const [state, setState] = useState<PairState>('idle');
  const [code, setCode] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [devices, setDevices] = useState<PairedDevice[]>([]);
  const [revokingId, setRevokingId] = useState<string | null>(null);
  const [countdown, setCountdown] = useState(300); // 5 min in seconds
  const [relayUrl, setRelayUrl] = useState('http://localhost:3000');
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const loadDevices = useCallback(async () => {
    try {
      const list = await api<PairedDevice[]>('/api/v2/pairing/devices');
      setDevices(list);
    } catch {
      setDevices([]);
    }
  }, []);

  useEffect(() => {
    loadDevices();
  }, [loadDevices]);

  // Countdown timer when QR is active
  useEffect(() => {
    if (state === 'active') {
      setCountdown(300);
      timerRef.current = setInterval(() => {
        setCountdown((prev) => {
          if (prev <= 1) {
            // Code expired — reset
            if (timerRef.current) clearInterval(timerRef.current);
            setCode(null);
            setState('idle');
            return 0;
          }
          return prev - 1;
        });
      }, 1000);
      return () => {
        if (timerRef.current) clearInterval(timerRef.current);
      };
    }
  }, [state]);

  async function startPairing() {
    setState('loading');
    setError(null);
    setCode(null);
    try {
      const result = await api<{ code: string; relay_url: string }>('/api/v2/pairing/start', {
        method: 'POST',
      });
      setCode(result.code);
      if (result.relay_url) setRelayUrl(result.relay_url);
      setState('active');
    } catch (err) {
      if (err instanceof ApiError && err.status === 503) {
        setState('no-relay');
        setError(t('pairPhone.relay.noRelayError'));
      } else {
        setState('error');
        setError(
          err instanceof ApiError ? err.detail : t('pairPhone.relay.genCodeFailed'),
        );
      }
    }
  }

  async function revokeDevice(phoneId: string) {
    setRevokingId(phoneId);
    try {
      await api(`/api/v2/pairing/devices/${phoneId}`, { method: 'DELETE' });
      setDevices((prev) => prev.filter((d) => d.phone_id !== phoneId));
    } catch {
      // ignore
    } finally {
      setRevokingId(null);
    }
  }

  function resetPairing() {
    if (timerRef.current) clearInterval(timerRef.current);
    setCode(null);
    setState('idle');
    setError(null);
  }

  const qrValue = code ? `${relayUrl}/pair?code=${code}` : '';
  const minutes = Math.floor(countdown / 60);
  const seconds = countdown % 60;

  // ---- Relay mode: existing pairing code flow ----
  return (
    <div>
      {/* ---- Section header ---- */}
      <div className="flex items-center gap-2.5 mb-5">
        <div className="w-8 h-8 rounded-lg bg-accent/10 flex items-center justify-center">
          <Smartphone className="w-4 h-4 text-accent" />
        </div>
        <div>
          <h3 className="text-body font-semibold text-primary ">
            {t('pairPhone.relay.header')}
          </h3>
          <p className="text-caption text-secondary">
            {t('pairPhone.relay.subhead')}
          </p>
        </div>
      </div>

      {/* ---- QR Pairing Card (WhatsApp-style) ---- */}
      <div className="surface-float-static overflow-hidden">
        {/* Top section: instructions + QR side by side */}
        {state === 'active' && code ? (
          <div className="flex max-md:flex-col">
            {/* Left: instructions */}
            <div className="flex-1 p-6 flex flex-col justify-center">
              <h4 className="text-title font-semibold text-primary mb-4">
                {t('pairPhone.relay.pairTitle')}
              </h4>
              <ol className="space-y-3">
                {[
                  t('pairPhone.relay.step1'),
                  t('pairPhone.relay.step2'),
                  t('pairPhone.relay.step3'),
                ].map((step, i) => (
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

              {/* Timer + refresh */}
              <div className="flex items-center gap-3 mt-5 pt-4 border-t border-border">
                <Clock className="w-3.5 h-3.5 text-secondary" />
                <span className="text-caption text-secondary tabular-nums">
                  Expires in{' '}
                  <span
                    className={
                      countdown < 60 ? 'text-error font-medium' : 'text-primary font-medium'
                    }
                  >
                    {minutes}:{seconds.toString().padStart(2, '0')}
                  </span>
                </span>
                <button
                  onClick={startPairing}
                  className="ml-auto flex items-center gap-1.5 text-caption text-accent hover:text-accent/80 transition-colors"
                >
                  <RefreshCw className="w-3 h-3" />
                  {t('pairPhone.relay.newCode')}
                </button>
              </div>
            </div>

            {/* Right: QR code */}
            <div className="flex-shrink-0 p-6 flex flex-col items-center justify-center border-l border-border bg-[var(--bg-primary,#111)] max-md:border-l-0 max-md:border-t">
              <div className="bg-qr-surface p-3 rounded-[var(--r-card)] shadow-lg shadow-black/20 max-md:max-w-full">
                <QRCodeSVG
                  value={qrValue}
                  size={176}
                  level="M"
                  bgColor="#ffffff"
                  fgColor="#000000"
                  className="max-md:w-full max-md:h-auto"
                />
              </div>
              <p className="text-caption text-secondary mt-3 font-mono tracking-[0.25em] select-all">
                {code}
              </p>
            </div>
          </div>
        ) : (
          /* Idle / loading / error state */
          <div className="p-6 flex items-center gap-5">
            {/* Illustration placeholder */}
            <div className="flex-shrink-0 w-24 h-24 rounded-[var(--r-card)] bg-accent/5 border border-accent/10 flex flex-col items-center justify-center gap-1.5">
              <Scan className="w-8 h-8 text-accent/40" />
              <span className="type-label text-secondary">
                Scan
              </span>
            </div>

            <div className="flex-1 min-w-0">
              <h4 className="text-body font-semibold text-primary mb-1">
                {t('pairPhone.relay.useTitle')}
              </h4>
              <p className="text-caption text-secondary mb-3">
                {t('pairPhone.relay.useBody')}
              </p>

              {error && (
                <div className="text-caption text-error bg-error/5 border border-error/15 rounded-lg px-3 py-2 mb-3">
                  {error}
                </div>
              )}

              <button
                onClick={startPairing}
                disabled={state === 'loading'}
                className="inline-flex items-center gap-2 bg-accent text-white text-caption font-medium rounded-lg px-4 py-2 hover:bg-accent/90 disabled:opacity-50 transition-all duration-150 max-md:w-full max-md:min-h-[44px] max-md:justify-center"
              >
                {state === 'loading' ? (
                  <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <LinkIcon className="w-3.5 h-3.5" />
                )}
                {state === 'loading' ? t('pairPhone.relay.generating') : t('pairPhone.relay.linkDevice')}
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Cancel button when QR is showing */}
      {state === 'active' && (
        <button
          onClick={resetPairing}
          className="mt-2 text-caption text-secondary hover:text-primary transition-colors"
        >
          {t('pairPhone.relay.cancelPairing')}
        </button>
      )}

      {/* ---- Paired Devices List ---- */}
      <div className="mt-6">
        <div className="flex items-center justify-between mb-3">
          <h4 className="type-label text-secondary">
            {t('pairPhone.relay.pairedDevices')}
          </h4>
          {devices.length > 0 && (
            <span className="text-caption text-secondary">
              {t('pairPhone.relay.deviceCount', { n: devices.length })}
            </span>
          )}
        </div>

        {devices.length === 0 ? (
          <div className="surface-float-static px-5 py-8 flex flex-col items-center text-center">
            <div className="w-10 h-10 rounded-full bg-secondary/5 flex items-center justify-center mb-3">
              <Laptop className="w-5 h-5 text-secondary/40" />
            </div>
            <p className="text-caption text-secondary">
              {t('pairPhone.relay.noDevices')}
            </p>
          </div>
        ) : (
          <div className="space-y-1.5">
            {devices.map((device) => {
              const isRevoking = revokingId === device.phone_id;
              const pairedDate = device.paired_at
                ? new Date(device.paired_at)
                : null;

              return (
                <div
                  key={device.phone_id}
                  className={`group flex items-center gap-3 surface-float-static surface-float-nested px-4 py-3 transition-all duration-150 ${
                    isRevoking ? 'opacity-50' : 'hover:border-secondary/30'
                  }`}
                >
                  <div className="w-8 h-8 rounded-lg bg-accent/10 flex items-center justify-center flex-shrink-0">
                    <Smartphone className="w-4 h-4 text-accent" />
                  </div>

                  <div className="flex-1 min-w-0">
                    <p className="text-body text-primary font-medium truncate">
                      Phone &middot;{' '}
                      <span className="font-mono text-caption">
                        {device.phone_id.slice(0, 12)}
                      </span>
                    </p>
                    {pairedDate && (
                      <p className="text-caption text-secondary">
                        {t('pairPhone.relay.linkedAt', {
                          date: pairedDate.toLocaleDateString(undefined, {
                            month: 'short',
                            day: 'numeric',
                            year: 'numeric',
                          }),
                          time: pairedDate.toLocaleTimeString(undefined, {
                            hour: '2-digit',
                            minute: '2-digit',
                          }),
                        })}
                      </p>
                    )}
                  </div>

                  <button
                    onClick={() => revokeDevice(device.phone_id)}
                    disabled={isRevoking}
                    className="flex items-center gap-1.5 text-caption text-secondary hover:text-error opacity-0 group-hover:opacity-100 max-md:opacity-100 transition-all duration-150 rounded-lg px-2.5 py-1.5 hover:bg-error/5 max-md:min-h-[44px]"
                    title={t('pairPhone.relay.unlinkTitle')}
                  >
                    <Trash2 className="w-3 h-3" />
                    {t('pairPhone.relay.unlink')}
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
