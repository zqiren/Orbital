// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useState, useEffect, useCallback, useRef, type MutableRefObject, type ReactNode } from 'react';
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
  requestAnywhereCode,
  useAnywhere,
  type AnywhereState,
  type ConnectCard,
  type WifiCode,
} from '../phone/anywhere';
import PhoneNotificationsRow from './PhoneNotificationsRow';
import { Smartphone, RefreshCw, Trash2, Wifi, Globe, ICON_STROKE_STRONG } from './icons';

interface PairedDevice {
  phone_id: string;
  paired_at: string;
  name?: string;
  last_seen?: string;
  kind?: 'wifi' | 'anywhere' | 'relay';
  open_connections?: number;
}

interface WifiGrant {
  grant: string;
  expires_in: number;
  ip: string | null;
}

const DEFAULT_CODE_TTL_S = 300;

/** The Wi-Fi code for the card. No code reads as no LAN address. */
async function requestWifiCode(): Promise<WifiCode> {
  try {
    const w = await api<WifiGrant>('/api/v2/pairing/wifi-grant', { method: 'POST' });
    return {
      url: w.ip ? pairingUrl(window.location, w.ip, w.grant) : null,
      expiresIn: w.expires_in || DEFAULT_CODE_TTL_S,
    };
  } catch {
    return { url: null, expiresIn: DEFAULT_CODE_TTL_S };
  }
}

interface PairPhoneProps {
  /** Counts the presses of the sidebar's phone button (spec 240 §6): each new
   *  value counts as pressing Connect a phone. 0 or absent: no request, so
   *  opening Settings any other way never asks for a code. */
  connectRequest?: number;
}

/**
 * Settings → Phone. On the computer: one card and the paired phones with
 * Remove. With a relay configured the card rests on **Connect a phone** and
 * never asks for a code by itself (spec 240: opening Settings must not
 * contact the relay); pressing it shows the Wi-Fi QR at once, then the
 * any-network QR in its place, or the reason beside it when any-network
 * access cannot be turned on. With no relay configured the card is the Wi-Fi QR of spec 210, shown on mount. On a
 * paired phone: a one-tap move to the any-network address (when paired on
 * Wi-Fi and the computer has it on), its notifications, and the list without
 * Remove (only the computer pairs and removes phones).
 */
export default function PairPhone({ connectRequest = 0 }: PairPhoneProps) {
  const t = useT();
  const { on, off } = useWebSocket();
  const [who, setWho] = useState<'computer' | 'phone' | null>(null);
  const [via, setVia] = useState<string | null>(null);
  const [devices, setDevices] = useState<PairedDevice[]>([]);
  const [removingId, setRemovingId] = useState<string | null>(null);
  const { anywhere, loaded: anywhereLoaded } = useAnywhere();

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

  useEffect(() => {
    loadDevices();
  }, [loadDevices]);

  // A phone paired or was removed.
  useEffect(() => {
    on('pairing.changed', loadDevices);
    return () => off('pairing.changed', loadDevices);
  }, [on, off, loadDevices]);

  // The sidebar's phone button counts as one press of Connect a phone. The
  // request is taken here, once, when it is known who is looking and which
  // card shows. It is handed to the card as a press that the card uses up,
  // so a card that is mounted again later never connects by itself, and a
  // request that found no card (a phone, no relay configured) is dropped.
  const showConnectCard = who === 'computer' && anywhereLoaded && anywhere.available;
  const takenRequest = useRef(0);
  const pendingPress = useRef(false);
  const [pressTick, setPressTick] = useState(0);
  useEffect(() => {
    if (!showConnectCard) pendingPress.current = false;
    if (who === null || !anywhereLoaded) return;
    if (!connectRequest || connectRequest === takenRequest.current) return;
    takenRequest.current = connectRequest;
    if (!showConnectCard) return;
    pendingPress.current = true;
    setPressTick((n) => n + 1);
  }, [connectRequest, who, anywhereLoaded, showConnectCard]);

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
      {who === 'phone' && <PhoneSide via={via} anywhere={anywhere} />}

      {/* Which card: wait for the first real answer about any-network access
          (a failed request is not an answer), so a computer that has it never
          pairs a phone on Wi-Fi by accident. */}
      {who === 'computer' && anywhereLoaded && (
        anywhere.available ? (
          <ConnectPhoneCard
            anywhere={anywhere}
            pendingPress={pendingPress}
            pressTick={pressTick}
            hasAnywherePhone={devices.some((d) => d.kind === 'anywhere')}
          />
        ) : (
          <WifiCard />
        )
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
                    <Icon size={16} className="w-4 h-4 text-accent" />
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
                      <Trash2 size={12} className="w-3 h-3" />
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

const PRIMARY_BUTTON =
  'inline-flex shrink-0 items-center gap-2 bg-accent text-white text-caption font-medium rounded-lg px-4 py-2 hover:bg-accent/90 transition-all duration-150 max-md:min-h-[44px]';

/**
 * The card with a relay configured (spec 240 §5.3). It rests on the button.
 * The only request for an any-network code is `connect()`, from the button,
 * Retry, or a press handed in from the sidebar's phone button. It returns to
 * resting, with no request, when a phone is paired or removed, when the code
 * expires, and when the link to the daemon comes back (the daemon keeps
 * codes in memory only).
 */
function ConnectPhoneCard({
  anywhere,
  pendingPress,
  pressTick,
  hasAnywherePhone,
}: {
  anywhere: AnywhereState;
  /** A press from outside the card (the sidebar's phone button) that has not
   *  been used yet. The card uses it up; `pressTick` says when to look. */
  pendingPress: MutableRefObject<boolean>;
  pressTick: number;
  hasAnywherePhone: boolean;
}) {
  const t = useT();
  const { on, off, connectionState } = useWebSocket();
  const [card, setCardState] = useState<ConnectCard>({ view: 'resting' });
  const cardRef = useRef<ConnectCard>(card);
  // Each connect() and each return to resting takes a new number, so an
  // answer that arrives after the card moved on is dropped.
  const seq = useRef(0);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  const setCard = useCallback((next: ConnectCard) => {
    cardRef.current = next;
    setCardState(next);
  }, []);

  const rest = useCallback(() => {
    seq.current += 1;
    setCard({ view: 'resting' });
  }, [setCard]);

  const connect = useCallback(async () => {
    const mine = ++seq.current;
    const current = () => alive.current && seq.current === mine;
    // The Wi-Fi code shows while the any-network one is prepared. Both stay
    // good: a phone that scanned the Wi-Fi QR just before the swap still
    // pairs. Retry keeps the last QR up until the new one is there.
    const last = cardRef.current;
    setCard({
      view: 'working',
      url: last.view === 'fallback' ? last.url : null,
      expiresIn: last.view === 'fallback' ? last.expiresIn : DEFAULT_CODE_TTL_S,
    });
    const wifi = requestWifiCode();
    void wifi.then((w) => {
      if (current() && cardRef.current.view === 'working') setCard({ view: 'working', ...w });
    });
    const r = await requestAnywhereCode();
    if (!current()) return;
    if (r.ok) {
      setCard({ view: 'code', url: r.url, expiresIn: r.expiresIn });
      return;
    }
    if (r.why === 'daemon') {
      setCard({ view: 'error' });
      return;
    }
    const w = await wifi;
    if (current()) setCard({ view: 'fallback', reason: r.reason, ...w });
  }, [setCard]);

  // The sidebar's phone button counts as pressing Connect a phone. A QR that
  // is already showing (or a request already running) is kept: a second
  // press must not use up another code.
  useEffect(() => {
    if (!pendingPress.current) return;
    pendingPress.current = false;
    const view = cardRef.current.view;
    if (view === 'resting' || view === 'error') void connect();
  }, [pressTick, pendingPress, connect]);

  // A phone paired (the code is used up) or was removed (the daemon then
  // discards every outstanding code).
  useEffect(() => {
    on('pairing.changed', rest);
    return () => off('pairing.changed', rest);
  }, [on, off, rest]);

  // The code expired. No renewal: the button again.
  const liveUrl = 'url' in card ? card.url : null;
  const liveTtl = 'url' in card ? card.expiresIn : 0;
  useEffect(() => {
    if (!liveUrl) return;
    const id = setTimeout(rest, liveTtl * 1000);
    return () => clearTimeout(id);
  }, [liveUrl, liveTtl, rest]);

  // The link to the daemon came back after a drop: it may have restarted,
  // and codes do not survive that.
  const link = useRef({ wasConnected: false, dropped: false });
  useEffect(() => {
    if (connectionState === 'connected') {
      if (link.current.dropped) rest();
      link.current = { wasConnected: true, dropped: false };
    } else if (link.current.wasConnected) {
      link.current.dropped = true;
    }
  }, [connectionState, rest]);

  const retry = (
    <button type="button" data-testid="connect-retry" onClick={() => void connect()} className={PRIMARY_BUTTON}>
      <RefreshCw size={14} strokeWidth={ICON_STROKE_STRONG} className="w-3.5 h-3.5" />
      {t('pairPhone.retry')}
    </button>
  );

  // Paired any-network phones that can't reach the computer right now. The
  // fallback line already says the reason, so not both.
  const reasonKey = anywhere.reason ? REASON_KEYS[anywhere.reason] : undefined;
  const cutOff =
    !hasAnywherePhone || card.view === 'fallback'
      ? undefined
      : anywhere.state === 'failed'
        ? reasonKey
        : anywhere.state === 'on' && !anywhere.relay_connected
          ? ('pairPhone.anywhere.reason.relayUnreachable' as StringKey)
          : undefined;

  return (
    <>
      <div className="surface-float-static overflow-hidden" data-testid="pair-card" data-view={card.view}>
        {card.view === 'resting' && (
          <div className="p-6 flex items-center gap-4 max-md:flex-wrap">
            <div className="flex-shrink-0 w-10 h-10 rounded-[var(--r-card)] bg-accent/10 flex items-center justify-center">
              <Smartphone size={20} className="w-5 h-5 text-accent" />
            </div>
            <div className="flex-1 min-w-0">
              <h4 className="text-body font-semibold text-primary">{t('pairPhone.lan.scanTitle')}</h4>
              <AnyNetworkLine className="mt-1" />
            </div>
            <button type="button" data-testid="connect-phone" onClick={() => void connect()} className={PRIMARY_BUTTON}>
              {t('pairPhone.connect')}
            </button>
          </div>
        )}

        {card.view === 'working' && !card.url && (
          <div className="p-6 flex items-center justify-center gap-3" data-testid="connect-working">
            <RefreshCw size={16} className="w-4 h-4 text-secondary animate-spin" />
            <span className="text-body text-secondary">{t('pairPhone.anywhere.preparing')}</span>
          </div>
        )}

        {card.view === 'code' && (
          <QrPanel
            url={card.url}
            steps={[t('pairPhone.lan.step2'), t('pairPhone.lan.step3')]}
            footer={<AnyNetworkLine />}
          />
        )}

        {(card.view === 'fallback' || (card.view === 'working' && card.url)) && (
          <>
            <div className="px-6 py-3 min-h-[60px] flex items-center gap-3 border-b border-border">
              {card.view === 'working' ? (
                <>
                  <RefreshCw size={14} className="w-3.5 h-3.5 shrink-0 text-secondary animate-spin" />
                  <p className="flex-1 min-w-0 text-caption text-secondary" data-testid="anywhere-preparing">
                    {t('pairPhone.anywhere.preparingWifi')}
                  </p>
                </>
              ) : (
                <>
                  <p className="flex-1 min-w-0 text-caption text-secondary" data-testid="anywhere-fallback">
                    {card.reason && REASON_KEYS[card.reason]
                      ? t('pairPhone.anywhere.fallback', { reason: t(REASON_KEYS[card.reason]) })
                      : t('pairPhone.anywhere.fallbackPlain')}
                  </p>
                  {retry}
                </>
              )}
            </div>
            {card.url ? (
              <QrPanel
                url={card.url}
                steps={[t('pairPhone.lan.step1'), t('pairPhone.lan.step2'), t('pairPhone.lan.step3')]}
                footer={<LocalNetworkLine />}
              />
            ) : (
              <NoLan />
            )}
          </>
        )}

        {card.view === 'error' && (
          <div className="p-6 flex items-center gap-3" data-testid="connect-error">
            <span className="text-body text-secondary flex-1">{t('pairPhone.anywhere.qrFailed')}</span>
            {retry}
          </div>
        )}
      </div>

      {cutOff && (
        <p className="mt-2 text-caption text-secondary" data-testid="anywhere-offline">
          {t(cutOff)}
        </p>
      )}
      {anywhere.unknown_certificate && (
        <p className="mt-2 text-caption text-error" data-testid="anywhere-unknown-cert">
          {t('pairPhone.anywhere.unknownCert')}
        </p>
      )}
    </>
  );
}

/** "Any network", with the privacy hint behind a sign. */
function AnyNetworkLine({ className = '' }: { className?: string }) {
  const t = useT();
  return (
    <div className={`flex items-center gap-2 min-w-0 ${className}`}>
      <Globe size={14} className="w-3.5 h-3.5 shrink-0 text-secondary" />
      <span className="text-caption text-secondary truncate">{t('pairPhone.anywhere.network')}</span>
      <HintSign label={t('pairPhone.anywhere.hintAria')} testId="anywhere-hint">
        {t('pairPhone.anywhere.hint')}
      </HintSign>
    </div>
  );
}

function LocalNetworkLine() {
  const t = useT();
  return (
    <div className="flex items-center gap-2 min-w-0">
      <Wifi size={14} className="w-3.5 h-3.5 shrink-0 text-secondary" />
      <span className="text-caption text-secondary truncate">{t('pairPhone.lan.localNetwork')}</span>
    </div>
  );
}

/** Instructions on the left, the QR on the right. */
function QrPanel({ url, steps, footer }: { url: string; steps: string[]; footer: ReactNode }) {
  const t = useT();
  return (
    <div className="flex max-md:flex-col">
      <div className="flex-1 min-w-0 p-6 flex flex-col justify-center">
        <h4 className="text-title font-semibold text-primary mb-4">{t('pairPhone.lan.scanTitle')}</h4>
        <ol className="space-y-3">
          {steps.map((step, i) => (
            <li key={i} className="flex items-start gap-3">
              <span className="flex-shrink-0 w-5 h-5 rounded-full bg-accent/15 text-accent text-caption font-semibold flex items-center justify-center mt-0.5">
                {i + 1}
              </span>
              <span className="text-body text-secondary ">{step}</span>
            </li>
          ))}
        </ol>
        <div className="flex items-center gap-3 mt-5 pt-4 border-t border-border">{footer}</div>
      </div>

      <div className="flex-shrink-0 p-6 flex flex-col items-center justify-center border-l border-border bg-[var(--bg-primary,#111)] max-md:border-l-0 max-md:border-t">
        <div className="bg-qr-surface p-3 rounded-[var(--r-card)] shadow-lg shadow-black/20 max-md:max-w-full">
          <QRCodeSVG
            value={url}
            size={176}
            level="M"
            bgColor="#ffffff"
            fgColor="#000000"
            className="max-md:w-full max-md:h-auto"
            data-testid="pair-qr"
            data-url={url}
          />
        </div>
      </div>
    </div>
  );
}

/** No LAN address: nothing to put in a Wi-Fi QR. */
function NoLan({ error, onRetry }: { error?: string | null; onRetry?: () => void }) {
  const t = useT();
  return (
    <div className="p-6 flex items-center gap-5">
      <div className="flex-shrink-0 w-24 h-24 rounded-[var(--r-card)] bg-accent/5 border border-accent/10 flex flex-col items-center justify-center gap-1.5">
        <Wifi size={32} className="w-8 h-8 text-accent/40" />
        <span className="type-label text-secondary">LAN</span>
      </div>
      <div className="flex-1 min-w-0">
        <h4 className="text-body font-semibold text-primary mb-1">{t('pairPhone.lan.noNetworkTitle')}</h4>
        <p className={`text-caption text-secondary ${onRetry ? 'mb-3' : ''}`}>
          {error || t('pairPhone.lan.noNetworkBody')}
        </p>
        {onRetry && (
          <button
            onClick={onRetry}
            className={`${PRIMARY_BUTTON} max-md:w-full max-md:justify-center`}
          >
            <RefreshCw size={14} strokeWidth={ICON_STROKE_STRONG} className="w-3.5 h-3.5" />
            {t('pairPhone.retry')}
          </button>
        )}
      </div>
    </div>
  );
}

/**
 * The card with no relay configured: the Wi-Fi QR of spec 210, as before
 * spec 240. Asked for on mount, renewed shortly before it expires, and again
 * after a pairing or a removal. None of it contacts a relay.
 */
function WifiCard() {
  const t = useT();
  const { on, off } = useWebSocket();
  const [qrUrl, setQrUrl] = useState<string | null>(null);
  const [grantTtl, setGrantTtl] = useState(DEFAULT_CODE_TTL_S);
  const [qrLoading, setQrLoading] = useState(false);
  const [qrError, setQrError] = useState<string | null>(null);

  const fetchGrant = useCallback(async () => {
    setQrLoading(true);
    setQrError(null);
    try {
      const r = await api<WifiGrant>('/api/v2/pairing/wifi-grant', { method: 'POST' });
      setQrUrl(r.ip ? pairingUrl(window.location, r.ip, r.grant) : null);
      setGrantTtl(r.expires_in || DEFAULT_CODE_TTL_S);
    } catch {
      setQrError(t('pairPhone.lan.detectFailed'));
      setQrUrl(null);
    } finally {
      setQrLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    fetchGrant();
  }, [fetchGrant]);

  // A fresh QR shortly before this one's grant expires.
  useEffect(() => {
    if (!qrUrl) return;
    const id = setTimeout(fetchGrant, Math.max(5, grantTtl - 5) * 1000);
    return () => clearTimeout(id);
  }, [qrUrl, grantTtl, fetchGrant]);

  // A phone paired (the grant is used up) or was removed.
  useEffect(() => {
    on('pairing.changed', fetchGrant);
    return () => off('pairing.changed', fetchGrant);
  }, [on, off, fetchGrant]);

  return (
    <div className="surface-float-static overflow-hidden" data-testid="pair-card" data-view="wifi">
      {qrLoading && !qrUrl ? (
        <div className="p-6 flex items-center justify-center gap-3">
          <RefreshCw size={16} className="w-4 h-4 text-secondary animate-spin" />
          <span className="text-body text-secondary">{t('pairPhone.lan.detecting')}</span>
        </div>
      ) : qrUrl ? (
        <QrPanel
          url={qrUrl}
          steps={[t('pairPhone.lan.step1'), t('pairPhone.lan.step2'), t('pairPhone.lan.step3')]}
          footer={
            <>
              <LocalNetworkLine />
              <button
                onClick={fetchGrant}
                className="ml-auto flex shrink-0 items-center gap-1.5 text-caption text-accent hover:text-accent/80 transition-colors"
              >
                <RefreshCw size={12} className="w-3 h-3" />
                {t('pairPhone.refresh')}
              </button>
            </>
          }
        />
      ) : (
        <NoLan error={qrError} onRetry={fetchGrant} />
      )}
    </div>
  );
}

/** On a paired phone: move over to the any-network address, and notifications. */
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
            <Globe size={16} className="w-4 h-4 text-secondary shrink-0" />
            <span className="text-body text-primary min-w-0 flex-1">{t('phone.move.title')}</span>
            <button
              type="button"
              data-testid="phone-move"
              onClick={move}
              disabled={moving}
              className="shrink-0 inline-flex items-center gap-1.5 bg-accent text-white text-caption font-medium rounded-lg px-3 py-1.5 hover:bg-accent/90 disabled:opacity-60 min-h-[36px]"
            >
              {moving && <RefreshCw size={12} className="w-3 h-3 animate-spin" />}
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
