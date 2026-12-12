// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Notifications on the phone (spec 211). The computer sends them itself, as
 * web push encrypted to this phone's keys; this module only hands it the
 * subscription.
 *
 * - The service worker (`/sw.js`) runs on the anywhere address only: it needs
 *   https, and the computer's own window must never get a caching worker.
 * - Permission is asked from a tap (iOS refuses otherwise). Once granted, each
 *   load re-sends the subscription, so a phone paired again after Remove (a
 *   new device id) is subscribed again without asking.
 * - An iPhone gets push only from a Home Screen icon, so in Safari it is
 *   offered "Add to Home Screen" first.
 */

import { api } from '../config';

declare global {
  interface Window {
    __ORBITAL_ANYWHERE__?: boolean;
  }
  interface Navigator {
    standalone?: boolean;
  }
}

/** The page came through the anywhere address (https, through the relay). */
export const isAnywherePage: boolean =
  typeof window !== 'undefined' && window.__ORBITAL_ANYWHERE__ === true;

export interface NavigatorLike {
  userAgent: string;
  maxTouchPoints?: number;
  standalone?: boolean;
}

export function isIPhone(nav: NavigatorLike): boolean {
  if (/iPhone|iPad|iPod/.test(nav.userAgent)) return true;
  // iPadOS reports a Mac; a touch screen gives it away.
  return /Macintosh/.test(nav.userAgent) && (nav.maxTouchPoints ?? 0) > 1;
}

export function isStandalone(win: Window = window): boolean {
  try {
    if (win.matchMedia?.('(display-mode: standalone)').matches) return true;
  } catch {
    // no matchMedia
  }
  return win.navigator?.standalone === true;
}

export function pushCapable(win: Window = window): boolean {
  return (
    !!win.isSecureContext &&
    'serviceWorker' in win.navigator &&
    'PushManager' in win &&
    'Notification' in win
  );
}

export type PhoneOffer = 'move' | 'home-screen' | 'notifications' | null;

export interface OfferInput {
  remote: boolean;
  anywherePage: boolean;
  iPhone: boolean;
  standalone: boolean;
  pushCapable: boolean;
  permission: NotificationPermission | 'unsupported';
  /** This phone is paired on Wi-Fi and the computer's switch is on. */
  canMove: boolean;
  dismissed: ReadonlySet<string>;
}

/** The one thing to offer a phone right now, or nothing. */
export function phoneOffer(o: OfferInput): PhoneOffer {
  if (!o.remote) return null;
  if (o.canMove && !o.dismissed.has('move')) return 'move';
  if (o.anywherePage && o.iPhone && !o.standalone) {
    return o.dismissed.has('home-screen') ? null : 'home-screen';
  }
  if (o.pushCapable && o.permission === 'default' && !o.dismissed.has('notifications')) {
    return 'notifications';
  }
  return null;
}

const DISMISSED_KEY = 'orbital.phoneOffers.dismissed';

export function readDismissed(): Set<string> {
  try {
    const raw = localStorage.getItem(DISMISSED_KEY);
    const list = raw ? JSON.parse(raw) : [];
    return new Set(Array.isArray(list) ? list.filter((x) => typeof x === 'string') : []);
  } catch {
    return new Set();
  }
}

export function dismissOffer(offer: Exclude<PhoneOffer, null>): Set<string> {
  const next = readDismissed();
  next.add(offer);
  try {
    localStorage.setItem(DISMISSED_KEY, JSON.stringify([...next]));
  } catch {
    // private mode: dismissed for this load only
  }
  return next;
}

export function notificationPermission(): NotificationPermission | 'unsupported' {
  if (typeof Notification === 'undefined') return 'unsupported';
  return Notification.permission;
}

export function urlBase64ToBytes(b64u: string): Uint8Array<ArrayBuffer> {
  const pad = '='.repeat((4 - (b64u.length % 4)) % 4);
  const raw = atob((b64u + pad).replace(/-/g, '+').replace(/_/g, '/'));
  const out = new Uint8Array(new ArrayBuffer(raw.length));
  for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i);
  return out;
}

function sameKey(a: ArrayBuffer | null | undefined, b: Uint8Array): boolean {
  if (!a) return false;
  const x = new Uint8Array(a);
  if (x.length !== b.length) return false;
  for (let i = 0; i < x.length; i++) if (x[i] !== b[i]) return false;
  return true;
}

/** Register the service worker (anywhere address only). */
export async function registerServiceWorker(): Promise<ServiceWorkerRegistration | null> {
  if (!isAnywherePage || !('serviceWorker' in navigator)) return null;
  try {
    return await navigator.serviceWorker.register('/sw.js');
  } catch (err) {
    console.warn('[push] service worker registration failed:', err);
    return null;
  }
}

/**
 * Make sure the computer holds this phone's current subscription. Needs the
 * permission already granted. True when the computer has it.
 */
export async function syncSubscription(): Promise<boolean> {
  if (!pushCapable() || notificationPermission() !== 'granted') return false;
  try {
    const reg = (await navigator.serviceWorker.getRegistration()) ?? (await registerServiceWorker());
    if (!reg) return false;
    const { vapid_key } = await api<{ vapid_key: string }>('/api/v2/phone-push');
    const key = urlBase64ToBytes(vapid_key);
    let sub = await reg.pushManager.getSubscription();
    if (sub && !sameKey(sub.options?.applicationServerKey, key)) {
      // Made for another key (the computer's key file was replaced).
      await sub.unsubscribe();
      sub = null;
    }
    if (!sub) {
      sub = await reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: key });
    }
    await api('/api/v2/phone-push/subscription', {
      method: 'PUT',
      body: JSON.stringify(sub.toJSON()),
    });
    return true;
  } catch (err) {
    console.warn('[push] subscription failed:', err);
    return false;
  }
}

/**
 * From a tap: ask for permission (first, so iOS still counts it as the
 * user's gesture), then subscribe.
 */
export async function enableNotifications(): Promise<'on' | 'blocked' | 'failed'> {
  if (!pushCapable()) return 'failed';
  let perm: NotificationPermission;
  try {
    perm = await Notification.requestPermission();
  } catch {
    return 'failed';
  }
  if (perm === 'denied') return 'blocked';
  if (perm !== 'granted') return 'failed';
  return (await syncSubscription()) ? 'on' : 'failed';
}

/** Where a notification tap lands: `?project=<id>[&session=<id>]`. */
export function readNotificationTarget(search: string): { projectId: string; sessionId?: string } | null {
  const params = new URLSearchParams(search);
  const projectId = params.get('project');
  if (!projectId) return null;
  const sessionId = params.get('session') || undefined;
  return { projectId, sessionId };
}

export function withoutNotificationTarget(href: string): string {
  const url = new URL(href);
  url.searchParams.delete('project');
  url.searchParams.delete('session');
  return url.pathname + (url.search === '?' ? '' : url.search) + url.hash;
}
