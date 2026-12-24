// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * System notifications, page side. The desktop app shows them itself
 * (agent_os/desktop/notify.py), so its page shows none; a browser tab uses
 * the browser's own.
 */

function desktopAsk(): (() => Promise<void>) | undefined {
  const ask = window.pywebview?.api?.request_notifications;
  return typeof ask === 'function' ? ask : undefined;
}

/** The browser's Notification API; null in the desktop app (one banner, not
 *  two: WebView2 has the API) and where the page has none (WKWebView). */
export function pageNotifications(): typeof Notification | null {
  if (desktopAsk() || !('Notification' in window)) return null;
  return window.Notification;
}

/** The user sent a message: the desktop app lets macOS ask, once ever,
 *  whether Orbital may show notifications. A no-op anywhere else. */
export function askToNotify(): void {
  desktopAsk()?.().catch(() => {});
}
