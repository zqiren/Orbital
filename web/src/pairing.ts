// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Phone pairing on Wi-Fi (spec 210): the pieces the boot gate, the API
 * helper and the sockets share.
 *
 * The computer's QR opens `<page>/#pair=<grant>`. The fragment never reaches
 * a server log; the page redeems it once and removes it from the address.
 * An in-app browser (WeChat and the like) would use the one-time grant up in
 * its own cookie jar and leave the real browser unpaired, so it is told to
 * open the page in the browser instead, with the grant still in the address.
 */

export const NOT_PAIRED_EVENT = 'orbital:not-paired';

/** WebSocket close code the daemon sends when the phone is removed. */
export const CLOSE_REMOVED = 4401;

const IN_APP_BROWSER =
  /MicroMessenger|WeChat|WeCom|wxwork|DingTalk|AlipayClient|Weibo|\bQQ\/|Lark|Feishu|aweme|Douyin|BytedanceWebview|NewsArticle|FBAN|FBAV|Instagram|Line\/|; wv\)/i;

export function isInAppBrowser(userAgent: string): boolean {
  return IN_APP_BROWSER.test(userAgent);
}

export function readPairGrant(hash: string): string | null {
  const m = /^#pair=([A-Za-z0-9_-]+)$/.exec(hash);
  return m ? m[1] : null;
}

export function withoutPairFragment(href: string): string {
  const i = href.indexOf('#');
  return i < 0 ? href : href.slice(0, i);
}

export function pairingUrl(
  page: { protocol: string; port: string },
  ip: string,
  grant: string,
): string {
  const port = page.port ? `:${page.port}` : '';
  return `${page.protocol}//${ip}${port}/#pair=${grant}`;
}

export function isNotPairedBody(status: number, body: string): boolean {
  if (status !== 401) return false;
  try {
    const parsed = JSON.parse(body);
    return parsed?.detail?.code === 'not_paired';
  } catch {
    return false;
  }
}

export function notifyNotPaired(): void {
  window.dispatchEvent(new Event(NOT_PAIRED_EVENT));
}
