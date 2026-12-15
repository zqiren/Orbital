// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { clientOS, type ClientOS } from '../utils/clientPlatform';

/**
 * Whether this page can record at all. Browsers offer the microphone only on
 * a secure page: the desktop app (loopback), localhost and the https
 * anywhere address can; a phone on plain-http Wi-Fi cannot, and neither can
 * a web view that does not expose `getUserMedia`. Where it cannot, the mic is
 * not shown.
 */
export function canRecord(
  win: { isSecureContext?: boolean } = typeof window === 'undefined' ? {} : window,
  nav: { mediaDevices?: { getUserMedia?: unknown } } = typeof navigator === 'undefined' ? {} : navigator,
): boolean {
  return win.isSecureContext === true && typeof nav.mediaDevices?.getUserMedia === 'function';
}

/**
 * ⌘⇧Space on a Mac, Ctrl+Shift+Space elsewhere: no system, browser or app
 * binding (input-source switching is Ctrl+Space / Ctrl+⌥+Space on macOS,
 * Ctrl+Space and Shift+Space in Windows Chinese input methods). Never while
 * an input method is composing.
 */
export function isDictationShortcut(e: KeyboardEvent, os: ClientOS = clientOS()): boolean {
  if (e.isComposing || e.code !== 'Space' || !e.shiftKey || e.altKey) return false;
  return os === 'mac' ? e.metaKey && !e.ctrlKey : e.ctrlKey && !e.metaKey;
}

function touchOnly(): boolean {
  try {
    return typeof window !== 'undefined' && !!window.matchMedia
      && window.matchMedia('(hover: none) and (pointer: coarse)').matches;
  } catch {
    return false;
  }
}

/** The shortcut as shown in the mic's name; null on a touch-only device. */
export function shortcutLabel(os: ClientOS = clientOS(), touch: boolean = touchOnly()): string | null {
  if (touch) return null;
  return os === 'mac' ? '⌘⇧Space' : 'Ctrl+Shift+Space';
}
