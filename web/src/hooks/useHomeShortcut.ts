// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * App-wide shortcuts, one window-level keydown listener each: Meta or Ctrl
 * with the key, no Shift / Alt, not already handled, and not while focus is
 * inside the live browser view (`[data-browser-live]`), which forwards keys
 * to the agent's page.
 *
 *  - ⌘0 / Ctrl+0 (spec 154 §5.9): the Workbench.
 *  - ⌘N / Ctrl+N (2026-12-17): the New session page, as the compose icon.
 *    In a plain browser tab the browser may keep ⌘N for itself; in the
 *    desktop app the page receives it.
 */
import { useEffect, useRef } from 'react';

function useModShortcut(key: string, run: () => void): void {
  const ref = useRef(run);
  ref.current = run;
  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      if (e.defaultPrevented || e.shiftKey || e.altKey) return;
      if (!(e.metaKey || e.ctrlKey) || e.key.toLowerCase() !== key) return;
      const target = e.target as Element | null;
      if (target && typeof target.closest === 'function' && target.closest('[data-browser-live]')) return;
      e.preventDefault();
      ref.current();
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [key]);
}

export function useHomeShortcut(onHome: () => void): void {
  useModShortcut('0', onHome);
}

export function useNewSessionShortcut(onNew: () => void): void {
  useModShortcut('n', onNew);
}

function isMac(): boolean {
  const nav = typeof navigator !== 'undefined' ? navigator : undefined;
  const platform = (nav as { userAgentData?: { platform?: string } } | undefined)?.userAgentData?.platform
    ?? nav?.platform ?? '';
  return /mac|iphone|ipad/i.test(platform);
}

/** The New session shortcut as the platform names it: ⌘N, else Ctrl+N. */
export function newSessionShortcutLabel(): string {
  return isMac() ? '⌘N' : 'Ctrl+N';
}
