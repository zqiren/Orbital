// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The panel keys and the project search key (2026-12-19):
 *
 *  - ⌘B / Ctrl+B          the project list (a project's edge strip pin)
 *  - ⌘⇧B / Ctrl+Shift+B   the session column
 *  - ⌘. / Ctrl+.          the right panel
 *  - ⌘K / Ctrl+K          the project search
 *
 * ⌘ on a Mac and Ctrl elsewhere, never both: in a Mac text field Ctrl+B moves
 * the caret back a character, so it must stay the text field's. Not with
 * Alt or a Shift the key does not name, not while an input method is
 * composing, not when another handler already took the key, and not inside
 * the live browser view (it forwards keys to the agent's page), the same
 * rules ⌘0 / ⌘N follow.
 *
 * Whoever owns a panel registers its toggle while it is on screen
 * (`useAppShortcut`), so a key does nothing on a page without that panel.
 * One window listener serves them all; the newest registration wins. A
 * matched key always takes the default (the browser's ⌘⇧B bookmarks bar,
 * ⌘. stop), on a page that has the panel or not.
 */
import { useEffect, useRef } from 'react';
import { clientOS, type ClientOS } from '../utils/clientPlatform';

export type AppShortcut = 'projects' | 'sessions' | 'panel' | 'search';

const KEYS: Record<AppShortcut, { key: string; shift: boolean }> = {
  projects: { key: 'b', shift: false },
  sessions: { key: 'b', shift: true },
  panel: { key: '.', shift: false },
  search: { key: 'k', shift: false },
};

const ORDER: AppShortcut[] = ['projects', 'sessions', 'panel', 'search'];

function keyOf(e: KeyboardEvent): string {
  const k = (e.key || '').toLowerCase();
  // A letter on a non-Latin layout: the physical key names it.
  if (k.length === 1 && /[a-z.]/.test(k)) return k;
  if (e.code === 'KeyB') return 'b';
  if (e.code === 'KeyK') return 'k';
  if (e.code === 'Period' && !e.shiftKey) return '.';
  return k;
}

/** Which app shortcut this keydown is, if any. */
export function matchAppShortcut(e: KeyboardEvent, os: ClientOS = clientOS()): AppShortcut | null {
  if (e.isComposing || e.keyCode === 229 || e.altKey) return null;
  const mod = os === 'mac' ? e.metaKey && !e.ctrlKey : e.ctrlKey && !e.metaKey;
  if (!mod) return null;
  const key = keyOf(e);
  for (const which of ORDER) {
    const spec = KEYS[which];
    if (spec.key === key && spec.shift === e.shiftKey) return which;
  }
  return null;
}

/** The key as the platform writes it: ⌘B, else Ctrl+B. */
export function appShortcutLabel(which: AppShortcut, os: ClientOS = clientOS()): string {
  const { key, shift } = KEYS[which];
  const k = key.toUpperCase();
  if (os === 'mac') return `⌘${shift ? '⇧' : ''}${k}`;
  return `Ctrl+${shift ? 'Shift+' : ''}${k}`;
}

/** The `aria-keyshortcuts` value: Meta+B, else Control+B. */
export function appShortcutAria(which: AppShortcut, os: ClientOS = clientOS()): string {
  const { key, shift } = KEYS[which];
  return `${os === 'mac' ? 'Meta' : 'Control'}+${shift ? 'Shift+' : ''}${key.toUpperCase()}`;
}

const handlers: Record<AppShortcut, Array<{ current: () => void }>> = {
  projects: [],
  sessions: [],
  panel: [],
  search: [],
};
let registered = 0;

function onKeyDown(e: KeyboardEvent): void {
  if (e.defaultPrevented) return;
  const which = matchAppShortcut(e);
  if (!which) return;
  const target = e.target as Element | null;
  if (target && typeof target.closest === 'function' && target.closest('[data-browser-live]')) return;
  e.preventDefault();
  const stack = handlers[which];
  stack[stack.length - 1]?.current();
}

/**
 * Register `run` for `which` while mounted. `undefined` registers nothing
 * (the panel is not on screen here, or this is the phone).
 */
export function useAppShortcut(which: AppShortcut, run: (() => void) | undefined): void {
  const ref = useRef(run);
  ref.current = run;
  const on = run !== undefined;
  useEffect(() => {
    if (!on) return;
    const entry = { current: () => ref.current?.() };
    handlers[which].push(entry);
    if (registered++ === 0) window.addEventListener('keydown', onKeyDown);
    return () => {
      const stack = handlers[which];
      const i = stack.lastIndexOf(entry);
      if (i >= 0) stack.splice(i, 1);
      if (--registered === 0) window.removeEventListener('keydown', onKeyDown);
    };
  }, [which, on]);
}
