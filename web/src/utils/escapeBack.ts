// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * When Esc may take the user back from a page (project settings back to the
 * project's context page or chat, 2026-11-29). Copied from the abandoned
 * merged-sidebar branch's utils/returnSlot.ts (feat/1129-merged-sidebar),
 * the part this build needs.
 */

function defaultVisible(el: Element): boolean {
  // A closed drawer stays mounted off-screen, hidden from assistive tech
  // (aria-hidden / inert): it is not open, so it does not take the Esc.
  if (el.closest('[aria-hidden="true"], [inert]')) return false;
  return el.getClientRects().length > 0;
}

/**
 * Esc goes back only when nothing else wants it: not already handled, not
 * mid-IME, no open menu / dialog / listbox (Esc closes that first), and not
 * while the focus is in a field holding text.
 */
export function shouldGoBackOnEscape(
  e: KeyboardEvent,
  doc: Document = document,
  isVisible: (el: Element) => boolean = defaultVisible,
): boolean {
  if (e.key !== 'Escape' || e.defaultPrevented || e.isComposing) return false;
  const popups = doc.querySelectorAll('[role="dialog"], [role="menu"], [role="listbox"], [aria-modal="true"]');
  for (const el of popups) if (isVisible(el)) return false;
  const active = doc.activeElement as HTMLElement | null;
  if (active && (active.tagName === 'INPUT' || active.tagName === 'TEXTAREA' || active.isContentEditable)) {
    const text = active.tagName === 'INPUT' || active.tagName === 'TEXTAREA'
      ? (active as HTMLInputElement).value
      : active.textContent ?? '';
    if (text !== '') return false;
  }
  return true;
}
