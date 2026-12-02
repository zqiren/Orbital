// SPDX-License-Identifier: GPL-3.0-or-later
//
// What the two pictures share: an agent's mark as HTML for their tooltips and
// the file card, and when Esc is theirs.

import type { AgentMark } from './host.ts';

export const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]!));

export function markHtml(m: AgentMark): string {
  return m.src
    ? `<span class="cx-mark${m.tile ? ' cx-tile' : ''}"><img alt="" src="${esc(m.src)}"></span>`
    : `<span class="cx-mark" style="background:${esc(m.color)};color:#fff">${esc(m.letter.slice(0, 1))}</span>`;
}

/** The tree's slow turn at rest, in frames a second: while someone is looking at it (the window in use and the pointer
 *  over the picture), and while nobody is (the pointer elsewhere, or another window in front). Hidden: none at all. */
export const TURN_FPS = 24;
export const REST_FPS = 5;

/** How long the tree waits between two frames of its slow turn at rest (ms). `watched`: the window has the focus and the
 *  pointer is over the picture (a touch screen has no pointer to be over it: the focus alone). The turn goes on at the
 *  same speed either way, only drawn less often. */
export function turnWait(watched: boolean): number {
  return 1000 / (watched ? TURN_FPS : REST_FPS);
}

/** Esc is the picture's when nothing else holds it: no field with text in it. */
export function escapeIsFree(e: KeyboardEvent): boolean {
  if (e.key !== 'Escape' || e.defaultPrevented || e.isComposing) return false;
  const el = e.target as HTMLElement | null;
  if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT')) return !(el as HTMLInputElement).value;
  return !(el && el.isContentEditable && el.textContent);
}
