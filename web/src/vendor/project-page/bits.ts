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

/** Esc is the picture's when nothing else holds it: no field with text in it. */
export function escapeIsFree(e: KeyboardEvent): boolean {
  if (e.key !== 'Escape' || e.defaultPrevented || e.isComposing) return false;
  const el = e.target as HTMLElement | null;
  if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT')) return !(el as HTMLInputElement).value;
  return !(el && el.isContentEditable && el.textContent);
}
