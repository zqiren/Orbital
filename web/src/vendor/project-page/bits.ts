// SPDX-License-Identifier: GPL-3.0-or-later
//
// What the two pictures share: an agent's mark as HTML for their tooltips and
// the file card, and when Esc is theirs; when the window is in front (both
// pictures' turn at rest stops behind another window); and the rule of the
// tree's turn at rest (pure, so the tests can hold it).

import type { AgentMark } from './host.ts';

export const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]!));

export function markHtml(m: AgentMark): string {
  return m.src
    ? `<span class="cx-mark${m.tile ? ' cx-tile' : ''}"><img alt="" src="${esc(m.src)}"></span>`
    : `<span class="cx-mark" style="background:${esc(m.color)};color:#fff">${esc(m.letter.slice(0, 1))}</span>`;
}

/** The window is the one in front (it has the focus): its last focus or blur event said so, or `document.hasFocus()` does
 *  (undefined: nothing to ask, in front). Either is enough, so a focus that moved into a frame of the page, or an event the
 *  page missed, never stops a picture. Both pictures read it (watchFront): the tree's turn at rest and the orbit's. */
export function inFront(lastEvent: boolean, hasFocus: boolean | undefined): boolean {
  return lastEvent || hasFocus !== false;
}

const docHasFocus = () => (typeof document !== 'undefined' && typeof document.hasFocus === 'function' ? document.hasFocus() : undefined);

/** Follow the window's focus for a picture: `front()` is inFront now; `onFront` runs when the window comes back in front
 *  (its focus event). `dispose` removes the listeners. */
export function watchFront(onFront: () => void): { front: () => boolean; dispose: () => void } {
  let last = inFront(false, docHasFocus());
  const f = () => { last = true; onFront(); }, b = () => { last = false; };
  window.addEventListener('focus', f); window.addEventListener('blur', b);
  return {
    front: () => inFront(last, docHasFocus()),
    dispose: () => { window.removeEventListener('focus', f); window.removeEventListener('blur', b); },
  };
}

/** The tree's slow turn at rest is drawn at TURN_FPS frames a second, or not at all (see turnWanted). */
export const TURN_FPS = 24;
/** How long the turn takes to slow to a stop, or to pick up again (s). */
export const TURN_EASE_S = 0.5;

/** What the turn at rest depends on. */
export interface TurnSees {
  /** the window is the one in front (it has the focus) */
  focused: boolean;
  /** the page is shown and the picture is on screen */
  shown: boolean;
  /** the pointer is over the picture */
  over: boolean;
  /** the device's pointer hovers (false: a touch screen, where nothing is ever over the picture) */
  canHover: boolean;
}

/** The tree turns at rest while its window is in front and the picture shown, and the pointer is not over it: under the
 *  pointer it stands still, so its leaves are easy to point at. Another window in front, or the page hidden: it stands
 *  still and costs nothing. A touch screen has no pointer over it: the focus alone. */
export function turnWanted(s: TurnSees): boolean {
  return s.focused && s.shown && !(s.over && s.canHover);
}

/** The turn's phase one frame (`dt` s) on: 0 standing still, 1 turning; it moves at an even pace toward 1 while the turn
 *  is wanted and toward 0 while not, the whole way in TURN_EASE_S. A change of mind on the way goes back from where it is. */
export function turnPhase(p: number, wanted: boolean, dt: number): number {
  const step = Math.max(0, dt) / TURN_EASE_S;
  return wanted ? Math.min(1, p + step) : Math.max(0, p - step);
}

/** The share of the full turning speed at a phase: eased in and out, so the speed never jumps (and the angle goes on from
 *  where it stood). */
export function turnSpeed(p: number): number {
  const x = Math.min(1, Math.max(0, p));
  return x * x * (3 - 2 * x);
}

/** Whether the loop draws another frame of the turn at rest: while it turns, slows down or picks up. Standing still, no
 *  frame and no timer at all: the pointer leaving, the focus or the page coming back starts it again. */
export function turnDrawn(p: number, wanted: boolean): boolean {
  return wanted || p > 0;
}

/** Esc is the picture's when nothing else holds it: no field with text in it. */
export function escapeIsFree(e: KeyboardEvent): boolean {
  if (e.key !== 'Escape' || e.defaultPrevented || e.isComposing) return false;
  const el = e.target as HTMLElement | null;
  if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT')) return !(el as HTMLInputElement).value;
  return !(el && el.isContentEditable && el.textContent);
}
