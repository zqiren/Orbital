// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/** The one motion the Welcome bands fold and unfold with. */
export const GLIDE_MS = 180;
export const GLIDE_EASING = 'cubic-bezier(0.2, 0, 0, 1)';

export function reducedMotion(): boolean {
  try {
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  } catch {
    return false;
  }
}

/** Glides `el` from the height it had to the one it has now. For a band the
 *  card may squeeze (a scrolling list), where AutoHeight would pin the whole
 *  content's height. Nothing is left on the element afterwards. */
export function glideFrom(el: HTMLElement, from: number): void {
  if (typeof el.animate !== 'function' || reducedMotion()) return;
  for (const a of el.getAnimations()) a.cancel();
  const to = el.getBoundingClientRect().height;
  if (Math.abs(to - from) < 1) return;
  const held = { minHeight: '0px', flexShrink: '0', overflow: 'hidden' };
  el.animate([{ ...held, height: `${from}px` }, { ...held, height: `${to}px` }], { duration: GLIDE_MS, easing: GLIDE_EASING });
}
