// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The Welcome page's folding and its Start gate (batch 1123), kept pure so
 * the rules can be tested without a DOM.
 *
 * Three bands: Agents, Projects (it never folds), the Orbital Agent. Folded,
 * a band is one line that says its value.
 *
 *  - Starting to work in the Orbital band (focusing the key field, picking a
 *    tile) folds Agents. A passing key never folds the Orbital band.
 *  - A band folded by hand stays folded until it is opened by hand. Opening
 *    a band by hand ends the focus that pushed it aside.
 *  - With nothing ready (no signed-in agent, the Orbital Agent not
 *    connected) the bands that hold the way in never fold by themselves.
 */

export type FoldBand = 'agents' | 'orb';
export type Focus = null | 'orb';

export interface FoldState {
  /** Folded by hand. */
  col: Record<FoldBand, boolean>;
  focus: Focus;
}

export interface FoldInputs {
  /** Agents installed AND signed in. */
  ready: number;
  /** The Orbital Agent passed its test or signed in. */
  connected: boolean;
}

export const INITIAL_FOLD: FoldState = { col: { agents: false, orb: false }, focus: null };

/** Nothing can work yet: these bands hold the way in. */
export function isLocked(band: FoldBand, inp: FoldInputs): boolean {
  return inp.ready === 0 && !inp.connected && (band === 'agents' || band === 'orb');
}

export function isFolded(band: FoldBand, s: FoldState, inp: FoldInputs): boolean {
  if (s.col[band]) return true;
  if (isLocked(band, inp)) return false;
  return band === 'agents' && s.focus === 'orb';
}

/** A band header was clicked. */
export function toggleBand(s: FoldState, band: FoldBand, inp: FoldInputs): FoldState {
  if (!isFolded(band, s, inp)) {
    return {
      ...s,
      col: { ...s.col, [band]: true },
      focus: band === 'orb' && s.focus === 'orb' ? null : s.focus,
    };
  }
  // Opened by hand: it stays open, and the focus that pushed it aside ends.
  return { col: { ...s.col, [band]: false }, focus: band === 'orb' ? s.focus : null };
}

/** The user started working in the Orbital band (key field, a tile). */
export function engageOrb(s: FoldState): FoldState {
  return s.focus === null ? { ...s, focus: 'orb' } : s;
}

/**
 * The Start gate: at least one agent installed AND signed in, or the Orbital
 * Agent connected (a passing key or a sign-in). A signed-out agent does not
 * count: it could not answer the first message.
 */
export function canStart(inp: Pick<FoldInputs, 'ready' | 'connected'>): boolean {
  return inp.ready > 0 || inp.connected;
}
