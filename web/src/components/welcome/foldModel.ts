// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The Welcome page's folding and its Start gate (batch 1123), kept pure so
 * the rules can be tested without a DOM.
 *
 * Three bands: Agents, Projects, the Orbital Agent. Folded, a band is one
 * line that says its value.
 *
 *  - Agents starts folded when an agent is ready and there are projects to
 *    pick (agentsStart), so the projects have the page.
 *  - Projects starts open and folds only by hand: no rule here touches it, and
 *    it moves no other band.
 *  - Starting to work in the Orbital band (focusing the key field, picking a
 *    tile) folds Agents. A passing key never folds the Orbital band.
 *  - The hand wins: a band folded by hand stays folded until it is opened by
 *    hand, and one opened by hand is not folded again by any rule here.
 *  - With nothing ready (no signed-in agent, the Orbital Agent not
 *    connected) the bands that hold the way in never fold by themselves.
 */

export type FoldBand = 'agents' | 'projects' | 'orb';
export type Focus = null | 'orb';

export interface FoldState {
  /** Folded by hand. */
  col: Record<FoldBand, boolean>;
  /** Opened by hand. */
  opened?: Partial<Record<FoldBand, boolean>>;
  focus: Focus;
}

export interface FoldInputs {
  /** Agents installed AND signed in. */
  ready: number;
  /** The Orbital Agent passed its test or signed in. */
  connected: boolean;
  /** How the Agents band starts; absent reads as `open`. */
  agentsStart?: AgentsStart;
}

/** `wait`: the answer may still change; shown folded meanwhile, so the band
 *  can open once but never opens and then folds. */
export type AgentsStart = 'wait' | 'folded' | 'open';

/** Folded when an agent is ready and the scan found projects to pick. With no
 *  agent ready the tiles are the way in; with nothing found there is room.
 *  The page keeps the first answer that is not `wait`. */
export function agentsStart(i: { ready: number; checking: boolean; scanning: boolean; found: boolean }): AgentsStart {
  if (i.checking) return 'wait';
  if (i.ready === 0) return 'open';
  if (i.found) return 'folded';
  return i.scanning ? 'wait' : 'open';
}

export const INITIAL_FOLD: FoldState = { col: { agents: false, projects: false, orb: false }, focus: null };

/** Nothing can work yet: these bands hold the way in. */
export function isLocked(band: FoldBand, inp: FoldInputs): boolean {
  return inp.ready === 0 && !inp.connected && (band === 'agents' || band === 'orb');
}

export function isFolded(band: FoldBand, s: FoldState, inp: FoldInputs): boolean {
  if (s.col[band]) return true;
  if (s.opened?.[band]) return false;
  if (band === 'agents' && inp.agentsStart === 'wait') return true;
  if (isLocked(band, inp)) return false;
  return band === 'agents' && (s.focus === 'orb' || (inp.agentsStart === 'folded' && inp.ready > 0));
}

/** A band header was clicked. */
export function toggleBand(s: FoldState, band: FoldBand, inp: FoldInputs): FoldState {
  if (!isFolded(band, s, inp)) {
    return {
      ...s,
      col: { ...s.col, [band]: true },
      opened: { ...s.opened, [band]: false },
      focus: band === 'orb' && s.focus === 'orb' ? null : s.focus,
    };
  }
  // Opened by hand: it stays open. For Agents, the focus that pushed it aside ends.
  return { col: { ...s.col, [band]: false }, opened: { ...s.opened, [band]: true }, focus: band === 'agents' ? null : s.focus };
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
