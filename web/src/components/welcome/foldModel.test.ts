// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from 'vitest';
import {
  agentsStart, canStart, engageOrb, INITIAL_FOLD, isFolded, isLocked, toggleBand,
  type FoldInputs,
} from './foldModel';

const READY: FoldInputs = { ready: 2, connected: false };
const NOTHING: FoldInputs = { ready: 0, connected: false };

describe('Welcome folding', () => {
  it('starts with every band open', () => {
    expect(isFolded('agents', INITIAL_FOLD, READY)).toBe(false);
    expect(isFolded('orb', INITIAL_FOLD, READY)).toBe(false);
  });

  it('working in the Orbital band folds Agents, never the Orbital band', () => {
    const s = engageOrb(INITIAL_FOLD);
    expect(isFolded('agents', s, READY)).toBe(true);
    expect(isFolded('orb', s, READY)).toBe(false);
    // a passing key changes nothing about the Orbital band
    expect(isFolded('orb', s, { ...READY, connected: true })).toBe(false);
    // engaging again is a no-op
    expect(engageOrb(s)).toBe(s);
  });

  it('a band folded by hand stays folded through focus changes', () => {
    const s = toggleBand(INITIAL_FOLD, 'orb', READY);
    expect(isFolded('orb', s, READY)).toBe(true);
    expect(isFolded('orb', engageOrb(s), READY)).toBe(true);
  });

  it('opening a band by hand ends the focus that pushed it aside', () => {
    const working = engageOrb(INITIAL_FOLD);
    const opened = toggleBand(working, 'agents', READY);
    expect(isFolded('agents', opened, READY)).toBe(false);
    expect(opened.focus).toBe(null);
  });

  it('folding the Orbital band by hand ends its own focus', () => {
    const working = engageOrb(INITIAL_FOLD);
    const s = toggleBand(working, 'orb', READY);
    expect(s.focus).toBe(null);
    expect(isFolded('agents', s, READY)).toBe(false);
  });

  it('with nothing ready, the bands that hold the way in never fold by themselves', () => {
    expect(isLocked('agents', NOTHING)).toBe(true);
    expect(isLocked('orb', NOTHING)).toBe(true);
    const working = engageOrb(INITIAL_FOLD);
    expect(isFolded('agents', working, NOTHING)).toBe(false);
    expect(isFolded('orb', working, NOTHING)).toBe(false);
    // ...but the user can still fold one by hand
    expect(isFolded('agents', toggleBand(INITIAL_FOLD, 'agents', NOTHING), NOTHING)).toBe(true);
    // once the Orbital Agent connects, the rules apply again
    expect(isFolded('agents', working, { ...NOTHING, connected: true })).toBe(true);
  });
});

describe('the Agents band folds when there are projects to pick (2026-12-24)', () => {
  const at = (ready: number, found: boolean, over = {}) =>
    agentsStart({ ready, checking: false, scanning: false, found, ...over });

  it('folds only with a ready agent AND projects', () => {
    expect(at(1, true)).toBe('folded');
    expect(at(1, false)).toBe('open');
    expect(at(0, true)).toBe('open');
    expect(at(0, false)).toBe('open');
  });

  it('waits while the answer may still change, folded, so it never opens and then folds', () => {
    expect(at(0, true, { checking: true })).toBe('wait');
    expect(at(1, false, { scanning: true })).toBe('wait');
    // Known already: rows arrive before the scan ends; no agent is no agent.
    expect(at(1, true, { scanning: true })).toBe('folded');
    expect(at(0, false, { scanning: true })).toBe('open');
    expect(isFolded('agents', INITIAL_FOLD, { ...NOTHING, agentsStart: 'wait' })).toBe(true);
  });

  it('opened by hand it stays open; folded by hand it stays folded', () => {
    const inp: FoldInputs = { ...READY, agentsStart: 'folded' };
    expect(isFolded('agents', INITIAL_FOLD, inp)).toBe(true);
    const opened = toggleBand(INITIAL_FOLD, 'agents', inp);
    expect(isFolded('agents', opened, inp)).toBe(false);
    // Working in the Orbital band does not take it away again.
    expect(isFolded('agents', engageOrb(opened), inp)).toBe(false);
    expect(isFolded('agents', toggleBand(opened, 'agents', inp), inp)).toBe(true);
    // Opened while the answer was pending: the answer does not fold it.
    const early = toggleBand(INITIAL_FOLD, 'agents', { ...NOTHING, agentsStart: 'wait' });
    expect(isFolded('agents', early, inp)).toBe(false);
  });

  it('opens when the last ready agent is gone: the tiles are the way in', () => {
    expect(isFolded('agents', INITIAL_FOLD, { ...NOTHING, agentsStart: 'folded' })).toBe(false);
    expect(isFolded('agents', INITIAL_FOLD, { ready: 0, connected: true, agentsStart: 'folded' })).toBe(false);
  });
});

describe('the Projects band folds by hand only', () => {
  const states: FoldInputs[] = [
    READY, NOTHING, { ...READY, connected: true },
    { ...READY, agentsStart: 'wait' }, { ...READY, agentsStart: 'folded' }, { ...NOTHING, agentsStart: 'open' },
  ];

  it('starts open, and no rule folds it', () => {
    for (const inp of states) {
      expect(isFolded('projects', INITIAL_FOLD, inp)).toBe(false);
      expect(isFolded('projects', engageOrb(INITIAL_FOLD), inp)).toBe(false);
      expect(isFolded('projects', toggleBand(INITIAL_FOLD, 'agents', inp), inp)).toBe(false);
    }
  });

  it('folded by hand it stays folded until opened by hand', () => {
    let s = toggleBand(INITIAL_FOLD, 'projects', READY);
    for (const inp of states) expect(isFolded('projects', s, inp)).toBe(true);
    s = toggleBand(toggleBand(engageOrb(s), 'agents', READY), 'orb', READY);
    s = toggleBand(toggleBand(s, 'agents', READY), 'orb', READY);
    for (const inp of states) expect(isFolded('projects', s, inp)).toBe(true);
    s = toggleBand(s, 'projects', READY);
    for (const inp of states) expect(isFolded('projects', s, inp)).toBe(false);
  });

  it('folding or opening it never moves another band', () => {
    for (const start of [INITIAL_FOLD, engageOrb(INITIAL_FOLD)]) {
      for (const inp of states) {
        const folded = toggleBand(start, 'projects', inp);
        const opened = toggleBand(folded, 'projects', inp);
        for (const band of ['agents', 'orb'] as const) {
          expect(isFolded(band, folded, inp)).toBe(isFolded(band, start, inp));
          expect(isFolded(band, opened, inp)).toBe(isFolded(band, start, inp));
        }
      }
    }
  });
});

describe('Start gate', () => {
  it('needs a ready agent or a connected Orbital Agent', () => {
    expect(canStart({ ready: 0, connected: false })).toBe(false);
    expect(canStart({ ready: 1, connected: false })).toBe(true);
    expect(canStart({ ready: 0, connected: true })).toBe(true);
  });
});
