// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later
import { describe, expect, it } from 'vitest';
import { startersFor } from './starters';

const ready = (slug: string, extra = {}) => ({ slug, name: slug, installed: true, ready: true, ...extra });
const base = {
  place: 'home' as const, recipient: 'claude-code', managerReady: false, agents: ['claude-code', 'codex'],
  availability: { 'claude-code': ready('claude-code'), codex: ready('codex') },
};

describe('startersFor', () => {
  it('two ready agents: say hi, then last week', () => {
    expect(startersFor(base)).toEqual(['starter.hi', 'starter.lastWeek']);
  });

  it.each([
    ['one ready agent', { availability: { 'claude-code': ready('claude-code'), codex: ready('codex', { ready: false }) } }],
    ['the second needs an update', { availability: { 'claude-code': ready('claude-code'), codex: ready('codex', { update_needed: true }) } }],
    ['the second is off in this project', { agents: ['claude-code'] }],
    ['the recipient cannot hand work on', { availability: { 'claude-code': ready('claude-code', { can_dispatch: false }), codex: ready('codex') } }],
    ['Orbital without a model', { recipient: null }],
    ['nothing known yet', { availability: {} }],
  ])('no say hi: %s', (_why, over) => {
    expect(startersFor({ ...base, ...over })).toEqual(['starter.lastWeek']);
  });

  it('Orbital with a model can ask them', () => {
    expect(startersFor({ ...base, recipient: null, managerReady: true })[0]).toBe('starter.hi');
  });

  it('a project looks back only when it has conversations', () => {
    expect(startersFor({ ...base, place: 'project', hasHistory: true })).toEqual(['starter.hi', 'starter.here']);
    expect(startersFor({ ...base, place: 'project', hasHistory: false })).toEqual(['starter.hi']);
  });
});
