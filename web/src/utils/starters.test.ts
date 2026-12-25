// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later
import { describe, expect, it } from 'vitest';
import { startersFor } from './starters';

const ready = (slug: string, extra = {}) => ({ slug, name: slug, installed: true, ready: true, ...extra });
const CLAUDE = { slug: 'claude-code', name: 'Claude Code' };
const CODEX = { slug: 'codex', name: 'Codex' };
const PI = { slug: 'pi', name: 'Pi' };
const all = { 'claude-code': ready('claude-code'), codex: ready('codex'), pi: ready('pi') };
const base = {
  place: 'home' as const, recipient: 'claude-code' as string | null, managerReady: false,
  agents: [PI, CLAUDE, CODEX], availability: all,
};
const third = (over = {}) => startersFor({ ...base, ...over })[2];

describe('startersFor', () => {
  it('three on the New session page: looking back, every agent, one agent asking another', () => {
    const review = { key: 'starter.review', agent: 'Codex' };
    expect(startersFor(base)).toEqual([{ key: 'starter.lastWeek' }, { key: 'starter.hi' }, review]);
  });

  it('Claude Code and Codex name each other; anyone else the first ready agent in the list', () => {
    expect(third({ recipient: 'codex' }).agent).toBe('Claude Code');
    expect(third({ recipient: 'pi' }).agent).toBe('Claude Code');
    expect(third({ recipient: null, managerReady: true }).agent).toBe('Pi');
    expect(third({ availability: { ...all, codex: ready('codex', { ready: false }) } }).agent).toBe('Pi');
  });

  it.each([
    ['no other agent is ready', { availability: { 'claude-code': ready('claude-code') } }],
    ['the other needs an update', { agents: [CLAUDE, CODEX], availability: { ...all, codex: ready('codex', { update_needed: true }) } }],
    ['the other is off in this project', { agents: [CLAUDE] }],
    ['the recipient cannot hand work on', { availability: { ...all, 'claude-code': ready('claude-code', { can_dispatch: false }) } }],
    ['Orbital without a model', { recipient: null }],
    ['nothing known yet', { availability: {} }],
  ])('still three when no agent can ask another: %s', (_why, over) => {
    expect(startersFor({ ...base, ...over }).map((s) => s.key)).toEqual(['starter.lastWeek', 'starter.hi', 'starter.here']);
  });

  it.each([
    ['project', ['starter.notes', 'starter.hi', 'starter.here']],
    ['files', ['starter.files', 'starter.hi', 'starter.lastWeek']],
    ['empty', ['starter.goals', 'starter.hi', 'starter.lastWeek']],
  ] as const)('a project (%s) offers what it can answer, whoever is ready', (place, keys) => {
    expect(startersFor({ ...base, place }).map((s) => s.key)).toEqual(keys);
    expect(startersFor({ ...base, place, availability: {} }).map((s) => s.key)).toEqual(keys);
  });
});
