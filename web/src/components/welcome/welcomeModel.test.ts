// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from 'vitest';
import type { SubAgentListEntry } from '../../hooks/useSubAgentList';
import { NO_CHOICES, folderKey, withTickChange, type ImportableResponse, type ImportCandidate } from '../../utils/onboarding';
import { agentStateOf, importCount, importRequestOf, readyAgentCount, rowGroup, welcomeRows } from './welcomeModel';

const agent = (over: Partial<SubAgentListEntry>): SubAgentListEntry => ({
  slug: 'claude-code', name: 'Claude Code', installed: true, credentials_configured: true, ...over,
});

describe('agent state', () => {
  it('ready = installed and signed in; signed out has a login; key-only says key', () => {
    expect(agentStateOf(agent({}))).toBe('ready');
    expect(agentStateOf(agent({ auth_expired: true }))).toBe('out');
    expect(agentStateOf(agent({ credentials_configured: false }))).toBe('out');
    expect(agentStateOf(agent({ credentials_configured: false, supports_login: false }))).toBe('key');
  });

  it('signed out of an account Orbital cannot sign in to names that, not a missing key', () => {
    const e = { supports_login: false, ready: false };
    expect(agentStateOf(agent({ ...e, credentials_configured: false, not_ready: { reason: 'signed_out' } }))).toBe('off');
    expect(agentStateOf(agent({ ...e, auth_expired: true, not_ready: { reason: 'auth_expired' } }))).toBe('off');
    expect(agentStateOf(agent({ ...e, credentials_configured: false, not_ready: { reason: 'key_missing' } }))).toBe('key');
  });

  it("the daemon's ready wins: signed in but blocked is off, not ready", () => {
    expect(agentStateOf(agent({ ready: false }))).toBe('off');
    expect(agentStateOf(agent({ ready: true }))).toBe('ready');
    expect(readyAgentCount([agent({ ready: false }), agent({ slug: 'codex', ready: true })])).toBe(1);
  });

  it('a signed-out or not-installed agent does not count as ready', () => {
    expect(readyAgentCount(null)).toBe(0);
    expect(readyAgentCount([
      agent({}),
      agent({ slug: 'codex', auth_expired: true }),
      agent({ slug: 'pi', installed: false }),
      agent({ slug: 'kimi', credentials_configured: false }),
    ])).toBe(1);
  });
});

const DATA: ImportableResponse = {
  status: 'ready',
  candidates: [
    { source: 'claude-code', name: 'a', path: '/a', session_count: 5, last_activity: null, by_agent: { 'claude-code': 5, codex: 1 } },
    { source: 'codex', name: 'b', path: '/b', session_count: 9, last_activity: null },
    { source: 'claude-code', name: 'm', path: '/m', session_count: 1, last_activity: null, minor: true },
    { source: 'claude-code', name: 'done', path: '/d', session_count: 3, last_activity: null, already_imported: true },
    { source: 'obsidian', name: 'v', path: '/v', session_count: 0, last_activity: null },
  ],
  groups: [
    { id: 'g1', session_count: 2, last_activity: null, by_agent: { codex: 2 }, reasons: [], suggested_folder: '/g1', members: [] },
    { id: 'g2', session_count: 2, last_activity: null, by_agent: {}, reasons: [], suggested_folder: null, members: [] },
  ],
};

describe('what the page shows is what it imports', () => {
  it('no groups, no vaults, no repos found on disk, even when they come preticked', () => {
    const raw: ImportableResponse = {
      ...DATA,
      candidates: [...DATA.candidates, { source: 'git', name: 'r', path: '/r', session_count: 0, last_activity: null, preticked: true }],
      groups: DATA.groups!.map((g) => ({ ...g, preticked: true })),
    };
    // The bug: a preticked group with a folder went in unseen.
    expect(importRequestOf(raw, NO_CHOICES).groups).toEqual([{ id: 'g1', workspace: '/g1' }]);
    const shown = welcomeRows(raw);
    expect(importRequestOf(shown, NO_CHOICES)).toEqual({ folders: ['/a', '/b'], groups: [] });
    expect(importCount(shown, NO_CHOICES)).toBe(2);
    expect(welcomeRows(null)).toBeNull();
    expect(importCount(null, NO_CHOICES)).toBe(0);
  });

  it('a row that arrives after the user chose is not imported behind their back', () => {
    const c = withTickChange(NO_CHOICES, DATA, folderKey('/a'), false);
    const later: ImportableResponse = {
      ...DATA,
      candidates: [...DATA.candidates, { source: 'codex', name: 'late', path: '/late', session_count: 4, last_activity: null, preticked: true }],
    };
    expect(importRequestOf(welcomeRows(later), c)).toEqual({ folders: ['/b'], groups: [] });
  });
});

describe('the heading a row sits under', () => {
  const row = (over: Partial<ImportCandidate>): ImportCandidate => ({
    source: 'claude-code', name: 'x', path: '/x', session_count: 5, last_activity: null, ...over,
  });
  it("is the daemon's group", () => {
    expect(rowGroup(row({ group: 'codex', preticked: false }))).toBe('codex');
    expect(rowGroup(row({ group: 'other', preticked: false }))).toBe('other');
  });
  it('is never "other" for a row that starts ticked', () => {
    expect(rowGroup(row({ preticked: true }))).toBe('claude-code');
    expect(rowGroup(row({ group: 'other', preticked: true }))).toBe('claude-code');
    // Older than preticked: a real folder starts ticked, a minor one does not.
    expect(rowGroup(row({}))).toBe('claude-code');
    expect(rowGroup(row({ minor: true }))).toBe('other');
    expect(rowGroup(row({ preticked: false }))).toBe('other');
  });
});
