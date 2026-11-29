// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from 'vitest';
import {
  edgeFade, fmtTok, isBlank, memorySize, sessionAgents, shortDay, sortedArtifacts, sortedSessions, treeInput,
  type MemoryFile, type ProjectContext,
} from './contextModel';

function file(over: Partial<MemoryFile> = {}): MemoryFile {
  return {
    key: 'decisions', path: 'orbital/DECISIONS.md', exists: true, tokens: 0, loads: 0,
    budget: { soft: 7000, hard: 9000 }, budget_tokens: 0, over_soft: false, entries: [],
    writers: [], you: false, last: null, count: 0, ...over,
  };
}

function ctx(over: Partial<ProjectContext> = {}): ProjectContext {
  return {
    project: { id: 'p1', name: 'P', workspace: '/w', exists: true },
    sessions: [], artifacts: [], by_agent: {}, tokens: null,
    memory: { exists: false, loads: 0, files: [file({ key: 'goals', budget: null, exists: false, count: null })] },
    learnings: 0, now: '2026-11-29T10:00:00Z', ...over,
  };
}

describe('contextModel', () => {
  it('fades a list edge only where more of it is hidden', () => {
    expect(edgeFade(0, 200, 200)).toBe('');
    expect(edgeFade(0, 200, 600)).toBe('bottom');
    expect(edgeFade(150, 200, 600)).toBe('top bottom');
    expect(edgeFade(400, 200, 600)).toBe('top');
    // sub-pixel rounding at the end is still the end
    expect(edgeFade(399.5, 200, 600)).toBe('top');
  });

  it('formats token figures the plugin way', () => {
    expect(fmtTok(530)).toBe('530');
    expect(fmtTok(12_400)).toBe('12k');
    expect(fmtTok(8_400_000)).toBe('8.4M');
    expect(fmtTok(372_000_000)).toBe('372M');
    expect(fmtTok(1_180_000_000)).toBe('1.18B');
  });

  it('a memory row size is the soft measure against the soft budget, or absent', () => {
    expect(memorySize(file({ budget_tokens: 210, tokens: 400 }))).toBe('≈ 210 / 7,000');
    expect(memorySize(file({ key: 'goals', budget: null, tokens: 60, budget_tokens: null }))).toBe('≈ 60');
    expect(memorySize(file({ tokens: 0, budget_tokens: 0 }))).toBe('');
  });

  it('short days read as the plugin writes them', () => {
    const now = Date.parse('2026-11-29T10:00:00Z');
    expect(shortDay('2026-11-29', now, 'zh')).toBe('11月29日');
    expect(shortDay('2026-11-29', now, 'en')).toBe('Nov 29');
    expect(shortDay('2025-03-02', now, 'zh')).toBe('2025年3月');
    expect(shortDay('2025-03-02', now, 'en')).toBe('Mar 2025');
  });

  it('the figures show the agents with sessions, in slot order (Orbital after the CLI agents)', () => {
    const c = ctx({
      by_agent: {
        orbital: { sessions: 3, tokens: 10, artifacts: 0, edits: 0, entries: 0 },
        codex: { sessions: 2, tokens: null, artifacts: 0, edits: 0, entries: 0 },
        'claude-code': { sessions: 1, tokens: 5, artifacts: 0, edits: 0, entries: 0 },
        pi: { sessions: 0, tokens: null, artifacts: 1, edits: 1, entries: 0 },
      },
    });
    expect(sessionAgents(c)).toEqual(['claude-code', 'codex', 'orbital']);
  });

  it('a project with nothing accumulated is blank', () => {
    expect(isBlank(ctx())).toBe(true);
    expect(isBlank(ctx({ memory: { exists: true, loads: 3, files: [file({ entries: [{ id: 'a', text: 'x', section: null, created: null, touched: null, by: null, edited: null, pinned: false, tokens: 2 }] })] } }))).toBe(false);
    expect(isBlank(ctx({ sessions: [{ id: 's', agent: 'orbital', agents: ['orbital'], title: null, at: null, tokens: null, artifacts: 0, imported: false, unfinished: false, cause: null, resets_at: null }] }))).toBe(false);
  });

  it('orders artifacts by edits then time, sessions unfinished first then latest', () => {
    const a = (rel: string, edits: number, at: string) => ({ rel, name: rel, dir: '', exists: true, agents: {}, edits, sessions: 1, first_at: at, at });
    expect(sortedArtifacts([a('x', 1, '2026-11-01T00:00:00Z'), a('y', 3, '2026-10-01T00:00:00Z'), a('z', 1, '2026-11-20T00:00:00Z')]).map((x) => x.rel)).toEqual(['y', 'z', 'x']);
    const s = (id: string, at: string, unfinished = false) => ({ id, agent: 'orbital', agents: [], title: null, at, tokens: null, artifacts: 0, imported: false, unfinished, cause: null, resets_at: null });
    expect(sortedSessions([s('a', '2026-11-01T00:00:00Z'), s('b', '2026-11-20T00:00:00Z'), s('c', '2026-10-01T00:00:00Z', true)]).map((x) => x.id)).toEqual(['c', 'b', 'a']);
  });

  it('the tree takes the artifacts inside the folder, edits in the agents’ order', () => {
    const c = ctx({ artifacts: [
      { rel: 'site/index.html', name: 'index.html', dir: 'site', exists: true, agents: { codex: 2, 'claude-code': 6 }, edits: 8, sessions: 2, first_at: '2026-11-01T00:00:00Z', at: null },
      { rel: '../outside.md', name: 'outside.md', dir: '..', exists: true, agents: { codex: 1 }, edits: 1, sessions: 1, first_at: null, at: null },
    ] });
    const t = treeInput(c, ['claude-code', 'codex']);
    expect(t.files).toEqual([{ path: 'site/index.html', ed: [6, 2], fresh: false }]);
    expect(t.born).toBe(Date.parse('2026-11-01T00:00:00Z'));
  });
});
