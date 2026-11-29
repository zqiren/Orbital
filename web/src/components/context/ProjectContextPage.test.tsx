// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import type { ProjectContext } from './contextModel';

let answer: ProjectContext | null = null;
vi.mock('../../config', async (orig) => ({
  ...(await orig<typeof import('../../config')>()),
  api: vi.fn(async () => answer),
}));
// The canvas tree needs a real canvas; here it is a stub.
vi.mock('./ContextTree', () => ({ default: () => <div data-testid="context-tree" /> }));
let explorerProps: Record<string, unknown> = {};
vi.mock('../FileExplorer', () => ({ default: (p: Record<string, unknown>) => { explorerProps = p; return <div data-testid="file-explorer" />; } }));

import * as Page from './ProjectContextPage';
import ProjectContextPage from './ProjectContextPage';

const mem = (key: 'goals' | 'state' | 'decisions' | 'lessons', n: number, extra = {}) => ({
  key, path: key === 'goals' ? 'orbital/instructions/project_goals.md' : `orbital/${key.toUpperCase()}.md`,
  exists: n > 0, tokens: n * 10, loads: n * 5, budget: key === 'goals' ? null : { soft: 7000, hard: 9000 },
  budget_tokens: key === 'goals' ? null : n * 8, over_soft: false,
  entries: Array.from({ length: key === 'goals' ? 0 : n }, (_, i) => ({ id: `${key}${i}`, text: 't', section: null, created: '2026-11-20', touched: '2026-11-28', by: null, edited: null, pinned: false, tokens: 3 })),
  writers: n ? ['claude-code'] : [], you: false, last: n ? '2026-11-28' : null, count: key === 'goals' ? null : n, ...extra,
});

function full(): ProjectContext {
  return {
    project: { id: 'p1', name: 'Site', workspace: '/Users/x/site', path: '~/site', exists: true },
    sessions: [
      { id: 's1', agent: 'claude-code', agents: ['claude-code'], title: 'Hero copy', at: '2026-11-28T10:00:00Z', tokens: 12000, artifacts: 1, imported: false, unfinished: false, cause: null, resets_at: null },
      { id: 's2', agent: 'kimi-code', agents: ['kimi-code'], title: 'Pricing', at: '2026-11-27T10:00:00Z', tokens: null, artifacts: 0, imported: false, unfinished: true, cause: 'usage_limit', resets_at: null },
    ],
    artifacts: [{ rel: 'site/index.html', name: 'index.html', dir: 'site', exists: true, agents: { 'claude-code': 3 }, edits: 3, sessions: 1, first_at: '2026-11-20T00:00:00Z', at: '2026-11-28T10:00:00Z' }],
    by_agent: {
      'claude-code': { sessions: 1, tokens: 12000, artifacts: 1, edits: 3, entries: 0 },
      'kimi-code': { sessions: 1, tokens: null, artifacts: 0, edits: 0, entries: 0 },
    },
    tokens: 12000,
    memory: { exists: true, loads: 530, files: [mem('goals', 1), mem('state', 2), mem('decisions', 12), mem('lessons', 3)] },
    learnings: 15,
    now: '2026-11-29T10:00:00Z',
  };
}

async function show(data: ProjectContext | null, props: Partial<Parameters<typeof ProjectContextPage>[0]> = {}) {
  answer = data;
  const onOpenFile = vi.fn();
  const onOpenSession = vi.fn();
  await act(async () => {
    render(<ProjectContextPage projectId={`p-${Math.random()}`} projectName="Site" workspace="/Users/x/site" refreshKey={0}
      onOpenFile={onOpenFile} onOpenSession={onOpenSession} {...props} />);
  });
  return { onOpenFile, onOpenSession };
}

beforeEach(() => { answer = null; });
afterEach(cleanup);

describe('ProjectContextPage', () => {
  it('shows the figures the server recorded, and per agent', async () => {
    await show(full());
    expect(screen.getByTestId('context-name')).toHaveTextContent('Site');
    expect(screen.getByTestId('context-path')).toHaveTextContent('~/site');
    expect(screen.getByTestId('context-tokens')).toHaveTextContent('12k');
    const per = screen.getAllByTestId('context-sessions-of').map((n) => n.getAttribute('data-agent'));
    expect(per).toEqual(['claude-code', 'kimi-code']);
    expect(screen.getByTestId('context-learnings')).toHaveTextContent('15');
    expect(screen.getByTestId('context-loads')).toHaveTextContent('≈ 530');
    expect(screen.getByTestId('context-tree')).toBeInTheDocument();
  });

  it('no recorded tokens: no token figure (never a zero)', async () => {
    await show({ ...full(), tokens: null });
    expect(screen.queryByTestId('context-tokens')).toBeNull();
  });

  // 2026-11-29: a brand-new project shows the page's shape (its memory rows
  // and the tabs, empty) rather than a bare name over a blank sheet; no
  // figures (nothing was recorded) and no tree.
  it('a brand-new project shows the empty shape: memory rows and tabs, no figures', async () => {
    const blank = { ...full(), sessions: [], artifacts: [], by_agent: {}, tokens: null, learnings: 0,
      memory: { exists: false, loads: 0, files: [mem('goals', 0), mem('state', 0), mem('decisions', 0), mem('lessons', 0)] } };
    await show(blank);
    expect(screen.getByTestId('context-name')).toBeInTheDocument();
    expect(screen.getByTestId('context-path')).toBeInTheDocument();
    expect(screen.getAllByTestId('context-memory-row')).toHaveLength(4);
    expect(screen.getByRole('tablist')).toBeInTheDocument();
    expect(screen.queryByTestId('context-counts')).toBeNull();
    expect(screen.queryByTestId('context-tree')).toBeNull();
  });

  it('the figures are one band, the tree beside them', async () => {
    await show(full());
    const band = screen.getByTestId('context-band');
    expect(band).toContainElement(screen.getByTestId('context-tokens'));
    expect(band).toContainElement(screen.getByTestId('context-counts'));
    expect(band).toContainElement(screen.getByTestId('context-tree'));
  });

  it('nothing sits between the tabs and the composer: no 未完成 rows on this page', async () => {
    await show(full());
    expect(screen.queryByTestId('context-unfinished-rows')).toBeNull();
    expect('UnfinishedRows' in Page).toBe(false);
    // The tab list is the page's last element.
    const page = screen.getByTestId('project-context');
    expect(page.lastElementChild).toBe(screen.getByTestId('context-tab'));
  });

  it('a memory row opens its file', async () => {
    const { onOpenFile } = await show(full());
    const rows = screen.getAllByTestId('context-memory-row');
    expect(rows.map((r) => r.getAttribute('data-k'))).toEqual(['goals', 'state', 'decisions', 'lessons']);
    expect(within(rows[2]).getByText('12')).toBeInTheDocument();
    fireEvent.click(rows[2]);
    expect(onOpenFile).toHaveBeenCalledWith('orbital/DECISIONS.md');
  });

  it('the tabs: artifacts open their file, sessions open the session, files show the explorer', async () => {
    const { onOpenFile, onOpenSession } = await show(full());
    fireEvent.click(screen.getByTestId('context-artifact-row'));
    expect(onOpenFile).toHaveBeenCalledWith('site/index.html');
    fireEvent.click(screen.getByTestId('context-tab-sessions'));
    const rows = screen.getAllByTestId('context-session-row');
    expect(rows.map((r) => r.getAttribute('data-sid'))).toEqual(['s2', 's1']); // unfinished first
    expect(within(rows[0]).getByTestId('context-unfinished')).toBeInTheDocument();
    fireEvent.click(rows[1]);
    expect(onOpenSession).toHaveBeenCalledWith('s1');
    fireEvent.click(screen.getByTestId('context-tab-files'));
    expect(screen.getByTestId('file-explorer')).toBeInTheDocument();
    // A file there opens at full size too, not in the explorer's own pane.
    (explorerProps.onOpenFile as (p: string) => void)('docs/a.md');
    expect(onOpenFile).toHaveBeenLastCalledWith('docs/a.md');
  });
});
