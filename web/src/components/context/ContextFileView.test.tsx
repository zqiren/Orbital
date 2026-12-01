// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

// A file opened from the project page. A memory file the page's answer says
// does not exist yet (a new project's Goals, Now, Decisions, Lessons) is not
// asked for: its place says so calmly, under the same Back row.

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import type { ProjectPageData } from '@orbital/project-page/index.ts';

let answer: ProjectPageData | null = null;
vi.mock('../../config', async (orig) => ({
  ...(await orig<typeof import('../../config')>()),
  api: vi.fn(async () => answer),
}));
vi.mock('@orbital/project-page/Tree.tsx', () => ({ default: () => <div data-testid="context-tree" /> }));
vi.mock('@orbital/project-page/Orbit.tsx', () => ({ default: () => <div data-testid="context-orbit" /> }));

const getFileContent = vi.fn(async () => null);
const resolvePath = vi.fn(async () => null);
vi.mock('../../hooks/useFiles', async (orig) => ({
  ...(await orig<typeof import('../../hooks/useFiles')>()),
  useFiles: () => ({ getFileContent, resolvePath, saveFileContent: vi.fn() }),
}));
vi.mock('../FilePreview', () => ({
  default: (p: { fileContent: unknown; loading: boolean; selectedPath: string }) => (
    <div data-testid="file-preview" data-loading={String(p.loading)} data-path={p.selectedPath} data-has={String(!!p.fileContent)} />
  ),
}));

import ContextFileView from './ContextFileView';
import ProjectContextPage from './ProjectContextPage';
import { LocaleProvider } from '../../i18n/LocaleContext';

const GOALS = 'orbital/instructions/project_goals.md';
const mem = (key: 'goals' | 'state' | 'decisions' | 'lessons', exists: boolean) => ({
  key, path: key === 'goals' ? GOALS : `orbital/${key === 'state' ? 'PROJECT_STATE' : key.toUpperCase()}.md`,
  exists, tokens: exists ? 10 : 0, loads: exists ? 5 : 0, budget: null, budget_tokens: null, over_soft: false, entries: [], count: key === 'goals' ? null : 0,
});
const data = (exists: Partial<Record<'goals' | 'state' | 'decisions' | 'lessons', boolean>>): ProjectPageData => ({
  project: { id: 'p', name: 'Site', workspace: '/Users/x/site', path: '~/site', exists: true },
  sessions: [], artifacts: [], by_agent: {}, tokens: null, learnings: 0, now: '2026-11-29T10:00:00Z',
  memory: { exists: Object.values(exists).some(Boolean), loads: 0,
    files: (['goals', 'state', 'decisions', 'lessons'] as const).map((k) => mem(k, !!exists[k])) },
});

let n = 0;
/** The page (which fetches and keeps the project's answer), then a file opened from it. */
async function open(d: ProjectPageData | null, path: string, locale?: 'zh') {
  const projectId = `cf-${++n}`;
  answer = d;
  if (locale) localStorage.setItem('orbital.locale', locale);
  const onBack = vi.fn();
  // the page first (it fetches and keeps the answer), then the file opened from it, as in the app
  const tree = (file: boolean) => (
    <LocaleProvider>
      <ProjectContextPage projectId={projectId} projectName="Site" workspace="/Users/x/site" refreshKey={0} onOpenFile={vi.fn()} />
      {file && <ContextFileView projectId={projectId} path={path} onBack={onBack} onOpenPath={vi.fn()} />}
    </LocaleProvider>
  );
  const r = await act(async () => render(tree(false)));
  await act(async () => r.rerender(tree(true)));
  return { onBack, projectId };
}

beforeEach(() => { answer = null; getFileContent.mockClear(); resolvePath.mockClear(); localStorage.clear(); });
afterEach(cleanup);

describe('ContextFileView', () => {
  it('a memory file not written yet: no request, a calm note under the Back row', async () => {
    const { onBack } = await open(data({}), GOALS);
    expect(getFileContent).not.toHaveBeenCalled();
    expect(resolvePath).not.toHaveBeenCalled();
    expect(screen.queryByTestId('file-preview')).toBeNull();
    const note = screen.getByTestId('context-file-unwritten');
    expect(note.textContent).toMatch(/not been written yet/i);
    expect(screen.getByTestId('context-file-view').textContent).toContain('project_goals.md');
    fireEvent.click(screen.getByRole('button', { name: 'Back to overview' }));
    expect(onBack).toHaveBeenCalledTimes(1);
  });

  it('the same in Chinese', async () => {
    await open(data({}), 'orbital/DECISIONS.md', 'zh');
    expect(getFileContent).not.toHaveBeenCalled();
    expect(screen.getByTestId('context-file-unwritten').textContent).toContain('还没有写入');
    expect(screen.getByRole('button', { name: '返回概览' })).toBeTruthy();
  });

  it('a memory file that exists is asked for and previewed', async () => {
    await open(data({ goals: true }), GOALS);
    expect(getFileContent).toHaveBeenCalledWith(expect.any(String), GOALS);
    expect(screen.queryByTestId('context-file-unwritten')).toBeNull();
    expect(screen.getByTestId('file-preview')).toBeTruthy();
  });

  it('any other file is asked for, whatever the memory says', async () => {
    await open(data({}), 'docs/a.md');
    expect(getFileContent).toHaveBeenCalledWith(expect.any(String), 'docs/a.md');
    expect(screen.queryByTestId('context-file-unwritten')).toBeNull();
  });

  it('no answer for the project yet: asked for as before', async () => {
    await open(null, GOALS);
    expect(getFileContent).toHaveBeenCalledWith(expect.any(String), GOALS);
    expect(screen.queryByTestId('context-file-unwritten')).toBeNull();
  });

  it('written since: a fresh answer that has the file turns the note into the file', async () => {
    const { projectId } = await open(data({}), GOALS);
    expect(screen.getByTestId('context-file-unwritten')).toBeTruthy();
    answer = data({ goals: true });
    await act(async () => render(
      <LocaleProvider><ProjectContextPage projectId={projectId} projectName="Site" workspace="/Users/x/site" refreshKey={1} onOpenFile={vi.fn()} /></LocaleProvider>,
    ));
    expect(screen.queryByTestId('context-file-unwritten')).toBeNull();
    expect(getFileContent).toHaveBeenCalledWith(projectId, GOALS);
  });
});
