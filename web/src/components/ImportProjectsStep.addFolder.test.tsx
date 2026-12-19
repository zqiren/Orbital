// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * 1219 — Add folder in the import list. Pick a folder: its sub-folders show
 * as one block with one checkbox for all of them (each untickable), or the
 * folder as one row; Import sends them in the same one POST.
 */

import { render, screen, cleanup, fireEvent, waitFor, act } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { useState } from 'react';
import type { OnboardingScan } from '../hooks/useOnboardingScan';
import { NO_CHOICES, type ImportCandidate, type ImportableResponse, type ImportChoices } from '../utils/onboarding';

const apiMock = vi.hoisted(() => vi.fn());
const pickPath = vi.hoisted(() => ({ value: '/tmp/af/projects' }));
vi.mock('../config', () => ({ api: apiMock }));
vi.mock('./FolderBrowserPanel', () => ({
  default: ({ onSelect }: { onSelect: (p: string) => void }) => (
    <button type="button" data-testid="fake-browser" onClick={() => onSelect(pickPath.value)}>pick</button>
  ),
}));

import ImportProjectsStep from './ImportProjectsStep';

const row = (path: string, over: Partial<ImportCandidate> = {}): ImportCandidate => ({
  source: 'folder', name: path.split('/').pop()!, path, session_count: 0, last_activity: null,
  already_imported: false, kind: 'folder', minor: false, is_git: false, by_agent: {}, preticked: true, key: path, ...over,
});

const DATA: ImportableResponse = {
  status: 'ready',
  candidates: [
    row('/Users/x/app', { source: 'claude-code', by_agent: { 'claude-code': 12 }, session_count: 12 }),
    // detected, older, and inside the folder the user picks
    row('/tmp/af/projects/beta', { source: 'codex', by_agent: { codex: 3 }, session_count: 3, preticked: false }),
  ],
  groups: [],
};

const SUBS = ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta'];
let folderResponse: () => Promise<unknown>;

function scanOf(data: ImportableResponse = DATA): OnboardingScan {
  return { history: null, importable: data, error: false, settled: true, retry: vi.fn() };
}

beforeEach(() => {
  apiMock.mockReset();
  pickPath.value = '/tmp/af/projects';
  folderResponse = async () => ({
    path: '/tmp/af/projects', key: '/tmp/af/projects', single: false,
    candidates: SUBS.map((n) => row(`/tmp/af/projects/${n}`)),
  });
  apiMock.mockImplementation(async (path: string) => {
    if (path.startsWith('/api/v2/onboarding/folder-candidates')) return folderResponse();
    if (path === '/api/v2/onboarding/import') return { created: [], skipped: [] };
    return undefined;
  });
});
afterEach(() => cleanup());

const check = (p: string) => screen.getByTestId(`import-check-${p}`) as HTMLInputElement;
const blockBox = () => screen.getByTestId('import-added-check-/tmp/af/projects') as HTMLInputElement;
const submit = () => screen.getByTestId('import-submit') as HTMLButtonElement;

async function addFolder() {
  fireEvent.click(screen.getByTestId('import-add-folder'));
  await act(async () => { fireEvent.click(screen.getByTestId('fake-browser')); });
}

describe('Add folder — the block', () => {
  it('one quiet control opens the picker; the pick shows a ticked block, one row per sub-folder', async () => {
    render(<ImportProjectsStep scan={scanOf()} onImported={vi.fn()} />);
    const btn = screen.getByTestId('import-add-folder');
    expect(btn.textContent).toBe('Add folder');
    expect(btn.getAttribute('aria-expanded')).toBe('false');
    expect(submit().textContent).toBe('Import 1 project');
    await addFolder();
    expect(apiMock).toHaveBeenCalledWith('/api/v2/onboarding/folder-candidates?path=%2Ftmp%2Faf%2Fprojects');
    // the picker closes after a good pick
    expect(screen.queryByTestId('import-add-folder-browser')).toBeNull();
    expect(screen.getByTestId('import-added-path-/tmp/af/projects').textContent).toBe('/tmp/af/projects');
    expect(blockBox().checked).toBe(true);
    for (const n of SUBS) expect(check(`/tmp/af/projects/${n}`).checked).toBe(true);
    expect(submit().textContent).toBe('Import 7 projects');
  });

  it('the detected row for a sub-folder is not shown twice: it moves into the block', async () => {
    render(<ImportProjectsStep scan={scanOf()} onImported={vi.fn()} />);
    await addFolder();
    expect(screen.getAllByTestId('import-candidate-/tmp/af/projects/beta')).toHaveLength(1);
    const block = screen.getByTestId('import-added-/tmp/af/projects');
    expect(block.contains(screen.getByTestId('import-candidate-/tmp/af/projects/beta'))).toBe(true);
    // with its conversation count from the detected row
    expect(block.textContent).toContain('Codex 3');
  });

  it('the block box clears and ticks all; one untick reads some', async () => {
    render(<ImportProjectsStep scan={scanOf()} onImported={vi.fn()} />);
    await addFolder();
    fireEvent.click(blockBox());
    for (const n of SUBS) expect(check(`/tmp/af/projects/${n}`).checked).toBe(false);
    expect(submit().textContent).toBe('Import 1 project');
    fireEvent.click(blockBox());
    expect(submit().textContent).toBe('Import 7 projects');
    fireEvent.click(check('/tmp/af/projects/gamma'));
    expect(blockBox().indeterminate).toBe(true);
  });

  it('untick two, Import: one POST with the four ticked and the detected default', async () => {
    const onImported = vi.fn();
    render(<ImportProjectsStep scan={scanOf()} onImported={onImported} />);
    await addFolder();
    fireEvent.click(check('/tmp/af/projects/beta'));
    fireEvent.click(check('/tmp/af/projects/zeta'));
    expect(submit().textContent).toBe('Import 5 projects');
    await act(async () => { fireEvent.click(submit()); });
    await waitFor(() => expect(onImported).toHaveBeenCalled());
    const posts = apiMock.mock.calls.filter(([p]) => p === '/api/v2/onboarding/import');
    expect(posts).toHaveLength(1);
    expect(JSON.parse(posts[0][1].body).folders.sort()).toEqual([
      '/Users/x/app', '/tmp/af/projects/alpha', '/tmp/af/projects/delta', '/tmp/af/projects/epsilon', '/tmp/af/projects/gamma',
    ]);
  });

  it('a project folder comes in as one ticked row with no block header', async () => {
    pickPath.value = '/tmp/af/solo';
    folderResponse = async () => ({ path: '/tmp/af/solo', key: '/tmp/af/solo', single: true, candidates: [row('/tmp/af/solo', { is_git: true })] });
    render(<ImportProjectsStep scan={scanOf()} onImported={vi.fn()} />);
    await addFolder();
    expect(check('/tmp/af/solo').checked).toBe(true);
    expect(screen.queryByTestId('import-added-check-/tmp/af/solo')).toBeNull();
    expect(screen.queryByTestId('import-added-path-/tmp/af/solo')).toBeNull();
    expect(submit().textContent).toBe('Import 2 projects');
  });

  it('a sub-folder that is already a project shows as imported and is not counted', async () => {
    folderResponse = async () => ({
      path: '/tmp/af/projects', key: '/tmp/af/projects', single: false,
      candidates: [row('/tmp/af/projects/alpha'), row('/tmp/af/projects/done', { already_imported: true, preticked: false })],
    });
    render(<ImportProjectsStep scan={scanOf()} onImported={vi.fn()} />);
    await addFolder();
    expect(screen.getByTestId('import-imported-/tmp/af/projects/done')).toBeTruthy();
    expect(submit().textContent).toBe('Import 2 projects');
  });

  it('a folder that cannot be read: one line, nothing added, the picker stays open', async () => {
    folderResponse = async () => { throw new Error('403'); };
    render(<ImportProjectsStep scan={scanOf()} onImported={vi.fn()} />);
    await addFolder();
    expect(screen.getByTestId('import-add-folder-error').textContent).toBe("Can't open this folder");
    expect(screen.getByTestId('import-add-folder-browser')).toBeTruthy();
    expect(screen.queryByTestId('import-added-/tmp/af/projects')).toBeNull();
    expect(submit().textContent).toBe('Import 1 project');
  });

  it('a folder with nothing to add says so and adds nothing', async () => {
    folderResponse = async () => ({ path: '/tmp/af/projects', key: '/tmp/af/projects', single: false, candidates: [] });
    render(<ImportProjectsStep scan={scanOf()} onImported={vi.fn()} />);
    await addFolder();
    expect(screen.getByTestId('import-add-folder-error').textContent).toBe('No folders to add here');
    expect(submit().textContent).toBe('Import 1 project');
  });

  it('the dialog with nothing detected still offers Add folder', async () => {
    render(<ImportProjectsStep scan={scanOf({ status: 'ready', candidates: [], groups: [] })} onImported={vi.fn()} />);
    await addFolder();
    expect(submit().textContent).toBe('Import 6 projects');
  });
});

describe('Add folder — embedded (Welcome)', () => {
  function Embedded({ onChoices }: { onChoices: (c: ImportChoices) => void }) {
    const state = useState<ImportChoices>(NO_CHOICES);
    onChoices(state[0]);
    return <ImportProjectsStep scan={scanOf()} embedded choices={state} onImported={vi.fn()} />;
  }

  it('40 sub-folders: the search appears and finds rows in the block', async () => {
    folderResponse = async () => ({
      path: '/tmp/af/projects', key: '/tmp/af/projects', single: false,
      candidates: Array.from({ length: 40 }, (_, i) => row(`/tmp/af/projects/p${String(i).padStart(2, '0')}`)),
    });
    let latest: ImportChoices = NO_CHOICES;
    render(<Embedded onChoices={(c) => { latest = c; }} />);
    expect(screen.queryByTestId('import-search')).toBeNull();
    await addFolder();
    expect(screen.getByTestId('import-search')).toBeTruthy();
    fireEvent.change(screen.getByTestId('import-search-input'), { target: { value: 'p17' } });
    expect(screen.getByTestId('import-candidate-/tmp/af/projects/p17')).toBeTruthy();
    expect(screen.queryByTestId('import-candidate-/tmp/af/projects/p18')).toBeNull();
    expect(screen.queryByTestId('import-candidate-/Users/x/app')).toBeNull();
    // the choices (the Welcome page's) hold the block, so its line counts it
    expect(latest.added).toHaveLength(1);
  });
});
