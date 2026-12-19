// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * 1219 — Add folder in the import list: the tick model of an added folder.
 * Its rows join the list ticked, a detected row for the same folder moves
 * into the block, and the count and the import request include them.
 */

import { describe, it, expect } from 'vitest';
import {
  buildImportRequest, folderKey, NO_CHOICES, withAdded, withAddedFolder, withLateRowsUnchecked, withTickChange,
  type FolderCandidatesResponse, type ImportCandidate, type ImportableResponse, type ImportChoices,
} from './onboarding';
import { defaultImportCount, importCount, importLineTick, importRequestOf, toggleImportLine } from '../components/welcome/welcomeModel';

const row = (path: string, over: Partial<ImportCandidate> = {}): ImportCandidate => ({
  source: 'folder', name: path.split('/').pop()!, path, session_count: 0, last_activity: null,
  already_imported: false, kind: 'folder', minor: false, is_git: false, by_agent: {}, preticked: true,
  key: path, ...over,
});

const DATA: ImportableResponse = {
  status: 'ready',
  candidates: [
    // Detected: a recent project, and an old one inside the folder the user will pick.
    { ...row('/u/work'), source: 'claude-code', by_agent: { 'claude-code': 9 }, session_count: 9, preticked: true },
    { ...row('/private/tmp/p/b'), source: 'codex', key: '/private/tmp/p/b', by_agent: { codex: 2 }, session_count: 2, preticked: false },
  ],
  groups: [],
};

const PICK: FolderCandidatesResponse = {
  path: '/tmp/p', key: '/private/tmp/p', single: false,
  candidates: ['a', 'b', 'c', 'd'].map((n) => row(`/tmp/p/${n}`, { key: `/private/tmp/p/${n}` }))
    .map((r) => (r.name === 'd' ? { ...r, already_imported: true, preticked: false } : r)),
};

const send = (choices: ImportChoices) => importRequestOf(DATA, choices).folders;

describe('withAddedFolder — what one pick adds', () => {
  it('adds the sub-folders ticked, not the one already imported', () => {
    const c = withAddedFolder(NO_CHOICES, DATA, PICK);
    expect(c.added).toHaveLength(1);
    expect(send(c).sort()).toEqual(['/private/tmp/p/b', '/tmp/p/a', '/tmp/p/c', '/u/work']);
  });

  it('a detected row for a sub-folder moves into the block (one row), keeping its path and details', () => {
    const c = withAddedFolder(NO_CHOICES, DATA, PICK);
    const merged = withAdded(DATA, c.added)!;
    const bs = merged.candidates.filter((x) => x.key === '/private/tmp/p/b');
    expect(bs).toHaveLength(1);
    expect(bs[0].by_agent).toEqual({ codex: 2 });
    expect(c.added![0].rows.map((r) => r.name)).toEqual(['a', 'b', 'c', 'd']);
    // It was an older, unticked row; it comes in ticked with the block.
    expect(bs[0].path).toBe('/private/tmp/p/b');
    expect(c.ticks[folderKey('/private/tmp/p/b')]).toBe(true);
  });

  it('withAdded is idempotent', () => {
    const c = withAddedFolder(NO_CHOICES, DATA, PICK);
    const once = withAdded(DATA, c.added)!;
    expect(withAdded(once, c.added)!.candidates).toEqual(once.candidates);
  });

  it('picking the same folder again replaces its block and re-ticks it', () => {
    let c = withAddedFolder(NO_CHOICES, DATA, PICK);
    c = withTickChange(c, withAdded(DATA, c.added), folderKey('/tmp/p/a'), false);
    expect(send(c)).not.toContain('/tmp/p/a');
    c = withAddedFolder(c, DATA, PICK);
    expect(c.added).toHaveLength(1);
    expect(send(c)).toContain('/tmp/p/a');
  });

  it('a folder then its parent: rows move to the newest block, an emptied block goes', () => {
    const child: FolderCandidatesResponse = {
      path: '/tmp/p/a', key: '/private/tmp/p/a', single: true, candidates: [row('/tmp/p/a', { key: '/private/tmp/p/a' })],
    };
    let c = withAddedFolder(NO_CHOICES, DATA, child);
    expect(c.added!.map((b) => b.path)).toEqual(['/tmp/p/a']);
    c = withAddedFolder(c, DATA, PICK);
    expect(c.added!.map((b) => b.path)).toEqual(['/tmp/p']);
    expect(withAdded(DATA, c.added)!.candidates.filter((x) => x.path === '/tmp/p/a')).toHaveLength(1);
  });

  it('rows added after the user started choosing stay ticked (they were chosen)', () => {
    let c = withTickChange(NO_CHOICES, DATA, folderKey('/u/work'), false);
    expect(c.offered).not.toBeNull();
    c = withAddedFolder(c, DATA, PICK);
    const merged = withAdded(DATA, c.added)!;
    const ticks = withLateRowsUnchecked(merged, c.ticks, c.offered);
    expect(buildImportRequest(merged, ticks, c.chosen).folders.sort()).toEqual(['/private/tmp/p/b', '/tmp/p/a', '/tmp/p/c']);
  });
});

describe('the Welcome line counts added folders', () => {
  it('importCount and the default count include them; the line reads all', () => {
    const c = withAddedFolder(NO_CHOICES, DATA, PICK);
    expect(importCount(DATA, NO_CHOICES)).toBe(1);
    expect(importCount(DATA, c)).toBe(4);
    expect(defaultImportCount(DATA, c)).toBe(4);
    expect(importLineTick(DATA, c)).toBe('all');
  });

  it('the line checkbox clears added rows too, and ticks them again', () => {
    const c = withAddedFolder(NO_CHOICES, DATA, PICK);
    const cleared = toggleImportLine(c, DATA);
    expect(importCount(DATA, cleared)).toBe(0);
    const again = toggleImportLine(cleared, DATA);
    expect(importRequestOf(DATA, again).folders.sort()).toEqual(['/private/tmp/p/b', '/tmp/p/a', '/tmp/p/c', '/u/work']);
  });

  it('nothing added: the request is what it was', () => {
    expect(importRequestOf(DATA, NO_CHOICES)).toEqual({ folders: ['/u/work'], groups: [] });
    expect(importRequestOf(DATA, { ...NO_CHOICES, added: undefined })).toEqual({ folders: ['/u/work'], groups: [] });
  });
});
