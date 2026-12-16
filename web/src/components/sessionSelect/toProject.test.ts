// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it, vi } from 'vitest';
import type { Project, SessionListEntry } from '../../types';
import { moveEach, SameProjectError, sessionsToProject, sessionToOpen, type ToProjectDeps } from './toProject';

vi.mock('../../config', () => ({ api: vi.fn() }));

const row = (id: string, at: string | null, uuid: string | null = `u-${id}`): SessionListEntry => ({
  session_id: id, session_uuid: uuid, status: 'idle', last_terminal_event: null, last_activity_at: at,
});
const proj = (id: string, ws = `/w/${id}`) => ({ project_id: id, name: id, workspace: ws }) as unknown as Project;

function deps(over: Partial<ToProjectDeps> = {}): ToProjectDeps & { calls: string[] } {
  const calls: string[] = [];
  const d: ToProjectDeps = {
    findProject: vi.fn(async (folder: string) => { calls.push(`find ${folder}`); return null; }),
    createProject: vi.fn(async (req) => { calls.push(`create ${req.workspace} ${req.name}`); return proj('new', req.workspace); }),
    move: vi.fn(async (sid: string, to: string) => { calls.push(`move ${sid} ${to}`); }),
    copyFiles: vi.fn(async (from: string, ids: string[], to: string) => {
      calls.push(`copy ${from} [${ids.join(',')}] ${to}`);
      return { copied: ['a.txt'], kept_existing: [], missing: [], refused: [] };
    }),
    ...over,
  };
  return Object.assign(d, { calls });
}

const S = [row('s1', '2026-12-17T01:00:00Z'), row('s2', '2026-12-17T03:00:00Z'), row('s3', '2026-12-16T01:00:00Z')];
const base = { fromProjectId: 'scratch', sessions: S, folder: '/Users/me/发票整理', name: ' 发票整理 ', bring: true, fromScratch: true };

describe('sessionsToProject — create → move → copy → open', () => {
  it('creates with the dialog defaults, moves one after another, then copies', async () => {
    const d = deps();
    const r = await sessionsToProject({ ...base, openId: 's1' }, d);
    expect(d.calls).toEqual([
      'find /Users/me/发票整理',
      'create /Users/me/发票整理 发票整理',
      'move s1 new', 'move s2 new', 'move s3 new',
      'copy scratch [s1,u-s1,s2,u-s2,s3,u-s3] new',
    ]);
    expect(d.createProject).toHaveBeenCalledWith({
      name: '发票整理', workspace: '/Users/me/发票整理', autonomy: 'hands_off', safe_mode: false,
    });
    expect(r).toMatchObject({ created: true, moved: ['s1', 's2', 's3'], failed: [], openId: 's1', copyFailed: false });
    expect(r.copy?.copied).toEqual(['a.txt']);
  });

  it('a folder that already is a project: no second project, the sessions move into it', async () => {
    const d = deps({ findProject: vi.fn(async () => proj('existing')) });
    const r = await sessionsToProject(base, d);
    expect(d.createProject).not.toHaveBeenCalled();
    expect(d.move).toHaveBeenCalledWith('s1', 'existing');
    expect(r.created).toBe(false);
    expect(r.project.project_id).toBe('existing');
  });

  it('the folder of the very project the sessions are in is refused before anything moves', async () => {
    const d = deps({ findProject: vi.fn(async () => proj('scratch')) });
    await expect(sessionsToProject(base, d)).rejects.toBeInstanceOf(SameProjectError);
    expect(d.move).not.toHaveBeenCalled();
    expect(d.createProject).not.toHaveBeenCalled();
  });

  it('a failed create moves nothing (and copies nothing)', async () => {
    const d = deps({ createProject: vi.fn(async () => { throw new Error('409'); }) });
    await expect(sessionsToProject(base, d)).rejects.toThrow('409');
    expect(d.move).not.toHaveBeenCalled();
    expect(d.copyFiles).not.toHaveBeenCalled();
  });

  it('a session that fails stays; the rest move; only the moved ones bring files; opens the most recent moved', async () => {
    const d = deps({
      move: vi.fn(async (sid: string) => { if (sid === 's2') throw new Error('409 moving'); }),
    });
    const r = await sessionsToProject({ ...base, openId: 's2' }, d);
    expect(r.moved).toEqual(['s1', 's3']);
    expect(r.failed).toEqual(['s2']);
    expect(d.copyFiles).toHaveBeenCalledWith('scratch', ['s1', 'u-s1', 's3', 'u-s3'], 'new');
    expect(r.openId).toBe('s1'); // the open one (s2) did not move
  });

  it('no copy when the box is unticked, when the source is a real project, or when nothing moved', async () => {
    const d1 = deps();
    await sessionsToProject({ ...base, bring: false }, d1);
    expect(d1.copyFiles).not.toHaveBeenCalled();
    const d2 = deps();
    await sessionsToProject({ ...base, fromScratch: false, fromProjectId: 'p1' }, d2);
    expect(d2.copyFiles).not.toHaveBeenCalled();
    const d3 = deps({ move: vi.fn(async () => { throw new Error('x'); }) });
    const r3 = await sessionsToProject(base, d3);
    expect(d3.copyFiles).not.toHaveBeenCalled();
    expect(r3).toMatchObject({ moved: [], failed: ['s1', 's2', 's3'], openId: null });
  });

  it('a failed copy is reported and does not undo the moves', async () => {
    const d = deps({ copyFiles: vi.fn(async () => { throw new Error('500'); }) });
    const r = await sessionsToProject(base, d);
    expect(r).toMatchObject({ moved: ['s1', 's2', 's3'], copy: null, copyFailed: true });
  });
});

describe('moveEach / sessionToOpen', () => {
  it('keeps going after a failure, in order', async () => {
    const seen: string[] = [];
    const r = await moveEach(['a', 'b', 'c'], async (id) => { seen.push(id); if (id === 'a') throw new Error(); });
    expect(seen).toEqual(['a', 'b', 'c']);
    expect(r).toEqual({ moved: ['b', 'c'], failed: ['a'] });
  });
  it('opens the open session if it moved, else the most recent', () => {
    expect(sessionToOpen(S, 's3')).toBe('s3');
    expect(sessionToOpen(S, 'elsewhere')).toBe('s2');
    expect(sessionToOpen([row('x', null), row('y', null)], null)).toBe('x');
    expect(sessionToOpen([], 's1')).toBeNull();
  });
});
