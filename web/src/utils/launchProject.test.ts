// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect, vi } from 'vitest';
import {
  OPEN_PROJECT_EVENT, firstRoute, launchProjectMissing, projectIdOfEvent, takeLaunchProject,
} from './launchProject';

function loc(search: string, pathname = '/', hash = '') {
  return { search, pathname, hash };
}

describe('takeLaunchProject', () => {
  it('reads project= and drops it from the address, keeping the other params', () => {
    const replaceState = vi.fn();
    const id = takeLaunchProject(loc('?chrome=mac-inline&project=p_1%262', '/', '#x'), { replaceState });
    expect(id).toBe('p_1&2');
    expect(replaceState).toHaveBeenCalledWith(null, '', '/?chrome=mac-inline#x');
  });

  it('leaves a bare address bare', () => {
    const replaceState = vi.fn();
    expect(takeLaunchProject(loc('?project=abc'), { replaceState })).toBe('abc');
    expect(replaceState).toHaveBeenCalledWith(null, '', '/');
  });

  it('is null and touches nothing without the param, or with an empty one', () => {
    const replaceState = vi.fn();
    expect(takeLaunchProject(loc(''), { replaceState })).toBeNull();
    expect(takeLaunchProject(loc('?chrome=mac-inline'), { replaceState })).toBeNull();
    expect(replaceState).not.toHaveBeenCalled();
    expect(takeLaunchProject(loc('?project='), { replaceState })).toBeNull();
  });

  it('still answers when the history API refuses', () => {
    const replaceState = () => { throw new Error('SecurityError'); };
    expect(takeLaunchProject(loc('?project=abc'), { replaceState })).toBe('abc');
  });
});

describe('firstRoute', () => {
  it('opens the project the launch named, else home', () => {
    expect(firstRoute('abc')).toEqual({ name: 'project', projectId: 'abc', sessionId: undefined });
    expect(firstRoute(null)).toEqual({ name: 'list' });
  });
});

describe('launchProjectMissing', () => {
  const scratch = { project_id: 'qt', is_scratch: true };
  it('waits for a loaded list (an empty list is "not loaded")', () => {
    expect(launchProjectMissing('abc', [])).toBe(false);
  });
  it('is true only when the loaded list lacks the project', () => {
    expect(launchProjectMissing('abc', [scratch])).toBe(true);
    expect(launchProjectMissing('abc', [scratch, { project_id: 'abc', is_scratch: false }])).toBe(false);
    expect(launchProjectMissing(null, [scratch])).toBe(false);
  });
});

describe('projectIdOfEvent', () => {
  it('reads the id the desktop shell dispatches', () => {
    const e = new CustomEvent(OPEN_PROJECT_EVENT, { detail: { projectId: 'abc' } });
    expect(OPEN_PROJECT_EVENT).toBe('orbital:open-project');
    expect(projectIdOfEvent(e)).toBe('abc');
  });
  it('ignores anything else', () => {
    expect(projectIdOfEvent(new Event(OPEN_PROJECT_EVENT))).toBeNull();
    expect(projectIdOfEvent(new CustomEvent(OPEN_PROJECT_EVENT, { detail: { projectId: 7 } }))).toBeNull();
    expect(projectIdOfEvent(new CustomEvent(OPEN_PROJECT_EVENT, { detail: { projectId: '' } }))).toBeNull();
  });
});
