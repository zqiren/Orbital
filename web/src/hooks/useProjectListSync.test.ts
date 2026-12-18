// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { renderHook } from '@testing-library/react';

type Listener = (event: unknown) => void;
const listeners = new Map<string, Set<Listener>>();
const fakeWs = {
  on: (type: string, fn: Listener) => {
    if (!listeners.has(type)) listeners.set(type, new Set());
    listeners.get(type)!.add(fn);
  },
  off: (type: string, fn: Listener) => { listeners.get(type)?.delete(fn); },
};
vi.mock('./useWebSocket', () => ({ useWebSocket: () => fakeWs }));

import { useProjectListSync } from './useProjectListSync';

function emit(type: string) {
  listeners.get(type)?.forEach((fn) => fn({ type }));
}

function setVisibility(state: 'visible' | 'hidden') {
  Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => state });
  document.dispatchEvent(new Event('visibilitychange'));
}

// A project made on the phone shows in an already-open Mac window: the daemon
// sends `projects.changed` to every client, and a page back on screen
// refetches in case it slept through the event.
describe('useProjectListSync', () => {
  beforeEach(() => {
    listeners.clear();
    setVisibility('visible');
  });

  it('refetches the list when another client changes it', () => {
    const listProjects = vi.fn().mockResolvedValue([]);
    renderHook(() => useProjectListSync(listProjects));
    expect(listProjects).not.toHaveBeenCalled();
    emit('projects.changed');
    expect(listProjects).toHaveBeenCalledTimes(1);
  });

  it('refetches when the page comes back on screen, not when it hides', () => {
    const listProjects = vi.fn().mockResolvedValue([]);
    renderHook(() => useProjectListSync(listProjects));
    setVisibility('hidden');
    expect(listProjects).not.toHaveBeenCalled();
    setVisibility('visible');
    expect(listProjects).toHaveBeenCalledTimes(1);
  });

  it('stops listening on unmount', () => {
    const listProjects = vi.fn().mockResolvedValue([]);
    const { unmount } = renderHook(() => useProjectListSync(listProjects));
    unmount();
    emit('projects.changed');
    setVisibility('hidden');
    setVisibility('visible');
    expect(listProjects).not.toHaveBeenCalled();
  });
});
