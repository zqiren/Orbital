// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Keep the project list current when another window or the phone changes it.
 *
 * Events are per project and a window subscribes to the ids it already lists,
 * so it can never hear about a project made elsewhere. The daemon sends
 * `projects.changed` to every client after a create, rename, reorder or
 * delete; this refetches the list, and App's subscribe effect then picks up
 * the new ids. A page coming back on screen refetches too, for a phone that
 * slept through the event.
 */
import { useEffect } from 'react';
import { useWebSocket } from './useWebSocket';

export function useProjectListSync(listProjects: () => Promise<unknown>): void {
  const { on, off } = useWebSocket();
  useEffect(() => {
    const refetch = () => { void listProjects(); };
    const onVisibility = () => {
      if (document.visibilityState === 'visible') refetch();
    };
    on('projects.changed', refetch);
    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      off('projects.changed', refetch);
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, [on, off, listProjects]);
}
