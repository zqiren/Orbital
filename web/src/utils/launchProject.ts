// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The install command run by the user's agent (`--project <dir>`, then the
 * answer; agent_os/desktop/open_project.py). The daemon has already brought
 * the projects in and marked the first run done; the desktop shell tells the
 * SPA which project to show:
 *
 *  - window held back (hidden): the shell reloads it on `?project=<id>`,
 *    read once at module load into the first route, and only then shows it,
 *    so the first page the user sees is the project (never the Welcome page
 *    it held behind, nor the Workbench first);
 *  - window already shown: the shell dispatches `orbital:open-project` on
 *    the window with `{ projectId }`.
 */

import type { Project } from '../types';
import type { Route } from '../route';

export const OPEN_PROJECT_EVENT = 'orbital:open-project';

type Loc = Pick<Location, 'search' | 'pathname' | 'hash'>;

/** The `project` URL param, removed from the address so a reload does not
 *  open it again. Null when absent or empty. */
export function takeLaunchProject(loc: Loc, history: Pick<History, 'replaceState'>): string | null {
  const params = new URLSearchParams(loc.search);
  const id = params.get('project');
  if (id === null) return null;
  params.delete('project');
  const rest = params.toString();
  try {
    history.replaceState(null, '', `${loc.pathname}${rest ? `?${rest}` : ''}${loc.hash}`);
  } catch {
    // The address keeps the param; the route below is what matters.
  }
  return id || null;
}

export function firstRoute(launchProjectId: string | null): Route {
  return launchProjectId
    ? { name: 'project', projectId: launchProjectId, sessionId: undefined }
    : { name: 'list' };
}

/** True once the list has loaded (a loaded list always holds Quick Tasks, so
 *  empty means "not loaded") and the launch project is not in it. */
export function launchProjectMissing(
  launchProjectId: string | null,
  projects: readonly Pick<Project, 'project_id' | 'is_scratch'>[],
): boolean {
  if (!launchProjectId || projects.length === 0) return false;
  return !projects.some((p) => p.project_id === launchProjectId);
}

export function projectIdOfEvent(e: Event): string | null {
  const detail = (e as CustomEvent<unknown>).detail as { projectId?: unknown } | null | undefined;
  const id = detail?.projectId;
  return typeof id === 'string' && id ? id : null;
}
