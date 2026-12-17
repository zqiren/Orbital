// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Moving ticked sessions, and making a project from them (2026-12-17).
 *
 * Every step rides an existing route: the project is made by `POST
 * /projects` with the create dialog's defaults; each session moves by the
 * spec 180 move, one after another (a session that fails stays where it
 * was, the rest still move); only then, for sessions with no project and
 * with the box ticked, the files they created are copied (add-only) into
 * the new folder. A chosen folder that already is a project (or a worktree
 * of one) is used as it is: never a second project.
 */

import { api } from '../../config';
import type { Project, ProjectCreateRequest, SessionListEntry } from '../../types';

export interface CopyResult {
  copied: string[];
  kept_existing: string[];
  missing: string[];
  refused: string[];
}

export interface MoveOutcome {
  moved: string[];
  failed: string[];
}

/** Move each session in turn; one failing does not stop the rest. */
export async function moveEach(
  ids: readonly string[],
  move: (sessionId: string) => Promise<unknown>,
): Promise<MoveOutcome> {
  const moved: string[] = [];
  const failed: string[] = [];
  for (const id of ids) {
    try {
      await move(id);
      moved.push(id);
    } catch (e) {
      console.error('Failed to move session', id, e);
      failed.push(id);
    }
  }
  return { moved, failed };
}

/** The session the new project opens on: the open one if it moved, else the
 *  most recent that moved. */
export function sessionToOpen(
  moved: readonly SessionListEntry[],
  openId: string | null | undefined,
): string | null {
  if (openId && moved.some((s) => s.session_id === openId)) return openId;
  let best: SessionListEntry | null = null;
  let bestT = -Infinity;
  for (const s of moved) {
    const t = s.last_activity_at ? Date.parse(s.last_activity_at) : NaN;
    const v = Number.isNaN(t) ? -Infinity : t;
    if (best === null || v > bestT) {
      best = s;
      bestT = v;
    }
  }
  return best?.session_id ?? null;
}

/** The ids a session's file history may carry: its id and its uuid. */
export function historyIds(sessions: readonly SessionListEntry[]): string[] {
  const out = new Set<string>();
  for (const s of sessions) {
    out.add(s.session_id);
    if (s.session_uuid) out.add(s.session_uuid);
  }
  return [...out];
}

export interface ToProjectDeps {
  findProject: (folder: string) => Promise<Project | null>;
  createProject: (req: ProjectCreateRequest) => Promise<Project>;
  move: (sessionId: string, toProjectId: string) => Promise<unknown>;
  copyFiles: (fromProjectId: string, sessionIds: string[], toProjectId: string) => Promise<CopyResult>;
}

export interface ToProjectRequest {
  fromProjectId: string;
  /** The ticked sessions, in the column's order. */
  sessions: readonly SessionListEntry[];
  folder: string;
  name: string;
  /** Copy the files the sessions created (only honoured from no project). */
  bring: boolean;
  fromScratch: boolean;
  openId?: string | null;
}

export interface ToProjectResult {
  project: Project;
  /** False when the folder already was a project. */
  created: boolean;
  moved: string[];
  failed: string[];
  copy: CopyResult | null;
  copyFailed: boolean;
  openId: string | null;
}

/** Thrown when the chosen folder is the very project the sessions are in. */
export class SameProjectError extends Error {
  constructor() {
    super('same_project');
    this.name = 'SameProjectError';
  }
}

export async function sessionsToProject(req: ToProjectRequest, deps: ToProjectDeps): Promise<ToProjectResult> {
  const existing = await deps.findProject(req.folder);
  if (existing && existing.project_id === req.fromProjectId) throw new SameProjectError();
  const project = existing ?? await deps.createProject({
    name: req.name.trim(),
    workspace: req.folder,
    // The create dialog's defaults (CreateProject): hands-off, safe mode off.
    autonomy: 'hands_off',
    safe_mode: false,
  });
  // POST /projects answers a worktree folder with its repository's project.
  if (project.project_id === req.fromProjectId) throw new SameProjectError();
  const { moved, failed } = await moveEach(
    req.sessions.map((s) => s.session_id),
    (id) => deps.move(id, project.project_id),
  );
  const movedRows = req.sessions.filter((s) => moved.includes(s.session_id));
  let copy: CopyResult | null = null;
  let copyFailed = false;
  if (req.bring && req.fromScratch && movedRows.length > 0) {
    try {
      copy = await deps.copyFiles(req.fromProjectId, historyIds(movedRows), project.project_id);
    } catch (e) {
      console.error('Failed to copy the sessions’ files', e);
      copyFailed = true;
    }
  }
  return {
    project,
    created: !existing,
    moved,
    failed,
    copy,
    copyFailed,
    openId: sessionToOpen(movedRows, req.openId),
  };
}

// ── the HTTP side ──────────────────────────────────────────────────────

export async function fetchCreatedFileCount(projectId: string, sessions: readonly SessionListEntry[]): Promise<number> {
  const q = historyIds(sessions).map((id) => `session_id=${encodeURIComponent(id)}`).join('&');
  const res = await api<{ count?: number }>(`/api/v2/agents/${encodeURIComponent(projectId)}/created-files?${q}`);
  return typeof res?.count === 'number' ? res.count : 0;
}

export const httpDeps = (move: ToProjectDeps['move']): ToProjectDeps => ({
  findProject: async (folder) => {
    const res = await api<{ project?: Project | null }>(`/api/v2/project-for-folder?path=${encodeURIComponent(folder)}`);
    return res?.project ?? null;
  },
  createProject: (req) => api<Project>('/api/v2/projects', { method: 'POST', body: JSON.stringify(req) }),
  move,
  copyFiles: (fromProjectId, sessionIds, toProjectId) => api<CopyResult>(
    `/api/v2/agents/${encodeURIComponent(fromProjectId)}/created-files/copy`,
    { method: 'POST', body: JSON.stringify({ session_ids: sessionIds, to_project_id: toProjectId }) },
  ),
});
