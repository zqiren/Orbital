// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Session worktree (2026-12-03): which session's files the panel shows.
 *
 * A session that works in a git worktree sees that worktree's files, so the
 * files panel, previews and file links of that session carry its id to the
 * daemon (`?session_id=`). Every other session carries nothing and reads the
 * project folder exactly as before. The value is the session id ONLY for a
 * worktree session; `undefined` everywhere else.
 */
import { createContext, useContext } from 'react';
import type { SessionListEntry } from '../types';

export const FilesSessionContext = createContext<string | undefined>(undefined);

/** The worktree session whose files this subtree shows, if any. */
export function useFilesSession(): string | undefined {
  return useContext(FilesSessionContext);
}

/** `sessionId` when its list entry works in a worktree, else undefined. */
export function worktreeSessionId(
  sessions: readonly SessionListEntry[] | undefined,
  sessionId: string | undefined,
): string | undefined {
  if (!sessionId || !sessions) return undefined;
  const row = sessions.find((s) => s.session_id === sessionId || s.session_uuid === sessionId);
  return row?.worktree?.path ? sessionId : undefined;
}

// The worktree session the project page shows, per project, for the file
// links opened above the chat (ProjectDetail's preview opener), which read
// it at click time. Set by ChatTab, the one that knows the session list.
const shown = new Map<string, string>();

/** ChatTab: `sessionId` (a worktree session) is on screen in `projectId`. */
export function setShownFilesSession(projectId: string, sessionId: string | undefined): void {
  if (sessionId) shown.set(projectId, sessionId);
  else shown.delete(projectId);
}

/** The worktree session on screen in `projectId`, if any. */
export function shownFilesSession(projectId: string): string | undefined {
  return shown.get(projectId);
}
