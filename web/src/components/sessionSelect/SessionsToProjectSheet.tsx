// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * 新建项目… for sessions: the sheet (NewProjectSheet) and what 创建 does —
 * make the project, move the sessions into it, bring their files along, open
 * it. Used by a session list's selection and by one row's Move picker.
 */

import { useEffect, useState } from 'react';
import type { SessionListEntry } from '../../types';
import { OPEN_PROJECT_EVENT } from '../../utils/launchProject';
import type { Placement } from '../workbench/ProjectPicker';
import NewProjectSheet, { type NewProjectValues } from './NewProjectSheet';
import { fetchCreatedFileCount, httpDeps, sessionsToProject, type ToProjectDeps } from './toProject';

export interface SessionsToProjectSheetProps {
  anchor: HTMLElement | null;
  placement: Placement;
  /** The project the sessions are in. */
  projectId: string;
  /** That is the no-project one: the files they created can come along. */
  fromScratch: boolean;
  /** The sessions, in the list's order, as they are when asked. */
  sessions: () => SessionListEntry[];
  /** The one open in the chat, if any. */
  openId?: string | null;
  move: ToProjectDeps['move'];
  /** The project exists: close the sheet, the rows are leaving. */
  onStarted: (ids: string[]) => void;
  /** Every move answered: the sessions that stayed, and whether a file copy failed. */
  onSettled: (failed: string[], copyFailed: boolean) => void;
  onClose: () => void;
}

export default function SessionsToProjectSheet({
  anchor, placement, projectId, fromScratch, sessions, openId, move, onStarted, onSettled, onClose,
}: SessionsToProjectSheetProps) {
  // The sheet's count: files the sessions created (no project only).
  const [fileCount, setFileCount] = useState(0);
  useEffect(() => {
    if (!fromScratch) return;
    let live = true;
    fetchCreatedFileCount(projectId, sessions())
      .then((n) => { if (live) setFileCount(n); })
      .catch(() => { /* no box: the files stay where they are */ });
    return () => { live = false; };
  }, [fromScratch, projectId]); // eslint-disable-line react-hooks/exhaustive-deps

  async function create(values: NewProjectValues) {
    const rows = sessions();
    const ids = rows.map((s) => s.session_id);
    const base = httpDeps(move);
    const res = await sessionsToProject(
      { fromProjectId: projectId, sessions: rows, folder: values.folder, name: values.name,
        bring: values.bring, fromScratch, openId },
      {
        ...base,
        // The project exists: the sheet's work is done; the rows fold out.
        findProject: async (folder) => {
          const p = await base.findProject(folder);
          if (p && p.project_id !== projectId) onStarted(ids);
          return p;
        },
        createProject: async (req) => {
          const p = await base.createProject(req);
          onStarted(ids);
          return p;
        },
      },
    );
    onSettled(res.failed, res.copyFailed);
    // Open the project on the session that was open, else the most recent
    // one that moved (App lists the projects again, then routes).
    if (res.openId) {
      window.dispatchEvent(new CustomEvent(OPEN_PROJECT_EVENT, {
        detail: { projectId: res.project.project_id, sessionId: res.openId },
      }));
    }
  }

  return (
    <NewProjectSheet
      anchor={anchor}
      placement={placement}
      fileCount={fileCount}
      onCreate={create}
      onClose={onClose}
    />
  );
}
