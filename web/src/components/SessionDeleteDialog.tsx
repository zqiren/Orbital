// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * SessionDeleteDialog — the one "Delete this session?" confirmation.
 *
 * For a session working in a worktree Orbital made, the dialog asks the
 * daemon what that worktree still holds when it opens. Work that deleting
 * the session would leave behind (uncommitted files, unmerged commits) adds
 * one line naming it and the branch, and an "Also delete this worktree"
 * checkbox, off by default. Anything else (no worktree, a clean one that
 * goes anyway, a hand-made checkout, an older daemon, a failed fetch) is the
 * plain dialog. It is usable at once: Delete works before the answer comes.
 */

import { useEffect, useState } from 'react';
import { api } from '../config';
import type { SessionWorktree, SessionWorktreeState } from '../types';
import type { StringKey } from '../i18n/strings';
import { useT, type TVars } from '../i18n/useT';

type Translate = (key: StringKey, vars?: TVars) => string;

/** The dialog's worktree line, or null when there is nothing to say. */
export function worktreeLine(state: SessionWorktreeState | null | undefined, t: Translate): string | null {
  if (!state || state.removable) return null;
  const files = state.uncommitted > 0
    ? t(state.uncommitted === 1 ? 'sessionItem.deleteConfirm.worktree.files.one'
                                : 'sessionItem.deleteConfirm.worktree.files.other', { n: state.uncommitted })
    : null;
  const commits = state.unmerged > 0
    ? t(state.unmerged === 1 ? 'sessionItem.deleteConfirm.worktree.commits.one'
                             : 'sessionItem.deleteConfirm.worktree.commits.other', { n: state.unmerged })
    : null;
  if (!files && !commits) return null;
  const branch = state.branch || 'HEAD';
  if (files && commits) return t('sessionItem.deleteConfirm.worktree.both', { files, commits, branch });
  return t('sessionItem.deleteConfirm.worktree.single', { what: (files || commits) as string, branch });
}

export interface SessionDeleteDialogProps {
  /** The session's project; without it no worktree state is asked for. */
  projectId?: string | null;
  sessionId: string;
  /** The session list's worktree mark; absent = no worktree, nothing asked. */
  worktree?: SessionWorktree | null;
  onCancel: () => void;
  /** `removeWorktree`: the user ticked "Also delete this worktree". */
  onConfirm: (removeWorktree: boolean) => void;
}

export function SessionDeleteDialog({ projectId, sessionId, worktree, onCancel, onConfirm }: SessionDeleteDialogProps) {
  const t = useT();
  const [state, setState] = useState<SessionWorktreeState | null>(null);
  const [removeWorktree, setRemoveWorktree] = useState(false);
  const ask = !!projectId && !!worktree;

  useEffect(() => {
    if (!ask) return;
    let live = true;
    api<{ worktree?: SessionWorktreeState | null }>(
      `/api/v2/agents/${encodeURIComponent(projectId as string)}/sessions/${encodeURIComponent(sessionId)}/worktree`,
    ).then((res) => {
      if (live) setState(res?.worktree ?? null);
    }).catch(() => {
      // An older daemon or a failed fetch: the plain dialog.
    });
    return () => { live = false; };
  }, [ask, projectId, sessionId]);

  const line = worktreeLine(state, t);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={t('sessionItem.deleteConfirm.aria')}
      data-testid="session-delete-confirm"
      className="fixed inset-0 z-[100] flex items-center justify-center bg-black/30"
      onClick={(e) => {
        e.stopPropagation();
        onCancel();
      }}
    >
      <div
        className="max-w-sm w-[320px] surface-float-pop p-4"
        onClick={(e) => e.stopPropagation()}
      >
        <p className="text-body text-primary font-medium mb-1">{t('sessionItem.deleteConfirm.title')}</p>
        <p className="text-caption text-secondary mb-4">
          {t('sessionItem.deleteConfirm.body')}
        </p>
        {line && (
          <div className="mb-4 -mt-2" data-testid="session-delete-worktree">
            <p className="text-caption text-secondary mb-2 [overflow-wrap:anywhere]" data-testid="session-delete-worktree-line">
              {line}
            </p>
            <label className="flex items-center gap-2 cursor-pointer max-md:min-h-[44px]">
              <input
                type="checkbox"
                data-testid="session-delete-worktree-checkbox"
                checked={removeWorktree}
                onChange={(e) => setRemoveWorktree(e.target.checked)}
                onClick={(e) => e.stopPropagation()}
                className="rounded border-border accent-accent"
              />
              <span className="text-body text-primary">{t('sessionItem.deleteConfirm.worktree.remove')}</span>
            </label>
          </div>
        )}
        <div className="flex justify-end gap-2">
          <button
            type="button"
            data-testid="session-delete-cancel"
            onClick={(e) => {
              e.stopPropagation();
              onCancel();
            }}
            className="px-3 py-1.5 text-body rounded-md border border-border text-secondary hover:bg-card-hover"
          >
            {t('sessionItem.deleteConfirm.cancel')}
          </button>
          <button
            type="button"
            data-testid="session-delete-confirm-button"
            onClick={(e) => {
              e.stopPropagation();
              onConfirm(!!line && removeWorktree);
            }}
            className="px-3 py-1.5 text-body rounded-md bg-red-600 text-white hover:bg-red-700"
          >
            {t('sessionItem.delete')}
          </button>
        </div>
      </div>
    </div>
  );
}
