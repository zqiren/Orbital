// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Upload one file into a project's workspace (`POST /files/upload`).
 *
 * Lifted out of FileExplorer (spec 137 gap 2) so the workspace panel's Files
 * view can offer the same affordance the old Files tab had, from one
 * implementation: the same relay-only 10 MB cap, the same relay auth header, the same
 * error text.
 */
import { useCallback, useState } from 'react';
import { BASE_URL } from '../config';
import { uploadCap } from '../lib/attachment-upload';
import { useT } from '../i18n/useT';
import { useFilesSession } from './filesSession';
import { withFilesSession } from './useFiles';

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export interface WorkspaceUpload {
  /** Resolves true once the file is on disk; false on a size/HTTP error (see `error`). */
  upload: (file: File) => Promise<boolean>;
  uploading: boolean;
  error: string | null;
  clearError: () => void;
}

/**
 * `sessionId` (a worktree session): the file lands in that worktree, where
 * the files panel's tree is. Defaults to the surrounding worktree session
 * (`useFilesSession`); an explicit value wins, for a caller that sits above
 * its own provider.
 */
export function useWorkspaceUpload(projectId: string, sessionId?: string): WorkspaceUpload {
  const t = useT();
  const scoped = useFilesSession();
  const filesSession = sessionId ?? scoped;
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const upload = useCallback(
    async (file: File): Promise<boolean> => {
      if (file.size > uploadCap()) {
        setError(t('fileExplorer.tooLarge', { size: formatSize(file.size) }));
        return false;
      }
      setUploading(true);
      setError(null);
      try {
        const formData = new FormData();
        formData.append('file', file);
        const url = withFilesSession(`${BASE_URL}/api/v2/projects/${encodeURIComponent(projectId)}/files/upload`, filesSession);
        const response = await fetch(url, { method: 'POST', body: formData });
        if (!response.ok) {
          const body = await response.text();
          let detail: string;
          try {
            const parsed = JSON.parse(body);
            detail = parsed.detail ?? body;
          } catch {
            detail = body;
          }
          throw new Error(detail || t('fileExplorer.uploadFailed'));
        }
        return true;
      } catch (err) {
        setError(err instanceof Error ? err.message : t('fileExplorer.uploadFailed'));
        return false;
      } finally {
        setUploading(false);
      }
    },
    // `t` is a fresh closure per render; the locale it reads is what matters.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [projectId, filesSession],
  );

  const clearError = useCallback(() => setError(null), []);

  return { upload, uploading, error, clearError };
}
