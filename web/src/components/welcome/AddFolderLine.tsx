// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The Projects band when the scan found nothing (1219): one quiet line,
 * Add folder, that opens the system's folder window (desktop app) or the
 * folder browser under it. A pick hands the
 * daemon's rows up; the band then turns into the usual import line.
 */

import { useState } from 'react';
import { FolderPlus, Loader2 } from '../icons';
import { api } from '../../config';
import { useT } from '../../i18n/useT';
import type { FolderCandidatesResponse } from '../../utils/onboarding';
import FolderBrowserPanel from '../FolderBrowserPanel';
import { canPickFolder, pickFolder } from '../../lib/pickFolder';

export default function AddFolderLine({ onAdded }: { onAdded: (picked: FolderCandidatesResponse) => void }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<'unreadable' | 'empty' | null>(null);

  async function add(path: string) {
    if (busy) return;
    setBusy(true);
    setError(null);
    try {
      const picked = await api<FolderCandidatesResponse>(
        `/api/v2/onboarding/folder-candidates?path=${encodeURIComponent(path)}`,
      );
      if (!picked || !Array.isArray(picked.candidates) || picked.candidates.length === 0) {
        setError('empty');
        return;
      }
      onAdded(picked);
    } catch {
      // 403 unreadable, 404 gone: the picker stays open for another choice.
      setError('unreadable');
    } finally {
      setBusy(false);
    }
  }

  async function openPicker() {
    setError(null);
    if (open || !canPickFolder()) { setOpen((v) => !v); return; }
    const pick = await pickFolder();
    if (pick.kind === 'picked') void add(pick.path);
    else if (pick.kind === 'unavailable') setOpen(true);
  }

  return (
    <>
      <button
        type="button"
        onClick={() => { void openPicker(); }}
        aria-expanded={open}
        data-testid="welcome-add-folder"
        className="flex h-12 w-full min-w-0 items-center gap-2.5 px-3.5 text-left text-body font-medium text-secondary transition-colors duration-150 hover:text-primary"
      >
        {busy
          ? <Loader2 size={16} className="h-4 w-4 shrink-0 animate-spin" aria-hidden="true" />
          : <FolderPlus size={16} className="h-4 w-4 shrink-0" aria-hidden="true" />}
        <span className="truncate">{t('importProjects.addFolder')}</span>
      </button>
      {open && (
        <div className="border-t border-border/60" data-testid="welcome-add-folder-browser">
          <FolderBrowserPanel compact onSelect={(path) => { void add(path); }} />
        </div>
      )}
      {error && (
        <p className="px-3.5 pb-2.5 text-caption text-error" role="alert" data-testid="welcome-add-folder-error">
          {t(error === 'empty' ? 'importProjects.addFolder.empty' : 'importProjects.addFolder.unreadable')}
        </p>
      )}
    </>
  );
}
