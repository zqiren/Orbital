// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * A file opened from the project context page, at full size over the whole
 * main area (2026-11-29, owner review: "a full screen display instead of
 * half of the side bar"). It is the app's own file preview (FilePreview) in
 * its panel-header form, the one row the docked and maximized Files view use:
 * Back at the top-left, the file name, the file's own actions and More. A
 * missing or unreadable file shows FilePreview's own fallback under the same
 * row, so Back is never lost. The maximized panel itself covers the whole
 * window (session column included); this covers only the main area, so the
 * session column and its 概览 row stay where they are.
 *
 * The page stays mounted under it (ChatTab), so Back or Esc returns to it
 * exactly as it was: same tab, same list scroll.
 */

import { useEffect, useState } from 'react';
import { useT } from '../../i18n/useT';
import { useFiles } from '../../hooks/useFiles';
import { fetchPathWithFallback } from '../../utils/openPathWithFallback';
import { OpenPathContext } from '../filePreviewContext';
import FilePreview from '../FilePreview';
import type { FileContent } from '../../types';

export default function ContextFileView({ projectId, path, onBack, onOpenPath }: {
  projectId: string;
  /** Workspace-relative path; an abbreviated one resolves as a chat path does. */
  path: string;
  onBack: () => void;
  /** A relative link inside the file opens the file it names, here. */
  onOpenPath: (path: string) => void;
}) {
  const t = useT();
  const { getFileContent, resolvePath, saveFileContent } = useFiles();
  const [shown, setShown] = useState<{ for: string; path: string; content: FileContent | null } | null>(null);
  const [historyTick, setHistoryTick] = useState(0);

  useEffect(() => {
    let live = true;
    void fetchPathWithFallback(
      (p) => getFileContent(projectId, p),
      (p) => resolvePath(projectId, p),
      path,
    ).then((outcome) => {
      if (!live) return;
      setShown(outcome.status === 'ok'
        ? { for: path, path: outcome.path, content: outcome.content }
        : { for: path, path, content: null });
    });
    return () => { live = false; };
  }, [projectId, path, historyTick, getFileContent, resolvePath]);

  const current = shown?.for === path ? shown : null;
  return (
    <div
      data-testid="context-file-view"
      className="sheet-pad-top absolute inset-0 z-[25] flex min-h-0 flex-col bg-dock"
    >
      <OpenPathContext.Provider value={onOpenPath}>
        <div className="flex-1 overflow-hidden min-h-0 flex flex-col">
          <FilePreview
            fileContent={current?.content ?? null}
            loading={current === null}
            selectedPath={current?.path ?? path}
            onSave={(p, c) => saveFileContent(projectId, p, c)}
            history={{ projectId, onChanged: () => setHistoryTick((n) => n + 1) }}
            panelHeader={{ onBack, backLabel: t('context.back') }}
          />
        </div>
      </OpenPathContext.Provider>
    </div>
  );
}
