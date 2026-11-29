// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Sessions with no project (2026-11-29). The hidden scratch project (Quick
 * Tasks) is no longer a row in the project panel; its sessions show in the
 * session column while 工作台 is selected, under a 工作台 header with no
 * project name. Nothing on disk moves: the list is the scratch project's
 * sessions, as before. A new one starts from the Workbench composer (its
 * router falls back to the scratch project), so the header's + (and the
 * column's New session row) put the caret there.
 */

import { Plus } from 'lucide-react';
import { useT } from '../i18n/useT';
import { usePanelDockable } from '../hooks/usePanelState';
import { SessionSidebar } from './SessionSidebar';
import { FOCUS_WORKBENCH_COMPOSER_EVENT } from '../utils/focusComposer';
import type { Project } from '../types';

/** Go to the Workbench (when not there) and put the caret in its composer. */
export function focusWorkbenchComposer(goHome?: () => void): void {
  goHome?.();
  requestAnimationFrame(() => requestAnimationFrame(() => window.dispatchEvent(new Event(FOCUS_WORKBENCH_COMPOSER_EVENT))));
}

/** The column header in that state: 工作台 (the way back to the Workbench
 *  page) and a + that focuses its composer. */
export function HomeColumnHeader({ onHome, onNew, active }: { onHome: () => void; onNew: () => void; active: boolean }) {
  const t = useT();
  return (
    <div className="flex items-center gap-2 min-w-0 px-4 pt-[18px] pb-1.5 shrink-0" data-testid="home-column-header">
      <h1 className="min-w-0 flex">
        <button
          type="button"
          data-testid="home-column-name"
          aria-current={active ? 'page' : undefined}
          onClick={onHome}
          className={`min-w-0 truncate -mx-1.5 px-1.5 py-0.5 rounded-[var(--r-small)] text-left text-title font-semibold text-primary transition-colors hover:bg-chrome-hover ${
            active ? 'bg-session-selected' : ''
          }`}
        >
          {t('workbench.title')}
        </button>
      </h1>
      <button
        type="button"
        data-testid="home-column-new"
        aria-label={t('sessionSidebar.newSessionRow')}
        onClick={onNew}
        className="ml-auto inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-secondary transition-colors hover:bg-chrome-hover hover:text-primary focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
      >
        <Plus size={16} strokeWidth={1.9} aria-hidden="true" />
      </button>
    </div>
  );
}

export default function HomeSessionColumn({ scratch, onOpenSession, onHome, projects }: {
  scratch: Project;
  onOpenSession: (sessionId: string) => void;
  onHome: () => void;
  projects?: Project[];
}) {
  const dockable = usePanelDockable();
  const onNew = () => focusWorkbenchComposer();
  return (
    <aside
      data-testid="home-session-column"
      style={{ width: dockable ? 260 : 220 }}
      className="project-column relative z-[1] flex flex-col shrink-0 min-h-0 pt-chrome"
    >
      <HomeColumnHeader onHome={onHome} onNew={onNew} active />
      <SessionSidebar
        projectId={scratch.project_id}
        selectedSessionId={undefined}
        onSessionSelect={onOpenSession}
        onNewSession={onNew}
        projects={projects}
      />
    </aside>
  );
}
