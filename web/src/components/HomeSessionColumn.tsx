// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Sessions with no project (2026-11-29). The hidden scratch project (Quick
 * Tasks) is no longer a row in the project panel; its sessions show in the
 * session column while 工作台 is selected, under a 工作台 header with no
 * project name. Nothing on disk moves: the list is the scratch project's
 * sessions, as before. A new one starts from the Workbench composer (its
 * router falls back to the scratch project), so the column's New session row
 * puts the caret there; it is the one way to start one here (no header +).
 * The column folds to the same rail as a project's, under the same per-device
 * fold (utils/sessionColumn).
 */

import { useState } from 'react';
import { ChevronLeft } from 'lucide-react';
import { useT } from '../i18n/useT';
import { usePanelDockable } from '../hooks/usePanelState';
import { SessionRail, SessionSidebar } from './SessionSidebar';
import { FOCUS_WORKBENCH_COMPOSER_EVENT } from '../utils/focusComposer';
import { readSessionColumnCollapsed, writeSessionColumnCollapsed } from '../utils/sessionColumn';
import type { Project } from '../types';

/** Go to the Workbench (when not there) and put the caret in its composer. */
export function focusWorkbenchComposer(goHome?: () => void): void {
  goHome?.();
  requestAnimationFrame(() => requestAnimationFrame(() => window.dispatchEvent(new Event(FOCUS_WORKBENCH_COMPOSER_EVENT))));
}

/** The column header in that state: 工作台, the way back to the Workbench page. */
export function HomeColumnHeader({ onHome, active }: { onHome: () => void; active: boolean }) {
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
    </div>
  );
}

export default function HomeSessionColumn({ scratch, onOpenSession, onHome, projects }: {
  scratch: Project;
  onOpenSession: (sessionId: string) => void;
  onHome: () => void;
  projects?: Project[];
}) {
  const t = useT();
  const dockable = usePanelDockable();
  const [collapsed, setCollapsedState] = useState(readSessionColumnCollapsed);
  function setCollapsed(next: boolean) {
    setCollapsedState(next);
    writeSessionColumnCollapsed(next);
  }
  const onNew = () => focusWorkbenchComposer();
  if (collapsed) {
    return (
      <aside
        data-testid="session-rail"
        aria-label={t('workbench.title')}
        className="project-rail relative z-[1] w-5 shrink-0 min-h-0 pt-chrome"
      >
        <SessionRail projectId={scratch.project_id} onExpand={() => setCollapsed(false)} onNewSession={onNew} />
      </aside>
    );
  }
  return (
    <aside
      data-testid="home-session-column"
      style={{ width: dockable ? 260 : 220 }}
      className="project-column relative z-[1] flex flex-col shrink-0 min-h-0 pt-chrome"
    >
      <HomeColumnHeader onHome={onHome} active />
      <SessionSidebar
        projectId={scratch.project_id}
        selectedSessionId={undefined}
        onSessionSelect={onOpenSession}
        onNewSession={onNew}
        projects={projects}
      />
      {/* The project column's fold handle, verbatim (ProjectDetail). */}
      <button
        type="button"
        data-testid="session-column-handle"
        aria-label={t('sessionSidebar.collapse')}
        aria-expanded={true}
        onClick={() => setCollapsed(true)}
        className="absolute top-[calc(50%+var(--chrome-top)/2)] -right-3 z-10 flex h-9 w-[18px] -translate-y-1/2 items-center justify-center rounded-full border border-border bg-card text-secondary transition-[color,background-color] duration-150 hover:bg-card-hover hover:text-primary focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
      >
        <ChevronLeft size={12} strokeWidth={2.25} aria-hidden="true" />
      </button>
    </aside>
  );
}
