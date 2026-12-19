// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Sessions with no project (2026-11-29). The hidden scratch project (Quick
 * Tasks) is not a row in the project list; its sessions show in this column
 * under a header with no project name. Nothing on disk moves: the list is
 * the scratch project's sessions, as before.
 *
 * 2026-12-17 (the New session page split from the Workbench): the header
 * reads 无项目 / No project and opens the New session page; the column rests
 * on that page (and inside a session with no project, as ProjectDetail's
 * column). Its New session row (#208) no longer mints a blank session: it
 * returns to the New session page's empty composer, and nothing is created
 * until a send. The folded rail has none, as a project's rail has none.
 *
 * 2026-11-30: on the New session page the column rests folded to its rail on
 * every arrival (from a project, a session or a reload); the chevron opens
 * it and its handle folds it again. The open state is not remembered here,
 * and the projects' per-device fold (utils/sessionColumn) is never read or
 * written. Inside a session with no project the column is ProjectDetail's.
 */

import { useState } from 'react';
import { useT } from '../i18n/useT';
import { usePanelDockable } from '../hooks/usePanelState';
import { SessionRail, SessionSidebar } from './SessionSidebar';
import SessionColumnEdge, { SessionColumnHandle } from './SessionColumnEdge';
import { useAppShortcut } from '../hooks/usePanelShortcuts';
import type { Project } from '../types';

/** The column header in that state: 无项目 / No project; it opens the New
 *  session page (the column's own start). Never drawn as selected. */
export function HomeColumnHeader({ onHome }: { onHome: () => void; active?: boolean }) {
  const t = useT();
  return (
    <div className="flex items-center gap-2 min-w-0 px-4 pt-[18px] pb-1.5 shrink-0" data-testid="home-column-header">
      <h1 className="min-w-0 flex">
        <button
          type="button"
          data-testid="home-column-name"
          onClick={onHome}
          className="min-w-0 truncate -mx-1.5 px-1.5 py-0.5 rounded-[var(--r-small)] text-left text-title font-semibold text-primary transition-colors hover:bg-chrome-hover"
        >
          {t('newSession.noProject')}
        </button>
      </h1>
    </div>
  );
}

export default function HomeSessionColumn({ scratch, onOpenSession, onHome, onNewSession, projects }: {
  scratch: Project;
  onOpenSession: (sessionId: string) => void;
  /** The header: the New session page. */
  onHome: () => void;
  /** The New session row: the New session page's empty composer. */
  onNewSession: () => void;
  projects?: Project[];
}) {
  const t = useT();
  const dockable = usePanelDockable();
  const [collapsed, setCollapsed] = useState(true);
  // 2026-12-19: ⌘⇧B / Ctrl+Shift+B, as the rail and the handle.
  useAppShortcut('sessions', () => setCollapsed((c) => !c));
  if (collapsed) {
    return (
      <aside
        data-testid="session-rail"
        aria-label={t('newSession.noProject')}
        className="project-rail relative z-[1] w-5 shrink-0 min-h-0 pt-chrome"
      >
        <SessionColumnEdge />
        <SessionRail projectId={scratch.project_id} onExpand={() => setCollapsed(false)} />
      </aside>
    );
  }
  return (
    <aside
      data-testid="home-session-column"
      style={{ width: dockable ? 260 : 220 }}
      className="project-column relative z-[1] flex flex-col shrink-0 min-h-0 pt-chrome"
    >
      <SessionColumnEdge />
      <HomeColumnHeader onHome={onHome} />
      <SessionSidebar
        projectId={scratch.project_id}
        selectedSessionId={undefined}
        onSessionSelect={onOpenSession}
        onNewSession={onNewSession}
        projects={projects}
      />
      {/* The project column's fold handle (ProjectDetail). */}
      <SessionColumnHandle label={t('sessionSidebar.collapse')} onCollapse={() => setCollapsed(true)} />
    </aside>
  );
}
