// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Sessions with no project (2026-11-29). The hidden scratch project (Quick
 * Tasks) is no longer a row in the project list; its sessions show in the
 * session column while 工作台 is selected, under a 工作台 header with no
 * project name. Nothing on disk moves: the list is the scratch project's
 * sessions, as before.
 *
 * #208 (reverses 2026-11-30, which left this column without one): the column
 * has the New session row a project's column has, doing what that row does
 * in the scratch project (it has no context page): mint a blank session
 * (`useMintBlankSession`, the mint half of `useSessionNav.newSession`) and
 * open it with `onOpenSession`, the way any of its sessions opens. Shown in a
 * keyless install too, as a project's row is. The folded rail has none, as a
 * project's rail has none. The Workbench composer still starts one as well.
 *
 * 2026-11-30: on the Workbench page the column rests folded to its rail on
 * every arrival (from a project, a session or a reload); the chevron opens
 * it and its handle folds it again. The open state is not remembered here,
 * and the projects' per-device fold (utils/sessionColumn) is never read or
 * written. Inside a session with no project the column is ProjectDetail's.
 */

import { useState } from 'react';
import { useT } from '../i18n/useT';
import { usePanelDockable } from '../hooks/usePanelState';
import { useMintBlankSession } from '../hooks/useSessionNav';
import { SessionRail, SessionSidebar } from './SessionSidebar';
import SessionColumnEdge, { SessionColumnHandle } from './SessionColumnEdge';
import type { Project } from '../types';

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
  const [collapsed, setCollapsed] = useState(true);
  const mintBlankSession = useMintBlankSession(scratch.project_id);
  async function handleNewSession() {
    const id = await mintBlankSession();
    if (id) onOpenSession(id);
  }
  if (collapsed) {
    return (
      <aside
        data-testid="session-rail"
        aria-label={t('workbench.title')}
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
      <HomeColumnHeader onHome={onHome} active />
      <SessionSidebar
        projectId={scratch.project_id}
        selectedSessionId={undefined}
        onSessionSelect={onOpenSession}
        onNewSession={() => void handleNewSession()}
        projects={projects}
      />
      {/* The project column's fold handle (ProjectDetail). */}
      <SessionColumnHandle label={t('sessionSidebar.collapse')} onCollapse={() => setCollapsed(true)} />
    </aside>
  );
}
