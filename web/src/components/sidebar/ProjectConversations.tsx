// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * ProjectConversations — an open project's conversations, in place in the
 * desktop sidebar (2026-12-24). Which rows and in what order:
 * utils/sidebarRows. The rows and what they can do (⋯ and right-click menus,
 * rename, ticking several to move them): sessionSelect/useSessionRows.
 *
 * Folding the project unmounts this, so "Show more" starts over.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import type { Project, SessionListEntry } from '../../types';
import { useT } from '../../i18n/useT';
import type { SessionFilter } from '../../utils/sessionGroups';
import { SIDEBAR_MORE_ROWS, sidebarRows } from '../../utils/sidebarRows';
import { useSessionRows } from '../sessionSelect/useSessionRows';

export interface ProjectConversationsProps {
  projectId: string;
  projects: readonly Project[];
  /** The conversation in the main area, when it is this project's. */
  openId: string | null;
  /** Draw it as current (false while a page of the project is up). */
  current: boolean;
  activeOnly: boolean;
  kind: SessionFilter;
  /** The guide line down the left (a project's rows; not No project's). */
  guide: boolean;
  onOpen: (projectId: string, sessionId: string) => void;
  onDeleted: (projectId: string, sessionId: string, remaining: SessionListEntry[]) => void;
  onMoved: (projectId: string, sessionId: string, toProjectId: string) => void;
  /** Start one here: the only row of a project that has none. */
  onNew: (projectId: string) => void;
  selectionHere: boolean;
  onSelectionStart: (projectId: string) => void;
  /** Where the selection bar goes: the foot of the column. */
  foot: HTMLElement | null;
}

export default function ProjectConversations({
  projectId, projects, openId, current, activeOnly, kind, guide,
  onOpen, onDeleted, onMoved, onNew, selectionHere, onSelectionStart, foot,
}: ProjectConversationsProps) {
  const t = useT();
  const [extra, setExtra] = useState(0);
  const [asked, setAsked] = useState(false);
  // Stable handlers: the rows are memoized, and the sidebar re-renders on
  // every status event.
  const live = useRef({ onOpen, onDeleted, onMoved, onSelectionStart });
  useEffect(() => { live.current = { onOpen, onDeleted, onMoved, onSelectionStart }; });
  const select = useCallback((sid: string) => live.current.onOpen(projectId, sid), [projectId]);
  const deleted = useCallback(
    (sid: string, remaining: SessionListEntry[]) => live.current.onDeleted(projectId, sid, remaining), [projectId]);
  const moved = useCallback((sid: string, to: string) => live.current.onMoved(projectId, sid, to), [projectId]);
  const ticking = useCallback(() => live.current.onSelectionStart(projectId), [projectId]);
  const { sessions, sorted, loading, unreadOf, renderRow, renderGroup, overlay } = useSessionRows({
    projectId,
    selectedSessionId: current ? openId : null,
    onSessionSelect: select,
    onSessionDeleted: deleted,
    projects,
    onSessionMoved: moved,
    dense: true,
    selectionHere,
    onSelectionStart: ticking,
  });
  // "No conversations" is only known once a listing has answered.
  if (loading && !asked) setAsked(true);
  const { rows, hidden } = useMemo(
    () => sidebarRows({ sorted, unreadOf, openId, activeOnly, kind, extra }),
    [sorted, unreadOf, openId, activeOnly, kind, extra],
  );
  // A conversation opened from elsewhere (the search, the Workbench) comes
  // into view, once its row is there; one clicked here already is.
  const listRef = useRef<HTMLDivElement>(null);
  const listed = current && openId !== null && sessions.some((s) => s.session_id === openId) ? openId : null;
  useEffect(() => {
    if (listed) listRef.current?.querySelector('.is-sel')?.scrollIntoView?.({ block: 'nearest' });
  }, [listed]);
  const none = asked && !loading && sessions.length === 0;

  return (
    <div data-testid={`project-sessions-${projectId}`}>
      <div ref={listRef} className={guide ? 'side-kids has-guide' : 'side-kids'}>
        {rows.map((n) => (n.type === 'session' ? renderRow(n.session) : renderGroup(n.group)))}
      </div>
      {none && (
        <button
          type="button"
          data-testid={`sidebar-new-in-${projectId}`}
          onClick={() => onNew(projectId)}
          className="side-row side-conv is-quiet"
        >
          <span className="session-mark" aria-hidden="true" />
          <span className="min-w-0 truncate text-caption">{t('sessionSidebar.newSessionRow')}</span>
        </button>
      )}
      {hidden > 0 && (
        <button
          type="button"
          data-testid={`sidebar-show-more-${projectId}`}
          onClick={() => setExtra((n) => n + SIDEBAR_MORE_ROWS)}
          className="side-row side-conv is-quiet"
        >
          <span className="session-mark" aria-hidden="true" />
          <span className="min-w-0 truncate text-caption">{t('sessionSidebar.showMore')}</span>
        </button>
      )}
      {foot && createPortal(overlay, foot)}
    </div>
  );
}
