// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * 最近 / Recent on the New session page: the five most recent sessions of any
 * project (recentModel), then, behind "Show more", every other session with
 * no project — this is their home (2026-12-24); a project's own are under it
 * in the sidebar. Pinned ones lead that second part. A session with no project
 * that is also a card above is listed there too, since a card has no menu.
 *
 * A row does what the sidebar's session rows do, with the same menu
 * (SessionMenu) and the same calls (sessionOps). The rest of a project's list
 * is `GET /projects/{id}/sessions` (it does not page: the steps are here).
 */

import { useMemo, useRef, useState } from 'react';
import type { Project, SessionListEntry } from '../../types';
import { useT } from '../../i18n/useT';
import { sessionOps, useListedSessions } from '../../hooks/useSessions';
import { markUnread, resolveMarkedUnread, useUnreadFlags } from '../../hooks/useSeenReplies';
import { patchFeedSession } from '../../hooks/useWorkbenchFeed';
import { seenKey } from '../../utils/sessionUnread';
import { sessionSearchTitle } from '../../utils/sessionGroups';
import { formatRelativeTime } from '../../utils/relativeTime';
import { SIDEBAR_MORE_ROWS } from '../../utils/sidebarRows';
import { sessionRowState, type RowState } from '../sessionStatus';
import { useSessionRows } from '../sessionSelect/useSessionRows';
import SessionsToProjectSheet from '../sessionSelect/SessionsToProjectSheet';
import { SessionMark } from '../SessionStatusGlyph';
import SessionMenu from '../SessionMenu';
import SessionRenameInput from '../SessionRenameInput';
import AgentGlyph from '../welcome/AgentGlyph';
import { olderNoProject, type RecentItem } from './recentModel';

export interface RecentListProps {
  /** The first five (buildRecent). */
  recent: readonly RecentItem[];
  projects: readonly Project[];
  scratch: Project | null;
  agentName: (slug: string) => string;
  /** Cards are above: a wider gap. */
  after: boolean;
  onOpen: (projectId: string, sessionId: string) => void;
  /** A move that left the session or its files behind, in words. */
  onNotice: (text: string) => void;
}

export default function RecentList({
  recent, projects, scratch, agentName, after, onOpen, onNotice,
}: RecentListProps) {
  const t = useT();
  const [extra, setExtra] = useState(0);
  const scratchId = scratch?.project_id ?? null;
  const { sorted, unreadOf } = useSessionRows({ projectId: scratchId });
  const flags = useUnreadFlags();
  const listed = useListedSessions(recent.filter((r) => r.projectId !== scratchId));
  const older = useMemo(() => olderNoProject(sorted, recent, scratchId), [sorted, recent, scratchId]);
  if (recent.length === 0 && older.length === 0) return null;

  const row = (item: RecentItem) => {
    const mine = item.projectId === scratchId;
    const session = mine
      ? sorted.find((s) => s.session_id === item.sessionId)
      : listed(item.projectId, item.sessionId);
    // A project's session here is at rest by definition (a live one is a
    // card); only a mark made on this row is news until its card arrives.
    const unread = !!session && (mine
      ? unreadOf(session)
      : resolveMarkedUnread(flags, item.projectId, seenKey(session), false));
    return (
      <RecentRow
        key={item.sessionId}
        item={item}
        session={session}
        state={session && mine ? sessionRowState(session, unread) : { kind: unread ? 'unread' : 'idle' }}
        unread={unread}
        noProject={mine}
        projects={projects}
        agentName={agentName}
        onOpen={onOpen}
        onNotice={onNotice}
      />
    );
  };

  return (
    <section
      className={`wb-recent${after ? ' is-after' : ''}`}
      aria-labelledby="wb-recent-label"
      data-testid="workbench-recent"
    >
      <h2 id="wb-recent-label" className="wb-rlabel">{t('workbench.recent')}</h2>
      <ul className="wb-rlist">
        {recent.map(row)}
        {older.slice(0, extra).map(row)}
      </ul>
      {older.length > extra && (
        <button
          type="button"
          className="wb-rrow wb-rmore"
          data-testid="workbench-recent-more"
          onClick={() => setExtra((n) => n + SIDEBAR_MORE_ROWS)}
        >
          <span aria-hidden="true" />
          {t('sessionSidebar.showMore')}
        </button>
      )}
    </section>
  );
}

interface RecentRowProps extends Pick<RecentListProps, 'projects' | 'agentName' | 'onOpen' | 'onNotice'> {
  item: RecentItem;
  /** Its entry in its project's list; until that is read, no menu. */
  session: SessionListEntry | undefined;
  state: RowState;
  unread: boolean;
  noProject: boolean;
}

function RecentRow({
  item, session, state, unread, noProject, projects, agentName, onOpen, onNotice,
}: RecentRowProps) {
  const t = useT();
  const { projectId, sessionId } = item;
  const [focused, setFocused] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [moveOpen, setMoveOpen] = useState(false);
  const [sheet, setSheet] = useState<HTMLElement | null>(null);
  const [editing, setEditing] = useState(false);
  // The picker and the sheet open under the ⋯, which sits over the time.
  const endRef = useRef<HTMLSpanElement>(null);
  // Hover is the stylesheet's: a row that moves away under the pointer (just
  // pinned) never hears the pointer leave.
  const shown = !editing && (focused || menuOpen || moveOpen || !!sheet);
  const title = (session?.name && sessionSearchTitle(session)) || item.title || t('workbench.card.untitled');

  /** As in the sidebar, a refused change is logged and the list says what is. */
  async function run(what: string, op: () => Promise<unknown>) {
    try {
      await op();
    } catch (e) {
      console.error(`Failed to ${what} session`, e);
    }
  }
  const rename = (name: string) => run('rename', async () => {
    await sessionOps.rename(projectId, sessionId, name);
    patchFeedSession(projectId, sessionId, { name });
  });
  const move = async (id: string, to: string) => {
    const res = await sessionOps.move(projectId, id, to);
    patchFeedSession(projectId, id, { project_id: res.project_id });
    return res;
  };

  const cells = (
    <>
      <AgentGlyph slug={item.agent ?? 'orbital'} size={16} title={item.agent ? agentName(item.agent) : 'Orbital'} />
      {noProject ? (
        <span className="wb-rproj none" title={t('newSession.noProject')}>{t('newSession.noProject')}</span>
      ) : (
        <span className="wb-rproj" title={item.projectName}>{item.projectName}</span>
      )}
      {editing ? (
        <SessionRenameInput
          name={title}
          onRename={(name) => void rename(name)}
          onClose={() => setEditing(false)}
          className="wb-rname"
        />
      ) : (
        <span className="wb-rtitle" title={title}>{title}</span>
      )}
      {(state.kind !== 'idle' || session?.pinned) && (
        <span className="wb-rmark"><SessionMark state={state} pinned={!!session?.pinned} /></span>
      )}
      <span ref={endRef} className="wb-rtime">{formatRelativeTime(item.time, t)}</span>
    </>
  );

  return (
    <li
      className={`wb-ritem${session && !editing ? ' has-menu' : ''}${shown ? ' is-on' : ''}`}
      onFocus={(e) => { if (e.target.matches(':focus-visible')) setFocused(true); }}
      onBlur={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) setFocused(false); }}
      onContextMenu={session && !editing ? (e) => { e.preventDefault(); setMenuOpen(true); } : undefined}
    >
      {editing ? <div className="wb-rrow">{cells}</div> : (
        <button
          type="button"
          className="wb-rrow"
          data-testid={`workbench-recent-${sessionId}`}
          onClick={() => onOpen(projectId, sessionId)}
        >
          {cells}
        </button>
      )}
      {session && (
        <SessionMenu
          session={session}
          label={title}
          shown={shown}
          hidden={editing}
          open={menuOpen}
          onOpenChange={setMenuOpen}
          moveOpen={moveOpen}
          onMoveOpenChange={setMoveOpen}
          anchorRef={endRef}
          placement="below"
          intoView
          unread={unread}
          projectId={projectId}
          onPin={(id, pinned) => run('pin', () => sessionOps.pin(projectId, id, pinned))}
          onRename={() => setEditing(true)}
          onMarkUnread={() => void markUnread(projectId, seenKey(session))}
          onMove={(to) => {
            setMoveOpen(false);
            if (to !== projectId) void run('move', () => move(sessionId, to));
          }}
          moveProjects={projects}
          onNewProject={(_, anchor) => setSheet(anchor)}
          onDelete={(id, opts) => run('delete', async () => {
            await sessionOps.remove(projectId, id, opts);
            patchFeedSession(projectId, id, null);
          })}
        />
      )}
      {sheet && session && (
        <SessionsToProjectSheet
          anchor={sheet}
          placement="below"
          projectId={projectId}
          fromScratch={noProject}
          sessions={() => [session]}
          move={move}
          onStarted={() => setSheet(null)}
          onSettled={(failed, copyFailed) => {
            if (failed.length) onNotice(t('sessionSelect.failed.one', { n: failed.length }));
            else if (copyFailed) onNotice(t('sessionSelect.copyFailed'));
          }}
          onClose={() => setSheet(null)}
        />
      )}
    </li>
  );
}
