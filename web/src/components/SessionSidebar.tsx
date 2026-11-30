// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * SessionSidebar — the session half of the project column (spec 137, the
 * folder shell: name, state, status line, then this). It fills whatever room
 * the column gives it; the column owns the width, the tint and the absence of
 * any border. It sits directly on the column tint: the status line above it is
 * the column's ONE white card (spec 137 round 4 — a full-height white session
 * card read as a second panel and clashed with the pinned project list's
 * square corner).
 *
 * Header (item 157, 2026-11-04 — reverses the 2026-10-28 "always shown"
 *   call): "会话 · N" with a filter icon at its right (tooltip 筛选; a
 *   chevron until 2026-11-18, when chevrons came to mean "collapse this
 *   column"). It expands the All | Chats | Automations control inline under the
 *   header; open/closed and the choice are remembered per device. A filter
 *   other than All while the control is closed reads in the header itself
 *   ("会话 · 自动任务 · 4") with the icon in accent — no pill, no row.
 * Body: pinned rows first (spec 067), then everything else most recent first.
 *   Sessions a schedule, a file watch or the queue fired are folded into ONE
 *   row per automation, sitting where its latest run was (see
 *   utils/sessionGroups). Spec 066 4b had parked them in a section below the
 *   chats so hundreds of identical runs stopped burying the conversations —
 *   but in a project with hundreds of chats that put them a long scroll away.
 *   One row per automation un-buries the chats without hiding the
 *   automations, and the filter makes either half one click away. A session's
 *   state is derived purely from its current condition
 *   (running/waiting/idle/error/pending_approval/new_session).
 * Cap (session import, 2026-10-21): only the 50 most recent rows below the
 *   pins render, then a "Show older (n)" row that reveals the rest for this
 *   project until the sidebar moves to another one. Importing a heavy Claude
 *   Code / Codex history can add hundreds of rows; the cap applies to the whole
 *   list, imported or not. An automation group counts as one row; n counts
 *   the sessions behind the hidden rows. Inside an opened group the same cap
 *   applies at 5 runs (spec 201), with its own "Show older (n)" row; closing
 *   the group resets it.
 * First row (item 157): "+ 新建会话", styled like a session row on a white
 *   tint (--card / --elevated), sticky at the top while the list scrolls. The
 *   bottom button is gone. Calls onNewSession (no implementation here).
 *
 * ALL sessions are listed regardless of origin. A collapsed automation group
 * still shows its active runs and the selected one, so nothing live or open
 * is ever hidden.
 *
 * Unread badge (spec 108, moved into the daemon by spec 154): a row whose
 * agent replied after the user's last message, and whose reply the user has
 * not checked on any device, carries a dot (`hasUnseenReply` = the one
 * `isUnchecked` predicate, with its 14-day window). The row being viewed
 * never shows it — its reply is checked the moment the list learns of it —
 * and the user's own newer message clears it without a write. An automation
 * group's header shows how many of its runs that are not rendered wait on the
 * user (a number) (spec 150, folded into 154; spec 201).
 *
 * Selection is CONTROLLED: the highlighted (active) session is driven by the
 * `selectedSessionId` prop, NOT an internal hook. ChatTab owns the single
 * source of truth (route.sessionId, resolved from route → persisted →
 * most-recent) and passes it down, so the sidebar highlight can never disagree
 * with the conversation being shown. Persistence (useSession.setActiveSessionId)
 * is owned by ChatTab too — the sidebar only reports selections via
 * onSessionSelect.
 *
 * Props:
 *   projectId         — passed to useSessions for the session list.
 *   selectedSessionId — the active session_id to highlight (from ChatTab's
 *                       route resolution). null/undefined → no row highlighted.
 *   onNewSession      — called when the user clicks "+ new session".
 *   onSessionSelect   — called with the clicked session_id; ChatTab updates the
 *                       route and persists.
 */

import { useCallback, useEffect, useMemo, useState } from 'react';
import { ChevronDown, ChevronRight, Clock, FolderSearch, Layers, ListFilter, ListOrdered, PanelRight, Plus, Settings } from 'lucide-react';
import { useSessions } from '../hooks/useSessions';
import { useSeenReplies } from '../hooks/useSeenReplies';
import { hasUnseenReply, seenKey } from '../utils/sessionUnread';
import { isWaiting } from '../utils/waitingOnYou';
import type { Project, SessionListEntry } from '../types';
import { SessionListItem } from './SessionListItem';
import { formatRelativeTime } from '../utils/relativeTime';
import { getStatusDisplay, rowDisplayStatus } from './sessionStatus';
import {
  buildSessionList,
  type AutomationGroup,
  type SessionFilter,
} from '../utils/sessionGroups';
import type { StringKey } from '../i18n/strings';
import { useT } from '../i18n/useT';

const FILTER_KEY = 'orbital:sessionSidebar.filter';
const FILTER_OPEN_KEY = 'orbital:sessionSidebar.filterOpen';

/** Rows shown below the pins before "Show older (n)". */
const SESSION_ROW_CAP = 50;

/** Runs an opened automation group shows before its own "Show older (n)"
 * (spec 201): one daily task reached 130 runs, a wall in one click. */
const GROUP_RUN_CAP = 5;

const FILTERS: { key: SessionFilter; labelKey: StringKey }[] = [
  { key: 'all', labelKey: 'sessionSidebar.filter.all' },
  { key: 'chats', labelKey: 'sessionSidebar.filter.chats' },
  { key: 'automations', labelKey: 'sessionSidebar.automations' },
];

const GROUP_KIND_KEY: Record<AutomationGroup['kind'], StringKey> = {
  queue: 'sessionItem.kind.queue',
  schedule: 'sessionItem.kind.schedule',
  file_watch: 'sessionItem.kind.fileWatch',
};

/** The group header states its kind with an icon (labelled by the same
 * strings the row chips use) rather than a text chip: at 260px the chip cost
 * the automation's NAME most of its room. */
const GROUP_KIND_ICON = {
  queue: ListOrdered,
  schedule: Clock,
  file_watch: FolderSearch,
} as const;

function readFilterOpen(): boolean {
  try {
    return localStorage.getItem(FILTER_OPEN_KEY) === '1';
  } catch {
    return false;
  }
}

function readFilter(): SessionFilter {
  try {
    const v = localStorage.getItem(FILTER_KEY);
    return v === 'chats' || v === 'automations' ? v : 'all';
  } catch {
    return 'all'; // storage unavailable (private/locked-down webview)
  }
}

export interface SessionSidebarProps {
  projectId: string | null;
  selectedSessionId?: string | null;
  onNewSession?: () => void;
  onSessionSelect?: (sessionId: string) => void;
  /**
   * Called after a session is successfully deleted. ChatTab uses this to
   * navigate away when the deleted session was the one being viewed. Receives
   * the deleted session_id and the list of session_ids that REMAIN (already
   * pruned), so the caller can navigate to the most-recent remaining session.
   */
  onSessionDeleted?: (deletedId: string, remaining: SessionListEntry[]) => void;
  /**
   * Spec 137: a page (Tasks, Settings) fills the right area. The selected
   * session is then only where the user came from, so its row drops to the
   * faint "was here" mark instead of the selected fill.
   */
  pageOpen?: boolean;
  /** Spec 180: every project, sidebar order — the 移动到项目… picker. */
  projects?: readonly Project[];
  /** Spec 180: a session moved to another project (same id). */
  onSessionMoved?: (sessionId: string, toProjectId: string) => void;
  /**
   * 2026-11-29: the 概览 row at the very top of the panel, the way back to
   * the project's context page from a chat. `active` while the page (or a
   * file opened from it) shows. Absent under 工作台 and on the phone.
   */
  overview?: { active: boolean; onOpen: () => void };
}

/** The row's fold-out (workbench.css `.session-row.is-gone`). */
const MOVE_FOLD_MS = 340;

export function SessionSidebar({
  projectId,
  selectedSessionId,
  onNewSession,
  onSessionSelect,
  onSessionDeleted,
  pageOpen = false,
  projects,
  onSessionMoved,
  overview,
}: SessionSidebarProps) {
  const { sessions, loading, renameSession, pinSession, deleteSession, moveSession } =
    useSessions(projectId);
  const t = useT();

  // Spec 108: the per-device "which reply have I shown" map. The row being
  // viewed is marked seen whenever the list carries a newer reply for it, so
  // a reply that lands while the user is looking never badges later.
  const { seenAt, markSeen } = useSeenReplies(projectId, sessions);
  useEffect(() => {
    if (!selectedSessionId) return;
    const row = sessions.find((s) => s.session_id === selectedSessionId);
    if (!row?.last_reply_at) return;
    const key = seenKey(row);
    const seen = seenAt(key);
    if (seen === undefined || Date.parse(row.last_reply_at) > Date.parse(seen)) {
      markSeen(key, row.last_reply_at);
    }
  }, [selectedSessionId, sessions, seenAt, markSeen]);

  // One unified list of ALL sessions: pinned rows first (spec 067), then
  // last-activity descending (most recent first) WITHIN each group. Null/
  // missing timestamps sort last. Sort a copy so we never mutate the hook's
  // array. Bug #48 (fix D): memoized (with stable useCallback handlers below)
  // so an agent.status-triggered refresh doesn't re-sort and re-render every
  // row on unrelated parent renders.
  //
  // A pin outranks liveness deliberately: a running-but-unpinned session stays
  // below the pins and is found by its status glyph, not by its position. The
  // alternative (float running rows above pins) would let the top of the list
  // move on its own, which is half of what pinning exists to stop.
  const sortedSessions: SessionListEntry[] = useMemo(
    () =>
      [...sessions].sort((a, b) => {
        if (!!a.pinned !== !!b.pinned) return a.pinned ? -1 : 1;
        const ta = a.last_activity_at ? Date.parse(a.last_activity_at) : NaN;
        const tb = b.last_activity_at ? Date.parse(b.last_activity_at) : NaN;
        const va = Number.isNaN(ta) ? -Infinity : ta;
        const vb = Number.isNaN(tb) ? -Infinity : tb;
        return vb - va;
      }),
    [sessions],
  );

  const [filter, setFilter] = useState<SessionFilter>(readFilter);
  const [filterOpen, setFilterOpen] = useState<boolean>(readFilterOpen);
  const toggleFilterOpen = useCallback(() => {
    setFilterOpen((open) => {
      const next = !open;
      try {
        localStorage.setItem(FILTER_OPEN_KEY, next ? '1' : '0');
      } catch {
        /* storage unavailable — still toggles for this visit */
      }
      return next;
    });
  }, []);
  const chooseFilter = useCallback((next: SessionFilter) => {
    setFilter(next);
    try {
      localStorage.setItem(FILTER_KEY, next);
    } catch {
      /* storage unavailable — the filter still works for this visit */
    }
  }, []);

  // Pinned rows (any kind — a pin is the user saying "keep this at the top"),
  // then the rest in the order above, with each automation's runs folded into
  // one group node.
  const { pinned, nodes, counts } = useMemo(
    () => buildSessionList(sortedSessions, filter),
    [sortedSessions, filter],
  );

  // The cap. Revealed per project and in memory only: the reveal belongs to
  // the project it was clicked in, so switching projects starts capped again.
  const [showOlderFor, setShowOlderFor] = useState<string | null>(null);
  const showAll = projectId !== null && showOlderFor === projectId;
  const { shownNodes, olderCount } = useMemo(() => {
    if (showAll || nodes.length <= SESSION_ROW_CAP) return { shownNodes: nodes, olderCount: 0 };
    const hidden = nodes.slice(SESSION_ROW_CAP);
    return {
      shownNodes: nodes.slice(0, SESSION_ROW_CAP),
      olderCount: hidden.reduce(
        (n, node) => n + (node.type === 'session' ? 1 : node.group.runs.length),
        0,
      ),
    };
  }, [nodes, showAll]);

  // Which automation groups are open. Not persisted: a group is opened to look
  // something up, and a sidebar that remembers every expansion drifts back to
  // the wall of runs this grouping exists to remove.
  const [openGroups, setOpenGroups] = useState<ReadonlySet<string>>(() => new Set());
  // Spec 201: opened groups whose runs past the cap were revealed, keyed
  // `${projectId}|${group.key}` (two projects can hold a same-named trigger).
  // In memory only, for the reason above, and closing a group drops its key
  // so it opens at the cap again.
  const [revealedGroups, setRevealedGroups] = useState<ReadonlySet<string>>(() => new Set());
  const toggleGroup = useCallback((key: string) => {
    // Whether this click closes the group is read from the rendered set, not
    // from inside the updater below (React 19 may defer it; see CLAUDE.md).
    const closing = openGroups.has(key);
    setOpenGroups((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
    if (closing) {
      const revealKey = `${projectId}|${key}`;
      setRevealedGroups((prev) => {
        if (!prev.has(revealKey)) return prev;
        const next = new Set(prev);
        next.delete(revealKey);
        return next;
      });
    }
  }, [openGroups, projectId]);
  const revealGroup = useCallback((key: string) => {
    setRevealedGroups((prev) => new Set(prev).add(`${projectId}|${key}`));
  }, [projectId]);

  const handleSelect = useCallback(
    (sessionId: string) => {
      onSessionSelect?.(sessionId);
    },
    [onSessionSelect],
  );

  const handleRename = useCallback(
    async (sessionId: string, name: string) => {
      try {
        await renameSession(sessionId, name);
      } catch (e) {
        console.error('Failed to rename session', e);
      }
    },
    [renameSession],
  );

  const handlePin = useCallback(
    async (sessionId: string, pinned: boolean) => {
      try {
        await pinSession(sessionId, pinned);
      } catch (e) {
        console.error('Failed to pin session', e);
      }
    },
    [pinSession],
  );

  const handleDelete = useCallback(
    async (sessionId: string) => {
      try {
        await deleteSession(sessionId);
        // Compute the remaining set (sorted, most-recent first) so ChatTab can
        // navigate to the most recent remaining session if the deleted one was
        // being viewed.
        const remaining = sortedSessions.filter((s) => s.session_id !== sessionId);
        onSessionDeleted?.(sessionId, remaining);
      } catch (e) {
        // 409 (running session) or network error — surface to console; the row
        // stays put because deleteSession only prunes on success.
        console.error('Failed to delete session', e);
      }
    },
    [deleteSession, onSessionDeleted, sortedSessions],
  );

  const handleMove = useCallback(
    async (sessionId: string, toProjectId: string) => {
      try {
        const res = await moveSession(sessionId, toProjectId, MOVE_FOLD_MS);
        onSessionMoved?.(res.session_id, res.project_id);
      } catch (e) {
        // The row comes back; the session stays where it was.
        console.error('Failed to move session', e);
        throw e;
      }
    },
    [moveSession, onSessionMoved],
  );

  function renderRow(session: SessionListEntry, inGroup = false) {
    const current = selectedSessionId === session.session_id;
    const selected = current && !pageOpen;
    return (
      <SessionListItem
        key={session.session_uuid ?? session.session_id}
        session={session}
        hideKindChip={inGroup}
        selected={selected}
        wasHere={current && pageOpen}
        // The viewed row is never unread (its marker is written by the
        // effect above, one commit later — this keeps the dot from flashing
        // in between).
        unread={!current && hasUnseenReply(session, seenAt(seenKey(session)))}
        onSelect={handleSelect}
        onRename={handleRename}
        onPin={handlePin}
        onDelete={handleDelete}
        onMove={projects ? handleMove : undefined}
        moveProjects={projects}
        projectId={projectId}
      />
    );
  }

  function renderGroup(group: AutomationGroup) {
    const open = openGroups.has(group.key);
    const revealed = revealedGroups.has(`${projectId}|${group.key}`);
    // Collapsed hides only resting runs: a running/waiting/blocked run and the
    // session being viewed always stay visible. A run whose worker is working
    // (spec 102) counts as running, exactly like a manager-running run.
    // Open (spec 201), the 5 most recent runs show, plus — by that same rule —
    // any older run that is live or viewed, in place; revealed, all of them.
    const alwaysShown = (r: SessionListEntry) =>
      r.session_id === selectedSessionId || !getStatusDisplay(rowDisplayStatus(r)).resting;
    const visibleRuns = !open
      ? group.runs.filter(alwaysShown)
      : revealed
        ? group.runs
        : group.runs.filter((r, i) => i < GROUP_RUN_CAP || alwaysShown(r));
    const hiddenCount = open ? group.runs.length - visibleRuns.length : 0;
    const kindLabel = t(GROUP_KIND_KEY[group.kind]);
    const KindIcon = GROUP_KIND_ICON[group.kind];
    // Spec 150 (folded into 154), as a number since 2026-11-04, by the one
    // `isWaiting` predicate the project count uses: the header counts the
    // runs waiting on the user that are NOT rendered (spec 201) — a rendered
    // run carries its own dot. Collapsed that is (nearly) every waiting run;
    // open and capped, the ones behind "Show older"; revealed, none. The
    // viewed run is always rendered, so it never counts.
    const shown = new Set(visibleRuns);
    const waitingRuns = group.runs.filter(
      (r) => !shown.has(r) && isWaiting({ ...r, checked_reply_at: seenAt(seenKey(r)) ?? null }),
    ).length;
    const waitingLabel = t(
      waitingRuns === 1 ? 'sidebar.project.waiting.one' : 'sidebar.project.waiting.other',
      { n: waitingRuns },
    );
    return (
      <div key={`group:${group.key}`} data-testid="session-automation-group">
        <button
          type="button"
          data-testid="session-automation-group-toggle"
          aria-expanded={open}
          onClick={() => toggleGroup(group.key)}
          className="w-full flex items-center gap-1.5 px-2.5 py-[7px] rounded-[var(--r-small)] text-left select-none transition-colors hover:bg-session-selected/50"
        >
          <span className="w-[14px] shrink-0 flex items-center justify-center text-secondary">
            {open ? (
              <ChevronDown size={12} aria-hidden="true" />
            ) : (
              <ChevronRight size={12} aria-hidden="true" />
            )}
          </span>
          <span className="flex-1 min-w-0 flex items-baseline gap-1.5">
            <KindIcon
              size={12}
              role="img"
              aria-label={kindLabel}
              className="shrink-0 self-center text-secondary"
            />
            {/* A group with no trigger name left (queue items, renamed runs)
                is named by its kind. */}
            <span
              className="flex-1 min-w-0 truncate text-caption font-medium text-primary"
              title={group.name ?? kindLabel}
            >
              {group.name ?? kindLabel}
            </span>
            {waitingRuns > 0 && (
              <span
                data-testid="session-group-waiting-count"
                role="img"
                aria-label={waitingLabel}
                title={waitingLabel}
                className="shrink-0 self-center text-micro tabular-nums font-medium leading-none px-1.5 py-0.5 rounded-full text-secondary bg-chrome-badge"
              >
                {waitingRuns > 99 ? '99+' : waitingRuns}
              </span>
            )}
            <span className="text-micro text-secondary shrink-0">
              {t('sessionSidebar.group.runs', { n: group.runs.length })}
              {' · '}
              {formatRelativeTime(group.runs[0].last_activity_at, t)}
            </span>
          </span>
        </button>
        {visibleRuns.length > 0 && (
          <div className="ml-[13px] pl-1.5 border-l border-border/60 flex flex-col gap-0.5">
            {visibleRuns.map((r) => renderRow(r, true))}
            {/* Spec 201: the list's own Show older row, inside the group. No
                "show less": the header chevron closes the group, and closing
                resets the cap. */}
            {hiddenCount > 0 && (
              <button
                type="button"
                data-testid="session-group-show-older"
                onClick={() => revealGroup(group.key)}
                className="w-full px-2.5 py-[7px] rounded-[var(--r-small)] text-left text-caption text-secondary hover:text-primary hover:bg-session-selected/50 transition-colors"
              >
                {t('session.showOlder', { n: hiddenCount })}
              </button>
            )}
          </div>
        )}
      </div>
    );
  }

  const visibleCount = counts[filter];
  const emptyKey: StringKey =
    filter === 'chats'
      ? 'sessionSidebar.emptyChats'
      : filter === 'automations'
        ? 'sessionSidebar.emptyAutomations'
        : 'sessionSidebar.empty';

  return (
    <section
      data-testid="session-sidebar"
      aria-label={t('sessionSidebar.header')}
      className="flex flex-col flex-1 min-h-0"
    >
      {/* 概览 (2026-11-29): one persistent row above the sessions, styled as
          a session row; its pill while the context page shows is the only
          selection in the panel then (no session is open). */}
      {overview && (
        <div className="shrink-0 px-1.5 pt-0.5 pb-1">
          <button
            type="button"
            data-testid="session-overview-row"
            aria-current={overview.active ? 'page' : undefined}
            onClick={overview.onOpen}
            style={overview.active ? { background: 'var(--color-session-selected)' } : undefined}
            className={`w-full flex items-center gap-1.5 px-2.5 py-[7px] rounded-[var(--r-small)] text-left text-caption transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50 ${
              overview.active ? 'font-medium text-selected-text' : 'text-primary hover:bg-session-selected/50'
            }`}
          >
            <span className="w-[14px] shrink-0 flex items-center justify-center text-secondary">
              <Layers size={13} strokeWidth={2} aria-hidden="true" />
            </span>
            <span className="flex-1 min-w-0 truncate">{t('sessionSidebar.overview')}</span>
          </button>
        </div>
      )}
      {/* Header (item 157): "会话 · 16" and a filter icon that expands the
          filter inline. A filter left on while closed reads in the header:
          "会话 · 自动任务 · 4", icon in accent. */}
      <div
        className="flex items-center gap-1.5 px-4 pt-2.5 pb-0.5 min-h-[32px] shrink-0 type-label text-secondary"
        data-testid="session-sidebar-header"
      >
        <span>{t('sessionSidebar.header')}</span>
        <span className="text-muted" aria-hidden="true">·</span>
        {filter !== 'all' && !filterOpen && (
          <>
            <span data-testid="session-header-filter">{t(FILTERS.find((f) => f.key === filter)!.labelKey)}</span>
            <span className="text-muted" aria-hidden="true">·</span>
          </>
        )}
        <span data-testid="session-active-count" className="tabular-nums">{visibleCount}</span>
        <button
          type="button"
          data-testid="session-filter-toggle"
          aria-expanded={filterOpen}
          aria-label={t('sessionSidebar.filterToggle')}
          title={t('sessionSidebar.filterToggle')}
          onClick={toggleFilterOpen}
          className={`ml-auto -mr-[5px] inline-flex h-[22px] w-[22px] shrink-0 items-center justify-center rounded-md transition-colors hover:bg-chrome-hover hover:text-primary ${
            filterOpen ? 'bg-chrome-hover text-primary' : filter !== 'all' ? 'text-accent' : 'text-muted'
          }`}
        >
          {/* A filter icon, not a chevron: in the column headers a chevron
              means only "collapse this column" (2026-11-18). */}
          <ListFilter size={14} aria-hidden="true" />
        </button>
      </div>

      {/* All | Chats | Automations — the segmented control, shown only while
          the header's filter icon has it open. */}
      {filterOpen && (
        <div className="px-4 pt-0.5 pb-1.5 shrink-0">
          <div
            role="tablist"
            aria-label={t('sessionSidebar.filter.label')}
            className="flex gap-0.5 rounded-lg border border-border bg-nav p-0.5"
          >
            {FILTERS.map((f) => {
              const active = filter === f.key;
              return (
                <button
                  key={f.key}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  data-testid={`session-filter-${f.key}`}
                  onClick={() => chooseFilter(f.key)}
                  className={`flex-auto whitespace-nowrap text-micro font-medium px-1.5 py-1 rounded-md transition-colors duration-150 ${
                    active
                      ? 'bg-segment-on text-segment-on-text shadow-[0_1px_2px_rgb(0_0_0/0.06)]'
                      : 'text-secondary hover:text-primary'
                  }`}
                >
                  {t(f.labelKey)}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Session list: pinned, then the rest most-recent first, one row per automation */}
      <div
        className="flex-1 overflow-y-auto px-1.5 pb-1.5 flex flex-col gap-0.5"
        data-testid="session-list"
      >
        {/* Item 157 + design pass D (8.7): New session is the first row, a
            solid raised button, sticky while the list scrolls; 12px below it
            before the first session, whose selected state is a flat pill.
            The sticky wrapper repaints the window's chrome (chrome-fill) so
            rows scrolling under it never show through its gaps. */}
        <div
          className="chrome-fill sticky top-0 z-[2] -mx-1.5 shrink-0 px-1.5 pt-0.5 pb-3"
          data-testid="session-new-row"
        >
          <button
            type="button"
            data-testid="session-new-button"
            onClick={onNewSession}
            className="new-session-raised w-full flex items-center gap-1.5 px-2.5 py-[7px] rounded-[var(--r-small)] text-left text-caption text-primary transition-colors"
          >
            <span className="w-[14px] shrink-0 flex items-center justify-center text-secondary">
              <Plus size={13} strokeWidth={2} aria-hidden="true" />
            </span>
            <span className="flex-1 min-w-0 truncate">{t('sessionSidebar.newSessionRow')}</span>
          </button>
        </div>
        {loading && sortedSessions.length === 0 && (
          <p className="text-caption text-secondary px-2 py-2" data-testid="session-loading">
            {t('sessionSidebar.loading')}
          </p>
        )}
        {!loading && visibleCount === 0 && (
          <p className="text-caption text-secondary px-2 py-2" data-testid="session-empty">
            {t(emptyKey)}
          </p>
        )}
        {pinned.map((p) => renderRow(p))}
        {/* Hairline closing the pinned block — the same "pinned above a rule"
            pattern the nav column uses for Quick Tasks. Only rendered when
            there is both a pin AND something under it — a rule at the very
            bottom of the list would separate nothing. */}
        {pinned.length > 0 && nodes.length > 0 && (
          <div
            role="separator"
            data-testid="session-pin-divider"
            className="my-1 border-t border-border/60"
          />
        )}
        {shownNodes.map((node) =>
          node.type === 'session' ? renderRow(node.session) : renderGroup(node.group),
        )}
        {olderCount > 0 && (
          <button
            type="button"
            data-testid="session-show-older"
            onClick={() => setShowOlderFor(projectId)}
            className="w-full px-2.5 py-[7px] rounded-[var(--r-small)] text-left text-caption text-secondary hover:text-primary hover:bg-session-selected/50 transition-colors"
          >
            {t('session.showOlder', { n: olderCount })}
          </button>
        )}
      </div>

    </section>
  );
}

export interface SessionRailProps {
  projectId: string | null;
  selectedSessionId?: string | null;
  onExpand: () => void;
  onNewSession?: () => void;
  /** The open column's header gear, kept on the rail (2026-11-19). */
  onOpenSettings?: () => void;
  /** Settings (or a page under it) fills the right area: the gear is lit. */
  settingsSelected?: boolean;
  /** The header's panel button, only below the dock threshold (2026-11-19). */
  onOpenPanel?: () => void;
  /** 概览 (2026-11-29): the context page, reachable while folded. */
  onOverview?: () => void;
  overviewActive?: boolean;
}

/**
 * SessionRail — the session column folded to 20px (2026-11-18), modelled on
 * the project list's edge strip: the whole rail is the expand toggle, with
 * its chevron at the vertical centre, where the open column's edge handle
 * is (round 3). New session stays one click away
 * (a sibling stacked above the rail: a button cannot hold a button), and a
 * single dot says that some other session waits on the user, by the same
 * `isWaiting` predicate the automation groups count with — no count, no
 * second definition. The session being viewed never lights it, as its row
 * never shows unread. The rail carries no hover tips (2026-11-18): its
 * controls are named by aria-label only.
 *
 * The open column's header controls stay on the rail (2026-11-19: folded,
 * the gear and, below the dock threshold, the panel button were out of
 * reach). The gear sits on the header's own line, where it is when the
 * column is open; the panel button, which exists only on a narrow window,
 * goes under New session so its coming and going moves nothing else.
 */
export function SessionRail({
  projectId,
  selectedSessionId,
  onExpand,
  onNewSession,
  onOpenSettings,
  settingsSelected = false,
  onOpenPanel,
  onOverview,
  overviewActive = false,
}: SessionRailProps) {
  const t = useT();
  const { sessions } = useSessions(projectId);
  const { seenAt } = useSeenReplies(projectId, sessions);
  const waiting = sessions.some(
    (s) =>
      s.session_id !== selectedSessionId &&
      isWaiting({ ...s, checked_reply_at: seenAt(seenKey(s)) ?? null }),
  );
  return (
    <div className="relative h-full w-full">
      {/* The whole rail expands. Its chevron sits at the rail's vertical
          centre, where the open column's collapse handle is (round 3,
          2026-11-18), so folding and unfolding happen under one pointer
          position. 2026-11-29: the same pill as the open column's handle,
          visible at rest, stronger on rail hover. The dot
          keeps its place at the top, under where the chevron used to be: the
          edge strip keeps its own dot on that line. */}
      <button
        type="button"
        data-testid="session-rail-expand"
        aria-label={t('sessionSidebar.expand')}
        aria-expanded={false}
        onClick={onExpand}
        className="group absolute inset-0 focus:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-accent"
      >
        <span
          data-testid="session-rail-chevron"
          className="absolute left-px top-1/2 flex h-9 w-[18px] -translate-y-1/2 items-center justify-center rounded-full border border-border bg-card text-secondary transition-[color,background-color] duration-150 group-hover:bg-card-hover group-hover:text-primary"
        >
          <ChevronRight size={12} strokeWidth={2.25} aria-hidden="true" />
        </span>
        {waiting && (
          <span
            data-testid="session-rail-dot"
            role="img"
            aria-label={t('sessionSidebar.railWaiting')}
            className="absolute left-1/2 top-[52px] h-1.5 w-1.5 -translate-x-1/2 rounded-full bg-accent"
          />
        )}
      </button>
      {/* 概览 (2026-11-29), then New session, stacked above the rail at fixed
          heights so the dot coming and going never moves them. */}
      {onOverview && (
        <button
          type="button"
          data-testid="session-rail-overview"
          aria-label={t('sessionSidebar.overview')}
          aria-current={overviewActive ? 'page' : undefined}
          onClick={onOverview}
          className={`absolute left-0 top-16 ${RAIL_BUTTON} ${
            overviewActive
              ? 'bg-card text-primary shadow-[0_1px_2px_rgb(0_0_0/0.06)]'
              : 'text-secondary hover:bg-chrome-hover hover:text-primary'
          }`}
        >
          <Layers size={13} strokeWidth={2} aria-hidden="true" />
        </button>
      )}
      <button
        type="button"
        data-testid="session-rail-new"
        aria-label={t('sessionSidebar.newSessionRow')}
        onClick={onNewSession}
        className={`absolute left-0 ${onOverview ? 'top-[94px]' : 'top-16'} flex h-7 w-5 items-center justify-center rounded-md text-secondary transition-colors hover:bg-chrome-hover hover:text-primary focus:outline-none focus-visible:ring-1 focus-visible:ring-accent max-md:min-h-[44px]`}
      >
        <Plus size={14} strokeWidth={2} aria-hidden="true" />
      </button>
      {onOpenSettings && (
        <span data-tour="project-settings" className="absolute left-0 top-[18px] inline-flex">
          <button
            type="button"
            data-testid="session-rail-settings"
            aria-label={t('settingsIcon.aria')}
            aria-current={settingsSelected ? 'page' : undefined}
            onClick={onOpenSettings}
            className={`${RAIL_BUTTON} ${
              settingsSelected
                ? 'bg-card text-primary shadow-[0_1px_2px_rgb(0_0_0/0.06)]'
                : 'text-secondary hover:bg-chrome-hover hover:text-primary'
            }`}
          >
            <Settings size={14} aria-hidden="true" />
          </button>
        </span>
      )}
      {onOpenPanel && (
        <button
          type="button"
          data-testid="panel-open-button"
          data-tour="panel-button"
          aria-label={t('projectDetail.openPanel')}
          onClick={onOpenPanel}
          className={`absolute left-0 ${onOverview ? 'top-[124px]' : 'top-[94px]'} ${RAIL_BUTTON} text-secondary hover:bg-chrome-hover hover:text-primary`}
        >
          <PanelRight size={14} aria-hidden="true" />
        </button>
      )}
    </div>
  );
}

/** A rail control's box: New session's, 20 × 28. */
const RAIL_BUTTON =
  'flex h-7 w-5 items-center justify-center rounded-md transition-colors focus:outline-none focus-visible:ring-1 focus-visible:ring-accent';
