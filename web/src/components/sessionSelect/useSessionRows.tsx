// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * useSessionRows — one project's session rows and everything a row can do
 * (2026-12-24, moved out of SessionSidebar so the desktop sidebar's in-place
 * conversations and the phone's session sheet share it): the list itself,
 * the unread marks, rename / pin / mark unread / delete / move, ticking
 * several rows to move them together, and an automation's runs folded into
 * one row. The caller decides which rows show and in what order; it draws
 * them with `renderRow` / `renderGroup`, top to bottom (the order they are
 * drawn in is the range a Shift-click covers), and puts `overlay` (the
 * selection bar, the move picker, the new-project sheet) where it belongs.
 *
 * `dense` is the sidebar's look: one 28px line per row, a step quieter.
 */

import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { ChevronDown, ChevronRight, Clock, FolderSearch, ListOrdered } from '../icons';
import { useSessions } from '../../hooks/useSessions';
import { markUnread, useSeenReplies } from '../../hooks/useSeenReplies';
import { seenKey } from '../../utils/sessionUnread';
import { isUnchecked, isWaiting } from '../../utils/waitingOnYou';
import type { Project, SessionListEntry } from '../../types';
import { SessionListItem } from '../SessionListItem';
import { formatRelativeTime, formatShortTime } from '../../utils/relativeTime';
import { sessionRowState } from '../sessionStatus';
import type { AutomationGroup } from '../../utils/sessionGroups';
import { sessionKeyOf, useWorkbenchFeed } from '../../hooks/useWorkbenchFeed';
import type { StringKey } from '../../i18n/strings';
import { useT } from '../../i18n/useT';
import {
  EMPTY_SELECTION,
  isTickable,
  pruneSelection,
  rangeSelect,
  toggleSelect,
  type Selection,
} from './selection';
import SelectionBar from './SelectionBar';
import NewProjectSheet, { type NewProjectValues } from './NewProjectSheet';
import { AnchoredProjectPicker, type Placement } from '../workbench/ProjectPicker';
import { fetchCreatedFileCount, httpDeps, moveEach, sessionsToProject } from './toProject';
import { OPEN_PROJECT_EVENT } from '../../utils/launchProject';
import './sessionSelect.css';

/** Runs an opened automation group shows before its own "Show older (n)"
 * (spec 201): one daily task reached 130 runs, a wall in one click. */
const GROUP_RUN_CAP = 5;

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

/** The row's fold-out (workbench.css `.session-row.is-gone`). */
const MOVE_FOLD_MS = 340;

/** 2026-12-17: the column's Move picker or new-project sheet, for the ticked
 *  rows (opened from the bar or a ticked row's ⋯) or one row's 新建项目…. */
interface MoveFlow {
  kind: 'picker' | 'sheet';
  ids: string[];
  anchor: HTMLElement;
  placement: Placement;
  fromBar: boolean;
}

/** How long a "not moved" line stays. */
const NOTICE_MS = 4000;

export interface SessionRowsOptions {
  projectId: string | null;
  /** The session open in the chat: its row is highlighted. */
  selectedSessionId?: string | null;
  onSessionSelect?: (sessionId: string) => void;
  /** After a delete: the id and the sessions that remain, in list order. */
  onSessionDeleted?: (deletedId: string, remaining: SessionListEntry[]) => void;
  /** Every project, sidebar order: where a session can be moved. */
  projects?: readonly Project[];
  onSessionMoved?: (sessionId: string, toProjectId: string) => void;
  /** The rows' ⋯ / right-click / rename menus and ticking. */
  rowMenus?: boolean;
  dense?: boolean;
  /** Several lists on one screen share one selection: false = another list
   *  holds it, so nothing is ticked here. */
  selectionHere?: boolean;
  onSelectionStart?: () => void;
}

export interface SessionRows {
  sessions: SessionListEntry[];
  /** Pinned first, then most recent activity first. */
  sorted: SessionListEntry[];
  loading: boolean;
  unreadOf: (s: SessionListEntry) => boolean;
  renderRow: (session: SessionListEntry, inGroup?: boolean, query?: string) => ReactNode;
  renderGroup: (group: AutomationGroup) => ReactNode;
  /** A selection exists in this list. */
  selecting: boolean;
  overlay: ReactNode;
}

export function useSessionRows({
  projectId,
  selectedSessionId,
  onSessionSelect,
  onSessionDeleted,
  projects,
  onSessionMoved,
  rowMenus = true,
  dense = false,
  selectionHere = true,
  onSelectionStart,
}: SessionRowsOptions): SessionRows {
  const { sessions, loading, renameSession, pinSession, deleteSession, moveSession } =
    useSessions(projectId);
  const t = useT();

  // Spec 108: the per-device "which reply have I shown" map. The row being
  // viewed is marked seen whenever the list carries a newer reply for it, so
  // a reply that lands while the user is looking never badges later.
  // #207: a session marked unread is checked (and unmarked) only on the run
  // that first finds it opened; while it stays the viewed one it is left
  // alone, so marking the viewed session holds until it is left and reopened.
  const { seenAt, markSeen, isMarked } = useSeenReplies(projectId, sessions);
  const openedRef = useRef<string | null>(null);
  useEffect(() => {
    if (!selectedSessionId) {
      openedRef.current = null;
      return;
    }
    const row = sessions.find((s) => s.session_id === selectedSessionId);
    if (!row) return;
    const opened = `${projectId}\u0000${selectedSessionId}`;
    const justOpened = openedRef.current !== opened;
    openedRef.current = opened;
    const key = seenKey(row);
    if (isMarked(row)) {
      if (justOpened) markSeen(key, row.last_reply_at ?? null, true);
      return;
    }
    if (!row.last_reply_at) return;
    const seen = seenAt(key);
    if (seen === undefined || Date.parse(row.last_reply_at) > Date.parse(seen)) {
      markSeen(key, row.last_reply_at);
    }
  }, [projectId, selectedSessionId, sessions, seenAt, markSeen, isMarked]);

  /** The row as the unread predicate reads it: checked time and flag applied. */
  const effective = useCallback(
    (s: SessionListEntry): SessionListEntry => ({
      ...s,
      checked_reply_at: seenAt(seenKey(s)) ?? null,
      marked_unread: isMarked(s),
    }),
    [seenAt, isMarked],
  );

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

  // Spec 108/154: a row's unread answer, as its dot shows it. The viewed row
  // is never unread (its reply is checked the moment the list learns of it),
  // unless the user marked it unread (#207).
  const unreadOf = useCallback(
    (s: SessionListEntry): boolean => {
      const row = effective(s);
      return (selectedSessionId !== s.session_id || !!row.marked_unread) && isUnchecked(row);
    },
    [effective, selectedSessionId],
  );

  // Spec 222: what a working session is doing and its to-do list, live, from
  // the Workbench store (the same `agent.activity` events its cards read);
  // only that row re-renders, the list is not refetched.
  const feed = useWorkbenchFeed();
  const liveOf = useCallback(
    (s: SessionListEntry) => (projectId ? feed.activity[sessionKeyOf(projectId, s.session_id)] : undefined),
    [feed.activity, projectId],
  );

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
    async (sessionId: string, opts?: { removeWorktree?: boolean }) => {
      try {
        if (opts?.removeWorktree) await deleteSession(sessionId, { removeWorktree: true });
        else await deleteSession(sessionId);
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

  const handleMarkUnread = useCallback(
    (sessionId: string) => {
      const row = sessions.find((s) => s.session_id === sessionId);
      if (!row || !projectId) return;
      void markUnread(projectId, seenKey(row));
    },
    [sessions, projectId],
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

  // ── Ticking sessions to move them together (2026-12-17) ──────────────
  // Per column, in memory: a project switch starts empty; rows that left the
  // list (moved, deleted) drop out. Off where rows have no menus (the phone)
  // and where there is no project list to move to.
  const selectable = rowMenus && !!projects && !!onSessionSelect;
  const [selState, setSelState] = useState<{ project: string | null; sel: Selection }>(
    { project: projectId, sel: EMPTY_SELECTION },
  );
  const sessionById = useMemo(() => new Map(sessions.map((s) => [s.session_id, s] as const)), [sessions]);
  const sel = useMemo(() => {
    if (!selectionHere || selState.project !== projectId) return EMPTY_SELECTION;
    return pruneSelection(selState.sel, new Set(sessionById.keys()));
  }, [selState, projectId, sessionById, selectionHere]);
  const selecting = selectable && sel.ids.size > 0;
  const tickable = useCallback((id: string) => {
    const s = sessionById.get(id);
    return !!s && isTickable(s);
  }, [sessionById]);
  // The rows as drawn, top to bottom (filled while rendering): the range a
  // Shift-click covers.
  const orderRef = useRef<string[]>([]);
  const order: string[] = [];
  const onTick = useCallback((id: string, mode: 'toggle' | 'range') => {
    onSelectionStart?.();
    setSelState({
      project: projectId,
      sel: mode === 'range'
        ? rangeSelect(sel, orderRef.current, id, selectedSessionId, tickable)
        : toggleSelect(sel, id, tickable),
    });
  }, [projectId, sel, selectedSessionId, tickable, onSelectionStart]);
  const clearSelection = useCallback(() => setSelState({ project: projectId, sel: EMPTY_SELECTION }), [projectId]);

  const [flow, setFlow] = useState<MoveFlow | null>(null);
  const flowRef = useRef<MoveFlow | null>(null);
  flowRef.current = flow;
  const [leaving, setLeaving] = useState<ReadonlySet<string>>(() => new Set());
  const [notice, setNotice] = useState<string | null>(null);
  useEffect(() => {
    if (!notice) return;
    const id = setTimeout(() => setNotice(null), NOTICE_MS);
    return () => clearTimeout(id);
  }, [notice]);
  useEffect(() => { setFlow(null); }, [projectId]);
  const barRef = useRef<HTMLDivElement>(null);
  const isScratch = !!projects?.find((p) => p.project_id === projectId)?.is_scratch;

  // Esc clears the selection — unless a picker, sheet or field takes it (they
  // listen too; the sheet marks its Esc handled). Capture, so this runs
  // before the picker's own listener closes it.
  useEffect(() => {
    if (!selecting) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape' || e.defaultPrevented || e.isComposing || flowRef.current) return;
      const el = e.target as HTMLElement | null;
      if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.isContentEditable)) return;
      clearSelection();
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [selecting, clearSelection]);

  const openSelectionPicker = useCallback((anchor: HTMLElement, fromBar: boolean) => {
    setFlow({ kind: 'picker', ids: [...sel.ids], anchor, placement: 'side', fromBar });
  }, [sel]);
  const onMoveSelection = useCallback((anchor: HTMLElement) => openSelectionPicker(anchor, false), [openSelectionPicker]);
  const onRowNewProject = useCallback((sessionId: string, anchor: HTMLElement) => {
    setFlow({ kind: 'sheet', ids: [sessionId], anchor, placement: 'side', fromBar: false });
  }, []);

  /** The ticked rows in the column's order. */
  const rowsOf = useCallback((ids: readonly string[]) => {
    const want = new Set(ids);
    const ordered = orderRef.current.filter((id) => want.has(id));
    for (const id of ids) if (!ordered.includes(id)) ordered.push(id);
    return ordered.map((id) => sessionById.get(id)).filter((s): s is SessionListEntry => !!s);
  }, [sessionById]);

  /** After a move of several: failures stay ticked and are said once. */
  const settle = useCallback((failed: string[], extra?: string | null) => {
    setLeaving(new Set());
    setSelState({ project: projectId, sel: failed.length ? { ids: new Set(failed), anchor: null } : EMPTY_SELECTION });
    const parts: string[] = [];
    if (failed.length) parts.push(t(failed.length === 1 ? 'sessionSelect.failed.one' : 'sessionSelect.failed.other', { n: failed.length }));
    if (extra) parts.push(extra);
    setNotice(parts.length ? parts.join(' · ') : null);
  }, [projectId, t]);

  const moveFlowTo = useCallback(async (toProjectId: string) => {
    const f = flowRef.current;
    setFlow(null);
    if (!f || toProjectId === projectId) return;
    const ids = rowsOf(f.ids).map((s) => s.session_id);
    setLeaving(new Set(ids));
    const { moved, failed } = await moveEach(ids, (id) => moveSession(id, toProjectId, 0));
    for (const id of moved) onSessionMoved?.(id, toProjectId);
    settle(failed);
  }, [projectId, rowsOf, moveSession, onSessionMoved, settle]);

  // The sheet's count: files the sessions created (no project only).
  const [fileCount, setFileCount] = useState(0);
  const sheetIds = flow?.kind === 'sheet' ? flow.ids.join('\u0000') : null;
  useEffect(() => {
    setFileCount(0);
    if (sheetIds === null || !isScratch || !projectId) return;
    let live = true;
    fetchCreatedFileCount(projectId, rowsOf(sheetIds.split('\u0000')))
      .then((n) => { if (live) setFileCount(n); })
      .catch(() => { /* no box: the files stay where they are */ });
    return () => { live = false; };
  }, [sheetIds, isScratch, projectId]); // eslint-disable-line react-hooks/exhaustive-deps

  const createFromFlow = useCallback(async (values: NewProjectValues) => {
    const f = flowRef.current;
    if (!f || !projectId) return;
    const rows = rowsOf(f.ids);
    const ids = rows.map((s) => s.session_id);
    const base = httpDeps((id, to) => moveSession(id, to, 0));
    const res = await sessionsToProject(
      { fromProjectId: projectId, sessions: rows, folder: values.folder, name: values.name,
        bring: values.bring, fromScratch: isScratch, openId: selectedSessionId },
      {
        ...base,
        // The project exists: the sheet's work is done; the rows fold out.
        findProject: async (folder) => {
          const p = await base.findProject(folder);
          if (p && p.project_id !== projectId) { setFlow(null); setLeaving(new Set(ids)); }
          return p;
        },
        createProject: async (req) => {
          const p = await base.createProject(req);
          setFlow(null);
          setLeaving(new Set(ids));
          return p;
        },
      },
    );
    settle(res.failed, res.copyFailed ? t('sessionSelect.copyFailed') : null);
    // Open the project on the session that was open, else the most recent
    // one that moved (App lists the projects again, then routes).
    if (res.openId) {
      window.dispatchEvent(new CustomEvent(OPEN_PROJECT_EVENT, {
        detail: { projectId: res.project.project_id, sessionId: res.openId },
      }));
    }
  }, [projectId, rowsOf, moveSession, isScratch, selectedSessionId, settle, t]);

  function renderRow(session: SessionListEntry, inGroup = false, q = '') {
    order.push(session.session_id);
    const current = selectedSessionId === session.session_id;
    const a = liveOf(session);
    return (
      <SessionListItem
        key={session.session_uuid ?? session.session_id}
        session={session}
        hideKindChip={inGroup}
        selected={current}
        // The viewed row is never unread (its marker is written by the
        // effect above, one commit later — this keeps the dot from flashing
        // in between), unless the user marked it unread (#207).
        unread={unreadOf(session)}
        activity={a?.summary ?? a?.step ?? null}
        livePlan={a?.plan ?? null}
        query={q}
        onSelect={handleSelect}
        onRename={handleRename}
        onPin={handlePin}
        onDelete={handleDelete}
        onMarkUnread={handleMarkUnread}
        onMove={projects ? handleMove : undefined}
        moveProjects={projects}
        projectId={projectId}
        menus={rowMenus}
        onTick={selectable ? onTick : undefined}
        selecting={selecting}
        checked={selecting && sel.ids.has(session.session_id)}
        tickable={isTickable(session)}
        onMoveSelection={selectable ? onMoveSelection : undefined}
        onNewProject={selectable ? onRowNewProject : undefined}
        leaving={leaving.has(session.session_id)}
        dense={dense}
        nested={dense && inGroup}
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
    const alwaysShown = (r: SessionListEntry) => {
      if (r.session_id === selectedSessionId) return true;
      const k = sessionRowState(r, false).kind;
      return k === 'working' || k === 'need';
    };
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
      (r) => !shown.has(r) && isWaiting(effective(r)),
    ).length;
    const waitingLabel = t(
      waitingRuns === 1 ? 'sidebar.project.waiting.one' : 'sidebar.project.waiting.other',
      { n: waitingRuns },
    );
    if (dense) {
      const name = group.name ?? kindLabel;
      const time = formatShortTime(group.runs[0].last_activity_at, t);
      const runs = t('sessionSidebar.group.runs', { n: group.runs.length });
      return (
        <Fragment key={`group:${group.key}`}>
          <button
            type="button"
            data-testid="session-automation-group-toggle"
            data-mark="true"
            aria-expanded={open}
            aria-label={[kindLabel, name, runs, waitingRuns > 0 ? waitingLabel : null, time].filter(Boolean).join(' · ')}
            title={`${name}\n${runs}`}
            onClick={() => toggleGroup(group.key)}
            className="side-row side-conv side-group"
          >
            {/* The kind; on hover the fold chevron, as a project's folder. */}
            <span className="session-mark" aria-hidden="true">
              <span className="side-ic-rest"><KindIcon size={12} /></span>
              <span className="side-ic-hover">{open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}</span>
            </span>
            <span className="min-w-0 flex-1 truncate text-caption">{name}</span>
            {waitingRuns > 0 && (
              <span
                data-testid="session-group-waiting-count"
                title={waitingLabel}
                className="shrink-0 text-micro tabular-nums font-medium leading-none px-1.5 py-0.5 rounded-full text-secondary bg-chrome-badge"
              >
                {waitingRuns > 99 ? '99+' : waitingRuns}
              </span>
            )}
            <span data-testid="session-group-count" className="shrink-0 text-micro tabular-nums text-muted">
              {group.runs.length} · {time}
            </span>
          </button>
          {visibleRuns.map((r) => renderRow(r, true))}
          {hiddenCount > 0 && (
            <button
              type="button"
              data-testid="session-group-show-older"
              onClick={() => revealGroup(group.key)}
              className="side-row side-conv is-nested is-quiet"
            >
              <span className="session-mark" aria-hidden="true" />
              <span className="min-w-0 truncate text-caption">{t('session.showOlder', { n: hiddenCount })}</span>
            </button>
          )}
        </Fragment>
      );
    }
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
                className="w-full flex items-center gap-1.5 px-2.5 py-[7px] rounded-[var(--r-small)] text-left text-caption text-secondary hover:text-primary hover:bg-session-selected/50 transition-colors"
              >
                {/* The run rows' status-glyph slot (SessionListItem: 14px,
                    then the same gap), so the label starts where their
                    names do (2026-12-02; it sat 20px to their left). */}
                <span className="w-[14px] shrink-0" aria-hidden="true" data-testid="session-group-show-older-indent" />
                <span className="min-w-0 truncate">{t('session.showOlder', { n: hiddenCount })}</span>
              </button>
            )}
          </div>
        )}
      </div>
    );
  }
  orderRef.current = order;

  const overlay = (
    <>
      {selecting && (
        <SelectionBar
          ref={barRef}
          count={sel.ids.size}
          moving={!!flow?.fromBar && flow.kind === 'picker'}
          onMove={() => {
            if (flow?.fromBar) setFlow(null);
            else if (barRef.current) openSelectionPicker(barRef.current, true);
          }}
          onClear={() => { setFlow(null); clearSelection(); }}
        />
      )}
      {notice && (
        <div className={`session-select-notice${selecting ? ' above-bar' : ''}`} role="status" data-testid="session-select-notice">
          {notice}
        </div>
      )}
      {flow?.kind === 'picker' && projects && (
        <AnchoredProjectPicker
          anchor={flow.anchor}
          placement={flow.placement}
          projects={projects}
          selectedId={projectId}
          onPick={(id) => void moveFlowTo(id)}
          onNewProject={() => setFlow({ ...flow, kind: 'sheet' })}
          onClose={() => setFlow(null)}
          testId="session-select-picker"
        />
      )}
      {flow?.kind === 'sheet' && (
        <NewProjectSheet
          anchor={flow.anchor}
          placement={flow.placement}
          fileCount={fileCount}
          onCreate={createFromFlow}
          onClose={() => setFlow(null)}
        />
      )}
    </>
  );

  return { sessions, sorted: sortedSessions, loading, unreadOf, renderRow, renderGroup, selecting, overlay };
}
