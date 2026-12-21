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
 * Live rows (spec 222, replacing the 50-row cap of 2026-10-21): the main
 *   list holds only sessions that are pinned, working, need the user, are
 *   unread, or were active in the last 7 days (utils/sessionGroups
 *   `isLiveSession`); everything else sits behind ONE row at the bottom,
 *   "Earlier (N)", which opens in place 25 at a time ("Show more") and stays
 *   where it is when clicked. The main list always shows at least 5 rows
 *   (`MIN_VISIBLE_ROWS`: pinned rows + live nodes, a group being one row, in
 *   the current filter) when there are that many: a project opened rarely
 *   has nothing inside the window, so the newest folded rows are moved up,
 *   in their own place in the order, and N counts only what stays folded.
 *   They are ordinary rows. A session opened from the main list keeps its
 *   place while it is open. Nothing is stored: the fold is computed.
 *   Inside an opened automation group the run cap stays at 5 (spec 201).
 * Search (spec 222): the header's magnifier turns the header line into a
 *   field in place. Typing lists every session whose title matches, folded
 *   ones included, flat and newest first, one row per automation. It ignores
 *   the All | Chats | Automations filter: the field covers the header that
 *   would say which filter is on, so a filtered search would hide results
 *   for a reason the user cannot see. Esc or clearing returns to the list.
 * First row (item 157): "+ 新建会话", styled like a session row on a white
 *   tint (--card / --elevated), sticky at the top while the list scrolls. The
 *   bottom button is gone. Calls onNewSession (no implementation here); no
 *   onNewSession, no row. Every column passes one, the Workbench's column of
 *   sessions with no project included (#208 reversed its 2026-11-30 removal).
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
 * and the user's own newer message clears it without a write.
 *
 * Mark as unread (#207): the row menu puts the dot back (a flag in the
 * daemon's checked store, so every device sees it). A marked row shows the
 * dot even while it is the one being viewed. The flag clears through the
 * same check, but only when the session is OPENED (selected after being
 * elsewhere): marking the viewed session keeps it unread until the user
 * leaves and comes back, and replies landing meanwhile are not checked. An automation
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
 *   onNewSession      — called when the user clicks "+ new session"; absent,
 *                       the row is not drawn.
 *   onSessionSelect   — called with the clicked session_id; ChatTab updates the
 *                       route and persists.
 */

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { ChevronDown, ChevronRight, Clock, FolderSearch, Layers, ListFilter, ListOrdered, Plus, Search, X } from 'lucide-react';
import { useSessions } from '../hooks/useSessions';
import { markUnread, useSeenReplies } from '../hooks/useSeenReplies';
import { seenKey } from '../utils/sessionUnread';
import { isUnchecked, isWaiting } from '../utils/waitingOnYou';
import type { Project, SessionListEntry } from '../types';
import { SessionListItem } from './SessionListItem';
import { formatRelativeTime } from '../utils/relativeTime';
import { sessionRowState } from './sessionStatus';
import {
  buildSessionList,
  EARLIER_PAGE,
  foldSessionNodes,
  isLiveSession,
  MIN_VISIBLE_ROWS,
  searchSessions,
  type AutomationGroup,
  type SessionFilter,
  type SessionListNode,
} from '../utils/sessionGroups';
import { sessionKeyOf, useWorkbenchFeed } from '../hooks/useWorkbenchFeed';
import type { StringKey } from '../i18n/strings';
import { useT } from '../i18n/useT';
import {
  EMPTY_SELECTION,
  isTickable,
  pruneSelection,
  rangeSelect,
  toggleSelect,
  type Selection,
} from './sessionSelect/selection';
import SelectionBar from './sessionSelect/SelectionBar';
import NewProjectSheet, { type NewProjectValues } from './sessionSelect/NewProjectSheet';
import { AnchoredProjectPicker, type Placement } from './workbench/ProjectPicker';
import { fetchCreatedFileCount, httpDeps, moveEach, sessionsToProject } from './sessionSelect/toProject';
import { OPEN_PROJECT_EVENT } from '../utils/launchProject';
import { appShortcutAria } from '../hooks/usePanelShortcuts';
import './sessionSelect/sessionSelect.css';

const FILTER_KEY = 'orbital:sessionSidebar.filter';
const FILTER_OPEN_KEY = 'orbital:sessionSidebar.filterOpen';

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
  /**
   * The rows' ⋯ / rename menus (default on). The phone's session sheet turns
   * them off: there a row only switches sessions.
   */
  rowMenus?: boolean;
}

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
  rowMenus = true,
}: SessionSidebarProps) {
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

  // Spec 222: the session being viewed keeps its place while it is open
  // (opening it checks its reply, which can end the "unread" that kept it on
  // top). Only a session that was in the main list when it was opened is
  // held there; one opened from Earlier stays in Earlier.
  const liveIdsRef = useRef<ReadonlySet<string>>(new Set());
  const keepRef = useRef<{ sel: string | null | undefined; keep: string | null }>({ sel: undefined, keep: null });
  if (keepRef.current.sel !== selectedSessionId) {
    keepRef.current = {
      sel: selectedSessionId,
      keep: selectedSessionId && liveIdsRef.current.has(selectedSessionId) ? selectedSessionId : null,
    };
  }
  const keep = keepRef.current.keep;

  // The fold. A clock for the 7-day window, read once per list change: the
  // fold never moves on its own under the pointer. The main list (pins
  // included) is topped up to MIN_VISIBLE_ROWS from the newest folded rows.
  const { live, earlier, earlierCount } = useMemo(() => {
    const now = Date.now();
    const minRows = Math.max(0, MIN_VISIBLE_ROWS - pinned.length);
    return foldSessionNodes(nodes, (s) => isLiveSession(s, unreadOf(s), now), keep, minRows);
  }, [nodes, pinned.length, unreadOf, keep]);
  liveIdsRef.current = useMemo(() => {
    const ids = new Set<string>(pinned.map((p) => p.session_id));
    for (const n of live) {
      if (n.type === 'session') ids.add(n.session.session_id);
      else for (const r of n.group.runs) ids.add(r.session_id);
    }
    return ids;
  }, [pinned, live]);

  // Earlier: open and how many it shows, per project, in memory only
  // (switching projects starts folded).
  const [earlierState, setEarlierState] = useState<{ project: string | null; shown: number } | null>(null);
  const earlierOpen = earlierState !== null && earlierState.project === projectId;
  const earlierShown = earlierOpen ? earlierState!.shown : EARLIER_PAGE;

  // The toggle stays under the pointer: folding can shrink the list below
  // the scroll position, so a spacer holds the height until the user scrolls
  // back up past it (the prototype's keepInPlace).
  const listRef = useRef<HTMLDivElement>(null);
  const earlierRef = useRef<HTMLButtonElement>(null);
  const anchorRef = useRef<number | null>(null);
  const [spacer, setSpacerState] = useState(0);
  const spacerRef = useRef(0);
  const setSpacer = useCallback((h: number) => {
    spacerRef.current = h;
    setSpacerState(h);
  }, []);
  const toggleEarlier = useCallback(() => {
    const list = listRef.current;
    const btn = earlierRef.current;
    anchorRef.current = list && btn ? btn.getBoundingClientRect().top - list.getBoundingClientRect().top : null;
    setEarlierState(earlierOpen ? null : { project: projectId, shown: EARLIER_PAGE });
  }, [earlierOpen, projectId]);
  useLayoutEffect(() => {
    const off = anchorRef.current;
    anchorRef.current = null;
    const list = listRef.current;
    const btn = earlierRef.current;
    if (off === null || !list || !btn) return;
    const want = list.scrollTop + (btn.getBoundingClientRect().top - list.getBoundingClientRect().top) - off;
    const max = list.scrollHeight - list.clientHeight;
    if (want > max) {
      // Grow the spacer now (before paint), so the scroll can reach `want`.
      const next = spacerRef.current + want - max;
      const sp = list.querySelector<HTMLElement>('[data-testid="session-fold-spacer"]');
      if (sp) sp.style.height = `${next}px`;
      spacerRef.current = next;
      setSpacer(next);
    }
    list.scrollTop = want;
  }, [earlierOpen]);
  const onListScroll = useCallback(() => {
    if (spacer === 0) return;
    const list = listRef.current;
    const sp = list?.querySelector<HTMLElement>('[data-testid="session-fold-spacer"]');
    if (list && sp && sp.offsetTop >= list.scrollTop + list.clientHeight) setSpacer(0);
  }, [spacer, setSpacer]);

  // Search: the header line becomes a field in place.
  const [searchOpen, setSearchOpen] = useState(false);
  const [query, setQuery] = useState('');
  const searchRef = useRef<HTMLInputElement>(null);
  const closeSearch = useCallback(() => {
    setSearchOpen(false);
    setQuery('');
  }, []);
  useEffect(() => {
    if (searchOpen) searchRef.current?.focus();
  }, [searchOpen]);
  // A project switch closes the search (it belonged to the other list).
  useEffect(() => {
    setSearchOpen(false);
    setQuery('');
  }, [projectId]);
  const searching = searchOpen && query.trim() !== '';
  const hits = useMemo(
    () => (searching ? searchSessions(sortedSessions, query) : []),
    [searching, sortedSessions, query],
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
    if (selState.project !== projectId) return EMPTY_SELECTION;
    return pruneSelection(selState.sel, new Set(sessionById.keys()));
  }, [selState, projectId, sessionById]);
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
    setSelState({
      project: projectId,
      sel: mode === 'range'
        ? rangeSelect(sel, orderRef.current, id, selectedSessionId, tickable)
        : toggleSelect(sel, id, tickable),
    });
  }, [projectId, sel, selectedSessionId, tickable]);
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
    const selected = current && !pageOpen;
    const a = liveOf(session);
    return (
      <SessionListItem
        key={session.session_uuid ?? session.session_id}
        session={session}
        hideKindChip={inGroup}
        selected={selected}
        wasHere={current && pageOpen}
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
  const renderNode = (node: SessionListNode) =>
    node.type === 'session' ? renderRow(node.session) : renderGroup(node.group);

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
      className="session-select-scope relative flex flex-col flex-1 min-h-0"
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
        {searchOpen ? (
          // Spec 222: the field sits in the header row itself, so opening it
          // moves nothing below.
          <label className="session-search-field" data-testid="session-search-field">
            <Search size={12} aria-hidden="true" className="shrink-0 text-muted" />
            <input
              ref={searchRef}
              type="text"
              data-testid="session-search-input"
              spellCheck={false}
              autoComplete="off"
              value={query}
              placeholder={t('sessionSidebar.search')}
              aria-label={t('sessionSidebar.search')}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.nativeEvent.isComposing || e.keyCode === 229) return;
                if (e.key === 'Escape') {
                  e.preventDefault();
                  closeSearch();
                }
              }}
              onBlur={() => {
                if (!query) closeSearch();
              }}
            />
            <button
              type="button"
              data-testid="session-search-clear"
              aria-label={t('sessionSidebar.searchClear')}
              data-tip={t('sessionSidebar.searchClear')}
              style={{ visibility: query ? 'visible' : 'hidden' }}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => {
                setQuery('');
                searchRef.current?.focus();
              }}
            >
              <X size={12} aria-hidden="true" />
            </button>
          </label>
        ) : (
          <>
            <span>{t('sessionSidebar.header')}</span>
            <span className="text-muted" aria-hidden="true">·</span>
            {filter !== 'all' && !filterOpen && (
              <>
                <span data-testid="session-header-filter">{t(FILTERS.find((f) => f.key === filter)!.labelKey)}</span>
                <span className="text-muted" aria-hidden="true">·</span>
              </>
            )}
            <span data-testid="session-active-count" className="tabular-nums">{visibleCount}</span>
            <span className="ml-auto -mr-[5px] flex shrink-0 gap-0.5">
              <button
                type="button"
                data-testid="session-search-toggle"
                aria-label={t('sessionSidebar.search')}
                data-tip={t('sessionSidebar.search')}
                onClick={() => setSearchOpen(true)}
                className="inline-flex h-[22px] w-[22px] shrink-0 items-center justify-center rounded-md text-muted transition-colors hover:bg-chrome-hover hover:text-primary"
              >
                <Search size={14} aria-hidden="true" />
              </button>
              <button
                type="button"
                data-testid="session-filter-toggle"
                aria-expanded={filterOpen}
                aria-label={t('sessionSidebar.filterToggle')}
                data-tip={t('sessionSidebar.filterToggle')}
                onClick={toggleFilterOpen}
                className={`inline-flex h-[22px] w-[22px] shrink-0 items-center justify-center rounded-md transition-colors hover:bg-chrome-hover hover:text-primary ${
                  filterOpen ? 'bg-chrome-hover text-primary' : filter !== 'all' ? 'text-accent' : 'text-muted'
                }`}
              >
                {/* A filter icon, not a chevron: in the column headers a chevron
                    means only "collapse this column" (2026-11-18). */}
                <ListFilter size={14} aria-hidden="true" />
              </button>
            </span>
          </>
        )}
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
        ref={listRef}
        onScroll={onListScroll}
        className={`session-list flex-1 overflow-y-auto px-1.5 pb-1.5 flex flex-col gap-0.5${searching ? ' is-searching' : ''}${selecting ? ' has-selbar' : ''}`}
        data-testid="session-list"
      >
        {/* Item 157 + design pass D (8.7): New session is the first row, a
            solid raised button, sticky while the list scrolls; 12px below it
            before the first session, whose selected state is a flat pill.
            The sticky wrapper repaints the window's chrome (chrome-fill) so
            rows scrolling under it never show through its gaps. */}
        {onNewSession && (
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
        )}
        {searching ? (
          hits.length > 0 ? (
            hits.map((h) => renderRow(h, false, query.trim()))
          ) : (
            <p className="text-caption text-secondary py-2 pl-[30px] pr-2" data-testid="session-search-empty">
              {t('sessionSidebar.noMatch')}
            </p>
          )
        ) : (
          <>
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
            {live.map(renderNode)}
            {/* Spec 222: everything else behind one row. No heading, no
                dates; it opens in place and stays where it is. */}
            {earlier.length > 0 && (
              <button
                ref={earlierRef}
                type="button"
                data-testid="session-earlier"
                aria-expanded={earlierOpen}
                onClick={toggleEarlier}
                className="w-full flex items-center gap-1.5 px-2.5 py-[7px] rounded-[var(--r-small)] text-left text-caption text-secondary hover:text-primary hover:bg-session-selected/50 transition-colors"
              >
                <span className="w-[14px] shrink-0 flex items-center justify-center">
                  {earlierOpen ? <ChevronDown size={12} aria-hidden="true" /> : <ChevronRight size={12} aria-hidden="true" />}
                </span>
                <span className="min-w-0 truncate">{t('sessionSidebar.earlier', { n: earlierCount })}</span>
              </button>
            )}
            {earlierOpen && earlier.slice(0, earlierShown).map(renderNode)}
            {earlierOpen && earlier.length > earlierShown && (
              <button
                type="button"
                data-testid="session-earlier-more"
                onClick={() => setEarlierState({ project: projectId, shown: earlierShown + EARLIER_PAGE })}
                className="w-full flex items-center gap-1.5 px-2.5 py-[7px] rounded-[var(--r-small)] text-left text-caption text-secondary hover:text-primary hover:bg-session-selected/50 transition-colors"
              >
                <span className="w-[14px] shrink-0" aria-hidden="true" />
                <span className="min-w-0 truncate">{t('sessionSidebar.showMore')}</span>
              </button>
            )}
          </>
        )}
        <div data-testid="session-fold-spacer" aria-hidden="true" className="shrink-0" style={{ height: spacer }} />
      </div>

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
    </section>
  );
}

export interface SessionRailProps {
  projectId: string | null;
  selectedSessionId?: string | null;
  onExpand: () => void;
}

/**
 * SessionRail — the session column folded to 20px (2026-11-18), modelled on
 * the project list's edge strip: the whole rail is the expand toggle, with
 * its chevron at the vertical centre, where the open column's edge handle
 * is (round 3), and a single dot says that some other session waits on the
 * user, by the same `isWaiting` predicate the automation groups count with —
 * no count, no second definition. The session being viewed lights it only
 * when the user marked it unread (#207), as its row. Hovering the rail shows
 * its label with the key, to the right of its chevron (2026-12-19, reverses
 * the 2026-11-18 no-tip call).
 *
 * 2026-11-30: the rail carries only its chevron (and the dot, a signal, not
 * a control). The New session, gear, 概览 and narrow-window panel buttons
 * that were stacked on it are gone; each is one click away on the open
 * column. The chevron is the folded right panel's (PanelHandle): 16px at a
 * 2.5 stroke, secondary at rest, its box lighting while the rail is hovered.
 */
export function SessionRail({
  projectId,
  selectedSessionId,
  onExpand,
}: SessionRailProps) {
  const t = useT();
  const { sessions } = useSessions(projectId);
  const { seenAt, isMarked } = useSeenReplies(projectId, sessions);
  const waiting = sessions.some((s) => {
    const marked = isMarked(s);
    // The viewed session lights it only when marked unread (#207), as its row.
    return (s.session_id !== selectedSessionId || marked) &&
      isWaiting({ ...s, checked_reply_at: seenAt(seenKey(s)) ?? null, marked_unread: marked });
  });
  return (
    <div className="relative h-full w-full">
      {/* The whole rail expands. Its chevron sits at the rail's vertical
          centre, where the open column's collapse handle is (round 3,
          2026-11-18), so folding and unfolding happen under one pointer
          position. The dot keeps its place near the top: the edge strip
          keeps its own dot on that line. */}
      <button
        type="button"
        data-testid="session-rail-expand"
        aria-label={t('sessionSidebar.expand')}
        data-tip={t('sessionSidebar.expand')}
        data-tip-keys="mod+shift+b"
        data-tip-side="right"
        aria-expanded={false}
        aria-keyshortcuts={appShortcutAria('sessions')}
        onClick={onExpand}
        className="group absolute inset-0 focus:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-accent"
      >
        <span
          data-testid="session-rail-chevron"
          className="absolute left-0 top-1/2 flex h-7 w-5 -translate-y-1/2 items-center justify-center rounded-md text-secondary transition-colors group-hover:bg-chrome-hover group-hover:text-primary"
        >
          <ChevronRight size={16} strokeWidth={2.5} aria-hidden="true" />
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
    </div>
  );
}
