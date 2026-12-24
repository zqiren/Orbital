// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * SessionSidebar — one project's sessions as a list of their own: the
 * phone's session sheet (PhoneSessionSheet). The desktop has no session
 * column since 2026-12-24; there a project's sessions open in place in the
 * sidebar (sidebar/ProjectConversations). Both draw their rows with
 * sessionSelect/useSessionRows.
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
 *   onSessionSelect   — called with the clicked session_id; ChatTab updates the
 *                       route and persists.
 */

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { ChevronDown, ChevronRight, ListFilter, Search, X } from './icons';
import type { Project, SessionListEntry } from '../types';
import {
  buildSessionList,
  EARLIER_PAGE,
  foldSessionNodes,
  isLiveSession,
  MIN_VISIBLE_ROWS,
  searchSessions,
  type SessionFilter,
  type SessionListNode,
} from '../utils/sessionGroups';
import type { StringKey } from '../i18n/strings';
import { useT } from '../i18n/useT';
import { useSessionRows } from './sessionSelect/useSessionRows';

const FILTER_KEY = 'orbital:sessionSidebar.filter';
const FILTER_OPEN_KEY = 'orbital:sessionSidebar.filterOpen';

const FILTERS: { key: SessionFilter; labelKey: StringKey }[] = [
  { key: 'all', labelKey: 'sessionSidebar.filter.all' },
  { key: 'chats', labelKey: 'sessionSidebar.filter.chats' },
  { key: 'automations', labelKey: 'sessionSidebar.automations' },
];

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
  onSessionSelect?: (sessionId: string) => void;
  /**
   * Called after a session is successfully deleted. ChatTab uses this to
   * navigate away when the deleted session was the one being viewed. Receives
   * the deleted session_id and the list of session_ids that REMAIN (already
   * pruned), so the caller can navigate to the most-recent remaining session.
   */
  onSessionDeleted?: (deletedId: string, remaining: SessionListEntry[]) => void;
  /** Spec 180: every project, sidebar order — the 移动到项目… picker. */
  projects?: readonly Project[];
  /** Spec 180: a session moved to another project (same id). */
  onSessionMoved?: (sessionId: string, toProjectId: string) => void;
  /**
   * The rows' ⋯ / rename menus (default on). The phone's session sheet turns
   * them off: there a row only switches sessions.
   */
  rowMenus?: boolean;
}

export function SessionSidebar({
  projectId,
  selectedSessionId,
  onSessionSelect,
  onSessionDeleted,
  projects,
  onSessionMoved,
  rowMenus = true,
}: SessionSidebarProps) {
  const t = useT();
  const { sorted: sortedSessions, loading, unreadOf, renderRow, renderGroup, selecting, overlay } =
    useSessionRows({
      projectId, selectedSessionId, onSessionSelect, onSessionDeleted, projects, onSessionMoved, rowMenus,
    });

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

      {overlay}
    </section>
  );
}
