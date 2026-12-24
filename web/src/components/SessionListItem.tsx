// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * SessionListItem — one row in the Chat-tab session sidebar.
 *
 * Renders (spec 222 §4.2: one state per row, see sessionRowState):
 *   - The mark in the 14px slot (SessionMark): green spinner working,
 *     accent "?" needs you, the 10px blue unread dot (finished, not seen;
 *     half filled once opened and left before its end, spec 228),
 *     amber "!" failed, grey hourglass limited, else the pin on a pinned row.
 *   - One line unless live: a session that needs the user or is working gets
 *     a second muted line (what is asked / what it is doing).
 *   - The time slot says the state's value: nothing (needs you), "Failed",
 *     "until 21:00", the to-do count "3/5" (its checklist on hover, tap on a
 *     phone) or the elapsed working time, else the relative time.
 *
 * Before spec 222 (kept for the record):
 *   - Status glyph (◐/⟳/⚠/⏸) in the status color.
 *   - Kind chip at the FRONT of the name for machine-originated sessions
 *     (queue / schedule trigger / file-watch trigger), classified from the
 *     auto-derived name + origin field by lib/sessionLabel.ts. Attachment-
 *     first sessions get no chip — their label becomes the file basename.
 *   - Display name (cleaned label → per-kind fallback → "New session").
 *   - last_activity_at as a short relative time (or "—" if null).
 *   - SessionStatusGlyph error indicator (amber ⚠ when last_terminal_event.type === 'error').
 *   - Unread badge (spec 108): a 6 px accent dot before the time + a bolder
 *     name while `unread` — the agent replied after the user's last message
 *     and this device has not shown that reply yet. Its own slot: an errored
 *     session can be both unread and errored, a pinned one unread and pinned.
 *   - Imported sessions (session import, 2026-10-21): the source agent's mark
 *     (the shared MessageAvatar, scaled to the row) before the name. Ordinary
 *     sessions carry no mark, so the mark alone identifies the row; "Imported"
 *     lives in the accessible label and the mark's tooltip, never as a text
 *     chip (at 260 px a chip left the name ~55 px).
 *   - Hover-revealed three-dot menu: Pin, Rename, Mark as unread (#207: only
 *     on a row not already showing as unread, so it never does nothing),
 *     Move, Delete.
 *
 * Inline rename: double-click the name (or pick Rename from the menu) → editable
 * input → Enter or blur saves via onRename; Escape cancels.
 *
 * Delete: pick Delete from the menu → confirmation dialog (SessionDeleteDialog,
 * which may offer to delete the session's worktree too) → Delete confirms via
 * onDelete.
 *
 * Move (spec 180): 移动到项目… opens the Workbench's project picker (no 自动
 * row, every project, this one ticked) beside the row. A pick moves the
 * session at once — a running one too, no confirmation — and the row folds
 * out of this project's list. On a device with no hover (a touch screen) the
 * ⋯ is always visible, so the menu is reachable without a long-press.
 *
 * Active row: white bg + subtle shadow + font-weight 500.
 */

import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Check, Clock, FolderSearch, ICON_STROKE_STRONG, ListOrdered, type LucideIcon } from './icons';
import type { Project, SessionListEntry, SessionPlan } from '../types';
import { AnchoredProjectPicker } from './workbench/ProjectPicker';
import { SessionMark } from './SessionStatusGlyph';
import { formatElapsed, formatResetTime, sessionRowState, type RowState } from './sessionStatus';
import { leadStarts, matchRange } from '../utils/sessionGroups';
import { classifySessionName, type SessionKind } from '../lib/sessionLabel';
import type { StringKey } from '../i18n/strings';
import { useT } from '../i18n/useT';
import { formatRelativeTime, formatShortTime } from '../utils/relativeTime';
import MessageAvatar from './MessageAvatar';
import { agentDisplayName } from '../utils/onboarding';
import { SessionDeleteDialog } from './SessionDeleteDialog';
import { BranchMark } from './WorktreeToggle';
import { isToggleClick } from './sessionSelect/selection';
import './sessionSelect/sessionSelect.css';

export interface SessionListItemProps {
  session: SessionListEntry;
  selected: boolean;
  /** Select this session. Receives the sessionId (stable-callback friendly). */
  onSelect: (sessionId: string) => void;
  /** Persist a renamed display label. Receives (sessionId, newName). */
  onRename?: (sessionId: string, name: string) => void | Promise<void>;
  /** Pin/unpin this session. Receives (sessionId, nextPinnedState). */
  onPin?: (sessionId: string, pinned: boolean) => void | Promise<void>;
  /** Delete this session. Receives the sessionId, plus `{ removeWorktree:
   *  true }` when the user ticked "Also delete this worktree". */
  onDelete?: (sessionId: string, opts?: { removeWorktree?: boolean }) => void | Promise<void>;
  /**
   * #207: put the unread dot back on this session. Offered only while the
   * row is not showing as unread. Absent: not in the menu.
   */
  onMarkUnread?: (sessionId: string) => void;
  /**
   * Spec 180: move this session to another project. Resolves when it moved
   * (the row is gone from this list by then); rejects to put the row back.
   * Absent: no 移动到项目… in the menu.
   */
  onMove?: (sessionId: string, toProjectId: string) => Promise<void>;
  /** Spec 180: the move picker's projects (every project, sidebar order). */
  moveProjects?: readonly Project[];
  /** Spec 180: the project this row is in (ticked in the move picker). */
  projectId?: string | null;
  /**
   * Drop the kind chip. Set for runs listed under their automation's group
   * header, which already states the kind — repeating it on every run only
   * squeezes the name. The chip still feeds the accessible label.
   */
  hideKindChip?: boolean;
  /**
   * The agent replied after the user's last message and this device has not
   * shown that reply (spec 108, derived by the sidebar from the two server
   * timestamps + the per-device seen map). A boolean so `memo` stays effective.
   */
  unread?: boolean;
  /**
   * The row's ⋯ menu, its right-click menu and double-click rename. Off in
   * the phone's session sheet, where the row only switches sessions (a 20px
   * ⋯ and a dropdown inside a scrolling sheet do not work by touch).
   */
  menus?: boolean;
  /**
   * Spec 222: the live line of a working session (the Workbench store's
   * activity: the manager's status line, else the last tool step). null =
   * nothing reported since this client connected.
   */
  activity?: string | null;
  /** Spec 222: a to-do list reported live in this turn; wins over the
   *  list entry's `plan` (which is as old as the last list fetch). */
  livePlan?: SessionPlan | null;
  /** Spec 222: the search query; its match in the title is emphasised and
   *  kept in view past the ellipsis. */
  query?: string;
  /**
   * 2026-12-17, ticking sessions to move them together. `onTick` present:
   * Cmd-click (Ctrl-click off the Mac) toggles this row, Shift-click ticks the
   * range up to it, and the ⋯ menu offers 选择 above Move. Absent (the
   * phone's sheet): no selection.
   */
  onTick?: (sessionId: string, mode: 'toggle' | 'range') => void;
  /** A selection exists in the column: the mark slot is a round checkbox and
   *  a plain click toggles instead of opening. */
  selecting?: boolean;
  /** This row is ticked. */
  checked?: boolean;
  /** The move route takes this session (default true); false: never ticked,
   *  no checkbox. */
  tickable?: boolean;
  /** ⋯ → Move on a ticked row acts on the whole selection (the column opens
   *  its picker beside this row). */
  onMoveSelection?: (anchor: HTMLElement) => void;
  /** The Move picker's first row 新建项目… for this one session. */
  onNewProject?: (sessionId: string, anchor: HTMLElement) => void;
  /** The column is moving this row with the selection: it folds out, and
   *  comes back when the move failed. */
  leaving?: boolean;
  /** The desktop sidebar (2026-12-24): one 28px line on the folder rows' own
   *  grid. What the column showed around the title goes where it does not
   *  move it: a live row's second line and the imported mark into the row's
   *  tooltip, the automation kind behind the title, the ⋯ over the time. */
  dense?: boolean;
  /** `dense`: a run listed under its automation's row, one step in. */
  nested?: boolean;
}

/** The menu of a row near the foot of the list opens below its edge: bring
 *  it into view. */
function scrollMenuIntoView(el: HTMLElement | null): void {
  el?.scrollIntoView?.({ block: 'nearest' });
}

/** i18n key for each machine-session chip; attachment/plain render no chip. */
const KIND_CHIP_KEY: Partial<Record<SessionKind, StringKey>> = {
  queue: 'sessionItem.kind.queue',
  schedule: 'sessionItem.kind.schedule',
  file_watch: 'sessionItem.kind.fileWatch',
  memory: 'sessionItem.kind.memory',
};

/** The same kinds as an icon, where a word would push the title. */
const KIND_ICON: Partial<Record<SessionKind, LucideIcon>> = {
  queue: ListOrdered,
  schedule: Clock,
  file_watch: FolderSearch,
};

function SessionListItemBase({
  session,
  selected,
  onSelect,
  onRename,
  onPin,
  onDelete,
  onMarkUnread,
  onMove,
  moveProjects,
  projectId = null,
  hideKindChip = false,
  unread = false,
  menus = true,
  activity = null,
  livePlan = null,
  query = '',
  onTick,
  selecting = false,
  checked = false,
  tickable = true,
  onMoveSelection,
  onNewProject,
  leaving = false,
  dense = false,
  nested = false,
}: SessionListItemProps) {
  const [hovered, setHovered] = useState(false);
  const [focused, setFocused] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState('');
  const [confirmingDelete, setConfirmingDelete] = useState(false);
  const [moveOpen, setMoveOpen] = useState(false);
  const [gone, setGone] = useState(false);
  const rowRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const t = useT();
  // The column folds this row out while it moves with the selection (from
  // its own height, as a single move does); back in place if it failed.
  useLayoutEffect(() => {
    const el = rowRef.current;
    if (!el) return;
    if (leaving) {
      el.style.height = `${el.offsetHeight}px`;
      void el.offsetHeight;
    } else if (!gone) {
      el.style.height = '';
    }
  }, [leaving]); // eslint-disable-line react-hooks/exhaustive-deps
  const canTick = !!onTick && tickable;
  const showBox = selecting && canTick;
  // Spec 222: one state per row. A running worker (spec 102) reads as
  // working although the manager-only `status` stays idle.
  const state: RowState = useMemo(
    () => sessionRowState(livePlan ? { ...session, plan: livePlan } : session, unread),
    [session, livePlan, unread],
  );
  const liveLine =
    state.kind === 'need'
      // A permission names what it would run ("批准：rm -rf build"); a
      // question or an ask is its own text.
      ? state.text && (state.about === 'approval' ? t('sessionItem.need.approve', { text: state.text }) : state.text)
      : state.kind === 'working'
        // Nothing reported yet since this client connected (a reload during
        // a long step): who is working, so the row keeps its two-line height
        // when the first step arrives instead of growing under the pointer.
        ? activity || state.plan?.current || agentDisplayName(session.pinned_target ?? null)
        : null;
  const line2 = dense ? null : liveLine;
  const strong = state.kind === 'need' || state.kind === 'unread' || state.kind === 'half';

  const labelInfo = useMemo(
    () => classifySessionName(session.name, session.origin),
    [session.name, session.origin],
  );
  const chipKey = KIND_CHIP_KEY[labelInfo.kind];
  const chipText = chipKey ? t(chipKey) : null;
  // Fallback chain: cleaned label → "Attachment" for basename-less attachment
  // sessions → '' for chip-carried machine sessions → "New session" for plain
  // (a raw id means nothing to the user).
  const label =
    labelInfo.displayName ??
    (labelInfo.kind === 'attachment'
      ? t('sessionItem.kind.attachment')
      : chipText
        ? ''
        : t('sessionHeading.new'));
  // Session import: a native Claude Code / Codex conversation. The agent comes
  // from the import block, else the pin the daemon gives every imported row.
  const isImported = session.origin === 'imported' || session.imported !== undefined;
  const importAgent = isImported
    ? (session.imported?.agent || session.pinned_target || undefined)
    : undefined;
  const importedText = isImported ? t('session.imported') : null;
  // Dense: the slot before the title is the mark's alone, so every title
  // starts on one line; an automation's kind sits behind it.
  const KindIcon = dense && !hideKindChip ? KIND_ICON[labelInfo.kind] : undefined;
  const importedTip = importedText && importAgent ? `${importedText} · ${importAgent}` : importedText;
  const denseTip = dense ? [label || chipText, liveLine, importedTip].filter(Boolean).join('\n') : undefined;
  const dotsShown = hovered || menuOpen || moveOpen || (dense ? focused : selected);
  const ariaLabel = [importedText, chipText, label].filter(Boolean).join(' ').trim() || label;

  // Focus the rename input when editing starts.
  useEffect(() => {
    if (editing && inputRef.current) {
      inputRef.current.focus();
      inputRef.current.select();
    }
  }, [editing]);

  // Close the menu on outside click / Escape.
  useEffect(() => {
    if (!menuOpen) return;
    function onDocMouseDown(e: MouseEvent) {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    }
    function onKey(e: KeyboardEvent) {
      if (e.key === 'Escape') setMenuOpen(false);
    }
    document.addEventListener('mousedown', onDocMouseDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDocMouseDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [menuOpen]);

  function startRename() {
    setMenuOpen(false);
    setDraft(label);
    setEditing(true);
  }

  function commitRename() {
    const trimmed = draft.trim();
    setEditing(false);
    if (trimmed && trimmed !== label) {
      void onRename?.(session.session_id, trimmed);
    }
  }

  function cancelRename() {
    setEditing(false);
    setDraft('');
  }

  async function moveTo(toProjectId: string) {
    setMoveOpen(false);
    if (!onMove || toProjectId === projectId) return;
    // Fold the row out from its own height (prototype `.srow.gone`).
    const el = rowRef.current;
    if (el) {
      el.style.height = `${el.offsetHeight}px`;
      void el.offsetHeight;
    }
    setGone(true);
    try {
      await onMove(session.session_id, toProjectId);
    } catch {
      setGone(false);
      if (rowRef.current) rowRef.current.style.height = '';
    }
  }

  function confirmDelete(removeWorktree: boolean) {
    setConfirmingDelete(false);
    if (removeWorktree) void onDelete?.(session.session_id, { removeWorktree: true });
    else void onDelete?.(session.session_id);
  }

  return (
    <div
      ref={rowRef}
      role="button"
      tabIndex={0}
      aria-selected={selected}
      aria-label={t(unread ? 'sessionItem.ariaUnread' : 'sessionItem.aria', { label: ariaLabel })}
      data-testid={`session-list-item-${session.session_id}`}
      onClick={(e) => {
        if (editing) return;
        if (canTick) {
          if (e.shiftKey) { onTick!(session.session_id, 'range'); return; }
          if (isToggleClick(e) || selecting) { onTick!(session.session_id, 'toggle'); return; }
        }
        onSelect(session.session_id);
      }}
      onKeyDown={(e) => {
        if (editing) return;
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          if (selecting && canTick) onTick!(session.session_id, 'toggle');
          else onSelect(session.session_id);
        }
      }}
      onContextMenu={menus ? (e) => {
        e.preventDefault();
        e.stopPropagation();
        setMenuOpen(true);
      } : undefined}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      onFocus={dense ? (e) => { if (e.target.matches(':focus-visible')) setFocused(true); } : undefined}
      onBlur={dense ? (e) => { if (!e.currentTarget.contains(e.relatedTarget)) setFocused(false); } : undefined}
      title={editing ? undefined : denseTip}
      style={
        selected && !dense
          ? { background: 'var(--color-session-selected)' }
          : undefined
      }
      className={[
        dense
          ? `session-row side-row side-conv${nested ? ' is-nested' : ''}${selected ? ' is-sel' : ''}${dotsShown ? ' has-dots' : ''}`
          : 'session-row relative flex items-center gap-1.5 px-2.5 py-[7px] rounded-[var(--r-small)] cursor-pointer select-none transition-colors',
        line2 !== null ? 'is-two' : '',
        dense ? '' : selected ? 'font-medium text-selected-text' : 'hover:bg-session-selected/50',
        gone || leaving ? 'is-gone' : '',
      ].join(' ')}
      data-checked={showBox ? String(checked) : undefined}
      data-mark={dense && (showBox || state.kind !== 'idle' || session.pinned) ? 'true' : undefined}
    >
      {/* The mark: one state at a time (SessionMark). The 14px slot is
          always reserved so names align across the list. */}
      {showBox ? (
        // Selecting: the same 14px slot holds the round checkbox, so it sits
        // exactly where the mark was and the row keeps its height.
        <span data-testid="session-select-box" className="session-mark">
          <span
            role="checkbox"
            aria-checked={checked}
            aria-label={t('sessionSelect.tick')}
            className={`session-cbox${checked ? ' is-on' : ''}`}
          >
            <Check strokeWidth={ICON_STROKE_STRONG} size={10} aria-hidden="true" />
          </span>
        </span>
      ) : (
        <span data-testid="session-status-glyph" data-state={state.kind} className="session-mark">
          <SessionMark
            state={state}
            pinned={!!session.pinned}
            detail={session.last_terminal_event?.type === 'error' ? session.last_terminal_event.details : null}
          />
        </span>
      )}

      {/* Session name + time (or inline rename input). Machine-originated
          sessions (queue / triggers) carry a quiet kind chip at the FRONT of
          the name; when nothing human-readable survived the machine prefix
          the chip carries the row alone. A live row puts its second line
          under the title, starting at the title's left edge. */}
      <span className={line2 !== null ? 'flex-1 min-w-0 flex flex-col' : 'contents'}>
      <span className="session-line1 flex-1 min-w-0 flex items-baseline gap-1.5">
        {!editing && importAgent && !dense && (
          // MessageAvatar is a 26 px box; the row has room for 16. Scale the
          // shared component rather than fork a second avatar.
          <span
            data-testid="session-agent-mark"
            aria-hidden="true"
            title={importedText ?? undefined}
            className="w-4 h-4 shrink-0 self-center flex items-center justify-center"
          >
            <span className="flex scale-[0.615]">
              <MessageAvatar variant="agent" agentHandle={importAgent} />
            </span>
          </span>
        )}
        {!editing && chipText && !hideKindChip && !dense && (
          <span
            data-testid="session-kind-chip"
            title={labelInfo.detail}
            className="text-micro leading-3.5 text-secondary border border-border rounded px-1 shrink-0"
          >
            {chipText}
          </span>
        )}
        {editing ? (
          <input
            ref={inputRef}
            type="text"
            data-testid="session-rename-input"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onClick={(e) => e.stopPropagation()}
            onBlur={commitRename}
            onKeyDown={(e) => {
              e.stopPropagation();
              // Enter that commits an IME (e.g. Pinyin) candidate must not
              // commit the rename — it belongs to the input method.
              if (e.nativeEvent.isComposing || e.keyCode === 229) return;
              if (e.key === 'Enter') {
                e.preventDefault();
                commitRename();
              } else if (e.key === 'Escape') {
                e.preventDefault();
                cancelRename();
              }
            }}
            className="flex-1 min-w-0 text-caption text-primary bg-card border border-border rounded px-1 py-0.5"
          />
        ) : (
          <>
            <SessionTitle
              label={dense ? label || chipText || '' : label}
              query={query}
              className={`session-title text-caption truncate${dense ? (selected ? ' text-primary' : ' text-secondary') : ` text-primary${strong ? ' font-medium' : ''}`}`}
              onDoubleClick={menus ? (e) => {
                e.stopPropagation();
                startRename();
              } : undefined}
            />
            {/* Session worktree: a small branch mark (the name on hover). */}
            {KindIcon && chipText && (
              <span
                data-testid="session-kind-icon"
                role="img"
                aria-label={chipText}
                title={chipText}
                className="flex shrink-0 self-center text-muted"
              >
                <KindIcon size={11} aria-hidden="true" />
              </span>
            )}
            {session.worktree && <BranchMark worktree={session.worktree} compact />}
            <TimeSlot state={state} lastActivityAt={session.last_activity_at} short={dense} />
          </>
        )}
      </span>
      {line2 !== null && !editing && (
        <span
          data-testid="session-line2"
          className={`session-line2 text-micro truncate${state.kind === 'need' ? ' is-need' : ''}`}
          style={importAgent ? { paddingLeft: 22 } : undefined}
        >
          {line2}
        </span>
      )}
      </span>

      {/* Three-dot menu — shown only on hover (or when selected/open) */}
      {!editing && menus && (
        <div
          ref={menuRef}
          className="session-dots relative"
          data-testid="session-three-dot-menu"
          style={{ visibility: dotsShown ? 'visible' : 'hidden' }}
          aria-hidden={!dotsShown}
        >
          <button
            type="button"
            aria-label={t('sessionItem.optionsAria', { label: ariaLabel })}
            data-tip={t('sessionItem.more')}
            aria-haspopup="menu"
            aria-expanded={menuOpen}
            data-testid="session-three-dot-trigger"
            onClick={(e) => {
              e.stopPropagation();
              setMenuOpen((v) => !v);
            }}
            className="flex items-center justify-center w-5 h-5 rounded text-secondary hover:text-primary hover:bg-chrome-hover transition-colors"
            style={{ fontSize: '14px', lineHeight: 1 }}
          >
            ⋯
          </button>

          {menuOpen && (
            <div
              role="menu"
              data-testid="session-three-dot-dropdown"
              ref={dense ? scrollMenuIntoView : undefined}
              className="absolute right-0 top-full mt-1 z-50 min-w-[140px] surface-float-pop overflow-hidden py-1"
            >
              {/* Pin leads the menu: it is the action taken most often and the
                  only one that is reversible with no consequence. */}
              <button
                type="button"
                role="menuitem"
                data-testid="session-action-pin"
                onClick={(e) => {
                  e.stopPropagation();
                  setMenuOpen(false);
                  void onPin?.(session.session_id, !session.pinned);
                }}
                className="w-full text-left px-3 py-1.5 text-body text-primary hover:bg-card-hover"
              >
                {session.pinned ? t('sessionItem.unpin') : t('sessionItem.pin')}
              </button>
              <button
                type="button"
                role="menuitem"
                data-testid="session-action-rename"
                onClick={(e) => {
                  e.stopPropagation();
                  startRename();
                }}
                className="w-full text-left px-3 py-1.5 text-body text-primary hover:bg-card-hover"
              >
                {t('sessionItem.rename')}
              </button>
              {onMarkUnread && !unread && (
                <button
                  type="button"
                  role="menuitem"
                  data-testid="session-action-mark-unread"
                  onClick={(e) => {
                    e.stopPropagation();
                    setMenuOpen(false);
                    onMarkUnread(session.session_id);
                  }}
                  className="w-full text-left px-3 py-1.5 text-body text-primary hover:bg-card-hover"
                >
                  {t('sessionItem.markUnread')}
                </button>
              )}
              {/* 2026-12-17: 选择 starts a selection with this row ticked,
                  just above Move. */}
              {canTick && !checked && (
                <button
                  type="button"
                  role="menuitem"
                  data-testid="session-action-select"
                  onClick={(e) => {
                    e.stopPropagation();
                    setMenuOpen(false);
                    onTick!(session.session_id, 'toggle');
                  }}
                  className="w-full text-left px-3 py-1.5 text-body text-primary hover:bg-card-hover"
                >
                  {t('sessionSelect.select')}
                </button>
              )}
              {/* A worktree session stays in its repository's project: moving
                  it elsewhere would leave its work behind (the daemon refuses).
                  With 新建项目… in the picker there is somewhere to go even
                  when this is the only project. */}
              {onMove && moveProjects && (moveProjects.length > 1 || !!onNewProject) && !session.worktree?.path && (
                <button
                  type="button"
                  role="menuitem"
                  data-testid="session-action-move"
                  onClick={(e) => {
                    e.stopPropagation();
                    setMenuOpen(false);
                    if (checked && onMoveSelection && rowRef.current) onMoveSelection(rowRef.current);
                    else setMoveOpen(true);
                  }}
                  className="w-full text-left px-3 py-1.5 text-body text-primary hover:bg-card-hover"
                >
                  {t('sessionItem.moveTo')}
                </button>
              )}
              <button
                type="button"
                role="menuitem"
                data-testid="session-action-delete"
                onClick={(e) => {
                  e.stopPropagation();
                  setMenuOpen(false);
                  setConfirmingDelete(true);
                }}
                className="w-full text-left px-3 py-1.5 text-body text-error-text hover:bg-error-surface"
              >
                {t('sessionItem.delete')}
              </button>
            </div>
          )}
        </div>
      )}

      {moveOpen && moveProjects && (
        <AnchoredProjectPicker
          anchor={rowRef.current}
          placement="side"
          projects={moveProjects}
          selectedId={projectId}
          onPick={(id) => void moveTo(id)}
          onNewProject={onNewProject ? () => {
            setMoveOpen(false);
            if (rowRef.current) onNewProject(session.session_id, rowRef.current);
          } : undefined}
          onClose={() => setMoveOpen(false)}
          testId="session-move-picker"
        />
      )}

      {/* Delete confirmation dialog */}
      {confirmingDelete && (
        <SessionDeleteDialog
          projectId={projectId}
          sessionId={session.session_id}
          worktree={session.worktree}
          onCancel={() => setConfirmingDelete(false)}
          onConfirm={confirmDelete}
        />
      )}
    </div>
  );
}

/**
 * The row's title. While searching, the match is emphasised; when it would
 * sit past the ellipsis the title starts a few characters before it, led by
 * "…" (never mid-word). Drawn imperatively: the fit is a measurement.
 */
function SessionTitle({
  label, query, className, onDoubleClick,
}: {
  label: string;
  query: string;
  className: string;
  onDoubleClick?: (e: React.MouseEvent) => void;
}) {
  const ref = useRef<HTMLSpanElement>(null);
  const range = query ? matchRange(label, query) : null;
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const draw = (from: number) => {
      el.textContent = '';
      if (!range) { el.textContent = label; return; }
      const before = from > 0 ? `…${label.slice(from, range.start).trimStart()}` : label.slice(0, range.start);
      if (before) el.appendChild(document.createTextNode(before));
      const m = document.createElement('mark');
      m.textContent = label.slice(range.start, range.end);
      el.appendChild(m);
      el.appendChild(document.createTextNode(label.slice(range.end)));
    };
    const fits = () => {
      const m = el.querySelector('mark');
      if (!m) return true;
      // Leave room for the ellipsis the browser draws over the clipped end.
      const room = el.scrollWidth > el.clientWidth + 0.5 ? 13 : 0;
      return m.getBoundingClientRect().right <= el.getBoundingClientRect().right - room + 0.5;
    };
    const fit = () => {
      draw(0);
      if (!range || fits()) return;
      for (const from of leadStarts(label, range.start)) {
        draw(from);
        if (fits()) return;
      }
    };
    fit();
    if (!range || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => fit());
    ro.observe(el);
    return () => ro.disconnect();
  }, [label, range?.start, range?.end]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <span
      ref={ref}
      data-testid="session-name"
      title={query ? label : undefined}
      className={className}
      onDoubleClick={onDoubleClick}
    />
  );
}

/** The time slot: the value of the row's state, never the state's name
 *  where the mark already says it. */
function TimeSlot({ state, lastActivityAt, short = false }: {
  state: RowState;
  lastActivityAt?: string | null;
  short?: boolean;
}) {
  const t = useT();
  const cls = 'text-micro text-secondary shrink-0 font-normal';
  switch (state.kind) {
    case 'need':
      return null;
    case 'failed':
      return <span data-testid="session-time" className={cls}>{t('sessionItem.failed')}</span>;
    case 'limited': {
      const at = formatResetTime(state.resetsAt);
      return (
        <span data-testid="session-time" className={cls}>
          {at ? t('sessionItem.limitedUntil', { time: at }) : t('sessionItem.limited')}
        </span>
      );
    }
    case 'working':
      if (state.plan) return <TodoCount plan={state.plan} />;
      if (state.startedAt) return <Elapsed startedAt={state.startedAt} className={cls} />;
      break;
    default:
      break;
  }
  return <span data-testid="session-time" className={cls}>{(short ? formatShortTime : formatRelativeTime)(lastActivityAt, t)}</span>;
}

/** Elapsed working time, ticking: every second under a minute, then every
 *  15 seconds (the text changes once a minute). */
function Elapsed({ startedAt, className }: { startedAt: string; className: string }) {
  const t = useT();
  const [now, setNow] = useState(() => Date.now());
  const text = formatElapsed(startedAt, t, now);
  const young = now - Date.parse(startedAt) < 60_000;
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), young ? 1000 : 15_000);
    return () => clearInterval(id);
  }, [young]);
  return <span data-testid="session-time" className={`${className} tabular-nums`}>{text}</span>;
}

/** Most checklist lines the popover shows (the current step stays in view). */
const TODO_LINES = 6;

/**
 * The to-do count ("3/5"). Hovering it (a tap on a phone) opens the
 * checklist beside the row: done steps ticked and muted, the current one
 * emphasised, pending ones muted. The only place the list shows a checklist.
 */
function TodoCount({ plan }: { plan: SessionPlan }) {
  const t = useT();
  const ref = useRef<HTMLSpanElement>(null);
  const popRef = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<{ left: number; top: number } | null>(null);
  const hideTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const hasList = plan.entries.length > 0;
  const pointerType = useRef<string>('mouse');

  const show = () => {
    clearTimeout(hideTimer.current);
    if (hasList) setOpen(true);
  };
  const hide = (now = false) => {
    clearTimeout(hideTimer.current);
    if (now) setOpen(false);
    else hideTimer.current = setTimeout(() => setOpen(false), 140);
  };
  useEffect(() => () => clearTimeout(hideTimer.current), []);

  // Beside the row, just past the column's edge, top-aligned with the row;
  // where there is no room beside it (the phone's sheet), under the count.
  useLayoutEffect(() => {
    if (!open) return;
    const anchor = ref.current;
    const pop = popRef.current;
    if (!anchor || !pop) return;
    const row = (anchor.closest('.session-row') as HTMLElement | null)?.getBoundingClientRect() ?? anchor.getBoundingClientRect();
    const col = (anchor.closest('[data-testid="session-sidebar"], [data-testid="app-sidebar"]') as HTMLElement | null)?.getBoundingClientRect() ?? row;
    const w = pop.offsetWidth;
    const h = pop.offsetHeight;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    if (col.right + 6 + w <= vw - 8) {
      setPos({ left: col.right + 6, top: Math.max(8, Math.min(vh - h - 8, row.top - 5)) });
    } else {
      const a = anchor.getBoundingClientRect();
      const below = a.bottom + 6;
      setPos({
        left: Math.max(8, Math.min(vw - w - 8, a.right - w)),
        top: below + h <= vh - 8 ? below : Math.max(8, a.top - 6 - h),
      });
    }
  }, [open, plan]);

  // Close on scroll (the anchor moves) and, after a tap, on a tap elsewhere.
  useEffect(() => {
    if (!open) return;
    const onScroll = () => hide(true);
    const onDown = (e: PointerEvent) => {
      const target = e.target as Node;
      if (ref.current?.contains(target) || popRef.current?.contains(target)) return;
      hide(true);
    };
    window.addEventListener('scroll', onScroll, true);
    document.addEventListener('pointerdown', onDown);
    return () => {
      window.removeEventListener('scroll', onScroll, true);
      document.removeEventListener('pointerdown', onDown);
    };
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps

  const entries = plan.entries;
  const cur = entries.findIndex((e) => e.status === 'in_progress');
  const curIdx = cur >= 0 ? cur : entries.findIndex((e) => e.status === 'pending');
  const from = Math.max(0, Math.min(entries.length - TODO_LINES, (curIdx >= 0 ? curIdx : 0) - 2));
  const shown = entries.slice(from, from + TODO_LINES);
  const label = t('sessionItem.todo.aria', { done: plan.done, total: plan.total });

  return (
    <>
      <span
        ref={ref}
        data-testid="session-time"
        data-todo="true"
        aria-label={label}
        aria-expanded={hasList ? open : undefined}
        className={`session-todo text-micro text-secondary shrink-0 font-normal tabular-nums${open ? ' is-open' : ''}`}
        onPointerDown={(e) => { pointerType.current = e.pointerType; }}
        onPointerEnter={(e) => { if (e.pointerType === 'mouse') show(); }}
        onPointerLeave={(e) => {
          if (e.pointerType !== 'mouse') return;
          if (popRef.current && e.relatedTarget instanceof Node && popRef.current.contains(e.relatedTarget)) return;
          hide();
        }}
        onClick={(e) => {
          // A tap (phone) toggles the list instead of opening the session;
          // a mouse click opens the session like the rest of the row.
          if (!hasList || pointerType.current === 'mouse') return;
          e.stopPropagation();
          if (open) hide(true);
          else show();
        }}
      >
        {plan.done}/{plan.total}
      </span>
      {open && hasList && createPortal(
        <div
          ref={popRef}
          role="tooltip"
          data-testid="session-todo-pop"
          className="session-todo-pop text-caption"
          style={pos ? { left: pos.left, top: pos.top } : { left: -9999, top: 0 }}
          onMouseEnter={() => clearTimeout(hideTimer.current)}
          onMouseLeave={() => hide()}
        >
          <ol className="m-0 list-none p-0">
            {shown.map((e, i) => {
              const done = e.status === 'completed';
              const isCur = from + i === curIdx;
              return (
                <li key={from + i} className={done ? 'is-done' : isCur ? 'is-cur' : ''} data-status={e.status}>
                  <span className="tm">
                    {done ? <Check size={12} aria-hidden="true" />
                      : isCur ? <span className="session-spin" aria-hidden="true" />
                        : <span className="ring" aria-hidden="true" />}
                  </span>
                  <span className="min-w-0 truncate">{e.content}</span>
                </li>
              );
            })}
          </ol>
        </div>,
        document.body,
      )}
    </>
  );
}

// Bug #48 (fix D): memoized so an agent.status-triggered session-list refresh
// re-renders only rows whose props actually changed, not the whole list.
// Effective only because SessionSidebar passes stable (useCallback) handlers.
export const SessionListItem = memo(SessionListItemBase);
