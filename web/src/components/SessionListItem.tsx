// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * SessionListItem — one row in the Chat-tab session sidebar.
 *
 * Renders:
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
 * Delete: pick Delete from the menu → confirmation dialog → Delete confirms via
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

import { memo, useEffect, useMemo, useRef, useState } from 'react';
import { Pin } from 'lucide-react';
import type { Project, SessionListEntry } from '../types';
import { AnchoredProjectPicker } from './workbench/ProjectPicker';
import { SessionStatusGlyph } from './SessionStatusGlyph';
import { getStatusDisplay, rowDisplayStatus } from './sessionStatus';
import { classifySessionName, type SessionKind } from '../lib/sessionLabel';
import type { StringKey } from '../i18n/strings';
import { useT } from '../i18n/useT';
import { formatRelativeTime } from '../utils/relativeTime';
import MessageAvatar from './MessageAvatar';
import { BranchMark } from './WorkingFolderSelect';

export interface SessionListItemProps {
  session: SessionListEntry;
  selected: boolean;
  /**
   * Spec 137 (the folder shell): a page fills the right area and this is the
   * session the user came from. A faint mark — secondary text, regular
   * weight, no fill — so the column still says where the chat is, without
   * claiming the row is what the right area shows. Clicking it returns to
   * the chat like any row.
   */
  wasHere?: boolean;
  /** Select this session. Receives the sessionId (stable-callback friendly). */
  onSelect: (sessionId: string) => void;
  /** Persist a renamed display label. Receives (sessionId, newName). */
  onRename?: (sessionId: string, name: string) => void | Promise<void>;
  /** Pin/unpin this session. Receives (sessionId, nextPinnedState). */
  onPin?: (sessionId: string, pinned: boolean) => void | Promise<void>;
  /** Delete this session. Receives the sessionId. */
  onDelete?: (sessionId: string) => void | Promise<void>;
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
}

/** i18n key for each machine-session chip; attachment/plain render no chip. */
const KIND_CHIP_KEY: Partial<Record<SessionKind, StringKey>> = {
  queue: 'sessionItem.kind.queue',
  schedule: 'sessionItem.kind.schedule',
  file_watch: 'sessionItem.kind.fileWatch',
  memory: 'sessionItem.kind.memory',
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
  wasHere = false,
  menus = true,
}: SessionListItemProps) {
  const [hovered, setHovered] = useState(false);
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
  // Spec 102: a running worker lights the row even though the manager-only
  // `status` stays idle for the whole pinned run.
  const display = getStatusDisplay(rowDisplayStatus(session));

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

  function confirmDelete() {
    setConfirmingDelete(false);
    void onDelete?.(session.session_id);
  }

  return (
    <div
      ref={rowRef}
      role="button"
      tabIndex={0}
      aria-selected={selected}
      aria-label={t(unread ? 'sessionItem.ariaUnread' : 'sessionItem.aria', { label: ariaLabel })}
      data-testid={`session-list-item-${session.session_id}`}
      data-was-here={wasHere || undefined}
      onClick={() => {
        if (editing) return;
        onSelect(session.session_id);
      }}
      onKeyDown={(e) => {
        if (editing) return;
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          onSelect(session.session_id);
        }
      }}
      onContextMenu={menus ? (e) => {
        e.preventDefault();
        e.stopPropagation();
        setMenuOpen(true);
      } : undefined}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      style={
        selected
          ? { background: 'var(--color-session-selected)' }
          : undefined
      }
      className={[
        'session-row relative flex items-center gap-1.5 px-2.5 py-[7px] rounded-[var(--r-small)] cursor-pointer select-none transition-colors',
        selected ? 'font-medium text-selected-text' : 'hover:bg-session-selected/50',
        gone ? 'is-gone' : '',
      ].join(' ')}
    >
      {/* Status glyph — only differentiating states (running/waiting/blocked/
          starting) light up; idle rows stay clean. The fixed-width slot is
          always reserved so names align across mixed-state lists. */}
      {/* A pinned row fills the slot with a muted pin — but only while resting.
          Status keeps the slot whenever it has something to say: it is
          time-sensitive, whereas the pin is already announced by the row's
          position at the top of the list. Two glyphs would need two slots and
          would misalign every name below. */}
      <span
        aria-hidden="true"
        data-testid="session-status-glyph"
        className="w-[14px] text-center"
        style={{ color: display.color, fontSize: '13px', lineHeight: 1, flexShrink: 0 }}
      >
        {display.resting ? (
          session.pinned ? (
            <Pin
              size={10}
              className="inline text-secondary"
              fill="currentColor"
              data-testid="session-pin-glyph"
            />
          ) : (
            ''
          )
        ) : (
          display.glyph
        )}
      </span>

      {/* Session name + time (or inline rename input). Machine-originated
          sessions (queue / triggers) carry a quiet kind chip at the FRONT of
          the name; when nothing human-readable survived the machine prefix
          the chip carries the row alone. */}
      <span className="flex-1 min-w-0 flex items-baseline gap-1.5">
        {!editing && importAgent && (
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
        {!editing && chipText && !hideKindChip && (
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
            <span
              data-testid="session-name"
              className={`text-caption truncate${wasHere ? ' text-secondary font-normal' : ' text-primary'}${unread ? ' font-medium' : ''}`}
              onDoubleClick={menus ? (e) => {
                e.stopPropagation();
                startRename();
              } : undefined}
            >
              {label}
            </span>
            {/* Session worktree: a small branch mark (the name on hover). */}
            {session.worktree && <BranchMark worktree={session.worktree} compact />}
            {/* Unread dot (spec 108) — the "something for you" accent blue the
                waiting/queued glyphs use. Not in the glyph slot (status and
                pin own it) and not where ⚠ sits. */}
            {unread && (
              <span
                data-testid="session-unread-dot"
                title={t('sessionItem.unread')}
                className="w-1.5 h-1.5 rounded-full bg-accent shrink-0 self-center"
              />
            )}
            <span
              data-testid="session-time"
              className="text-micro text-secondary shrink-0"
            >
              {formatRelativeTime(session.last_activity_at, t)}
            </span>
          </>
        )}
      </span>

      {/* Error indicator (amber ⚠ from SessionStatusGlyph) */}
      <SessionStatusGlyph lastTerminalEvent={session.last_terminal_event} />

      {/* Three-dot menu — shown only on hover (or when selected/open) */}
      {!editing && menus && (
        <div
          ref={menuRef}
          className="session-dots relative"
          data-testid="session-three-dot-menu"
          style={{ visibility: hovered || selected || menuOpen || moveOpen ? 'visible' : 'hidden' }}
          aria-hidden={!hovered && !selected && !menuOpen && !moveOpen}
        >
          <button
            type="button"
            aria-label={t('sessionItem.optionsAria', { label: ariaLabel })}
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
              {/* A worktree session stays in its repository's project: moving
                  it elsewhere would leave its work behind (the daemon refuses). */}
              {onMove && moveProjects && moveProjects.length > 1 && !session.worktree?.path && (
                <button
                  type="button"
                  role="menuitem"
                  data-testid="session-action-move"
                  onClick={(e) => {
                    e.stopPropagation();
                    setMenuOpen(false);
                    setMoveOpen(true);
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
          onClose={() => setMoveOpen(false)}
          testId="session-move-picker"
        />
      )}

      {/* Delete confirmation dialog */}
      {confirmingDelete && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={t('sessionItem.deleteConfirm.aria')}
          data-testid="session-delete-confirm"
          className="fixed inset-0 z-[100] flex items-center justify-center bg-black/30"
          onClick={(e) => {
            e.stopPropagation();
            setConfirmingDelete(false);
          }}
        >
          <div
            className="max-w-sm w-[320px] surface-float-pop p-4"
            onClick={(e) => e.stopPropagation()}
          >
            <p className="text-body text-primary font-medium mb-1">{t('sessionItem.deleteConfirm.title')}</p>
            <p className="text-caption text-secondary mb-4">
              {t('sessionItem.deleteConfirm.body')}
            </p>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                data-testid="session-delete-cancel"
                onClick={(e) => {
                  e.stopPropagation();
                  setConfirmingDelete(false);
                }}
                className="px-3 py-1.5 text-body rounded-md border border-border text-secondary hover:bg-card-hover"
              >
                {t('sessionItem.deleteConfirm.cancel')}
              </button>
              <button
                type="button"
                data-testid="session-delete-confirm-button"
                onClick={(e) => {
                  e.stopPropagation();
                  confirmDelete();
                }}
                className="px-3 py-1.5 text-body rounded-md bg-red-600 text-white hover:bg-red-700"
              >
                {t('sessionItem.delete')}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// Bug #48 (fix D): memoized so an agent.status-triggered session-list refresh
// re-renders only rows whose props actually changed, not the whole list.
// Effective only because SessionSidebar passes stable (useCallback) handlers.
export const SessionListItem = memo(SessionListItemBase);
