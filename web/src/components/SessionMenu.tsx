// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * SessionMenu — what can be done with a session, behind its row's ⋯: pin,
 * rename, mark as unread (only while it is not unread), select, move, delete
 * (with its confirmation) and the move picker. The one menu for the session
 * rows of the sidebar, the phone's list and the New session page's Recent.
 *
 * The row owns whether it is open, so its right-click can open it and its ⋯
 * stays while a menu or picker is up. An action the row does not pass is not
 * in the menu.
 */

import { useEffect, useRef, useState, type RefObject } from 'react';
import type { Project, SessionListEntry } from '../types';
import { AnchoredProjectPicker, type Placement } from './workbench/ProjectPicker';
import { SessionDeleteDialog } from './SessionDeleteDialog';
import { useT } from '../i18n/useT';

export interface SessionMenuProps {
  session: SessionListEntry;
  /** The session's name, for the ⋯'s accessible label. */
  label: string;
  /** The ⋯ shows (hovered, focused, open). A touch screen always shows it. */
  shown: boolean;
  /** The row is being renamed: no ⋯. */
  hidden?: boolean;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  moveOpen: boolean;
  onMoveOpenChange: (open: boolean) => void;
  /** What the move picker and the new-project sheet open beside. */
  anchorRef: RefObject<HTMLElement | null>;
  placement?: Placement;
  /** A row near the foot of its list: bring the opened menu into view. */
  intoView?: boolean;
  unread: boolean;
  /** The project the session is in (ticked in the move picker). */
  projectId: string | null;
  onPin?: (sessionId: string, pinned: boolean) => void | Promise<void>;
  /** Start the row's inline rename. */
  onRename: () => void;
  onMarkUnread?: (sessionId: string) => void;
  /** Start a selection with this row. */
  onSelect?: () => void;
  onMove?: (toProjectId: string) => void;
  moveProjects?: readonly Project[];
  /** This row is part of a selection: Move acts on all of it. */
  onMoveSelection?: (anchor: HTMLElement) => void;
  onNewProject?: (sessionId: string, anchor: HTMLElement) => void;
  onDelete?: (sessionId: string, opts?: { removeWorktree?: boolean }) => void | Promise<void>;
}

/** The menu of a row near the foot of the list opens below its edge: bring
 *  it into view. */
function scrollMenuIntoView(el: HTMLElement | null): void {
  el?.scrollIntoView?.({ block: 'nearest' });
}

export default function SessionMenu({
  session, label, shown, hidden = false, open, onOpenChange, moveOpen, onMoveOpenChange, anchorRef, placement = 'side',
  intoView = false, unread, projectId, onPin, onRename, onMarkUnread, onSelect, onMove, moveProjects,
  onMoveSelection, onNewProject, onDelete,
}: SessionMenuProps) {
  const t = useT();
  const menuRef = useRef<HTMLDivElement>(null);
  const [confirmingDelete, setConfirmingDelete] = useState(false);
  const closeRef = useRef(onOpenChange);
  useEffect(() => { closeRef.current = onOpenChange; });

  // Close the menu on outside click / Escape.
  useEffect(() => {
    if (!open) return;
    function onDocMouseDown(e: MouseEvent) {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) closeRef.current(false);
    }
    function onKey(e: KeyboardEvent) {
      if (e.key === 'Escape') closeRef.current(false);
    }
    document.addEventListener('mousedown', onDocMouseDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDocMouseDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  function confirmDelete(removeWorktree: boolean) {
    setConfirmingDelete(false);
    if (removeWorktree) void onDelete?.(session.session_id, { removeWorktree: true });
    else void onDelete?.(session.session_id);
  }

  return (
    <>
      {!hidden && (
        <div
          ref={menuRef}
          className="session-dots relative"
          data-testid="session-three-dot-menu"
          style={{ visibility: shown ? 'visible' : 'hidden' }}
          aria-hidden={!shown}
        >
          <button
            type="button"
            aria-label={t('sessionItem.optionsAria', { label })}
            data-tip={t('sessionItem.more')}
            aria-haspopup="menu"
            aria-expanded={open}
            data-testid="session-three-dot-trigger"
            onClick={(e) => {
              e.stopPropagation();
              onOpenChange(!open);
            }}
            className="flex items-center justify-center w-5 h-5 rounded text-secondary hover:text-primary hover:bg-chrome-hover transition-colors"
            style={{ fontSize: '14px', lineHeight: 1 }}
          >
            ⋯
          </button>

          {open && (
            <div
              role="menu"
              data-testid="session-three-dot-dropdown"
              ref={intoView ? scrollMenuIntoView : undefined}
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
                  onOpenChange(false);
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
                  onOpenChange(false);
                  onRename();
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
                    onOpenChange(false);
                    onMarkUnread(session.session_id);
                  }}
                  className="w-full text-left px-3 py-1.5 text-body text-primary hover:bg-card-hover"
                >
                  {t('sessionItem.markUnread')}
                </button>
              )}
              {/* 2026-12-17: 选择 starts a selection with this row ticked,
                  just above Move. */}
              {onSelect && (
                <button
                  type="button"
                  role="menuitem"
                  data-testid="session-action-select"
                  onClick={(e) => {
                    e.stopPropagation();
                    onOpenChange(false);
                    onSelect();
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
                    onOpenChange(false);
                    if (onMoveSelection && anchorRef.current) onMoveSelection(anchorRef.current);
                    else onMoveOpenChange(true);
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
                  onOpenChange(false);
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
          anchor={anchorRef.current}
          placement={placement}
          projects={moveProjects}
          selectedId={projectId}
          onPick={(id) => onMove?.(id)}
          onNewProject={onNewProject ? () => {
            onMoveOpenChange(false);
            if (anchorRef.current) onNewProject(session.session_id, anchorRef.current);
          } : undefined}
          onClose={() => onMoveOpenChange(false)}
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
    </>
  );
}
