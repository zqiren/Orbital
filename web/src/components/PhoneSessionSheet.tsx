// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useEffect, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { SessionSidebar } from './SessionSidebar';
import { useT } from '../i18n/useT';
import './workbench/workbench.css';

interface PhoneSessionSheetProps {
  projectId: string;
  selectedSessionId?: string;
  onSelect: (sessionId: string) => void;
  onClose: () => void;
  /** A row above the sessions (the project's way into Tasks, 2026-12-14);
   *  none for a session with no project. */
  top?: ReactNode;
}

/**
 * The phone's session sheet (batch 1214): opened from the project name in the
 * phone's single project row. It is the desktop session column's list itself
 * (SessionSidebar: same rows, glyphs, unread marks, pins and automation
 * groups, same order, same data), minus the row menus and the New session
 * row (the + in the header mints one). Sessions only: the project list is
 * the header's Back. The Workbench's sheet (`wb-sheet` / `wb-scrim` / `wb-grab`),
 * portalled to <body> and raised over the chat's floating composer.
 *
 * 2026-12-14: the phone chat has no Tasks line, so the one way into Tasks is
 * `top` — a navigation row above the "Sessions · n" heading, a hairline under it.
 */
export default function PhoneSessionSheet({
  projectId,
  selectedSessionId,
  onSelect,
  onClose,
  top,
}: PhoneSessionSheetProps) {
  const t = useT();

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  return createPortal(
    <>
      <div
        className="wb-scrim is-raised"
        data-testid="phone-session-scrim"
        onClick={onClose}
        aria-hidden="true"
      />
      <aside
        role="dialog"
        aria-modal="true"
        aria-label={t('sessionSidebar.header')}
        className="wb-sheet is-raised phone-session-sheet"
        data-testid="phone-session-sheet"
      >
        <div className="wb-grab" aria-hidden="true" />
        {top && (
          <div className="shrink-0 pt-1" data-testid="phone-session-sheet-top">
            {top}
            <div className="mx-4 border-t border-border/60" aria-hidden="true" />
          </div>
        )}
        <SessionSidebar
          projectId={projectId}
          selectedSessionId={selectedSessionId}
          onSessionSelect={onSelect}
          rowMenus={false}
        />
      </aside>
    </>,
    document.body,
  );
}
