// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The pieces under and above the project list that the desktop sidebar and
 * the phone's project list both draw: the notices and the connection line.
 */

import { useState, type ReactNode } from 'react';
import { X } from '../icons';
import type { Project } from '../../types';
import { useT } from '../../i18n/useT';
import { useUpdatePillShown, useUpdatePillSlot } from '../UpdatePill';

export type SidebarConnection = 'connected' | 'reconnecting' | 'disconnected' | 'daemon_offline';

/** Spec 117 D10: per-device dismissal of the upgrade notice, like the tour
 *  state. Every access is guarded — storage can be absent or throw (private
 *  window, cleared site data), and the notice must still render correctly. */
const SAFE_MODE_NOTICE_KEY = 'orbital.safeModeNotice.dismissed';

function readNoticeDismissed(): boolean {
  try {
    return localStorage.getItem(SAFE_MODE_NOTICE_KEY) === '1';
  } catch {
    return false;
  }
}

function writeNoticeDismissed(): void {
  try {
    localStorage.setItem(SAFE_MODE_NOTICE_KEY, '1');
  } catch {
    // Best effort: the notice is gone for this render either way.
  }
}

export function SidebarNotices({ projects, importFailed = false, importLeft, importBlocked = [], onRetryImport, onDismissImportFailure }: {
  projects: Project[];
  /** The first-run import answered with an error. */
  importFailed?: boolean;
  /** Only this many of them failed; absent = the whole import. */
  importLeft?: number;
  /** Of those, the folders a macOS privacy setting keeps closed. */
  importBlocked?: string[];
  onRetryImport?: () => void;
  onDismissImportFailure?: () => void;
}) {
  const t = useT();
  // Spec 117 D10: the sandbox is off for NEW projects; projects that predate
  // the build keep it on. The notice exists for the people with such a
  // project and nobody else — a fresh install never has one (`safe_mode` is
  // checked for an explicit true: a pre-117 daemon sends no field, and the
  // feature it describes does not exist there). Quick Tasks is excluded: it
  // is created by the daemon, not the user, so its flag says nothing about
  // whether the user has projects that were sandboxed before.
  const [noticeDismissed, setNoticeDismissed] = useState(readNoticeDismissed);
  const showSafeModeNotice =
    !noticeDismissed && projects.some((p) => !p.is_scratch && p.safe_mode === true);
  function dismissSafeModeNotice() {
    writeNoticeDismissed();
    setNoticeDismissed(true);
  }
  const blockedName = importBlocked[0]?.split('/').filter(Boolean).pop() ?? '';
  // What failed for another reason keeps its count beside the blocked ones.
  const otherLeft = importLeft === undefined ? 0 : importLeft - importBlocked.length;
  return (
    <>
      {importFailed && (
        <div
          role="alert"
          data-testid="sidebar-import-failed"
          className="mx-2 mb-1.5 flex items-center gap-2 surface-float-static px-2.5 py-2"
        >
          <div className="min-w-0 flex-1 text-micro text-secondary">
            {importBlocked.length > 0 && (
              <p className="break-words" title={importBlocked.join('\n')} data-testid="sidebar-import-blocked">
                {t(importBlocked.length === 1 ? 'sidebar.import.blocked.one' : 'sidebar.import.blocked.other',
                  { name: blockedName, n: importBlocked.length })}
              </p>
            )}
            {(importBlocked.length === 0 || otherLeft > 0) && (
              <p className="truncate">
                {!importLeft ? t('sidebar.import.failed')
                  : t(otherLeft === 1 ? 'sidebar.import.failedSome.one' : 'sidebar.import.failedSome.other', { n: otherLeft })}
              </p>
            )}
          </div>
          {onRetryImport && (
            <button
              type="button"
              onClick={onRetryImport}
              data-testid="sidebar-import-retry"
              className="shrink-0 text-micro font-medium text-accent hover:underline max-md:min-h-[44px]"
            >
              {t('importProjects.retry')}
            </button>
          )}
          {onDismissImportFailure && (
            <button
              type="button"
              onClick={onDismissImportFailure}
              aria-label={t('sidebar.import.dismiss')}
              data-tip={t('sidebar.import.dismiss')}
              data-testid="sidebar-import-dismiss"
              className="shrink-0 -mr-0.5 p-0.5 text-secondary hover:text-primary transition-colors duration-150 max-md:min-h-[44px] max-md:min-w-[44px] max-md:flex max-md:items-center max-md:justify-center"
            >
              <X size={12} aria-hidden="true" />
            </button>
          )}
        </div>
      )}

      {showSafeModeNotice && (
        <div
          role="status"
          data-testid="safe-mode-notice"
          className="mx-2 mb-1.5 flex items-start gap-2 surface-float-static px-2.5 py-2"
        >
          <p className="min-w-0 flex-1 text-micro text-secondary">
            {t('safeMode.notice.body')}
          </p>
          <button
            type="button"
            onClick={dismissSafeModeNotice}
            aria-label={t('safeMode.notice.dismiss')}
            data-tip={t('safeMode.notice.dismiss')}
            className="shrink-0 -mr-0.5 -mt-0.5 p-0.5 text-secondary hover:text-primary transition-colors duration-150 max-md:min-h-[44px] max-md:min-w-[44px] max-md:flex max-md:items-center max-md:justify-center"
          >
            <X size={12} aria-hidden="true" />
          </button>
        </div>
      )}
    </>
  );
}

export function ConnectionLine({ connectionState }: { connectionState: SidebarConnection }) {
  const t = useT();
  const updatePillShown = useUpdatePillShown();
  return (
    <div
      data-testid="sidebar-connection"
      className={`flex items-center gap-1.5 px-3 py-1 max-md:py-2 shrink-0${
        connectionState === 'disconnected' || connectionState === 'daemon_offline' ? ' bg-error/5 rounded-lg' : ''
      }${updatePillShown ? ' invisible' : ''}`}
    >
      <span
        className={`w-1.5 h-1.5 rounded-full shrink-0 ${
          connectionState === 'connected'
            ? 'bg-success'
            : connectionState === 'reconnecting'
              ? 'bg-warning animate-pulse'
              : connectionState === 'daemon_offline'
                ? 'bg-warning'
                : 'bg-error'
        }`}
      />
      <span className={`text-micro ${
        connectionState === 'disconnected' || connectionState === 'daemon_offline' ? 'text-error' : 'text-secondary'
      }`}>
        {connectionState === 'connected'
          ? t('sidebar.conn.connected')
          : connectionState === 'reconnecting'
            ? t('sidebar.conn.reconnecting')
            : connectionState === 'daemon_offline'
              ? t('sidebar.conn.daemonOffline')
              : t('sidebar.conn.disconnected')}
      </span>
    </div>
  );
}

/** The owner's call, one line to flip: `true` keeps the desktop line's 24px box
 *  while it has nothing to show, so the footer never changes height. */
const KEEP_EMPTY_LINE = false;

/**
 * The desktop sidebar's footer line (spec 240 Part 2). It says nothing while
 * the link is up: a warning at once when it drops, the app's update pill in
 * its own room, and an agent update run in words (`trailing`, with its spinner
 * as `mark`). With none of those its box is not drawn.
 */
export function DesktopFootLine({ connectionState, mark, trailing }: {
  connectionState: SidebarConnection;
  /** In the mark column while the line is otherwise quiet. */
  mark?: ReactNode;
  trailing?: ReactNode;
}) {
  const t = useT();
  const pillShown = useUpdatePillShown();
  const pillSlot = useUpdatePillSlot();
  // Nothing during the first connect: the link starts as `connecting` (here
  // `reconnecting`), and the line waits until it has seen another state.
  const [settled, setSettled] = useState(connectionState !== 'reconnecting');
  if (!settled && connectionState !== 'reconnecting') setSettled(true);
  // The pill shows only while connected or while its own restart is the outage.
  const warn = settled && connectionState !== 'connected' && !pillShown;
  const bad = connectionState === 'disconnected' || connectionState === 'daemon_offline';
  const empty = !warn && !pillShown && !trailing;
  return (
    <div
      data-testid="sidebar-connection"
      data-state={warn ? connectionState : pillShown ? 'update' : 'quiet'}
      className={`side-line${warn ? ' is-warn' : ''}${warn && bad ? ' is-bad' : ''}${pillShown ? ' has-pill' : ''}${
        empty && !KEEP_EMPTY_LINE ? ' is-empty' : ''}`}
    >
      <span ref={pillSlot} className="side-line-pill" />
      <span className="side-line-mark">
        {warn ? (
          <span
            className={`w-1.5 h-1.5 rounded-full ${
              connectionState === 'reconnecting' ? 'bg-warning animate-pulse'
                : connectionState === 'daemon_offline' ? 'bg-warning' : 'bg-error'
            }`}
          />
        ) : mark}
      </span>
      {warn && (
        <span className={`shrink-0 text-micro ${bad ? 'text-error' : 'text-secondary'}`} data-testid="sidebar-connection-word">
          {connectionState === 'reconnecting'
            ? t('sidebar.conn.reconnecting')
            : connectionState === 'daemon_offline'
              ? t('sidebar.conn.daemonOffline')
              : t('sidebar.conn.disconnected')}
        </span>
      )}
      {trailing}
    </div>
  );
}
