// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useMemo, type ReactNode } from 'react';
import type { StringKey } from '../i18n/strings';
import { ChevronRight, Folder } from './icons';
import { useT } from '../i18n/useT';
import { classifySessionName, type SessionKind } from '../lib/sessionLabel';
import type { SessionListEntry } from '../types';

const KIND_KEY: Partial<Record<SessionKind, StringKey>> = {
  queue: 'sessionItem.kind.queue',
  schedule: 'sessionItem.kind.schedule',
  file_watch: 'sessionItem.kind.fileWatch',
  memory: 'sessionItem.kind.memory',
  attachment: 'sessionItem.kind.attachment',
};

interface SessionHeadingProps {
  /** The open session's list entry; undefined for a session that does not
   *  exist yet (the composer is open, nothing sent) or is not in the list. */
  session: SessionListEntry | undefined;
  /** The title for a `session` the list does not carry yet: the context
   *  page's first send, named as the daemon will name it. */
  pendingName?: string | null;
  /** Spec 225: beside the title (the session's document pill). */
  aside?: ReactNode;
  /** The breadcrumb's project part, before the title: it opens the project's
   *  page. Absent for a session with no project. */
  project?: { name: string; onOpen: () => void };
  /** At the far right (the panel button, a paused budget). */
  actions?: ReactNode;
}

/**
 * The top of the chat (desktop): "project › session" (2026-12-24; the
 * session column that named the project is gone). Same position as
 * PageHeading, so the chat and a page (Tasks, Settings) share one top line
 * and switching does not jump.
 *
 * The title is the session's name as the list shows it (the same cleaning
 * as SessionListItem). Above it, small, the things a row carries as a chip:
 * an automation's kind, or "Imported · codex". A session with no name yet
 * reads as "New session". No bar, no line: the messages scroll under a short
 * fade below the heading (`.session-heading` in index.css — a plain sRGB
 * gradient; Tailwind's oklab gradient to `transparent` paints a dark band in
 * WebKit, which is what the packaged app renders in), so the boundary is the
 * heading itself. While workers run, SubAgentStatusBar adds a line of agent
 * tiles under the title and carries the fade instead (`.sub-agent-line`).
 *
 * The phone keeps its project header and never mounts this.
 */
export default function SessionHeading({ session, pendingName, aside, project, actions }: SessionHeadingProps) {
  const t = useT();
  const name = session?.name;
  const origin = session?.origin;
  const info = useMemo(() => (session ? classifySessionName(name, origin) : null), [session, name, origin]);

  let title: string;
  let eyebrow: string | null = null;
  if (!session || !info) {
    title = pendingName || t('sessionHeading.new');
  } else {
    const kindKey = KIND_KEY[info.kind];
    const kindText = kindKey ? t(kindKey) : null;
    const isImported = session.origin === 'imported' || session.imported !== undefined;
    const importAgent = isImported ? session.imported?.agent || session.pinned_target || null : null;
    const importedText = isImported
      ? importAgent
        ? `${t('session.imported')} · ${importAgent}`
        : t('session.imported')
      : null;
    if (info.displayName) {
      title = info.displayName;
      eyebrow = [importedText, kindText].filter(Boolean).join(' · ') || null;
    } else {
      // A machine session with no name of its own: the kind is the title.
      title = kindText ?? t('sessionHeading.new');
      eyebrow = importedText;
    }
  }

  return (
    <div
      className="session-heading relative z-10 shrink-0 px-7 pt-[calc(20px+var(--sheet-pad-top))] pb-1 bg-card"
      data-testid="session-heading"
    >
      {eyebrow && (
        <p className="text-caption text-secondary truncate" data-testid="session-heading-eyebrow">
          {eyebrow}
        </p>
      )}
      <div className="flex min-w-0 items-center gap-2">
        {project && (
          // Folder and name, then the title. The title gives way first: the
          // project shrinks only past 40% of the line.
          <nav className="-ml-2 flex max-w-[40%] shrink-0 items-center gap-1" aria-label={t('settingsToolbar.breadcrumb')}>
            <button
              type="button"
              data-testid="session-heading-project"
              onClick={project.onOpen}
              title={project.name}
              className="flex h-7 min-w-0 items-center gap-1.5 rounded-[var(--r-small)] px-2 text-body text-secondary transition-colors hover:bg-card-hover hover:text-primary focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
            >
              <Folder size={14} aria-hidden="true" className="shrink-0" />
              <span className="min-w-0 truncate">{project.name}</span>
            </button>
            <ChevronRight size={12} aria-hidden="true" className="shrink-0 text-muted" />
          </nav>
        )}
        <h1
          className="min-w-0 text-title font-semibold text-primary truncate"
          data-testid="session-heading-title"
          title={title}
        >
          {title}
        </h1>
        {aside}
        {actions && <div className="ml-auto flex shrink-0 items-center gap-2">{actions}</div>}
      </div>
    </div>
  );
}
