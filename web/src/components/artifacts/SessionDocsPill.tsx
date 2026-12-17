// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 225 §5.3.8 — the session's document pill: beside the session's title,
 * a quiet count of the documents this session produced (the Artifacts page's
 * rule), shown only when there is one. A click opens the reader on the
 * newest. Read again whenever the project's file history moves (the epoch
 * the turn's changed-files line already follows); no new event.
 */

import { useEffect, useState } from 'react';
import { FileText } from 'lucide-react';
import { useT } from '../../i18n/useT';
import { useHistoryEpoch } from '../../hooks/useFileHistory';
import { fetchArtifacts, SESSION_PAGE, type ArtifactSession } from './artifactsModel';

export default function SessionDocsPill({ projectId, sessionId, onOpen }: {
  projectId: string;
  sessionId: string;
  onOpen: (session: ArtifactSession) => void;
}) {
  const t = useT();
  const epoch = useHistoryEpoch(projectId);
  const key = `${projectId}/${sessionId}`;
  const [held, setHeld] = useState<{ key: string; head: ArtifactSession | null } | null>(null);
  useEffect(() => {
    let live = true;
    fetchArtifacts({ session: key, limit: SESSION_PAGE }).then(
      (res) => { if (live) setHeld({ key, head: res?.sessions?.[0] ?? null }); },
      () => {},
    );
    return () => { live = false; };
  }, [key, epoch]);
  const head = held?.key === key ? held.head : null;
  if (!head || head.total < 1 || head.items.length < 1) return null;
  const label = t(head.total === 1 ? 'artifacts.sessionPill.aria.one' : 'artifacts.sessionPill.aria.other', { n: head.total });
  return (
    <button
      type="button"
      className="sess-docs-pill"
      aria-label={label}
      title={label}
      data-testid="session-docs-pill"
      onClick={() => onOpen(head)}
    >
      <FileText size={12} strokeWidth={1.9} aria-hidden="true" />
      <span>{head.total}</span>
    </button>
  );
}
