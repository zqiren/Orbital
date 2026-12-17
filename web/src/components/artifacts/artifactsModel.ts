// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 225 phase 3 — the Artifacts page's data and its layout, pure.
 *
 * `GET /api/v2/artifacts` answers sessions newest first, each with its first
 * few documents and its `total`. The page lays each session out as a light
 * label over one row of cards; when the session has more than fit, the last
 * slot is a "+N" tile that expands the row in place. Consecutive sessions
 * with a single document share one grid, each card under its own small label.
 */

import { api } from '../../config';

export type ArtifactKind = 'md' | 'html' | 'pdf' | 'sheet' | 'deck' | 'doc' | 'image';

export interface ArtifactItem {
  path: string;
  name: string;
  kind: ArtifactKind;
  /** The latest write the history credits to the session (ISO). */
  at: string;
  /** `exact`: Orbital's write tool; `inferred`: written while the session ran. */
  attrib: 'exact' | 'inferred';
  size: number;
  mtime: string;
}

export interface ArtifactSession {
  project_id: string;
  project_name: string;
  scratch: boolean;
  session_id: string;
  session_uuid: string | null;
  /** The session's name; null when the session is not in the list any more. */
  name: string | null;
  agent: string | null;
  /** False when the session cannot be opened (deleted, the memory session). */
  listed: boolean;
  at: string;
  total: number;
  items: ArtifactItem[];
}

export interface ArtifactsAnswer {
  sessions: ArtifactSession[];
  next_cursor: string | null;
}

const KINDS: Record<string, ArtifactKind> = {
  md: 'md', markdown: 'md', html: 'html', htm: 'html', pdf: 'pdf',
  xlsx: 'sheet', xls: 'sheet', numbers: 'sheet', pptx: 'deck', ppt: 'deck', key: 'deck',
  docx: 'doc', doc: 'doc', pages: 'doc',
};

/** A path's kind, as the daemon names it (images are the rest). */
export function kindOfPath(path: string): ArtifactKind {
  const dot = path.lastIndexOf('.');
  return (dot >= 0 && KINDS[path.slice(dot + 1).toLowerCase()]) || 'image';
}

export const MIN_CARD = 150;
export const GAP = 14;
export const SESSION_PAGE = 60;

export function sessionKey(s: { project_id: string; session_id: string }): string {
  return `${s.project_id}/${s.session_id}`;
}

/** How many cards fit one row of a column `width` px wide (at least 2). */
export function colsFor(width: number): number {
  if (!Number.isFinite(width) || width <= 0) return 4;
  return Math.max(2, Math.floor((width + GAP) / (MIN_CARD + GAP)));
}

export interface SectionBlock {
  type: 'section';
  session: ArtifactSession;
  /** Cards shown in the row. */
  shown: ArtifactItem[];
  /** The "+N" tile: how many more, and up to four of them for its mosaic. */
  more: { count: number; peek: ArtifactItem[] } | null;
  /** Expanded: the "Show less" tile closes it. */
  less: boolean;
}

export interface SinglesBlock {
  type: 'singles';
  sessions: ArtifactSession[];
}

export type Block = SectionBlock | SinglesBlock;

/**
 * The page's blocks. `expanded[key]` holds a session's full list once its
 * "+N" was opened (fetched page by page); while it is set the row shows it.
 */
export function buildBlocks(
  sessions: ArtifactSession[],
  cols: number,
  expanded: Record<string, ArtifactItem[] | undefined>,
): Block[] {
  const out: Block[] = [];
  let singles: ArtifactSession[] = [];
  const flush = () => {
    if (singles.length) out.push({ type: 'singles', sessions: singles });
    singles = [];
  };
  for (const s of sessions) {
    if (s.total <= 1 && s.items.length <= 1) {
      if (s.items.length === 1) singles.push(s);
      continue;
    }
    flush();
    const open = expanded[sessionKey(s)];
    const over = s.total > cols;
    if (open && over) {
      out.push({ type: 'section', session: s, shown: open, more: null, less: true });
      continue;
    }
    if (!over) {
      out.push({ type: 'section', session: s, shown: s.items.slice(0, cols), more: null, less: false });
      continue;
    }
    const shown = s.items.slice(0, cols - 1);
    out.push({
      type: 'section',
      session: s,
      shown,
      more: { count: s.total - shown.length, peek: s.items.slice(cols - 1, cols + 3) },
      less: false,
    });
  }
  flush();
  return out;
}

export function artifactsUrl(params: {
  q?: string;
  projectId?: string | null;
  session?: string;
  cursor?: string | null;
  perSession?: number;
  limit?: number;
}): string {
  const sp = new URLSearchParams();
  if (params.q?.trim()) sp.set('q', params.q.trim());
  if (params.projectId) sp.set('project_id', params.projectId);
  if (params.session) sp.set('session', params.session);
  if (params.cursor) sp.set('cursor', params.cursor);
  if (params.perSession) sp.set('per_session', String(params.perSession));
  if (params.limit) sp.set('limit', String(params.limit));
  const qs = sp.toString();
  return `/api/v2/artifacts${qs ? `?${qs}` : ''}`;
}

export function fetchArtifacts(params: Parameters<typeof artifactsUrl>[0]): Promise<ArtifactsAnswer> {
  return api<ArtifactsAnswer>(artifactsUrl(params));
}

/** One session's documents in full (paged by 60 on the daemon). */
export async function fetchSessionItems(
  projectId: string,
  sessionId: string,
  signal?: { cancelled: boolean },
): Promise<{ head: ArtifactSession | null; items: ArtifactItem[] }> {
  let cursor: string | null = null;
  let head: ArtifactSession | null = null;
  const items: ArtifactItem[] = [];
  for (let page = 0; page < 50; page++) {
    const res: ArtifactsAnswer = await fetchArtifacts({
      session: `${projectId}/${sessionId}`, cursor, limit: SESSION_PAGE,
    });
    if (signal?.cancelled) break;
    const s = res.sessions[0];
    if (!s) break;
    head = head ?? s;
    items.push(...s.items);
    cursor = res.next_cursor;
    if (!cursor) break;
  }
  return { head, items };
}
