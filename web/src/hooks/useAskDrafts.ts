// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useCallback, useEffect, useMemo, useState } from 'react';
import type { SessionAsk } from './useSessionAsks';

/** An answer being filled on the ask card: a tapped option, words, or both. */
export interface AskDraft {
  picked: string | null;
  text: string;
}

export const EMPTY_DRAFT: AskDraft = { picked: null, text: '' };

/** The answer as it is sent: the option, then the words under it. */
export function draftWords(d: AskDraft | undefined): string {
  if (!d) return '';
  return [d.picked ?? '', d.text.trim()].filter(Boolean).join('\n');
}

interface SessionDrafts {
  drafts: Readonly<Record<string, AskDraft>>;
  /** Asks this session's card has shown, in the order they first came: the
   *  card keeps that order, and still knows an ask that closed elsewhere
   *  while the user was answering it. */
  seen: ReadonlyMap<string, SessionAsk>;
}

const NONE: SessionDrafts = { drafts: {}, seen: new Map() };
/** Keyed by project + session, outside the component: a chat pane can remount
 *  on a session switch, and no session ever sees another's answers. */
const store = new Map<string, SessionDrafts>();
const listeners = new Set<() => void>();

function write(key: string, next: SessionDrafts): void {
  store.set(key, next);
  listeners.forEach((l) => l());
}

export function __resetAskDraftsForTests(): void {
  store.clear();
}

/**
 * The asks the card lists and the answers being filled on it. `asks` are the
 * session's open asks; an ask with a started answer stays listed even when it
 * closes elsewhere, so nothing the user typed disappears under them.
 */
export function useAskDrafts(projectId: string, sessionId: string | undefined, asks: readonly SessionAsk[]) {
  const key = `${projectId}\n${sessionId ?? ''}`;
  const [, bump] = useState(0);
  useEffect(() => {
    const l = () => bump((n) => n + 1);
    listeners.add(l);
    return () => { listeners.delete(l); };
  }, []);
  const entry = store.get(key) ?? NONE;

  useEffect(() => {
    const cur = store.get(key) ?? NONE;
    if (asks.every((a) => cur.seen.get(a.id) === a)) return;
    const seen = new Map(cur.seen);
    for (const a of asks) seen.set(a.id, a);
    write(key, { ...cur, seen });
  }, [key, asks]);

  const listed = useMemo(() => {
    const open = new Map(asks.map((a) => [a.id, a]));
    const out: SessionAsk[] = [];
    for (const [id, a] of entry.seen) {
      const live = open.get(id);
      if (live) out.push(live);
      else if (draftWords(entry.drafts[id])) out.push(a);
      open.delete(id);
    }
    out.push(...open.values());
    return out;
  }, [asks, entry]);

  const setDraft = useCallback((id: string, draft: AskDraft) => {
    const cur = store.get(key) ?? NONE;
    write(key, { ...cur, drafts: { ...cur.drafts, [id]: draft } });
  }, [key]);

  const clearDrafts = useCallback((ids: readonly string[]) => {
    const cur = store.get(key);
    if (!cur || !ids.some((id) => id in cur.drafts)) return;
    const drafts = { ...cur.drafts };
    for (const id of ids) delete drafts[id];
    write(key, { ...cur, drafts });
  }, [key]);

  return { listed, drafts: entry.drafts, setDraft, clearDrafts };
}
