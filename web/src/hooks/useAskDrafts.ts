// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useCallback, useEffect, useMemo, useState } from 'react';
import type { SessionAsk } from './useSessionAsks';
import { mergeIntoDraft } from '../utils/composerQueue';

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

/** A sent answer back as a draft: its option tapped again, its words in the
 *  field. */
export function draftFrom(words: string, options: readonly string[]): AskDraft {
  const [first, ...rest] = words.split('\n');
  return options.includes(first) ? { picked: first, text: rest.join('\n') } : { picked: null, text: words };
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
    const drafts = { ...cur.drafts };
    for (const a of asks) {
      // An answer put back before its ask was read (after a reload).
      if (!cur.seen.has(a.id) && drafts[a.id]?.picked === null) {
        drafts[a.id] = draftFrom(drafts[a.id].text, a.options ?? []);
      }
      seen.set(a.id, a);
    }
    write(key, { drafts, seen });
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

  /** Put sent answers back on the card (the queued message was taken back). */
  const restore = useCallback((answers: readonly { id: string; words: string }[]) => {
    const cur = store.get(key) ?? NONE;
    const drafts = { ...cur.drafts };
    for (const a of answers) {
      const back = draftFrom(a.words, cur.seen.get(a.id)?.options ?? []);
      const started = drafts[a.id];
      drafts[a.id] = draftWords(started) ? { ...started, text: mergeIntoDraft(started.text, a.words) } : back;
    }
    write(key, { ...cur, drafts });
  }, [key]);

  return { listed, drafts: entry.drafts, setDraft, clearDrafts, restore };
}
