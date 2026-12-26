// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 078 §11.5 — one transcript, two readers. ChatView owns the session's
 * message array (its `rawMessages`) and publishes it here by reference; the
 * workspace panel (ChatTab) subscribes and derives touched files and the
 * fallback screenshot from the same array instead of fetching the history a
 * second time. Module-level so the two siblings need no prop plumbing.
 */
import { useCallback, useSyncExternalStore } from 'react';
import type { ChatMessage } from '../types';
import { LruCache, RECENT_SESSIONS } from './lruCache';

// The recent sessions only; one on screen (its ChatView, or a reader) stays.
const store = new LruCache<ChatMessage[]>({ maxEntries: RECENT_SESSIONS });
const listeners = new Set<() => void>();

export function sessionMessagesKey(projectId: string, sessionId: string | null | undefined): string {
  return `${projectId}:${sessionId ?? ''}`;
}

export function publishSessionMessages(key: string, messages: ChatMessage[]): void {
  if (store.get(key) === messages) return;
  store.set(key, messages);
  listeners.forEach((l) => l());
}

/** Keep this session's transcript while it is on screen; returns the release. */
export function retainSessionMessages(key: string): () => void {
  return store.retain(key);
}

/** The published transcript for the key, or null when nothing has been published yet. */
export function useSessionMessages(key: string): ChatMessage[] | null {
  const subscribe = useCallback((l: () => void) => {
    listeners.add(l);
    const release = store.retain(key);
    return () => {
      listeners.delete(l);
      release();
    };
  }, [key]);
  return useSyncExternalStore(subscribe, () => store.peek(key) ?? null, () => null);
}

/** Test helper. */
export function __resetSessionMessagesStore(): void {
  store.clear();
  listeners.forEach((l) => l());
}
