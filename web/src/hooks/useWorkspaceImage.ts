// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * A workspace image drawn inline in a chat message (`![alt](docs/shot.png)`).
 *
 * The bytes come the way the side panel's image preview gets them: the
 * file-content route's JSON envelope (`type: "image"`, base64 `content`),
 * through `api`, never an `<img src>` on a binary route — the phone reaches
 * the daemon through a relay tunnel that corrupts binary bodies.
 *
 * Results are cached per project + worktree session + path, so a re-render
 * or a streamed token never fetches again. A new mount still asks once, with
 * `if_revision` set to the revision held: an unchanged file answers ~100
 * bytes and keeps the cached picture, a changed one replaces it. The cache is
 * bounded by entry count and total size; a failure drops the entry.
 */
import { useEffect, useState } from 'react';
import { api } from '../config';
import type { FileContent } from '../types';
import { fileContentPath } from './useFiles';

/**
 * Above this the picture stays a file card. The route base64s the whole file
 * with no cap of its own, so this is checked on the answer's `size`: it keeps
 * a huge data URL out of the message and out of the cache.
 */
export const INLINE_IMAGE_MAX_BYTES = 8 * 1024 * 1024;

const CACHE_MAX_ENTRIES = 32;
const CACHE_MAX_CHARS = 48 * 1024 * 1024;

interface Entry {
  src: string;
  revision?: string;
}

const cache = new Map<string, Entry>();
const inflight = new Map<string, Promise<Entry | null>>();
let cacheChars = 0;

function forget(key: string): void {
  const held = cache.get(key);
  if (!held) return;
  cacheChars -= held.src.length;
  cache.delete(key);
}

function remember(key: string, entry: Entry): void {
  forget(key);
  cache.set(key, entry);
  cacheChars += entry.src.length;
  // Oldest first (Map keeps insertion order); the newest entry always stays.
  while ((cache.size > CACHE_MAX_ENTRIES || cacheChars > CACHE_MAX_CHARS) && cache.size > 1) {
    const oldest = cache.keys().next().value as string;
    forget(oldest);
  }
}

/** Tests only: start from an empty cache. */
export function clearWorkspaceImageCache(): void {
  cache.clear();
  inflight.clear();
  cacheChars = 0;
}

function load(projectId: string, sessionId: string | undefined, path: string, key: string): Promise<Entry | null> {
  const running = inflight.get(key);
  if (running) return running;
  const held = cache.get(key);
  const request = api<FileContent>(fileContentPath(projectId, path, held?.revision, sessionId))
    .then(
      (data): Entry | null => {
        if (data?.unchanged) {
          if (!held) return null;
          remember(key, held);
          return held;
        }
        const size = data?.size ?? (data?.content?.length ?? 0) * 0.75;
        if (!data || data.type !== 'image' || !data.content || size > INLINE_IMAGE_MAX_BYTES) {
          forget(key);
          return null;
        }
        const entry: Entry = {
          src: `data:${data.mime ?? 'image/png'};base64,${data.content}`,
          revision: data.revision,
        };
        remember(key, entry);
        return entry;
      },
      () => {
        forget(key);
        return null;
      },
    )
    .finally(() => {
      inflight.delete(key);
    });
  inflight.set(key, request);
  return request;
}

export type WorkspaceImageState =
  | { status: 'loading' }
  | { status: 'ready'; src: string }
  | { status: 'error' };

const LOADING: WorkspaceImageState = { status: 'loading' };
const ERROR: WorkspaceImageState = { status: 'error' };

/**
 * The picture at `path` as a data URL. No `projectId` is an error at once
 * (the caller shows the file card). A result only ever lands for the key it
 * was asked for, and never after unmount.
 */
export function useWorkspaceImage(
  projectId: string | undefined,
  sessionId: string | undefined,
  path: string,
): WorkspaceImageState {
  const key = projectId ? `${projectId}\u0000${sessionId ?? ''}\u0000${path}` : null;
  const [settled, setSettled] = useState<{ key: string; entry: Entry | null } | null>(null);

  useEffect(() => {
    if (!projectId || !key) return;
    let alive = true;
    void load(projectId, sessionId, path, key).then((entry) => {
      if (alive) setSettled({ key, entry });
    });
    return () => {
      alive = false;
    };
  }, [key, projectId, sessionId, path]);

  if (!key) return ERROR;
  if (settled?.key === key) {
    return settled.entry ? { status: 'ready', src: settled.entry.src } : ERROR;
  }
  // While this mount revalidates, a picture already held shows at once.
  const held = cache.get(key);
  return held ? { status: 'ready', src: held.src } : LOADING;
}
