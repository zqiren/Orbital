// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Attach by local path (desktop app only).
 *
 * In the desktop app the files are already on this machine, so the composer
 * attaches a file by its absolute path instead of uploading a copy (no size
 * cap). The native bridge (`agent_os/desktop/main.py`) offers `pick_files()`
 * for the attach button and, for drag and drop, hands the dropped files' real
 * paths to the page as an `orbital:native-drop` event. Every other client
 * (browser, phone through the relay) has neither and keeps uploading.
 *
 * macOS app: a paste, and a drop with no lasting path (an image dragged from
 * WeChat or a browser), are read by the shell (`native_files.py`). What has no
 * path comes back "staged": saved on this machine, not yet in a project. The
 * composer moves it into `uploads/` with `saveStagedFile`, as an upload.
 */

import { timestampedName } from './attachment-upload';

export interface LocalFileEntry {
  /** Absolute realpath on this machine. */
  path: string;
  /** The file's own name. */
  name: string;
  size: number;
  mime: string;
  /** Saved by the shell in its own folder; to be moved into a project. */
  staged?: boolean;
}

/** What a paste or a drop brought: `failed` = items that were files or
 *  images but could not be read. */
export interface NativeFiles {
  files: LocalFileEntry[];
  failed: number;
}

export const NATIVE_DROP_EVENT = 'orbital:native-drop';

/** True in the desktop app whose bridge can pick files by path. */
export function canPickLocalFiles(): boolean {
  if (typeof window === 'undefined') return false;
  return typeof window.pywebview?.api?.pick_files === 'function';
}

/** The native multi-select dialog; `[]` on cancel or failure. */
export async function pickLocalFiles(): Promise<LocalFileEntry[]> {
  try {
    const picked = await window.pywebview!.api.pick_files!();
    return Array.isArray(picked) ? picked.filter(isEntry) : [];
  } catch {
    return [];
  }
}

function nativeFiles(result: unknown): NativeFiles {
  const r = (result ?? {}) as { files?: unknown; failed?: unknown };
  return {
    files: Array.isArray(r.files) ? r.files.filter(isEntry) : [],
    failed: typeof r.failed === 'number' ? r.failed : 0,
  };
}

/** True in the macOS app, whose shell reads the clipboard itself. */
export function canPasteNative(): boolean {
  return typeof window !== 'undefined'
    && typeof window.pywebview?.api?.paste_files === 'function';
}

/** The clipboard's files and images; `failed` 1 when the shell cannot say. */
export async function pasteNative(copyAll: boolean): Promise<NativeFiles> {
  try {
    return nativeFiles(await window.pywebview!.api.paste_files!(copyAll));
  } catch {
    return { files: [], failed: 1 };
  }
}

/** The token of a drop the shell took over, on the event it sends for it. */
export function nativeDropToken(e: Event | undefined): string | null {
  const token = (e as { orbitalDrop?: unknown } | undefined)?.orbitalDrop;
  return typeof token === 'string' ? token : null;
}

/** The content of a taken-over drop (waits while the source app writes it). */
export async function takeNativeDrop(token: string, copyAll: boolean): Promise<NativeFiles> {
  try {
    return nativeFiles(await window.pywebview!.api.take_drop!(token, copyAll));
  } catch {
    return { files: [], failed: 1 };
  }
}

/** Move a staged file into the project's `uploads/`: an upload's result. */
export async function saveStagedFile(
  path: string, projectId: string, name: string,
): Promise<{ path: string; size: number }> {
  return window.pywebview!.api.save_staged!(path, projectId, timestampedName(name));
}

/**
 * Did this paste or drop carry a file or an image, whether or not the page
 * can read it? Plain text and links did not. `drop`: a drop that exposes no
 * type at all counts too (WebKit shows a raw image drag that way).
 */
export function carriesFile(dt: DataTransfer | null | undefined, drop = false): boolean {
  if (!dt) return false;
  const types = Array.from(dt.types ?? []);
  if ((dt.files?.length ?? 0) > 0 || types.includes('Files')
    || types.some((t) => t.startsWith('image/'))
    || Array.from(dt.items ?? []).some((i) => i.kind === 'file')) return true;
  if (!drop) return false;
  return types.length === 0
    || (!types.includes('text/plain') && /<img\b/i.test(dt.getData?.('text/html') ?? ''));
}

/** True when the desktop shell reports dropped files' real paths. */
export function nativeDropAvailable(): boolean {
  return typeof window !== 'undefined' && window.__orbitalNativeDrop === true
    && canPickLocalFiles();
}

function isEntry(e: unknown): e is LocalFileEntry {
  if (!e || typeof e !== 'object') return false;
  const o = e as Record<string, unknown>;
  return typeof o.path === 'string' && o.path.length > 0
    && typeof o.name === 'string' && typeof o.size === 'number'
    && typeof o.mime === 'string';
}

/**
 * The real paths of the files in the drop being handled now. The shell sends
 * them right after the page's own drop event; if nothing arrives in time the
 * result is empty and the caller uploads the dropped files as before.
 */
export function waitForNativeDrop(timeoutMs = 1500): Promise<LocalFileEntry[]> {
  return new Promise((resolve) => {
    let done = false;
    const finish = (entries: LocalFileEntry[]) => {
      if (done) return;
      done = true;
      window.removeEventListener(NATIVE_DROP_EVENT, onEvent);
      clearTimeout(timer);
      resolve(entries);
    };
    const onEvent = (ev: Event) => {
      const detail = (ev as CustomEvent).detail;
      finish(Array.isArray(detail) ? detail.filter(isEntry) : []);
    };
    window.addEventListener(NATIVE_DROP_EVENT, onEvent);
    const timer = setTimeout(() => finish([]), timeoutMs);
  });
}

/**
 * Split a drop into files with a real path and files to upload. Matched by
 * name, each path used once (two dropped files may share a name only when
 * they come from different folders, and then each gets its own entry).
 */
export function splitDrop(
  files: readonly File[],
  entries: readonly LocalFileEntry[],
): { local: LocalFileEntry[]; upload: File[] } {
  const pool = [...entries];
  const local: LocalFileEntry[] = [];
  const upload: File[] = [];
  for (const f of files) {
    const i = pool.findIndex((e) => e.name === f.name);
    if (i >= 0) {
      local.push(pool[i]);
      pool.splice(i, 1);
    } else {
      upload.push(f);
    }
  }
  return { local, upload };
}
