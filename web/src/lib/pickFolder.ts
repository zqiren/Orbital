// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Choose a folder with the system's own window (Finder / File Explorer).
 * Only the desktop app has the bridge; a browser or a phone answers
 * `unavailable`, and the caller opens FolderBrowserPanel as before.
 */
export type FolderPick =
  | { kind: 'picked'; path: string }
  | { kind: 'cancelled' }
  | { kind: 'unavailable' };

/** True in the desktop app. Asked first, so everywhere else the in-app
 *  browser still opens on the click itself. */
export function canPickFolder(): boolean {
  return typeof window !== 'undefined' && typeof window.pywebview?.api?.pick_folder === 'function';
}

let open = false;

export async function pickFolder(start?: string | null): Promise<FolderPick> {
  if (!canPickFolder()) return { kind: 'unavailable' };
  const api = window.pywebview!.api;
  if (open) return { kind: 'cancelled' }; // the window is already up
  open = true;
  try {
    const path = await (start ? api.pick_folder(start) : api.pick_folder());
    return path ? { kind: 'picked', path } : { kind: 'cancelled' };
  } catch {
    return { kind: 'unavailable' };
  } finally {
    open = false;
  }
}
