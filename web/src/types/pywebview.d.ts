// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

interface PyWebViewApi {
  /** The system's folder window, opened at `start` when given: the folder, or
   *  null on cancel. Rejects when the window could not open. */
  pick_folder(start?: string): Promise<string | null>;
  /** Desktop app: native multi-select open dialog; the picked files by
   *  absolute path (`[]` on cancel). Absent on an older shell. */
  pick_files?(): Promise<Array<{ path: string; name: string; size: number; mime: string }>>;
  /** Desktop app: it shows the system notifications itself; called after a
   *  send, so macOS can ask the user once. Absent on an older shell. */
  request_notifications?(): Promise<void>;
  /** macOS app: the clipboard's files and images, read by the shell.
   *  `copyAll` = never by path (the queue composer). Absent elsewhere. */
  paste_files?(copyAll: boolean): Promise<unknown>;
  /** macOS app: the content of a drop the shell took from the web view. */
  take_drop?(token: string, copyAll: boolean): Promise<unknown>;
  /** macOS app: move a staged file into the project's `uploads/`. */
  save_staged?(path: string, projectId: string, name: string): Promise<{ path: string; size: number }>;
}

interface Window {
  pywebview?: { api: PyWebViewApi };
  /** Set by the desktop shell once it reports dropped files' real paths. */
  __orbitalNativeDrop?: boolean;
}
