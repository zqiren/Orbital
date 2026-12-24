// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * What the desktop sidebar remembers on this device: which projects are
 * open, the PROJECTS filter, and whether the column is folded (⌘B). Every
 * access is guarded: storage can be absent or throw.
 */

import type { SessionFilter } from './sessionGroups';

const OPEN_KEY = 'orbital:sidebar.openProjects';
const ACTIVE_ONLY_KEY = 'orbital:sidebar.activeOnly';
const KIND_KEY = 'orbital:sidebar.kind';
const FOLDED_KEY = 'orbital:sidebar.folded';

function read(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function write(key: string, value: string): void {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* storage unavailable: it still holds for this visit */
  }
}

/** The open projects; null = nothing chosen on this device yet. */
export function readOpenProjects(): string[] | null {
  try {
    const v: unknown = JSON.parse(read(OPEN_KEY) ?? 'null');
    return Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : null;
  } catch {
    return null;
  }
}
export const writeOpenProjects = (ids: readonly string[]) => write(OPEN_KEY, JSON.stringify(ids));

export const readActiveOnly = () => read(ACTIVE_ONLY_KEY) === '1';
export const writeActiveOnly = (on: boolean) => write(ACTIVE_ONLY_KEY, on ? '1' : '0');

export function readKind(): SessionFilter {
  const v = read(KIND_KEY);
  return v === 'chats' || v === 'automations' ? v : 'all';
}
export const writeKind = (kind: SessionFilter) => write(KIND_KEY, kind);

export const readSidebarFolded = () => read(FOLDED_KEY) === '1';
export const writeSidebarFolded = (folded: boolean) => write(FOLDED_KEY, folded ? '1' : '0');
