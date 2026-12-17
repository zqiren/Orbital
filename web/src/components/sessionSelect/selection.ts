// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Ticking several sessions in a session column (2026-12-17), to move them
 * together (Move picker, or 新建项目… to make a project from them).
 *
 * ⌘-click (Ctrl-click off the Mac) toggles a row and makes it the anchor;
 * Shift-click adds every row from the anchor (else the open session, else
 * the first row) to the clicked one; Esc clears. A row the move route would
 * refuse is never ticked. Pure: the column holds the state.
 */

import type { SessionListEntry } from '../../types';

export interface Selection {
  readonly ids: ReadonlySet<string>;
  /** The last toggled row: where the next Shift-click range starts. */
  readonly anchor: string | null;
}

export const EMPTY_SELECTION: Selection = { ids: new Set(), anchor: null };

/** What the move route takes (spec 180): not a session working in a git
 * worktree (409 `worktree`), not the memory session (400 `not_movable`). */
export function isTickable(s: Pick<SessionListEntry, 'worktree' | 'origin'>): boolean {
  return !s.worktree?.path && s.origin !== 'memory';
}

export function toggleSelect(sel: Selection, id: string, tickable: (id: string) => boolean): Selection {
  if (!tickable(id)) return sel;
  const ids = new Set(sel.ids);
  if (ids.has(id)) ids.delete(id);
  else ids.add(id);
  return { ids, anchor: id };
}

/** Shift-click: `order` is the column's rows as drawn, top to bottom. */
export function rangeSelect(
  sel: Selection,
  order: readonly string[],
  id: string,
  openId: string | null | undefined,
  tickable: (id: string) => boolean,
): Selection {
  const b = order.indexOf(id);
  if (b < 0) return toggleSelect(sel, id, tickable);
  let anchor = sel.anchor && order.includes(sel.anchor) ? sel.anchor : null;
  if (!anchor) anchor = openId && order.includes(openId) ? openId : order[0];
  const a = order.indexOf(anchor);
  const ids = new Set(sel.ids);
  for (const r of order.slice(Math.min(a, b), Math.max(a, b) + 1)) {
    if (tickable(r)) ids.add(r);
  }
  return { ids, anchor };
}

/** Drop ticked rows the column no longer lists (moved away, deleted). */
export function pruneSelection(sel: Selection, present: ReadonlySet<string>): Selection {
  let gone = false;
  for (const id of sel.ids) if (!present.has(id)) { gone = true; break; }
  if (!gone) return sel;
  const ids = new Set([...sel.ids].filter((id) => present.has(id)));
  if (ids.size === 0) return EMPTY_SELECTION;
  return { ids, anchor: sel.anchor && present.has(sel.anchor) ? sel.anchor : null };
}

/** ⌘ on the Mac, Ctrl elsewhere. */
export function isToggleClick(e: { metaKey: boolean; ctrlKey: boolean }): boolean {
  const mac = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
  return mac ? e.metaKey : e.ctrlKey;
}
