// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The Welcome page's data rules, pure: an agent's state, how many are ready,
 * and the Projects band: its rows, their headings, what Start imports.
 */

import { isSignedIn, type SubAgentListEntry } from '../../hooks/useSubAgentList';
import { isSignInReason } from '../../utils/agentIssue';
import { getAgentIcon } from '../../utils/agentIcons';
import {
  buildImportRequest, defaultFolderTick, withAdded, withLateRowsUnchecked,
  type ImportCandidate, type ImportChoices, type ImportableResponse, type ImportRequest,
} from '../../utils/onboarding';

/** ready = could answer now (the daemon's `ready`: installed, signed in,
 *  nothing blocking it); out = installed, signed out, has a login; key =
 *  installed, takes a key instead (its key lives in Settings); off = signed
 *  in but something else blocks it (its vendor refused a turn, its version
 *  floor, a failed handshake, a dependency), or signed out of an account
 *  Orbital has no sign-in for: the tile names it
 *  (`not_ready`) and offers the fix when there is one. */
export type AgentState = 'ready' | 'out' | 'key' | 'off';

/** The daemon's `ready` (and not a login the CLI said expired); an older
 *  daemon without `ready`: installed and signed in. */
export function isReady(e: SubAgentListEntry): boolean {
  return e.installed && (e.ready ?? isSignedIn(e)) && e.auth_expired !== true;
}

export function agentStateOf(e: SubAgentListEntry): AgentState {
  if (isReady(e)) return 'ready';
  if (!isSignedIn(e)) {
    if (e.supports_login !== false) return 'out';
    // No sign-in Orbital can open. A signed-out account is not a missing
    // key: the tile says so, in the daemon's reason and the agent's words.
    return isSignInReason(e.not_ready?.reason) ? 'off' : 'key';
  }
  return 'off';
}

/** Agents that could answer the first message right now. */
export function readyAgentCount(entries: readonly SubAgentListEntry[] | null): number {
  return (entries ?? []).filter(isReady).length;
}

/** The rows the Welcome page shows, and so the only ones it can import: no
 *  groups of scattered conversations, no Obsidian vaults, no repos an older
 *  daemon found on disk. The Import dialog offers those. */
export function welcomeRows(raw: ImportableResponse): ImportableResponse;
export function welcomeRows(raw: ImportableResponse | null): ImportableResponse | null;
export function welcomeRows(raw: ImportableResponse | null): ImportableResponse | null {
  if (!raw) return raw;
  return { ...raw, groups: [], candidates: raw.candidates.filter((c) => c.source !== 'obsidian' && c.source !== 'git') };
}

/** The heading a row sits under: the daemon's `group`. A row that starts
 *  ticked is never in `other`, whatever the daemon sent (an older one sends
 *  no group). Decided by the default tick, not the live one, so a row stays
 *  where it is when clicked. */
export function rowGroup(c: ImportCandidate): string {
  if (c.group && c.group !== 'other') return c.group;
  return defaultFolderTick(c) ? c.source : 'other';
}

/** The heading each row of the list is under: `added` for a folder added with
 *  Add folder (1219), else rowGroup. */
export function headingOf(choices: ImportChoices): (c: ImportCandidate) => string {
  const added = new Set((choices.added ?? []).flatMap((a) => a.rows.map((r) => r.key ?? r.path)));
  return (c) => (added.has(c.key ?? c.path) ? 'added' : rowGroup(c));
}

/** The agents whose headings hold a ticked project, in the list's order, one
 *  per mark (Claude Code and Claude Cowork share theirs). */
export function tickedAgents(data: ImportableResponse | null, choices: ImportChoices): string[] {
  const on = new Set(importRequestOf(data, choices).folders);
  const heading = headingOf(choices);
  const marks = new Map<string, string>();
  for (const c of withAdded(data, choices.added)?.candidates ?? []) {
    const g = heading(c);
    if (!on.has(c.path) || g === 'added' || g === 'other') continue;
    const mark = getAgentIcon(g).src ?? g;
    if (!marks.has(mark)) marks.set(mark, g);
  }
  return [...marks.values()];
}

/** What Start would import: the ticked rows of `data` (welcomeRows), folders
 *  added with Add folder included (1219). */
export function importRequestOf(data: ImportableResponse | null, choices: ImportChoices): ImportRequest {
  const shown = withAdded(data, choices.added);
  if (!shown) return { folders: [], groups: [] };
  return buildImportRequest(shown, withLateRowsUnchecked(shown, choices.ticks, choices.offered), choices.chosen);
}

export function importCount(data: ImportableResponse | null, choices: ImportChoices): number {
  const r = importRequestOf(data, choices);
  return r.folders.length + r.groups.length;
}
