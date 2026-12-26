// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * A pinned worker's own permission mode (2026-12-09), in the agent's own
 * words: Claude Code's Manual / Plan / Auto / Bypass Permissions, Codex's
 * Read Only / Default / Approve for me / Full Access, an ACP agent's list.
 * Names are the agent's and are never translated.
 *
 * What the pill shows: the mode the running worker reports (it may change
 * on its own, e.g. leaving plan mode), else this conversation's pick, else
 * where a new worker starts (`default`: the user's last pick for the agent,
 * the agent's own saved default, or its never-ask mode).
 */

import type { StringKey } from '../i18n/strings';

export interface WorkerMode {
  id: string;
  name: string;
  /** The agent's own description: a hover title, never on-screen text. */
  hint?: string;
  /** The agent's riskiest mode: the warning tone. */
  risky?: boolean;
}

/** Orbital's own entries, for an ACP agent with no never-ask mode of its own
 *  (Antigravity) or no list at all (Cursor, CodeBuddy): "Allow all" (the
 *  only state Orbital answers the agent's permission requests in) and, with
 *  no list, "Ask". The only pill names that are Orbital's, so translated. */
const ORBITAL_MODE_KEYS: Record<string, StringKey> = {
  'orbital-allow-all': 'composer.mode.allowAll',
  'orbital-ask': 'composer.mode.ask',
};

/** A mode's name in the pill: the agent's own words, or Orbital's entry in
 *  the UI language. */
export function workerModeLabel(mode: WorkerMode, t: (key: StringKey) => string): string {
  const key = ORBITAL_MODE_KEYS[mode.id];
  return key ? t(key) : mode.name;
}

export interface WorkerModeInfo {
  modes: WorkerMode[];
  default: string | null;
  /** `default` had the user never picked a mode (an older daemon: null). */
  initial: string | null;
}

/** The settings entry's `permission_modes`, or null (no pill: Pi, or an ACP
 *  agent whose list Orbital has not seen yet; an older daemon sends none). */
export function workerModeInfo(entry: { permission_modes?: unknown }): WorkerModeInfo | null {
  const raw = entry.permission_modes as { modes?: unknown; default?: unknown; initial?: unknown } | null | undefined;
  if (!raw || !Array.isArray(raw.modes)) return null;
  const modes = raw.modes.filter(
    (m): m is WorkerMode => !!m && typeof m.id === 'string' && typeof m.name === 'string',
  );
  if (modes.length === 0) return null;
  return { modes, default: typeof raw.default === 'string' ? raw.default : null,
    initial: typeof raw.initial === 'string' ? raw.initial : null };
}

/** A pick made here, and what the worker reported when it was made: until
 *  the worker reports something else, the pick is what the user sees (Codex
 *  takes it at its next message, not at once). */
export interface RecentModePick { mode: string; liveAtPick: string | null }

export function shownWorkerMode(
  info: WorkerModeInfo,
  pick: string | null | undefined,
  live: string | null | undefined,
  recent?: RecentModePick | null,
): WorkerMode | null {
  const fresh = recent && (live ?? null) === recent.liveAtPick ? recent.mode : null;
  const id = fresh || live || pick || info.default;
  if (!id) return info.modes[0] ?? null;
  return info.modes.find((m) => m.id === id) ?? { id, name: id };
}
