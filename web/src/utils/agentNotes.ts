// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/** GET /api/v2/projects/{pid}/agent-notes: what other agents noted down about
 *  this project on this computer, and how far merging it is. */

export interface AgentNotesFolder {
  /** Whose notes; '' for a `memory/` folder in the project itself. */
  agent: string;
  /** Notes, not counting the agent's own index file. */
  count: number;
  /** How many of them are not merged. */
  left: number;
  tokens: number;
  /** 'stopped': not finished, and nobody is working on it. */
  state: 'found' | 'merging' | 'stopped' | 'merged';
}

/** The clean-up of the user's rules for the project. */
export interface OwnRules {
  state: 'hint' | 'cleaning' | 'failed' | 'done';
  /** What every agent reads of rules, goals and preferences. */
  tokens: number;
  moved: { topic: string; count: number }[];
  repeats: number;
}

export interface AgentNotes {
  active: boolean;
  /** Who would merge: '' is Orbital's key, a slug the pinned agent, null nobody. */
  runsOn: string | null;
  folders: AgentNotesFolder[];
  rules: { id: string; text: string }[];
  /** Files a merge left out because they look like they hold a password or key. */
  leftOut: string[];
  /** Tokens of old notes the user was asked about and has not said yes to. */
  unsorted: number;
  sorting: boolean;
  /** The project's own old notes still to sort, while that is what is being
   *  done; a merge goes on after them. */
  sortLeft: number;
  /** Null: nothing to show. */
  ownRules: OwnRules | null;
}

const num = (v: unknown) => (typeof v === 'number' ? v : 0);

function parseOwnRules(raw: unknown): OwnRules | null {
  const r = (raw ?? {}) as Record<string, unknown>;
  if (r.state !== 'hint' && r.state !== 'cleaning' && r.state !== 'failed' && r.state !== 'done') return null;
  return {
    state: r.state,
    tokens: num(r.tokens),
    moved: (Array.isArray(r.moved) ? r.moved as Record<string, unknown>[] : [])
      .map((m) => ({ topic: String(m.topic ?? ''), count: num(m.count) })),
    repeats: num(r.repeats),
  };
}

export function parseAgentNotes(raw: unknown): AgentNotes | null {
  if (!raw || typeof raw !== 'object') return null;
  const r = raw as Record<string, unknown>;
  if (typeof r.active !== 'boolean' || !Array.isArray(r.folders) || !Array.isArray(r.rules)) return null;
  return {
    active: r.active,
    runsOn: typeof r.runs_on === 'string' ? r.runs_on : null,
    folders: (r.folders as Record<string, unknown>[]).map((f) => ({
      agent: typeof f.agent === 'string' ? f.agent : '',
      count: num(f.count),
      left: num(f.left),
      tokens: num(f.tokens),
      state: f.state === 'merging' || f.state === 'stopped' || f.state === 'merged' ? f.state : 'found',
    })),
    rules: (r.rules as Record<string, unknown>[])
      .filter((x) => typeof x.id === 'string' && typeof x.text === 'string')
      .map((x) => ({ id: x.id as string, text: x.text as string })),
    leftOut: Array.isArray(r.left_out) ? r.left_out.filter((x): x is string => typeof x === 'string') : [],
    unsorted: num(r.unsorted),
    sorting: r.sorting === true,
    sortLeft: num(r.sort_left),
    ownRules: parseOwnRules(r.own_rules),
  };
}

/** Notes done of all notes being merged, or null when no merge is under way. */
export function mergeProgress(notes: AgentNotes): { done: number; total: number; stopped: boolean } | null {
  const open = notes.folders.filter((f) => f.state === 'merging' || f.state === 'stopped');
  if (open.length === 0) return null;
  const total = open.reduce((sum, f) => sum + f.count, 0);
  return {
    done: total - open.reduce((sum, f) => sum + f.left, 0),
    total,
    stopped: open.every((f) => f.state === 'stopped'),
  };
}
