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
  /** Files, and how many of them are not merged. */
  total: number;
  left: number;
  tokens: number;
  state: 'found' | 'merging' | 'merged';
}

export interface AgentNotes {
  active: boolean;
  /** Who would merge: '' is Orbital's key, a slug the pinned agent, null nobody. */
  runsOn: string | null;
  folders: AgentNotesFolder[];
  rules: { id: string; text: string }[];
}

const num = (v: unknown) => (typeof v === 'number' ? v : 0);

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
      total: num(f.total),
      left: num(f.left),
      tokens: num(f.tokens),
      state: f.state === 'merging' || f.state === 'merged' ? f.state : 'found',
    })),
    rules: (r.rules as Record<string, unknown>[])
      .filter((x) => typeof x.id === 'string' && typeof x.text === 'string')
      .map((x) => ({ id: x.id as string, text: x.text as string })),
  };
}

/** Files done of all files being merged, or null when no merge runs. */
export function mergeProgress(notes: AgentNotes): { done: number; total: number } | null {
  const running = notes.folders.filter((f) => f.state === 'merging');
  if (running.length === 0) return null;
  const total = running.reduce((sum, f) => sum + f.total, 0);
  return { done: total - running.reduce((sum, f) => sum + f.left, 0), total };
}
