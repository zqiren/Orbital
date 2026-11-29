// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The project context page's data (GET /api/v2/projects/{id}/context) and
 * the small transforms the page draws from it. The rules follow the Orbit
 * plugin's project page (web/src/dashboard/project, memory/summary.ts; same
 * owner, GPL-3.0-or-later): every number is the server's recorded figure or
 * absent, never a zero or an estimate in its place.
 */

import type { TreeIn } from './canopy/scene';
import { inSlotOrder } from './agents';

export type MemoryKey = 'goals' | 'state' | 'decisions' | 'lessons';

export interface MemoryEntry {
  id: string | null;
  text: string;
  section: string | null;
  created: string | null;
  touched: string | null;
  by: string | null;
  edited: string | null;
  pinned: boolean;
  tokens: number;
}

export interface MemoryFile {
  key: MemoryKey;
  path: string;
  exists: boolean;
  tokens: number;
  loads: number;
  budget: { soft: number; hard: number } | null;
  budget_tokens: number | null;
  over_soft: boolean;
  entries: MemoryEntry[];
  /** Who wrote it: agent slugs (entries' marks and the file's history). */
  writers: string[];
  you: boolean;
  /** Last change, YYYY-MM-DD. */
  last: string | null;
  /** Entries; null for goals (one text). */
  count: number | null;
}

export interface ContextSession {
  id: string;
  agent: string;
  agents: string[];
  title: string | null;
  at: string | null;
  tokens: number | null;
  artifacts: number;
  imported: boolean;
  unfinished: boolean;
  cause: string | null;
  resets_at: string | null;
}

export interface ContextArtifact {
  rel: string;
  name: string;
  dir: string;
  exists: boolean;
  agents: Record<string, number>;
  edits: number;
  sessions: number;
  first_at: string | null;
  at: string | null;
}

export interface AgentTally {
  sessions: number;
  tokens: number | null;
  artifacts: number;
  edits: number;
  entries: number;
}

export interface ProjectContext {
  project: { id: string; name: string; workspace: string; path?: string; exists: boolean };
  sessions: ContextSession[];
  artifacts: ContextArtifact[];
  by_agent: Record<string, AgentTally>;
  tokens: number | null;
  memory: { exists: boolean; loads: number; files: MemoryFile[] };
  learnings: number;
  now: string;
}

export const fmtN = (n: number): string => Math.round(n).toLocaleString('en-US');

/** 1.18B · 372M · 55.7M · 12k, the same in Chinese (the plugin's fmtTok). */
export function fmtTok(n: number): string {
  n = Math.max(0, Math.round(n));
  if (n >= 1e9) return (n / 1e9).toFixed(2).replace(/0$/, '') + 'B';
  if (n >= 1e8) return Math.round(n / 1e6) + 'M';
  if (n >= 1e6) return (n / 1e6).toFixed(1).replace(/\.0$/, '') + 'M';
  if (n >= 1e3) return Math.round(n / 1e3) + 'k';
  return fmtN(n);
}

/** A memory row's size: "≈ 210 / 7,000" (the soft budget's measure against
 *  it), "≈ 60" for goals, "" when the file is empty or absent. */
export function memorySize(f: MemoryFile): string {
  const tok = f.budget ? f.budget_tokens ?? f.tokens : f.tokens;
  return tok ? `≈ ${fmtN(tok)}${f.budget ? ` / ${fmtN(f.budget.soft)}` : ''}` : '';
}

/** 11月29日 / Nov 29 (another year: 2025年3月 / Mar 2025). */
export function shortDay(day: string, now: number, locale: 'en' | 'zh'): string {
  const [y, m, d] = day.split('-').map(Number);
  if (!y || !m || !d) return '';
  const thisYear = y === new Date(now).getFullYear();
  if (locale === 'zh') return thisYear ? `${m}月${d}日` : `${y}年${m}月`;
  const MON = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  return `${MON[m - 1]} ${thisYear ? d : y}`;
}

/** The agents the figures show, in slot order: those with a session here. */
export function sessionAgents(ctx: ProjectContext): string[] {
  return inSlotOrder(Object.keys(ctx.by_agent).filter((a) => (ctx.by_agent[a]?.sessions ?? 0) > 0));
}

/** Nothing accumulated yet: no session, no artifact, no memory entry or
 *  goals text. The page then shows only the name, the path and the composer. */
export function isBlank(ctx: ProjectContext): boolean {
  return ctx.sessions.length === 0 && ctx.artifacts.length === 0
    && ctx.memory.files.every((f) => !f.exists || (f.entries.length === 0 && f.tokens === 0));
}

/** The artifacts, the most edited first (the plugin's ArtifactsTab order). */
export function sortedArtifacts(list: ContextArtifact[]): ContextArtifact[] {
  const t = (s: string | null) => (s ? Date.parse(s) || 0 : 0);
  return [...list].sort((x, y) => y.edits - x.edits || t(y.at) - t(x.at) || x.rel.localeCompare(y.rel));
}

/** The sessions: unfinished first, then the rest, latest first. */
export function sortedSessions(list: ContextSession[]): ContextSession[] {
  const t = (s: string | null) => (s ? Date.parse(s) || 0 : 0);
  return [...list].sort((x, y) => Number(y.unfinished) - Number(x.unfinished) || t(y.at) - t(x.at));
}

/** The tree's input: the artifacts inside the project folder, edits per agent
 *  in `agents`' order (the plugin's projectFiles). */
export function treeInput(ctx: ProjectContext, agents: string[]): TreeIn {
  const files = ctx.artifacts
    .filter((a) => a.rel && !a.rel.startsWith('../'))
    .map((a) => ({ path: a.rel, ed: agents.map((s) => a.agents[s] ?? 0), fresh: false }));
  const times = ctx.artifacts.map((a) => (a.first_at ? Date.parse(a.first_at) : NaN)).filter(Number.isFinite);
  return { id: ctx.project.id, key: ctx.project.id, name: ctx.project.name, born: times.length ? Math.min(...times) : NaN, files };
}

/** Which edges of a scrolled list fade (2026-11-29): `top` once rows are
 *  hidden above, `bottom` while rows are hidden below; '' when it all fits. */
export function edgeFade(scrollTop: number, clientHeight: number, scrollHeight: number): string {
  const top = scrollTop > 1;
  const bottom = scrollTop + clientHeight < scrollHeight - 1;
  return [top ? 'top' : '', bottom ? 'bottom' : ''].filter(Boolean).join(' ');
}
