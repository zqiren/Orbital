// SPDX-License-Identifier: GPL-3.0-or-later
//
// The small transforms the project page draws from its data (data.ts). Pure:
// no host, no DOM (the remembered picture choice aside, behind a try). Every
// number is the server's recorded figure or absent, never a zero or an
// estimate in its place.

import type { TreeIn } from './canopy/scene.ts';
import type { RootIn } from './canopy/roots.ts';
import { inSlotOrder } from './agents.ts';
import type { PageArtifact, ProjectPageData } from './data.ts';
import type { T } from './strings.ts';

export const fmtN = (n: number): string => Math.round(n).toLocaleString('en-US');

/** 1.18B · 372M · 55.7M · 12k, the same in Chinese. */
export function fmtTok(n: number): string {
  n = Math.max(0, Math.round(n));
  if (n >= 1e9) return (n / 1e9).toFixed(2).replace(/0$/, '') + 'B';
  if (n >= 1e8) return Math.round(n / 1e6) + 'M';
  if (n >= 1e6) return (n / 1e6).toFixed(1).replace(/\.0$/, '') + 'M';
  if (n >= 1e3) return Math.round(n / 1e3) + 'k';
  return fmtN(n);
}

const ms = (s: string | null | undefined): number => (s ? Date.parse(s) : NaN);

/** "3m ago" / "3 分钟前" by this machine's clock; "—" with no time. */
export function when(iso: string | null | undefined, t: T, now = Date.now()): string {
  const x = ms(iso);
  if (!Number.isFinite(x)) return '—';
  const s = Math.floor((now - x) / 1000);
  if (s < 60) return t('when.seconds', { n: Math.max(0, s) });
  const m = Math.floor(s / 60);
  if (m < 60) return t('when.minutes', { n: m });
  const h = Math.floor(m / 60);
  if (h < 24) return t('when.hours', { n: h });
  return t('when.days', { n: Math.floor(h / 24) });
}

/** The agents the figures show, in slot order: those with a session here. */
export function sessionAgents(d: ProjectPageData): string[] {
  return inSlotOrder(Object.keys(d.by_agent).filter((a) => (d.by_agent[a]?.sessions ?? 0) > 0));
}

/** The agents the pictures draw: every agent that wrote a file here, or worked here. */
export function pictureAgents(d: ProjectPageData): string[] {
  return inSlotOrder([...sessionAgents(d), ...d.artifacts.flatMap((a) => Object.keys(a.agents))]);
}

/** An agent is recorded writing it (an empty `agents`: a file the folder holds that no agent is recorded writing: the
 *  user's, a command's, or from before the history). */
export const made = (a: PageArtifact): boolean => Object.keys(a.agents).length > 0;

/** The page's data with only what agents made: the figures, the orbit, the line's 产出 N and the artifact sheet count
 *  and list these; only the tree draws the folder's own files too. The same object when there are none. */
export function agentMade(d: ProjectPageData): ProjectPageData {
  return d.artifacts.every(made) ? d : { ...d, artifacts: d.artifacts.filter(made) };
}

/** Nothing accumulated yet: no session, no artifact, no memory entry or goals text. The page then shows only its
 *  head and the line under it. */
export function isBlank(d: ProjectPageData): boolean {
  return d.sessions.length === 0 && !d.artifacts.some(made)
    && d.memory.files.every((f) => !f.exists || (f.entries.length === 0 && f.tokens === 0));
}

/** The pictures a project can draw, the first the one it falls back to: none while it is blank; else both. The orbit
 *  draws every real thing the project has (its files, the folder's own ones too, its memory and its sessions), so a
 *  project with no agent's artifact yet is still a small constellation there: its memory core and its sessions. */
export function pictures(d: ProjectPageData): Picture[] {
  return isBlank(d) ? [] : ['tree', 'orbit'];
}

/** The tree has roots: the project has memory with at least one of its files. */
export const hasRoots = (d: ProjectPageData): boolean => d.memory.exists && d.memory.files.some((f) => f.exists);

/** Inside the project folder: drawn in the tree, opened by its path. */
export const inside = (a: PageArtifact): a is PageArtifact & { rel: string } => !!a.rel && !a.rel.startsWith('../');

/** The artifacts, the most edited first. */
export function sortedArtifacts(list: PageArtifact[]): PageArtifact[] {
  const t = (s: string | null) => (s ? Date.parse(s) || 0 : 0);
  return [...list].sort((x, y) => y.edits - x.edits || t(y.at) - t(x.at) || (x.rel ?? x.name).localeCompare(y.rel ?? y.name));
}

/** The artifacts under a folder (null or '': all of them); `own`: only those directly in it (the orbit's swarm of a folder
 *  the Tree opens into its parts holds only its own files). */
export function artifactsIn(list: PageArtifact[], folder: string | null, own = false): PageArtifact[] {
  if (!folder) return list;
  if (own) return list.filter((a) => a.rel != null && a.dir === folder);
  return list.filter((a) => a.rel != null && (a.rel === folder || a.rel.startsWith(folder + '/')));
}

/** The window the page's growth is told over: the last 7 days. */
export const RECENT_DAYS = 7;
const DAY = 864e5;
/** The server's clock as the answer gives it (ms), else this machine's. */
export const serverNow = (d: ProjectPageData): number => ms(d.now) || Date.now();
/** The start of the recent window, by the server's clock. */
export const recentSince = (d: ProjectPageData): number => serverNow(d) - RECENT_DAYS * DAY;

/** The tree's input: the artifacts inside the project folder, edits per agent in `agents`' order (all zero: a file the
 *  folder holds that no agent is recorded writing, a quiet leaf). `fresh` (drawn a little lighter): an agent's, first
 *  written in the last 7 days. `born`: the first agent write. */
export function treeInput(d: ProjectPageData, agents: string[]): TreeIn {
  const since = recentSince(d);
  const seen = new Set<string>();
  const files = [];
  for (const a of d.artifacts) {
    if (!inside(a) || seen.has(a.rel)) continue;
    seen.add(a.rel);
    files.push({ path: a.rel, ed: agents.map((s) => a.agents[s] ?? 0), fresh: made(a) && ms(a.first_at) >= since, t: ms(a.first_at) });
  }
  const times = d.artifacts.filter(made).map((a) => ms(a.first_at)).filter(Number.isFinite);
  return { id: d.project.id, key: d.project.id, name: d.project.name, born: times.length ? Math.min(...times) : NaN, files };
}

/** The memory files as the tree's roots: each existing file, its entries with the agent that wrote each (its
 *  index in `agents`, -1 none or not drawn), when, and new since the last visit (created or touched in the last 7 days, the
 *  leaves' window). None when the project has no memory. */
export function rootsInput(d: ProjectPageData, agents: string[]): RootIn[] {
  if (!hasRoots(d)) return [];
  const since = recentSince(d);
  return d.memory.files.filter((f) => f.exists).map((f) => ({
    key: f.key,
    count: f.count,
    entries: f.count === null ? [] : f.entries.map((e) => ({
      a: e.by ? agents.indexOf(e.by) : -1,
      t: ms(e.created),
      fresh: Math.max(ms(e.created) || -Infinity, ms(e.touched) || -Infinity) >= since,
    })),
  }));
}

/** Which edges of a scrolled list fade: `top` once rows are hidden above, `bottom` while rows are hidden below; ''
 *  when it all fits. */
export function edgeFade(scrollTop: number, clientHeight: number, scrollHeight: number): string {
  const top = scrollTop > 1;
  const bottom = scrollTop + clientHeight < scrollHeight - 1;
  return [top ? 'top' : '', bottom ? 'bottom' : ''].filter(Boolean).join(' ');
}

/** Whether the answer splits its figures (the app): then the page counts the fresh tokens (input, cache writes,
 *  output), leaving out the cached re-reads of context; a backend that does not (the plugin) is counted as it is. */
const split = (d: ProjectPageData): boolean => d.tokens_fresh !== undefined;

/** The headline total: the fresh tokens where the answer has them, else the recorded total; null when none. */
export function headlineTokens(d: ProjectPageData): number | null {
  return split(d) ? d.tokens_fresh ?? null : d.tokens;
}

/** One day of the series as the headline counts it. */
const dayTokens = (d: ProjectPageData, x: { tokens: number; fresh?: number }): number => (split(d) ? x.fresh ?? 0 : x.tokens);

/** The tokens recorded today (the series' last day, which is today by the server's local calendar), as the headline
 *  counts them, exact; null when none, or no series. */
export function todayTokens(d: ProjectPageData): number | null {
  const s = d.tokens_by_day;
  if (headlineTokens(d) === null || !s?.length) return null;
  const n = dayTokens(d, s[s.length - 1]);
  return n > 0 ? n : null;
}

/** The running total as the headline counts it, day by day (its last value is the headline). */
export function cumulative(d: ProjectPageData): number[] {
  let t = 0;
  return headlineTokens(d) === null ? [] : (d.tokens_by_day ?? []).map((x) => (t += dayTokens(d, x)));
}

/** One day of the series as the headline counts it (the growth line's tip). */
export function dayFigure(d: ProjectPageData, i: number): number {
  const x = d.tokens_by_day?.[i];
  return x ? dayTokens(d, x) : 0;
}

/** A sparkline's path in a w×h box: the first value at the left foot, the highest at the top; a flat line runs
 *  through the middle. '' under two points. */
export function sparkPath(values: number[], w: number, h: number): string {
  if (values.length < 2) return '';
  const lo = Math.min(...values), hi = Math.max(...values), r = (n: number) => +n.toFixed(1);
  return values.map((v, i) => `${i ? 'L' : 'M'}${r(i / (values.length - 1) * w)},${r(hi > lo ? h - (v - lo) / (hi - lo) * h : h / 2)}`).join('');
}

/** The local midnight of a YYYY-MM-DD day (ms), or NaN. */
export function dayStart(day: string | undefined): number {
  const p = day?.split('-').map(Number);
  return p && p.length === 3 && p.every(Number.isFinite) ? new Date(p[0], p[1] - 1, p[2]).getTime() : NaN;
}

/** The earliest moment the answer records: a session's activity, a file's first write, or the first day with tokens
 *  (local midnight) (ms), or null. */
export function firstDay(d: ProjectPageData): number | null {
  const series = dayStart(d.tokens_by_day?.[0]?.day);
  const times = [...d.sessions.map((s) => ms(s.at)), ...d.artifacts.map((a) => ms(a.first_at)), series].filter(Number.isFinite);
  return times.length ? Math.min(...times) : null;
}

const MON = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
/** 10月19日 / Oct 19; another year: 2025年10月13日 / Oct 13, 2025 (local day). */
export function sinceDay(t: number, now: number, locale: 'en' | 'zh'): string {
  const d = new Date(t), y = d.getFullYear(), m = d.getMonth(), day = d.getDate();
  const thisYear = y === new Date(now).getFullYear();
  if (locale === 'zh') return thisYear ? `${m + 1}月${day}日` : `${y}年${m + 1}月${day}日`;
  return thisYear ? `${MON[m]} ${day}` : `${MON[m]} ${day}, ${y}`;
}

/** For the tree's growth when the page opens: each file's place in the project's story, 0 (first written) to 1
 *  (last), by its first write's time; a file with no time comes last. The folder's own files (no agent) are there
 *  from the start (0). */
export function growthOrder(d: ProjectPageData): (rel: string) => number {
  const ground = new Set(d.artifacts.filter((a) => inside(a) && !made(a)).map((a) => a.rel));
  const t = new Map(d.artifacts.filter((a) => inside(a) && made(a)).map((a) => [a.rel, ms(a.first_at)]));
  const known = [...t.values()].filter(Number.isFinite);
  const lo = known.length ? Math.min(...known) : 0, hi = known.length ? Math.max(...known) : 0;
  return (rel) => {
    if (ground.has(rel)) return 0;
    const x = t.get(rel);
    if (x === undefined || !Number.isFinite(x)) return 1;
    return hi > lo ? (x - lo) / (hi - lo) : 0;
  };
}

export type Picture = 'tree' | 'orbit';
const PICTURE_KEY = 'orbital:context.picture';
/** The picture shown: the tree unless the orbit was chosen on this device. */
export function readPicture(): Picture {
  try { return localStorage.getItem(PICTURE_KEY) === 'orbit' ? 'orbit' : 'tree'; } catch { return 'tree'; }
}
export function writePicture(v: Picture): void {
  try { localStorage.setItem(PICTURE_KEY, v); } catch { /* private mode: the choice lasts this page */ }
}
