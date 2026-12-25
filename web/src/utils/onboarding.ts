// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 138 — value-first onboarding from the user's agent history. The wire
 * shapes of the onboarding routes (history scan, importable projects, batch
 * import, left-off cards) and the pure decisions the wizard, the import
 * dialog and the left-off cards share, kept here so they test without a DOM.
 */

// ── Wire shapes ─────────────────────────────────────────────────────────────

/** GET /api/v2/onboarding/history — also starts the scan on first call. */
export interface HistoryStatus {
  status: 'scanning' | 'ready';
  sessions_total: number;
  /** A key per agent whose history reader loaded (0 allowed). */
  by_agent: Record<string, number>;
  /** Spec 153: private notes per agent (absent on an older daemon). */
  notes_by_agent?: Record<string, number>;
  /** Spec 153: the same notes by the folder they were kept about; `folder`
   *  null = the agent's dir holds notes but no transcript names its folder. */
  notes_by_folder?: NotesFolderRow[];
}

export interface NotesFolderRow {
  agent?: string;
  folder: string | null;
  /** The agent's own (lossy) dir name, shown when the folder is unknown. */
  encoded: string;
  n: number;
}

/** GET /api/v2/projects/{pid}/imported-notes (spec 153). */
export interface ImportedNotes {
  agent: string;
  count: number;
  /** The notes are in the project (the fold completed). */
  folded: boolean;
  /** Workspace-relative path of the imported index. */
  index_path: string;
}

/** One folder from GET /api/v2/onboarding/importable-projects. */
export interface ImportCandidate {
  /** `git`: a repo found on disk, sent by daemons before 2026-12-23. */
  source: 'claude-code' | 'codex' | 'obsidian' | 'git' | string;
  name: string;
  path: string;
  session_count: number;
  last_activity: string | null;
  /** The folder is already a project's workspace (spec 084). */
  already_imported?: boolean;
  kind?: string;
  /** Qualifies only by one or two conversations: offered collapsed, unchecked. */
  minor?: boolean;
  is_git?: boolean;
  by_agent?: Record<string, number>;
  /** Spec 153: private notes per agent kept about this folder. */
  notes?: Record<string, number>;
  /** The daemon's default tick: a project from an agent's own project list,
   *  or, with no such list on this computer, one of the three most recently
   *  active folders. Absent on an older daemon. */
  preticked?: boolean;
  /** 2026-12-23: the agent this row is listed under, or `other`. Absent on
   *  an older daemon. */
  group?: string;
  /** From an agent's own project list, and which agents list it. */
  native?: boolean;
  native_in?: string[];
  /** 1219: which folder this is (realpath on the daemon), so a folder added
   *  with Add folder and a detected row for it are one row. */
  key?: string;
}

/** 1219: GET /api/v2/onboarding/folder-candidates — what one picked folder
 *  adds: its sub-folders, or the folder itself as one row (`single`). */
export interface FolderCandidatesResponse {
  path: string;
  key: string;
  single: boolean;
  candidates: ImportCandidate[];
}

/** A folder the user added with Add folder: shown as one block (its path,
 *  one checkbox for all its rows), or as one row when `single`. */
export interface AddedFolder {
  path: string;
  key: string;
  single: boolean;
  rows: ImportCandidate[];
}

export interface GroupReason {
  kind: 'same_skill' | 'same_files' | 'same_request' | 'same_folder' | string;
  value: string;
  count: number;
}

/** Conversations that ran outside any project but belong together. */
export interface ImportGroup {
  id: string;
  session_count: number;
  last_activity: string | null;
  by_agent: Record<string, number>;
  reasons: GroupReason[];
  suggested_folder: string | null;
  members: Array<{ agent: string; native_id: string }>;
  /** The daemon's default tick (never, since 2026-12-23). */
  preticked?: boolean;
}

export interface ImportableResponse {
  /** Absent on an older daemon, which answers in one shot. */
  status?: 'scanning' | 'ready';
  candidates: ImportCandidate[];
  /** `[]` until the scan is ready; absent on an older daemon. */
  groups?: ImportGroup[];
}

export interface ImportRequest {
  folders: string[];
  groups: Array<{ id: string; workspace: string }>;
}

export interface ImportResult {
  created: Array<{ project_id: string; name: string; workspace: string; from: 'folder' | 'group' }>;
  /** `blocked_by: 'macos'`: a privacy setting keeps Orbital out of the folder. */
  skipped: Array<{ path: string; reason: string; blocked_by?: string }>;
}

export const STOP_CAUSES = ['usage_limit', 'model_unavailable', 'network_auth', 'interrupted', 'no_reply'] as const;
export type StopCause = (typeof STOP_CAUSES)[number];

export interface LeftOffGit {
  branch: string | null;
  session_branch?: string | null;
  uncommitted: number;
  commits_since: number;
}

export interface LeftOffLastTime {
  session_id: string;
  /** The slug the session ran on; null = the Orbital agent. */
  agent: string | null;
  user_text: string;
  at: string;
  git: LeftOffGit | null;
}

export interface LeftOffUnfinished {
  session_id: string;
  agent: string | null;
  user_text: string;
  at: string;
  cause: StopCause;
  /** Only while still in the future. */
  resets_at: string | null;
}

/** GET /api/v2/projects/{pid}/left-off */
export interface LeftOffResponse {
  last_time: LeftOffLastTime | null;
  unfinished: LeftOffUnfinished[];
}

// ── Agent names ─────────────────────────────────────────────────────────────

/** Product names of the agents with a history reader. Not translated. */
const KNOWN_AGENT_NAMES: Record<string, string> = {
  'claude-code': 'Claude Code',
  'claude-cowork': 'Claude Cowork',
  codex: 'Codex',
  pi: 'Pi',
  'kimi-code': 'Kimi Code',
  'minimax-code': 'MiniMax Code',
  obsidian: 'Obsidian',
};

/** `null` is the Orbital agent itself. */
export function agentDisplayName(
  slug: string | null,
  installed: ReadonlyArray<{ slug: string; name: string }> = [],
): string {
  if (!slug) return 'Orbital';
  return installed.find((a) => a.slug === slug)?.name ?? KNOWN_AGENT_NAMES[slug] ?? slug;
}

// ── The project checklist ───────────────────────────────────────────────────

/** Tick overrides keyed by folderKey/groupKey; absent = the default tick. */
export type TickOverrides = Record<string, boolean>;

export const folderKey = (path: string) => `f:${path}`;
export const groupKey = (id: string) => `g:${id}`;

/** The tick a folder shows before the user touches the list: the daemon's
 *  `preticked`. An older daemon without the field:
 *  every folder but the minor ones. An imported folder is not offered. */
export function defaultFolderTick(c: ImportCandidate): boolean {
  if (c.already_imported) return false;
  return c.preticked ?? !c.minor;
}

export function defaultGroupTick(g: ImportGroup): boolean {
  return g.preticked ?? true;
}

export function isFolderChecked(c: ImportCandidate, ticks: TickOverrides): boolean {
  if (c.already_imported) return false;
  return ticks[folderKey(c.path)] ?? defaultFolderTick(c);
}

export function isGroupChecked(g: ImportGroup, ticks: TickOverrides): boolean {
  return ticks[groupKey(g.id)] ?? defaultGroupTick(g);
}

/** A folder that waits in the collapsed fold of the checklist: the daemon
 *  put it in `other`; an older daemon said `minor` (one or two conversations). */
export function isMinorFolder(c: ImportCandidate): boolean {
  return c.group === undefined ? !!c.minor : c.group === 'other';
}

/** An older daemon (1216, no `group`): a real folder it left unticked because
 *  it was not worked on lately. It waits in its own fold under the list. */
export function isOlderFolder(c: ImportCandidate): boolean {
  return c.group === undefined && !c.minor && !c.already_imported && c.preticked === false;
}

/** The folder a group will be imported into: the user's choice, else the
 *  suggestion. null = it cannot be imported yet. */
export function groupFolder(g: ImportGroup, chosen: Record<string, string>): string | null {
  return chosen[g.id] ?? g.suggested_folder ?? null;
}

export function buildImportRequest(
  data: ImportableResponse,
  ticks: TickOverrides,
  chosen: Record<string, string>,
): ImportRequest {
  const folders = data.candidates.filter((c) => isFolderChecked(c, ticks)).map((c) => c.path);
  const groups: ImportRequest['groups'] = [];
  for (const g of data.groups ?? []) {
    const workspace = groupFolder(g, chosen);
    if (isGroupChecked(g, ticks) && workspace) groups.push({ id: g.id, workspace });
  }
  return { folders, groups };
}

/** What the user chose on the list: their tick changes, the rows on screen at
 *  their first change (null before it), and the folders picked for groups. */
export interface ImportChoices {
  ticks: TickOverrides;
  offered: string[] | null;
  chosen: Record<string, string>;
  /** 1219: folders added with Add folder, newest first. Nothing is stored
   *  before the import. */
  added?: AddedFolder[];
}

export const NO_CHOICES: ImportChoices = { ticks: {}, offered: null, chosen: {}, added: [] };

const identity = (c: ImportCandidate) => c.key ?? c.path;

/**
 * 1219: the list with the added folders in it. Their rows join the candidates
 * (so the count, the ticks and the import request treat them like any row),
 * and a detected row for the same folder is not shown twice: it lives in the
 * added block. Idempotent, so a list that already has them is unchanged.
 */
export function withAdded(data: ImportableResponse, added: readonly AddedFolder[] | undefined): ImportableResponse;
export function withAdded(data: ImportableResponse | null, added: readonly AddedFolder[] | undefined): ImportableResponse | null;
export function withAdded(data: ImportableResponse | null, added: readonly AddedFolder[] | undefined): ImportableResponse | null {
  if (!data || !added || added.length === 0) return data;
  const rows = added.flatMap((b) => b.rows);
  const inBlock = new Set(rows.map(identity));
  return { ...data, candidates: [...data.candidates.filter((c) => !inBlock.has(identity(c))), ...rows] };
}

/**
 * 1219: one folder picked with Add folder. Its rows come in ticked (not the
 * ones already imported). A row the list already has — detected, or in an
 * earlier added folder — moves into this block, keeping the detected row's
 * path and details. Picking the same folder again replaces its block. `data`
 * is the list as it comes from the daemon.
 */
export function withAddedFolder(
  prev: ImportChoices,
  data: ImportableResponse | null,
  picked: FolderCandidatesResponse,
): ImportChoices {
  const shown = withAdded(data, prev.added);
  const known = new Map((shown?.candidates ?? []).map((c) => [identity(c), c]));
  const rows = picked.candidates.map((r) => {
    const had = known.get(identity(r));
    const imported = !!(had?.already_imported || r.already_imported);
    return { ...(had ?? r), key: identity(r), minor: false, already_imported: imported, preticked: !imported };
  });
  const moved = new Set(rows.map(identity));
  const others = (prev.added ?? [])
    .filter((b) => b.key !== picked.key)
    .map((b) => ({ ...b, rows: b.rows.filter((r) => !moved.has(identity(r))) }))
    .filter((b) => b.rows.length > 0);
  const added = [{ path: picked.path, key: picked.key, single: picked.single, rows }, ...others];
  const next = { ...prev, added };
  const tick = rows.filter((r) => !r.already_imported).map((r) => folderKey(r.path));
  const base = data ?? { candidates: [] };
  return withTicksChange(next, withAdded(base, added), tick, true);
}

/** Every row key on the list (folders not yet imported, and groups). */
export function rowKeys(data: ImportableResponse): string[] {
  return [
    ...data.candidates.filter((c) => !c.already_imported).map((c) => folderKey(c.path)),
    ...(data.groups ?? []).map((g) => groupKey(g.id)),
  ];
}

/**
 * One tick change. The first one pins every row on the list to the tick it
 * shows at that moment, so from then on a row's tick changes only by the
 * user's click: a row's default can flip when the analysed list replaces the
 * first one (a minor folder gains conversations, 1111 pass 2), and a default
 * that flips would import a folder the user saw unchecked. `data` is the list
 * on screen at the click.
 */
export function withTickChange(
  prev: ImportChoices,
  data: ImportableResponse | null,
  key: string,
  checked: boolean,
): ImportChoices {
  if (prev.offered !== null || !data) {
    return { ...prev, ticks: { ...prev.ticks, [key]: checked } };
  }
  const pinned: TickOverrides = {};
  for (const c of data.candidates) {
    if (!c.already_imported) pinned[folderKey(c.path)] = isFolderChecked(c, prev.ticks);
  }
  for (const g of data.groups ?? []) pinned[groupKey(g.id)] = isGroupChecked(g, prev.ticks);
  return { ...prev, offered: rowKeys(data), ticks: { ...pinned, [key]: checked } };
}

/**
 * Spec 178 §5.1: one click on a section heading's checkbox — every key in
 * `keys` takes `checked`. Pins the list exactly as a single click does
 * (withTickChange): a bulk click is a choice, so rows that arrive later stay
 * unchecked.
 */
export function withTicksChange(
  prev: ImportChoices,
  data: ImportableResponse | null,
  keys: readonly string[],
  checked: boolean,
): ImportChoices {
  if (keys.length === 0) return prev;
  const next = withTickChange(prev, data, keys[0], checked);
  const ticks = { ...next.ticks };
  for (const key of keys) ticks[key] = checked;
  return { ...next, ticks };
}

export type SectionTick = 'all' | 'some' | 'none';

/**
 * A section heading's checkbox (spec 178 §5.1). It governs the rows on
 * screen (`visible`) and any row of the section that is ticked while hidden
 * (`hidden`: the collapsed minor folders). Its state: every governed row
 * ticked, some, or none. Its click: untick every row of the section when
 * anything is ticked (the hidden ones too), else tick the rows on screen —
 * a row the user cannot see is never imported by a bulk click.
 */
export function sectionToggle(
  visible: readonly string[],
  hidden: readonly string[],
  isTicked: (key: string) => boolean,
): { state: SectionTick; keys: string[]; checked: boolean } {
  const governed = [...visible, ...hidden.filter(isTicked)];
  const ticked = governed.filter(isTicked).length;
  const state: SectionTick = ticked === 0 ? 'none' : ticked === governed.length ? 'all' : 'some';
  if (ticked > 0) return { state, keys: [...visible, ...hidden], checked: false };
  return { state, keys: [...visible], checked: true };
}

/**
 * The list keeps filling in after it first shows (groups and the rebuilt
 * folder rows arrive with the history scan, and may replace the first rows
 * under new paths or ids). Everything is offered checked, but once the user
 * has started choosing (`offered` set by withTickChange), every row without
 * a tick of its own is unchecked, so a folder they never chose is not
 * imported behind their back.
 */
export function withLateRowsUnchecked(
  data: ImportableResponse,
  ticks: TickOverrides,
  offered: readonly string[] | null,
): TickOverrides {
  if (offered === null) return ticks;
  const late: TickOverrides = {};
  for (const key of rowKeys(data)) if (!(key in ticks)) late[key] = false;
  return { ...late, ...ticks };
}

/**
 * The list keeps filling in while it is open (the history scan), and the
 * daemon ranks every answer afresh.
 * A row already on screen keeps its place: the rows of `next` that `shown`
 * had come first in `shown`'s order, then the new ones in the daemon's order
 * (appended, since putting one in its ranked place would push the rows under
 * the pointer down). Rows the daemon no longer sends are dropped.
 */
export function keepShownOrder(shown: ImportableResponse | null, next: ImportableResponse): ImportableResponse {
  if (!shown) return next;
  return {
    ...next,
    candidates: inShownOrder(shown.candidates, next.candidates, (c) => c.path),
    groups: next.groups && inShownOrder(shown.groups ?? [], next.groups, (g) => g.id),
  };
}

function inShownOrder<T>(prev: readonly T[], rows: readonly T[], key: (r: T) => string): T[] {
  const at = new Map(prev.map((r, i) => [key(r), i]));
  const kept = rows.filter((r) => at.has(key(r))).sort((a, b) => at.get(key(a))! - at.get(key(b))!);
  return [...kept, ...rows.filter((r) => !at.has(key(r)))];
}

/** Items that were offered checked and the user unchecked (a row that
 *  started unticked never counts). */
export function uncheckedCount(data: ImportableResponse, ticks: TickOverrides): number {
  const folders = data.candidates.filter(
    (c) => defaultFolderTick(c) && !isFolderChecked(c, ticks),
  ).length;
  const groups = (data.groups ?? []).filter((g) => defaultGroupTick(g) && !isGroupChecked(g, ticks)).length;
  return folders + groups;
}

/** Whether the Projects step has anything to offer. */
export function hasImportables(data: ImportableResponse): boolean {
  return data.candidates.some((c) => !c.already_imported) || (data.groups?.length ?? 0) > 0;
}

const ts = (iso: string | null | undefined) => {
  const n = iso ? Date.parse(iso) : NaN;
  return Number.isNaN(n) ? -Infinity : n;
};

/** The created project whose conversations were most recently active. */
export function landingProjectId(
  result: ImportResult,
  request: ImportRequest,
  data: ImportableResponse,
): string | null {
  if (result.created.length === 0) return null;
  const activity = (c: ImportResult['created'][number]): number => {
    if (c.from === 'group') {
      const sent = request.groups.find((g) => g.workspace === c.workspace);
      return ts((data.groups ?? []).find((g) => g.id === sent?.id)?.last_activity);
    }
    return ts(data.candidates.find((x) => x.path === c.workspace)?.last_activity);
  };
  let best = result.created[0];
  for (const c of result.created) if (activity(c) > activity(best)) best = c;
  return best.project_id;
}

// ── Left-off cards ──────────────────────────────────────────────────────────

const isStr = (v: unknown): v is string => typeof v === 'string';

/** Validate the left-off body; anything malformed reads as "nothing to
 *  show", so the empty chat falls back to its example prompts. */
export function parseLeftOff(raw: unknown): LeftOffResponse | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const body = raw as { last_time?: unknown; unfinished?: unknown };
  let last: LeftOffLastTime | null = null;
  const lt = body.last_time as Partial<LeftOffLastTime> | null | undefined;
  if (lt && isStr(lt.session_id) && isStr(lt.user_text) && isStr(lt.at)) {
    last = {
      session_id: lt.session_id,
      agent: isStr(lt.agent) ? lt.agent : null,
      user_text: lt.user_text,
      at: lt.at,
      git: lt.git && typeof lt.git === 'object' ? lt.git : null,
    };
  }
  const rows = Array.isArray(body.unfinished) ? body.unfinished : [];
  const unfinished: LeftOffUnfinished[] = [];
  for (const r of rows as Array<Partial<LeftOffUnfinished>>) {
    if (!r || !isStr(r.session_id) || !isStr(r.user_text) || !isStr(r.at)) continue;
    if (!(STOP_CAUSES as readonly string[]).includes(r.cause as string)) continue;
    unfinished.push({
      session_id: r.session_id,
      agent: isStr(r.agent) ? r.agent : null,
      user_text: r.user_text,
      at: r.at,
      cause: r.cause as StopCause,
      resets_at: isStr(r.resets_at) ? r.resets_at : null,
    });
    if (unfinished.length === 3) break;
  }
  return { last_time: last, unfinished };
}

export function hasLeftOff(r: LeftOffResponse | null): boolean {
  return !!r && (r.last_time !== null || r.unfinished.length > 0);
}

/** The "N conversations" count the Agents step shows for one agent: null
 *  (no count) when the agent has no history reader, and also when it has
 *  none on this computer — "0 conversations" reads like something broke. */
export function conversationCount(
  byAgent: Record<string, number> | undefined,
  slug: string,
): number | null {
  const n = byAgent?.[slug];
  return typeof n === 'number' && n > 0 ? n : null;
}

/** Spec 153: the "N memories only it can use" count of one agent's wizard
 *  row; null hides the segment (none, or an older daemon). */
export function notesCount(history: HistoryStatus | null | undefined, slug: string): number | null {
  const n = history?.notes_by_agent?.[slug];
  return typeof n === 'number' && n > 0 ? n : null;
}

export interface NotesBreakdownRow {
  /** Folder basename, or the agent's dir name when the folder is unknown. */
  label: string;
  notFound: boolean;
  n: number;
}

/** The click-to-expand breakdown under an agent's row: one row per folder,
 *  most notes first (the daemon's order; re-sorted so a reorder there cannot
 *  break it). Rows of other agents are skipped; a row without `agent` (an
 *  older shape) is Claude Code's, the only reader. */
export function notesBreakdown(history: HistoryStatus | null | undefined, slug: string): NotesBreakdownRow[] {
  const rows = (history?.notes_by_folder ?? []).filter(
    (r) => (r.agent ?? 'claude-code') === slug && typeof r.n === 'number' && r.n > 0,
  );
  return rows
    .map((r) => {
      const folder = typeof r.folder === 'string' && r.folder ? r.folder : null;
      const base = folder ? folder.replace(/[\\/]+$/, '').split(/[\\/]/).pop() || folder : r.encoded;
      return { label: base, notFound: folder === null, n: r.n };
    })
    .sort((a, b) => b.n - a.n || Number(a.notFound) - Number(b.notFound) || a.label.localeCompare(b.label));
}

export function parseImportedNotes(raw: unknown): ImportedNotes | null {
  if (!raw || typeof raw !== 'object') return null;
  const r = raw as Record<string, unknown>;
  if (typeof r.count !== 'number' || typeof r.index_path !== 'string' || !r.index_path) return null;
  return {
    agent: typeof r.agent === 'string' ? r.agent : 'claude-code',
    count: r.count,
    folded: r.folded === true,
    index_path: r.index_path,
  };
}

/** Spec 153 §4.4: the private-notes card shows in an imported project with
 *  notes to share and at least two workers to share them with — with fewer,
 *  "every agent here can use them" would be false. */
export function showNotesCard(
  notes: ImportedNotes | null,
  project: { imported?: boolean; available_workers?: string[] } | null | undefined,
): boolean {
  if (!notes || notes.count <= 0 || !project?.imported) return false;
  return (project.available_workers?.length ?? 0) >= 2;
}
