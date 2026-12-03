// SPDX-License-Identifier: GPL-3.0-or-later
//
// The project page's data: the one shape both backends answer (the app's
// GET /api/v2/projects/{id}/context, the plugin's GET
// /api/plugin/projects/{id} when ready), each from its own store.
// sample.json is one answer of this shape; each backend has a test that
// checks its real output against it (same keys, types, what may be null or
// absent), so a field added on one side fails the other until it follows.
// Change this file and sample.json together.
//
// Every number is a recorded figure or absent (null), never a zero or an
// estimate in its place, except the memory sizes, which are the app's
// estimate (characters ÷ 4).

export type MemoryKey = 'goals' | 'state' | 'decisions' | 'lessons';

export interface PageMemoryEntry {
  id: string | null;
  text: string;
  section: string | null;
  created: string | null;
  touched: string | null;
  /** the agent that added it, or null */
  by: string | null;
  /** the day the user last edited it, or null */
  edited: string | null;
  pinned: boolean;
  tokens: number;
}

export interface PageMemoryFile {
  key: MemoryKey;
  /** relative to the project folder */
  path: string;
  exists: boolean;
  tokens: number;
  /** ≈ what a new session loads of it */
  loads: number;
  budget: { soft: number; hard: number } | null;
  budget_tokens: number | null;
  over_soft: boolean;
  /** entries; null for goals (one text) */
  count: number | null;
  entries: PageMemoryEntry[];
}

export interface PageSession {
  /** the host's session ref */
  id: string;
  agent: string;
  title: string | null;
  /** last activity, ISO */
  at: string | null;
  tokens: number | null;
  /** files outside orbital/ it wrote */
  artifacts: number;
  unfinished: boolean;
}

/** One session's writes to an artifact. */
export interface PageWrite {
  session: string;
  /** edits per agent slug */
  agents: Record<string, number>;
  at: string | null;
  edits: number;
  created: boolean;
}

export interface PageArtifact {
  /** relative to the project folder ('/'-separated); null for a file outside it (not drawn, not opened) */
  rel: string | null;
  name: string;
  /** rel's folder ('' at the top), null outside */
  dir: string | null;
  exists: boolean;
  /** a document (Markdown, HTML, PDF, slides, sheets, word-processor files; the app's: finished video too), what the sheet
   *  lists first. The app sends false for any other file an agent is recorded writing (code, data, text, images), and
   *  lists a file no agent is recorded writing only when it is a document. The plugin lists documents only and always
   *  sends true. */
  document: boolean;
  agents: Record<string, number>;
  edits: number;
  sessions: number;
  first_at: string | null;
  at: string | null;
  /** newest first */
  lineage: PageWrite[];
}

export interface PageAgentTally {
  sessions: number;
  tokens: number | null;
  artifacts: number;
  edits: number;
  entries: number;
}

export interface ProjectPageData {
  project: {
    id: string;
    name: string;
    workspace: string;
    /** the folder as the page prints it (the home folder as ~) */
    path: string;
    exists: boolean;
  };
  /** the server's clock, ISO */
  now: string;
  sessions: PageSession[];
  artifacts: PageArtifact[];
  by_agent: Record<string, PageAgentTally>;
  /** the recorded total, or null when no session recorded one (cached re-reads of context included) */
  tokens: number | null;
  /** the same tokens by the server's local day, first day with tokens to today, every day listed; sums to
   *  `tokens`. Absent where the backend cannot date them (the plugin): no today figure and no growth line. */
  tokens_by_day?: Array<{ day: string; tokens: number }>;
  memory: { exists: boolean; loads: number; files: PageMemoryFile[] };
  /** decisions + lessons entries */
  learnings: number;
}
