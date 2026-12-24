// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The `orbital` MCP server's two conversation tools, `list_sessions` and
 * `read_session`, as the chat's own capsule reads them (SessionToolLine):
 * which of the two a call is, what it asked for, and what it found.
 *
 * Every agent spells the tool its own way:
 *   Claude Code  mcp__orbital__list_sessions
 *   Codex        orbital.list_sessions
 *   ACP agents   orbital-list_sessions, orbital/list_sessions,
 *                orbital: list_sessions, "list_sessions (orbital MCP Server)"
 *   Orbital      list_sessions (its own registry)
 * Another server's tool of the same name (mcp__notion__list_sessions) is not
 * ours and keeps the plain row.
 */

export interface SessionToolCall {
  kind: 'list' | 'read';
  /** What was searched for, when there was a term. */
  term?: string;
  /** The conversation a `read_session` opened (a session_uuid). */
  uuid?: string;
  /** The project it was asked for in, when the call named one. */
  project_id?: string;
}

/** `project` of a conversation outside any project (sessions_tool.NO_PROJECT). */
export const NO_PROJECT = '(no project)';

/** The project fields are absent in results from before the search covered
 *  every project (2026-12-24): those are all of the chat's own project. */
export interface FoundSession {
  session_id: string;
  name: string;
  last_activity_at: string | null;
  project_id?: string;
  project?: string;
  /** Who holds the chat: an agent's slug, or `orbital`. */
  agent?: string;
}

export interface SessionSearchResult {
  total: number;
  sessions: FoundSession[];
}

const NAME_RE = /^\s*(?:mcp__orbital__|orbital__|orbital\s*[-/:.]\s*)?(list_sessions|read_session)(?=[\s(:]|$)/i;

function record(v: unknown): Record<string, unknown> | undefined {
  if (typeof v === 'string') {
    try {
      return record(JSON.parse(v));
    } catch {
      return undefined;
    }
  }
  return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : undefined;
}

/** An argument by name, at the top or inside the envelope some ACP agents
 *  put around the tool's own arguments. */
function arg(args: Record<string, unknown> | undefined, name: string): string | undefined {
  if (!args) return undefined;
  for (const from of [args, ...['arguments', 'args', 'input', 'params'].map((k) => record(args[k]))]) {
    const v = from?.[name];
    if (typeof v === 'string' && v.trim()) return v.trim();
  }
  return undefined;
}

/** The call, or undefined when the tool is not one of the two. */
export function sessionToolCall(
  toolName: string,
  args: Record<string, unknown> | undefined,
): SessionToolCall | undefined {
  const m = NAME_RE.exec(toolName);
  if (!m) return undefined;
  if (m[1].toLowerCase() === 'list_sessions') {
    const term = arg(args, 'grep');
    return { kind: 'list', ...(term ? { term } : {}) };
  }
  const uuid = arg(args, 'session_uuid');
  const project_id = arg(args, 'project_id');
  return { kind: 'read', ...(uuid ? { uuid } : {}), ...(project_id ? { project_id } : {}) };
}

/** A tool result's JSON object, out of the MCP envelope an ACP agent may hand
 *  it on in. */
function resultRecord(content: string | null | undefined): Record<string, unknown> | undefined {
  const data = content ? record(content) : undefined;
  return data && Array.isArray(data.content)
    ? record(data.content.map((p) => record(p)?.text ?? '').join(''))
    : data;
}

function foundSession(raw: unknown): FoundSession | undefined {
  const row = record(raw);
  if (!row || typeof row.session_id !== 'string') return undefined;
  const text = (v: unknown) => (typeof v === 'string' && v.trim() ? v : undefined);
  const project_id = text(row.project_id);
  const project = text(row.project);
  const agent = text(row.agent);
  return {
    session_id: row.session_id,
    name: text(row.name) ?? text(row.first_message) ?? '',
    last_activity_at: typeof row.last_activity_at === 'string' ? row.last_activity_at : null,
    ...(project_id ? { project_id } : {}),
    ...(project ? { project } : {}),
    ...(agent ? { agent } : {}),
  };
}

/** The conversation a `read_session` read, or null when its result does not
 *  say (an error, an older transcript, no result yet). */
export function parseSessionRead(content: string | null | undefined): FoundSession | null {
  const data = resultRecord(content);
  return (data && typeof data.session_uuid === 'string' && foundSession(data)) || null;
}

/** What a `list_sessions` found, or null when the result is not (whole) here:
 *  an error, a cut preview from an older transcript, no result yet. */
export function parseSessionSearch(content: string | null | undefined): SessionSearchResult | null {
  const data = resultRecord(content);
  if (!data || !Array.isArray(data.sessions)) return null;
  const total = data.matched ?? data.total_available;
  if (typeof total !== 'number') return null;
  const sessions: FoundSession[] = [];
  for (const raw of data.sessions) {
    const row = foundSession(raw);
    if (row) sessions.push(row);
  }
  return { total, sessions };
}
