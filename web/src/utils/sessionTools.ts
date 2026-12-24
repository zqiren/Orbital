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
}

export interface FoundSession {
  session_id: string;
  name: string;
  last_activity_at: string | null;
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
  return { kind: 'read', ...(uuid ? { uuid } : {}) };
}

/** What a `list_sessions` found, or null when the result is not (whole) here:
 *  an error, a cut preview from an older transcript, no result yet. */
export function parseSessionSearch(content: string | null | undefined): SessionSearchResult | null {
  let data = content ? record(content) : undefined;
  if (data && Array.isArray(data.content)) {
    // The MCP envelope, as an ACP agent may hand it on.
    data = record(data.content.map((p) => record(p)?.text ?? '').join(''));
  }
  if (!data || !Array.isArray(data.sessions)) return null;
  const total = data.matched ?? data.total_available;
  if (typeof total !== 'number') return null;
  const sessions: FoundSession[] = [];
  for (const raw of data.sessions) {
    const row = record(raw);
    if (!row || typeof row.session_id !== 'string') continue;
    sessions.push({
      session_id: row.session_id,
      name: [row.name, row.first_message].find((n): n is string => typeof n === 'string' && !!n.trim()) ?? '',
      last_activity_at: typeof row.last_activity_at === 'string' ? row.last_activity_at : null,
    });
  }
  return { total, sessions };
}
