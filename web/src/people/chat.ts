// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 226 — the exchange as the transcript carries it, both ways:
 *
 *  - mine: a `send_to_person` tool call (Orbital's own tool, or the same tool
 *    through a worker's MCP door, whose name ends in it);
 *  - theirs: a user row the daemon writes, quoted by `sources/framing.py`,
 *    marked `_meta.person_message` (a row that went to the built-in agent may
 *    have only the framing's header);
 *  - the first row of the sender's request session, `_meta.person_request_seed`.
 *
 * Pure: chatTransform and ChatView call these; the components draw them.
 */

import { parseAttachmentsBlock, type ParsedAttachment } from '../lib/attachment-parsing';
import { stripTurnNote } from '../utils/askAnswer';
import type { RequestMessage, RequestPoint } from './types';

export type MessageKind = 'message' | 'answer' | 'outcome' | 'stuck' | 'result';

export interface PersonCall {
  /** A person's name: this call opens a new request. */
  to: string | null;
  request: string | null;
  kind: MessageKind;
  title: string;
  message: string;
  files: string[];
  points: RequestPoint[];
  /** ISO; a date alone means the end of that day, as the daemon reads it. */
  due: string | null;
}

const KINDS: readonly string[] = ['message', 'answer', 'outcome', 'stuck', 'result'];
const asKind = (v: unknown): MessageKind => (KINDS.includes(v as string) ? (v as MessageKind) : 'message');
const str = (v: unknown): string => (typeof v === 'string' ? v : '');
const strings = (v: unknown): string[] =>
  (Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string' && x !== '') : []);
const fileName = (p: string) => p.replace(/\\/g, '/').split('/').pop() || p;

/** `send_to_person`, `mcp__orbital__send_to_person`, `orbital.send_to_person`. */
export function isSendToPerson(toolName: string): boolean {
  return /(^|[^a-z0-9])send_to_person$/i.test(toolName);
}

export function personCall(toolName: string, args: Record<string, unknown> | undefined): PersonCall | undefined {
  if (!args || !isSendToPerson(toolName)) return undefined;
  return {
    to: str(args.to).trim() || null,
    request: str(args.request).trim() || null,
    kind: asKind(args.kind),
    title: str(args.title).trim(),
    message: str(args.message),
    files: strings(args.files).map(fileName),
    points: (Array.isArray(args.points) ? args.points : [])
      .filter((p): p is Record<string, unknown> => !!p && typeof p === 'object')
      .map((p) => ({ who: p.who === 'me' ? 'me' as const : 'them' as const, text: str(p.text) }))
      .filter((p) => p.text !== ''),
    due: str(args.due).trim().replace(/^(\d{4}-\d{2}-\d{2})$/, '$1T23:59') || null,
  };
}

/** `{request_id, state}` out of the tool's result; null for a refusal, a
 *  list of matching names, or a call still running. */
export function callResult(result: string | null): { requestId: string; state: string } | null {
  if (!result) return null;
  try {
    const v = JSON.parse(result) as Record<string, unknown>;
    if (typeof v.request_id === 'string' && v.request_id) return { requestId: v.request_id, state: str(v.state) };
  } catch {
    // A live preview may be cut, or an agent's client may wrap the text.
    const m = /"request_id"\s*:\s*"([^"]+)"/.exec(result);
    if (m) return { requestId: m[1], state: /"state"\s*:\s*"([^"]+)"/.exec(result)?.[1] ?? '' };
  }
  return null;
}

/** A user row that is the exchange, not my own words. */
export type PersonRow =
  | { row: 'message'; name: string; requestId: string | null; kind: MessageKind }
  /** I pressed a button; the row's text is Orbital's instruction to my agent. */
  | { row: 'pressed'; button: 'start' | 'go' }
  | { row: 'seed'; name: string; requestId: string | null; title: string; message: string; files: string[]; notes: string };

export function personRow(meta: Record<string, unknown> | undefined): PersonRow | undefined {
  const seed = meta?.person_request_seed as Record<string, unknown> | undefined;
  if (seed && typeof seed === 'object') {
    return {
      row: 'seed',
      name: str(seed.contact_name),
      requestId: str(seed.request_id) || null,
      title: str(seed.title),
      message: str(seed.message),
      files: strings(seed.files).map(fileName),
      notes: str(seed.notes),
    };
  }
  const m = meta?.person_message as Record<string, unknown> | undefined;
  if (!m || typeof m !== 'object') return undefined;
  if (m.kind === 'start' || m.kind === 'go') return { row: 'pressed', button: m.kind };
  return { row: 'message', name: str(m.contact_name), requestId: str(m.request_id) || null, kind: asKind(m.kind) };
}

/** sources/framing.py KIND_WORDS, in the header's last place. */
const KIND_BY_WORD: Record<string, MessageKind> = {
  'Proposed outcome': 'outcome', 'Agreed outcome': 'outcome', 'A person must settle this': 'stuck', 'Delivered result': 'result',
  Answer: 'answer',
};

const HEADER_RE = /\n\[Task source: Person(?: · ([^\]\n]*))?\]/;
const ITEM_RE = /<source_item>\n([\s\S]*?)\n<\/source_item>/g;

/** `people/texts.py` started / go / go_on_working: Orbital's instruction to my
 *  agent after I pressed a button. */
const STARTED_RE = /^[^\n]+ pressed Start\. You can change this project now\. /;
const GO_RE = /^(?:Go on: answer the message from [^\n]+'s agent above with|The work stopped before a result was sent\. Go on, and send it with) `send_to_person`/;

/** The same row with no `_meta` (the live echo; the built-in agent's rows). */
export function personRowFromText(content: string): PersonRow | undefined {
  if (STARTED_RE.test(content)) return { row: 'pressed', button: 'start' };
  if (GO_RE.test(content)) return { row: 'pressed', button: 'go' };
  if (!content.includes('<source_item>')) return undefined;
  const m = HEADER_RE.exec(content.slice(0, content.indexOf('<source_item>')));
  if (!m) return undefined;
  const words = (m[1] ?? '').split(' · ');
  return { row: 'message', name: words[0], requestId: null, kind: KIND_BY_WORD[words[words.length - 1]] ?? 'message' };
}

export interface Quoted {
  text: string;
  points: RequestPoint[];
  /** The due date that came with an outcome (ISO). */
  due: string | null;
  files: ParsedAttachment[];
}

const DUE_RE = /\n\nDue: (\S+)$/;
const POINTS_RE = /\n\nPoints to settle:\n((?:- \([^\n]*(?:\n|$))+)$/;

/**
 * What the other side said, out of the daemon's row: only the quoted item,
 * whatever stands around it, so Orbital's own instruction to the agent is
 * never shown. The due date and the points, which `people/texts.py` writes
 * under the text for the agent, come back out as what they are.
 */
export function quoted(raw: string): Quoted {
  const { strippedContent, attachments } = parseAttachmentsBlock(stripTurnNote(raw));
  const parts = [...strippedContent.matchAll(ITEM_RE)].map((m) => {
    const lines = m[1].split('\n');
    let title = '';
    while (lines.length && /^(From|At|Title): /.test(lines[0])) {
      const line = lines.shift()!;
      if (line.startsWith('Title: ')) title = line.slice(7);
    }
    // The title names the request, which the session's header shows; it is
    // the text only when there is nothing else.
    return lines.join('\n').trim() || title;
  });
  let text = parts.length > 0 ? parts.join('\n\n') : strippedContent;
  let points: RequestPoint[] = [];
  const pm = POINTS_RE.exec(text);
  if (pm) {
    points = pm[1].trimEnd().split('\n').map((line) => {
      const mine = line.startsWith('- (your side) ');
      return { who: mine ? 'me' as const : 'them' as const, text: line.replace(/^- \([^)]*\) /, '') };
    });
    text = text.slice(0, pm.index);
  }
  const dm = DUE_RE.exec(text);
  if (dm) text = text.slice(0, dm.index);
  return { text, points, due: dm ? dm[1] : null, files: attachments };
}

/** A call the daemon did not take (its answers start with "Error"). */
export const refused = (result: string | null) => /^\s*Error\b/.test(result ?? '');

/**
 * Whether a call with no answer in the chat did go out: a worker may end its
 * turn before the tool answers. The daemon's own list of messages decides; a
 * result (or an answer with files) waiting for Deliver is not in it yet, and is shown so I can read it.
 */
export function wentOut(call: PersonCall, messages: readonly RequestMessage[] | null, state: string | undefined): boolean {
  const drafted = call.kind === 'result' || (call.kind === 'answer' && call.files.length > 0);
  if (drafted && (state === 'ready' || state === 'delivered')) return true;
  const plain = (x: string) => x.replace(/\s+/g, ' ').trim();
  return !!messages?.some((m) => m.side === 'me' && m.kind === call.kind && plain(m.text) === plain(call.message));
}
