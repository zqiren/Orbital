// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * 2026-11-29 "fold": a lead turn a worker's report triggered renders as one
 * report box; a turn the user triggered renders as today. chatTransform marks
 * where such a turn starts (`report_start`, from the rows the daemon writes);
 * this pass groups the flat list into boxes for the renderer. The list itself
 * is never reordered or cut: a box is a range of it, so live events keep
 * appending to the same array and land in the open box.
 *
 * A box runs from its marker to the next user message, the next report or a
 * session boundary. Markers with no lead content between them (two reports
 * read by one turn) are one box with both workers. A box the lead never
 * answered in (no message or step of its own) is no box: its items render as
 * they always did.
 */
import type { DisplayItem, ReportOutcome } from './chatTransform';
import { displayAgentText } from './statusTag';

export interface ReportWorker {
  handle: string;
  label: string;
  outcome: ReportOutcome;
}

export interface ReportBox {
  id: string;
  workers: ReportWorker[];
  /** `management` (Orbital) or the pinned worker's handle. */
  lead: string;
  /** Index of the (first) marker. */
  markerIndex: number;
  /** The box's items: `start` (inclusive) to `end` (exclusive). */
  start: number;
  end: number;
  /** The lead's own first sentence in the box ('' when it said nothing). */
  firstSentence: string;
  /** Timestamp of the lead's last message in the box (the seen rule). */
  replyAt: string | null;
  /** The user wrote after it. */
  followedByUser: boolean;
  /** Asks the lead opened inside it. */
  askIds: string[];
  /** Approval / question cards inside it (their tool_call ids). */
  approvalIds: string[];
}

export type ReportBoxSegment = { kind: 'box'; box: ReportBox };
export type ReportSegment = { kind: 'item'; index: number } | ReportBoxSegment;

type Marker = Extract<DisplayItem, { type: 'report_start' }>;

function isLeadItem(it: DisplayItem, lead: string): boolean {
  if (it.type === 'agent_message') {
    return lead === 'management' ? it.source === 'management' : it.source === lead;
  }
  if (it.type === 'agent_run') {
    if (it.memory_record || it.memory_tidy) return false;
    return lead === 'management' ? !it.source : it.source === lead;
  }
  // A card the lead dispatched from its report turn is the lead acting.
  if (it.type === 'dispatch_card') return lead === 'management' ? !it.folded : it.initiator === `worker:${lead}`;
  return false;
}

function closes(it: DisplayItem): boolean {
  return it.type === 'user_message' || it.type === 'session_separator';
}

/** The flat list as plain items and report boxes, in order. `keepEmptyTail`:
 *  the lead is answering right now, so a box at the foot of the list with
 *  nothing of the lead's in it yet is kept (its reply streams into it). */
export function reportLayout(
  items: readonly DisplayItem[],
  opts: { keepEmptyTail?: boolean } = {},
): ReportSegment[] {
  const out: ReportSegment[] = [];
  let i = 0;
  while (i < items.length) {
    const it = items[i];
    if (it.type !== 'report_start') {
      out.push({ kind: 'item', index: i });
      i++;
      continue;
    }
    const first = it as Marker;
    const workers: ReportWorker[] = [];
    const addWorker = (m: Marker) => {
      if (!workers.some((w) => w.handle === m.handle)) {
        workers.push({ handle: m.handle, label: m.label, outcome: m.outcome });
      }
    };
    addWorker(first);
    const lead = first.lead;
    let start = i + 1;
    let end = start;
    let hasLead = false;
    while (end < items.length) {
      const next = items[end];
      if (closes(next)) break;
      if (next.type === 'report_start') {
        if (!hasLead && next.lead === lead) {
          // Read by the same turn: one box, both workers.
          addWorker(next);
          end++;
          continue;
        }
        break;
      }
      if (isLeadItem(next, lead)) hasLead = true;
      end++;
    }
    if (!hasLead && !(opts.keepEmptyTail && end === items.length)) {
      // No reaction from the lead: render as today (the markers draw nothing).
      for (let k = i; k < end; k++) out.push({ kind: 'item', index: k });
      i = end;
      continue;
    }
    // Merged markers sit at the top of the range; the box's items follow them.
    while (start < end && items[start].type === 'report_start') start++;
    let sentence = '';
    let replyAt: string | null = null;
    const askIds: string[] = [];
    const approvalIds: string[] = [];
    for (let k = start; k < end; k++) {
      const c = items[k];
      if (c.type === 'agent_message' && isLeadItem(c, lead) && !c.isHeaderOnly && c.content.trim()) {
        if (!sentence) sentence = firstSentence(c.content);
        replyAt = c.timestamp;
      } else if (c.type === 'ask_line' && c.ask_id) {
        askIds.push(c.ask_id);
      } else if (c.type === 'approval_card' && !c.resolved) {
        approvalIds.push(c.tool_call_id);
      }
    }
    let followedByUser = false;
    for (let k = end; k < items.length; k++) {
      if (items[k].type === 'user_message') {
        followedByUser = true;
        break;
      }
    }
    out.push({
      kind: 'box',
      box: {
        id: first.box_id,
        workers,
        lead,
        markerIndex: i,
        start,
        end,
        firstSentence: sentence,
        replyAt,
        followedByUser,
        askIds,
        approvalIds,
      },
    });
    i = end;
  }
  return out;
}

export interface ReportBoxContext {
  /** The session's checked reply time when the user opened it (spec 108 /
   *  154 store), null when never checked or not known. */
  checkedAt: string | null;
  /** Asks still open in this session. */
  openAskIds?: ReadonlySet<string>;
  /** Approval / question cards still waiting (tool_call ids). */
  pendingApprovalIds?: ReadonlySet<string>;
  /** The user's own click on this box: true open, false folded. */
  override?: boolean;
}

/**
 * Open or folded, and unread. A box is unread until the user writes after
 * it, or until it was already on screen the last time the session was
 * checked (the checked time is at or after the lead's last message in it).
 * Unread boxes are open; seen ones fold to one line. A box still holding an
 * open ask or a waiting approval stays open until it is answered. The user's
 * click wins over all of it.
 */
export function reportBoxState(box: ReportBox, ctx: ReportBoxContext): { open: boolean; unread: boolean } {
  const checked = ctx.checkedAt ? Date.parse(ctx.checkedAt) : NaN;
  const reply = box.replyAt ? Date.parse(box.replyAt) : NaN;
  const seenOnScreen = Number.isFinite(checked) && Number.isFinite(reply) && checked >= reply;
  const unread = !box.followedByUser && !seenOnScreen;
  const waiting =
    box.askIds.some((id) => ctx.openAskIds?.has(id)) ||
    box.approvalIds.some((id) => ctx.pendingApprovalIds?.has(id));
  const open = ctx.override ?? (unread || waiting);
  return { open, unread };
}

/**
 * Live: worker `handle` just ended the task its card stands for. When that
 * end wakes the lead — a card Orbital started, with no worker pinned (a
 * pinned chat holds Orbital's wake); or a card the pinned lead itself
 * dispatched — and the lead is not in the middle of a turn of its own, the
 * report box opens now so the lead's reaction streams into it. A guess made
 * from what is on screen; the catch-up that follows the turn reseeds the list
 * from the persisted rows, whose marker is exact. Returns `items` unchanged
 * when no box opens.
 */
export function liveReportStart(
  items: DisplayItem[],
  handle: string,
  outcome: ReportOutcome,
  opts: { pinnedTarget: string | null; leadStreaming: boolean; timestamp: string },
): DisplayItem[] {
  let cardIdx = -1;
  for (let k = items.length - 1; k >= 0; k--) {
    const it = items[k];
    if (it.type === 'dispatch_card' && it.handle === handle) {
      cardIdx = k;
      break;
    }
  }
  if (cardIdx < 0) return items;
  const card = items[cardIdx] as Extract<DisplayItem, { type: 'dispatch_card' }>;
  const initiator = card.initiator ?? '';
  let lead: string;
  if (initiator.startsWith('worker:')) {
    lead = initiator.slice('worker:'.length);
  } else {
    if (opts.pinnedTarget) return items;
    lead = 'management';
  }
  if (lead === 'management' && opts.leadStreaming) return items;
  // The lead's own turn still going (since the user's last message), or the
  // user just spoke and the answer has not started: that turn reads it.
  for (let k = items.length - 1; k >= 0; k--) {
    const it = items[k];
    if (it.type === 'user_message') {
      if (k === items.length - 1) return items;
      break;
    }
    if (it.type === 'report_start' && it.handle === handle) return items;
    if (it.type === 'agent_run' && it.status === 'running' && !it.memory_record) {
      const owner = it.source ?? 'management';
      if (owner === lead) return items;
    }
  }
  const ms = Date.parse(opts.timestamp);
  return [
    ...items,
    {
      type: 'report_start',
      box_id: `report:live:${handle}:${Number.isFinite(ms) ? ms : 0}`,
      handle,
      label: card.label,
      lead,
      outcome,
      timestamp: opts.timestamp,
    },
  ];
}

const SENTENCE_END_RE = /^([\s\S]*?(?:[。！？!?]|[.](?=\s|$)|[：:](?=\s*\n)))/;

/** The first sentence of a message as plain text (markdown and the
 *  [STATUS: …] tag gone), for the folded line. */
export function firstSentence(content: string): string {
  const shown = displayAgentText(content)
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/!\[[^\]]*\]\([^)]*\)/g, ' ')
    .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/[*_`~]+/g, '')
    .replace(/^\s*(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s*)/gm, '');
  const firstPara = shown.split(/\n\s*\n/).map((p) => p.trim()).find(Boolean) ?? '';
  const m = (firstPara + '\n').match(SENTENCE_END_RE);
  const sentence = m ? m[1] : firstPara;
  return sentence.replace(/\s+/g, ' ').trim();
}
