// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Spec 241: an agent Claude Code starts itself is a card, and the live view
// and a reload put the cards in the same place.

import { describe, expect, it } from 'vitest';
import { transformChatHistory, type DisplayItem } from './chatTransform';
import {
  applyWorkerEvent, closeOwnerTurn, endCard, ensureLiveCard, findCardIndex, keepLongerSteps,
  uncoveredWorkerTiles, type DispatchCardItem,
} from './dispatchCards';
import { getAgentIcon } from './agentIcons';
import type { ChatMessage } from '../types';

const H = 'claude-code';
const at = (n: number) => `2026-12-30T10:00:${String(n).padStart(2, '0')}Z`;

// ── stored rows ─────────────────────────────────────────────────────────────
const user = (n: number, content: string): ChatMessage =>
  ({ role: 'user', content, source: 'user', target: H, timestamp: at(n) });
const sent = (n: number, handle: string, title: string, id: string, meta: Record<string, unknown>): ChatMessage => ({
  role: 'system', source: 'daemon', timestamp: at(n),
  content: `[Sub-agent] Message sent to ${handle}: "${title}". Transcript: /t.jsonl`,
  _meta: { dispatch_id: id, handle, transcript_path: '/t.jsonl', suppress_wake: true, ...meta },
});
const turn = (n: number, id: string) => sent(n, H, 'go', id, { initiator: 'user_pinned' });
const own = (n: number, agent: string, status: string, meta: Record<string, unknown> = {}): ChatMessage => ({
  ...sent(n, `${H}:${agent}`, `title ${agent}`, `d-${agent}`, {
    initiator: `worker:${H}`, status, model: 'general-purpose · haiku', prompt: `brief ${agent}`, ...meta,
  }),
  _kind: 'own_agent',
});
const run = (n: number, handle: string, reply: string, inFlight = false): ChatMessage => ({
  role: 'assistant', content: inFlight ? '' : reply, source: 'sub_agent', sub_agent_handle: handle,
  timestamp: at(n), sub_agent_tool_rows: [], sub_agent_duration: 3,
  sub_agent_stream: [{ kind: 'message', content: reply, timestamp: at(n) }],
  ...(inFlight ? { sub_agent_in_flight: true } : {}),
});
const ended = (n: number, kind: string, reply: string): ChatMessage => ({
  role: 'system', source: 'daemon', timestamp: at(n),
  content: `[Sub-agent] ${H} ${kind}. Summary: ${reply}. Transcript: /t.jsonl.`,
  // Only a `continued` row carries its handle; the others name it in the text.
  _meta: { event: 'sub_agent_terminal', kind, reply, ...(kind === 'continued' ? { handle: H } : {}) },
});

// ── the live events, as ChatView applies them ───────────────────────────────
const say = (items: DisplayItem[], text: string, n: number, route = { initiator: 'user_pinned' } as { initiator?: string; dispatchId?: string }) =>
  applyWorkerEvent(items, H, route, (l) => [...l, { type: 'sub_agent_message', content: text, source: H, timestamp: at(n) }]);
const open = (items: DisplayItem[], agent: string, n: number) => ensureLiveCard(items, {
  handle: `${H}:${agent}`, dispatchId: `d-${agent}`, initiator: `worker:${H}`, brief: `title ${agent}`, timestamp: at(n),
}).items;
const end = (items: DisplayItem[], agent: string, n: number) =>
  endCard(items, findCardIndex(items, { handle: `${H}:${agent}` }), 'completed', at(n), (s) => s);
const ask = (items: DisplayItem[], text: string, n: number): DisplayItem[] =>
  [...closeOwnerTurn(items, H), { type: 'user_message', content: text, target: H, timestamp: at(n) }];

const order = (items: DisplayItem[]) => items.map((i) =>
  i.type === 'dispatch_card' ? `card:${i.label}:${i.status}` : 'content' in i ? String(i.content) : i.type);
const cardOf = (items: DisplayItem[], label: string) =>
  items.find((i): i is DispatchCardItem => i.type === 'dispatch_card' && i.label === label)!;

describe('spec 241 — live and reload agree on where the cards are', () => {
  it('a foreground agent that ends in the middle of the turn', () => {
    let live = ask([], 'go', 0);
    live = open(live, 'A', 2);
    live = end(live, 'A', 4);
    live = say(live, 'the answer', 5);
    live = closeOwnerTurn(live, H);
    const reload = transformChatHistory([
      user(0, 'go'), turn(1, 't1'), run(1, H, 'the answer'),
      own(2, 'A', 'completed', { ended_at: at(4) }), run(2, `${H}:A`, 'report'), ended(6, 'completed', 'the answer'),
    ]);
    expect(order(live)).toEqual(['go', 'the answer', 'card:title A:completed']);
    expect(order(reload)).toEqual(order(live));
  });

  it('A done and B running when the next turn comes: the next turn goes below both', () => {
    let live = ask([], 'go', 0);
    live = open(open(live, 'A', 2), 'B', 3);
    live = closeOwnerTurn(say(live, 'both started', 4), H);
    live = end(live, 'A', 5);
    live = say(live, 'A is done', 7, {});
    const reload = transformChatHistory([
      user(0, 'go'), turn(1, 't1'), run(1, H, 'both started'),
      own(2, 'A', 'completed', { ended_at: at(5) }), run(2, `${H}:A`, 'report'),
      own(3, 'B', 'running'), run(3, `${H}:B`, 'so far', true),
      ended(4, 'completed', 'both started'), ended(8, 'continued', 'A is done'),
    ]);
    expect(order(live)).toEqual(
      ['go', 'both started', 'card:title A:completed', 'card:title B:running', 'A is done']);
    expect(order(reload)).toEqual(order(live));
  });

  it('an agent started in a turn the worker began itself: the turn\'s text goes above it', () => {
    let live = ask([], 'go', 0);
    live = closeOwnerTurn(say(live, 'waiting', 2), H);
    live = open(live, 'C', 4);
    live = closeOwnerTurn(say(live, 'one more to run', 5, {}), H);
    const reload = transformChatHistory([
      user(0, 'go'), turn(1, 't1'), run(1, H, 'waiting'), ended(2, 'completed', 'waiting'),
      own(4, 'C', 'running'), ended(5, 'continued', 'one more to run'),
    ]);
    expect(order(live)).toEqual(['go', 'waiting', 'one more to run', 'card:title C:running']);
    expect(order(reload)).toEqual(order(live));
  });

  it('a reload in the middle of the turn keeps holding the card for the text to come', () => {
    const seeded = transformChatHistory([user(0, 'go'), turn(1, 't1'), own(2, 'A', 'completed', { ended_at: at(4) })]);
    expect(order(say(seeded, 'the answer', 5))).toEqual(['go', 'the answer', 'card:title A:completed']);
  });
});

describe('spec 241 — the card', () => {
  it('its state, end, type and brief come from the marker', () => {
    const rows = (status: string, extra = {}) => transformChatHistory([own(2, 'A', status, extra), run(2, `${H}:A`, 'report')]);
    const done = cardOf(rows('completed', { ended_at: at(9) }), 'title A');
    expect(done).toMatchObject({
      handle: 'claude-code:A', model: 'general-purpose · haiku', prompt: 'brief A',
      status: 'completed', started_at: Date.parse(at(2)), ended_at: Date.parse(at(9)), folded: true,
    });
    expect(done.steps.some((s) => 'content' in s && s.content === 'report')).toBe(true);
    expect(cardOf(rows('error', { ended_at: at(9) }), 'title A').status).toBe('error');
    // The daemon died under it: no closing row, so the steps' length is its time.
    expect(cardOf(rows('stopped'), 'title A')).toMatchObject({ status: 'stopped', ended_at: Date.parse(at(5)) });
  });

  it('the live card takes the brief from its dispatch', () => {
    const { items } = ensureLiveCard([], {
      handle: `${H}:A`, dispatchId: 'd', initiator: `worker:${H}`, brief: 'title', prompt: 'the whole brief', timestamp: at(1),
    });
    expect(items[0]).toMatchObject({ label: 'title', prompt: 'the whole brief' });
  });

  it('wears its worker\'s mark', () => {
    expect(getAgentIcon('claude-code:a1b2')).toBe(getAgentIcon('claude-code'));
    expect(getAgentIcon('codex:x-y')).toBe(getAgentIcon('codex'));
    expect(getAgentIcon('worker:ab-0')).toBe(getAgentIcon('orbital'));
  });

  it('a history refetch keeps the steps that arrived while it was on its way', () => {
    const step = (t: string): DisplayItem => ({ type: 'sub_agent_message', content: t, source: `${H}:A`, timestamp: at(3) });
    const [base] = open([], 'A', 1) as DispatchCardItem[];
    const screen = [{ ...base, steps: [step('one'), step('two')] }];
    const history = [{ ...base, steps: [step('one')] }];
    expect((keepLongerSteps(history, screen)[0] as DispatchCardItem).steps).toHaveLength(2);
    expect(keepLongerSteps(screen, history)).toBe(screen);
    const over = [{ ...history[0], status: 'completed' as const }];
    expect(keepLongerSteps(over, screen)).toBe(over);
  });
});

describe('spec 241 — the Background status', () => {
  const tile = (n?: number) => ({ handle: H, status: 'background-running', background_uncarded: n });
  const items = open([], 'A', 1);
  it('hides when the running cards show all of it, and shows for anything else', () => {
    expect(uncoveredWorkerTiles([tile(0)], items)).toEqual([]);
    expect(uncoveredWorkerTiles([tile(1)], items)).toHaveLength(1);
    expect(uncoveredWorkerTiles([tile()], items)).toHaveLength(1);
    expect(uncoveredWorkerTiles([{ ...tile(0), status: 'running' }], items)).toHaveLength(1);
  });
});
