// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Batch 1214: a pinned worker's Orbital workers (handle `worker:<id>-0`,
// initiator `worker:<seat-holder>`) each render as their own card, with the
// model that ran it, on reload and live.

import { describe, it, expect } from 'vitest';
import { transformChatHistory, type DisplayItem } from './chatTransform';
import { ensureLiveCard, parseDispatchMarker } from './dispatchCards';
import { getAgentIcon, MAIN_AGENT_HANDLE } from './agentIcons';
import type { ChatMessage } from '../types';

type Card = Extract<DisplayItem, { type: 'dispatch_card' }>;
const cards = (items: DisplayItem[]) => items.filter((i): i is Card => i.type === 'dispatch_card');

const T0 = '2026-12-14T10:00:00Z';
const T1 = '2026-12-14T10:00:01Z';
const T2 = '2026-12-14T10:00:20Z';
const T3 = '2026-12-14T10:00:30Z';

function marker(handle: string, preview: string, ts: string, model: string): ChatMessage {
  const content = `[Sub-agent] Message sent to ${handle}: "${preview}". Transcript: /t/${handle}.jsonl`;
  return {
    role: 'system', content, source: 'management', timestamp: ts,
    _meta: {
      initiator: 'worker:claude-code', dispatch_id: `s1:${handle.slice(7, 15)}`, handle,
      transcript_path: `/t/${handle}.jsonl`, suppress_wake: true, model,
    },
  };
}

function completed(handle: string, ts: string, reply: string): ChatMessage {
  const display = `[Sub-agent] ${handle} completed. Summary: ${reply}. Transcript: /t/${handle}.jsonl.`;
  return {
    role: 'system', content: display, source: 'management', timestamp: ts,
    _meta: { event: 'sub_agent_terminal', kind: 'completed', display_content: display, reply, suppress_wake: true },
  };
}

function failed(handle: string, ts: string): ChatMessage {
  const display = `[Sub-agent] ${handle} stopped with error: Error: boom`;
  return {
    role: 'system', content: display, source: 'management', timestamp: ts,
    _meta: { event: 'sub_agent_terminal', kind: 'error', display_content: display, suppress_wake: true },
  };
}

describe('batch 1214 — Orbital workers a pinned worker dispatched', () => {
  it('a worker handle parses out of its dispatch marker', () => {
    expect(parseDispatchMarker('[Sub-agent] Message sent to worker:ab12cd34-0: "write a.txt". Transcript: /t/x.jsonl'))
      .toEqual({ handle: 'worker:ab12cd34-0', preview: 'write a.txt' });
    // CLI handles are unchanged.
    expect(parseDispatchMarker('[Sub-agent] Message sent to codex: "go". Transcript: /t/x.jsonl'))
      .toEqual({ handle: 'codex', preview: 'go' });
  });

  it('three workers are three folded cards, each with its model, ended by its own terminal', () => {
    const a = 'worker:aaaaaaaa-0';
    const b = 'worker:bbbbbbbb-0';
    const c = 'worker:cccccccc-0';
    const items = transformChatHistory([
      { role: 'user', content: 'three files at once', source: 'user', timestamp: T0, target: 'claude-code' },
      marker(a, 'write a.txt', T1, 'deepseek-v4.1-flash'),
      marker(b, 'write b.txt', T1, 'deepseek-v4.1-flash'),
      marker(c, 'write c.txt', T1, 'kimi-k2'),
      completed(b, T2, 'b written'),
      failed(c, T2),
      completed(a, T3, 'a written'),
    ]);
    const cs = cards(items);
    expect(cs.map((x) => x.handle)).toEqual([a, b, c]);
    expect(cs.map((x) => x.model)).toEqual(['deepseek-v4.1-flash', 'deepseek-v4.1-flash', 'kimi-k2']);
    expect(cs.map((x) => x.status)).toEqual(['completed', 'completed', 'error']);
    expect(cs.every((x) => x.folded)).toBe(true);
    // Folded: the reply stays in the card's steps, never a bubble in the chat.
    expect(items.some((i) => i.type === 'agent_message' && i.source?.startsWith('worker:'))).toBe(false);
    expect(cs[0].steps.some((s) => s.type === 'agent_message' && s.content === 'a written')).toBe(true);
  });

  it('a live card carries the model from the dispatched event', () => {
    const { items } = ensureLiveCard([], {
      handle: 'worker:aaaaaaaa-0', dispatchId: 's1:aaaaaaaa', initiator: 'worker:claude-code',
      brief: 'write a.txt', timestamp: T1, model: 'deepseek-v4.1-flash',
    });
    const [card] = cards(items);
    expect(card.model).toBe('deepseek-v4.1-flash');
    expect(card.folded).toBe(true);
  });

  it('an Orbital worker wears the Orbital mark', () => {
    expect(getAgentIcon('worker:aaaaaaaa-0')).toBe(getAgentIcon(MAIN_AGENT_HANDLE));
  });
});
