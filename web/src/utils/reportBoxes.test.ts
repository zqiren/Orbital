// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// 2026-11-29 "fold": a lead turn a worker's report triggered renders as one
// report box; a turn the user's message triggered renders as today. The
// trigger is read from the rows the daemon already writes (no prompt change).

import { describe, it, expect } from 'vitest';
import { transformChatHistory, type DisplayItem } from './chatTransform';
import { reportLayout, reportBoxState, firstSentence, liveReportStart, type ReportBoxSegment } from './reportBoxes';
import type { ChatMessage } from '../types';

const ts = (s: number) => new Date(Date.UTC(2026, 10, 29, 10, 0, s)).toISOString();

function user(content: string, s: number, extra: Partial<ChatMessage> = {}): ChatMessage {
  return { role: 'user', content, source: 'user', timestamp: ts(s), ...extra };
}
function say(content: string, s: number, source = 'management'): ChatMessage {
  return { role: 'assistant', content, source, timestamp: ts(s) };
}
const REPLY: Record<string, string> = { codex: 'Price cards now two columns.', 'claude-code': 'Two layouts drafted.' };
function dispatchTurn(s: number, text: string, agents: string[]): ChatMessage[] {
  const calls = agents.map((a, n) => ({
    id: `d${s}-${n}`, type: 'function' as const,
    function: { name: 'agent_message', arguments: JSON.stringify({ action: 'send', agent: a, message: `task for ${a}` }) },
  }));
  return [
    { role: 'assistant', content: text, source: 'management', timestamp: ts(s), tool_calls: calls },
    ...agents.flatMap((a, n): ChatMessage[] => [
      { role: 'tool', content: `Dispatched to ${a}. Awaiting completion.`, tool_call_id: `d${s}-${n}`, source: 'management', timestamp: ts(s), _meta: { yield_turn: true } },
      marker(a, `${a === 'codex' ? 'Fix the pricing page in Safari' : 'Pricing comparison table'}\nmore`, s),
      workerRun(a, s, REPLY[a] ?? 'ok'),
    ]),
  ];
}
function marker(handle: string, brief: string, s: number, initiator = 'management_agent'): ChatMessage {
  return {
    role: 'system',
    content: `[Sub-agent] Message sent to ${handle}: "${brief}". Transcript: /t/${handle}.jsonl`,
    source: 'daemon',
    timestamp: ts(s),
    _meta: { dispatch_id: `s1:${handle}:${s}`, handle, initiator, ...(initiator === 'user_pinned' ? { suppress_wake: true } : {}) },
  };
}
function workerRun(handle: string, s: number, reply: string): ChatMessage {
  return {
    role: 'assistant', content: reply, source: 'sub_agent', sub_agent_handle: handle, timestamp: ts(s),
    sub_agent_tool_rows: [], sub_agent_stream: [{ kind: 'message', content: reply, timestamp: ts(s) }],
  };
}
function terminal(handle: string, s: number, kind = 'completed', extra: Record<string, unknown> = {}): ChatMessage {
  const content = kind === 'completed'
    ? `[Sub-agent] ${handle} completed. Summary: done. Transcript: /t/${handle}.jsonl.`
    : `[Sub-agent] ${handle} stopped with error: boom`;
  return {
    role: 'system', content, source: 'daemon', timestamp: ts(s),
    _meta: { event: 'sub_agent_terminal', kind, display_content: content, ...(kind === 'completed' ? { reply: 'done' } : {}), ...extra },
  };
}
function memoryTurn(s: number): ChatMessage[] {
  return [
    { role: 'system', content: '[MEMORY] This run is ending.', source: 'daemon', timestamp: ts(s), _kind: 'memory_record', _meta: { event: 'memory_record' } },
    { role: 'assistant', content: 'nothing to record', source: 'management', timestamp: ts(s), _kind: 'memory_record' },
  ];
}

const boxes = (items: DisplayItem[]) =>
  reportLayout(items).filter((s): s is ReportBoxSegment => s.kind === 'box').map((s) => s.box);

/** What a reader sees outside every box: user bubbles and the lead's messages. */
function outsideText(items: DisplayItem[]): string[] {
  const out: string[] = [];
  for (const seg of reportLayout(items)) {
    if (seg.kind !== 'item') continue;
    const it = items[seg.index];
    if (it.type === 'user_message') out.push(`U:${it.content}`);
    if (it.type === 'agent_message' && it.source === 'management' && it.content) out.push(`O:${it.content}`);
  }
  return out;
}

/** The owner's scene: two workers out, the user keeps talking, both report. */
const scene: ChatMessage[] = [
  user('Two things this week: fix Safari, do the table.', 0),
  ...dispatchTurn(1, 'Codex takes Safari, Claude Code the table.', ['codex', 'claude-code']),
  ...memoryTurn(2),
  user('Should the free plan be in the table?', 10),
  say('I would include it. Looking thin is a layout problem.', 11),
  ...memoryTurn(12),
  terminal('codex', 20),
  say('Codex has fixed the Safari layout. I compared the screenshots; mobile is untested.', 21),
  ...memoryTurn(22),
  terminal('claude-code', 30),
  say('Claude Code needs your pick: A by feature or B by use case. I lean A.', 31),
  ...memoryTurn(32),
  user('Leave mobile for now. Where is DSH?', 40),
  say('OK, no mobile test for now.', 41),
];

describe('report boxes — Orbital as the lead', () => {
  it('a turn the user triggered is a message; a turn a report triggered is a box, in arrival order', () => {
    const items = transformChatHistory(scene);
    const bs = boxes(items);
    expect(bs.map((b) => b.workers.map((w) => w.handle))).toEqual([['codex'], ['claude-code']]);
    expect(bs.map((b) => b.lead)).toEqual(['management', 'management']);
    // Labelled with the worker's task: its card's first line.
    expect(bs[0].workers[0].label).toBe('Fix the pricing page in Safari');
    expect(bs[1].workers[0].label).toBe('Pricing comparison table');
    expect(bs[0].firstSentence).toBe('Codex has fixed the Safari layout.');
    // Each box holds the lead's text for that turn.
    const inBox = (b: (typeof bs)[number]) => items.slice(b.start, b.end);
    expect(inBox(bs[0]).some((i) => i.type === 'agent_message' && i.content.startsWith('Codex has fixed'))).toBe(true);
    expect(inBox(bs[1]).some((i) => i.type === 'agent_message' && i.content.startsWith('Claude Code needs'))).toBe(true);
  });

  it('reading only the user and the normal lead messages is one continuous conversation', () => {
    expect(outsideText(transformChatHistory(scene))).toEqual([
      'U:Two things this week: fix Safari, do the table.',
      'O:Codex takes Safari, Claude Code the table.',
      'U:Should the free plan be in the table?',
      'O:I would include it. Looking thin is a layout problem.',
      'U:Leave mobile for now. Where is DSH?',
      'O:OK, no mobile test for now.',
    ]);
  });

  it('nothing is dropped or moved: the boxes partition the same flat list', () => {
    const items = transformChatHistory(scene);
    const seen: number[] = [];
    for (const seg of reportLayout(items)) {
      if (seg.kind === 'item') seen.push(seg.index);
      else for (let k = seg.box.markerIndex; k < seg.box.end; k++) seen.push(k);
    }
    expect(seen).toEqual(items.map((_, k) => k));
  });

  it('two reports read by one turn are one box with both workers', () => {
    const items = transformChatHistory([
      user('go', 0),
      ...dispatchTurn(1, 'Both out.', ['codex', 'claude-code']),
      terminal('codex', 20),
      terminal('claude-code', 21),
      say('Both are back. Codex fixed Safari; Claude Code drafted two tables.', 22),
    ]);
    const bs = boxes(items);
    expect(bs).toHaveLength(1);
    expect(bs[0].workers.map((w) => w.handle)).toEqual(['codex', 'claude-code']);
  });

  it('a report that lands while the user\'s own turn is still working stays part of that turn', () => {
    // Deferred mid-run, drained after an ordinary tool batch: the next call
    // answers the user — not a report-triggered turn.
    const items = transformChatHistory([
      user('go', 0),
      ...dispatchTurn(1, 'Codex is on it.', ['codex']),
      user('meanwhile, read notes.md', 10),
      { role: 'assistant', content: '', source: 'management', timestamp: ts(11), tool_calls: [{ id: 'r1', type: 'function', function: { name: 'read', arguments: '{"path":"notes.md"}' } }] },
      { role: 'tool', content: 'notes…', tool_call_id: 'r1', source: 'management', timestamp: ts(12) },
      terminal('codex', 13),
      say('notes.md lists three open items.', 14),
    ]);
    expect(boxes(items)).toEqual([]);
  });

  it('a report deferred past the user\'s turn wakes its own turn: a box', () => {
    const items = transformChatHistory([
      user('go', 0),
      ...dispatchTurn(1, 'Codex is on it.', ['codex']),
      user('write me a long essay', 10),
      say('Here is the essay…', 11),
      terminal('codex', 12),
      say('Codex is done with Safari.', 13),
    ]);
    expect(boxes(items).map((b) => b.workers[0].handle)).toEqual(['codex']);
  });

  it('a pinned dispatch never wakes the lead: no box', () => {
    const items = transformChatHistory([
      user('hi codex', 0, { target: 'codex' }),
      marker('codex', 'hi codex', 0, 'user_pinned'),
      workerRun('codex', 1, 'hello'),
      terminal('codex', 2, 'completed', { suppress_wake: true }),
    ]);
    expect(boxes(items)).toEqual([]);
  });

  it('a failed worker\'s line goes inside its box, above the lead\'s reaction', () => {
    const items = transformChatHistory([
      user('go', 0),
      ...dispatchTurn(1, 'Codex is on it.', ['codex']),
      terminal('codex', 20, 'error'),
      say('Codex crashed. I will retry once.', 21),
    ]);
    const [b] = boxes(items);
    expect(b.workers[0].outcome).toBe('error');
    expect(items[b.start].type).toBe('sub_agent_activity');
  });

  it('a report turn that dispatches new work keeps the new card inside the box', () => {
    const items = transformChatHistory([
      user('go', 0),
      ...dispatchTurn(1, 'Codex is on it.', ['codex']),
      terminal('codex', 20),
      ...dispatchTurn(21, 'Codex is done; Claude Code will now write the table.', ['claude-code']),
    ]);
    const [b] = boxes(items);
    const inside = items.slice(b.start, b.end);
    expect(inside.some((i) => i.type === 'dispatch_card' && i.handle === 'claude-code')).toBe(true);
  });

  it('old rows without the signal render as today', () => {
    const old: ChatMessage[] = [
      user('go', 0),
      // A dispatch result row from before yield_turn was recorded.
      { role: 'assistant', content: 'Codex is on it.', source: 'management', timestamp: ts(1), tool_calls: [{ id: 'o1', type: 'function', function: { name: 'agent_message', arguments: '{"action":"send","agent":"codex","message":"x"}' } }] },
      { role: 'tool', content: 'Message sent', tool_call_id: 'o1', source: 'management', timestamp: ts(1) },
      terminal('codex', 20),
      say('Codex finished.', 21),
      // And a completion row from before it carried any event.
      say('Anything else?', 30),
      { role: 'system', content: '[Sub-agent] codex completed. Summary: ok. Transcript: /t/c.jsonl.', source: 'daemon', timestamp: ts(31) },
      say('Codex finished again.', 32),
    ];
    const items = transformChatHistory(old);
    expect(boxes(items)).toEqual([]);
    expect(items.some((i) => i.type === 'report_start')).toBe(false);
  });
});

describe('report boxes — a pinned worker as the lead', () => {
  it('the daemon\'s worker_result turn is the trigger; the lead\'s reply is the box', () => {
    const items = transformChatHistory([
      user('Claude Code, get Codex to fix Safari and tell me', 0, { target: 'claude-code' }),
      marker('claude-code', 'Claude Code, get Codex to fix Safari and tell me', 0, 'user_pinned'),
      workerRun('claude-code', 1, 'I asked Codex; I will report back.'),
      terminal('claude-code', 2, 'completed', { suppress_wake: true }),
      marker('codex', 'Fix the pricing page in Safari', 3, 'worker:claude-code'),
      workerRun('codex', 4, 'Two columns now.'),
      terminal('codex', 20, 'completed', { suppress_wake: true }),
      { role: 'user', content: 'Your dispatched worker codex finished. Its reply is in the conversation above (labelled assistant).', source: 'daemon', target: 'claude-code', timestamp: ts(21), _kind: 'worker_result' },
      marker('claude-code', 'Your dispatched worker codex finished.', 21, 'user_pinned'),
      workerRun('claude-code', 22, 'Codex fixed it: the cards are two columns now.'),
      terminal('claude-code', 23, 'completed', { suppress_wake: true }),
      user('thanks', 30, { target: 'claude-code' }),
    ]);
    const bs = boxes(items);
    expect(bs).toHaveLength(1);
    expect(bs[0].lead).toBe('claude-code');
    expect(bs[0].workers).toEqual([{ handle: 'codex', label: 'Fix the pricing page in Safari', outcome: 'completed' }]);
    expect(bs[0].firstSentence).toBe('Codex fixed it: the cards are two columns now.');
    // Its first message (the turn that dispatched) is not in a box.
    const first = reportLayout(items).find((s) => s.kind === 'item' && items[s.index].type === 'agent_message'
      && (items[s.index] as { content: string }).content.startsWith('I asked Codex'));
    expect(first).toBeTruthy();
  });

  it('a pinned worker that has not dispatched anything has no boxes', () => {
    const items = transformChatHistory([
      user('hi', 0, { target: 'claude-code' }),
      marker('claude-code', 'hi', 0, 'user_pinned'),
      workerRun('claude-code', 1, 'hello'),
    ]);
    expect(boxes(items)).toEqual([]);
  });
});

describe('report boxes — fold rule', () => {
  const items = transformChatHistory(scene);
  const [first, second] = boxes(items);

  it('a box the user has not seen is open and unread', () => {
    const tail = transformChatHistory(scene.slice(0, scene.length - 2));
    const last = boxes(tail).at(-1)!;
    expect(reportBoxState(last, { checkedAt: null })).toEqual({ open: true, unread: true });
  });

  it('a box before the user\'s next message is folded', () => {
    expect(reportBoxState(first, { checkedAt: null })).toEqual({ open: false, unread: false });
    expect(reportBoxState(second, { checkedAt: null })).toEqual({ open: false, unread: false });
  });

  it('a box that was on screen when the session was last checked is folded', () => {
    const tail = transformChatHistory(scene.slice(0, scene.length - 2));
    const last = boxes(tail).at(-1)!;
    expect(reportBoxState(last, { checkedAt: ts(31) })).toEqual({ open: false, unread: false });
    expect(reportBoxState(last, { checkedAt: ts(25) })).toEqual({ open: true, unread: true });
  });

  it('a box ending with an open ask stays open until it is answered', () => {
    const withAsk = transformChatHistory([
      user('go', 0),
      ...dispatchTurn(1, 'Codex is on it.', ['codex']),
      terminal('codex', 20),
      say('Codex drafted two tables; pick one.', 21),
      { role: 'system', content: 'A or B?', source: 'daemon', timestamp: ts(22), _kind: 'ask_card', _meta: { event: 'ask_opened', ask_id: 'ask-1' } },
      user('unrelated question', 30),
    ]);
    const [b] = boxes(withAsk);
    expect(b.askIds).toEqual(['ask-1']);
    expect(reportBoxState(b, { checkedAt: ts(40), openAskIds: new Set(['ask-1']) }).open).toBe(true);
    expect(reportBoxState(b, { checkedAt: ts(40), openAskIds: new Set() }).open).toBe(false);
  });

  it('the user\'s own click wins', () => {
    expect(reportBoxState(first, { checkedAt: null, override: true }).open).toBe(true);
    const tail = transformChatHistory(scene.slice(0, scene.length - 2));
    const last = boxes(tail).at(-1)!;
    expect(reportBoxState(last, { checkedAt: null, override: false })).toEqual({ open: false, unread: true });
  });
});

describe('firstSentence', () => {
  it('takes the lead\'s own first sentence, without markdown or the status tag', () => {
    expect(firstSentence('[STATUS: checking] **Codex** has fixed it. Next I will check mobile.')).toBe('Codex has fixed it.');
    expect(firstSentence('Codex 已完成“修复定价页 Safari 错位”：\n\n- 原因：…')).toBe('Codex 已完成“修复定价页 Safari 错位”：');
    expect(firstSentence('建议放进去。来定价页的人多半先找免费版。')).toBe('建议放进去。');
    expect(firstSentence('')).toBe('');
  });
});


describe('liveReportStart — the box opens as the report lands', () => {
  const base = transformChatHistory([
    user('go', 0),
    ...dispatchTurn(1, 'Codex is on it.', ['codex']),
  ]);
  const at = ts(20);

  it('opens a box at the tail for a card Orbital started, when Orbital is idle', () => {
    const next = liveReportStart(base, 'codex', 'completed', { pinnedTarget: null, leadStreaming: false, timestamp: at });
    const last = next.at(-1)!;
    expect(last.type).toBe('report_start');
    expect(last.type === 'report_start' && [last.handle, last.lead, last.label]).toEqual(['codex', 'management', 'Fix the pricing page in Safari']);
    // Idempotent: the handler can run twice.
    expect(liveReportStart(next, 'codex', 'completed', { pinnedTarget: null, leadStreaming: false, timestamp: at })).toBe(next);
  });

  it('does nothing while the session is pinned to a worker, or while Orbital is mid-turn', () => {
    expect(liveReportStart(base, 'codex', 'completed', { pinnedTarget: 'claude-code', leadStreaming: false, timestamp: at })).toBe(base);
    expect(liveReportStart(base, 'codex', 'completed', { pinnedTarget: null, leadStreaming: true, timestamp: at })).toBe(base);
    const asked = [...base, { type: 'user_message' as const, content: 'and?', timestamp: ts(19) }];
    expect(liveReportStart(asked, 'codex', 'completed', { pinnedTarget: null, leadStreaming: false, timestamp: at })).toBe(asked);
  });

  it('a card the pinned lead dispatched opens a box led by that worker', () => {
    const pinned = transformChatHistory([
      user('get codex on it', 0, { target: 'claude-code' }),
      marker('claude-code', 'get codex on it', 0, 'user_pinned'),
      workerRun('claude-code', 1, 'Asked Codex.'),
      marker('codex', 'Fix the pricing page in Safari', 3, 'worker:claude-code'),
      workerRun('codex', 4, 'Two columns now.'),
    ]);
    const next = liveReportStart(pinned, 'codex', 'completed', { pinnedTarget: 'claude-code', leadStreaming: false, timestamp: at });
    const last = next.at(-1)!;
    expect(last.type === 'report_start' && last.lead).toBe('claude-code');
  });
});

describe('reportLayout — the lead answering right now', () => {
  it('keeps a box at the foot with nothing of the lead in it yet, only while the lead answers', () => {
    const items = transformChatHistory([
      user('go', 0),
      ...dispatchTurn(1, 'Codex is on it.', ['codex']),
      terminal('codex', 20),
    ]);
    expect(boxes(items)).toEqual([]);
    const kept = reportLayout(items, { keepEmptyTail: true }).filter((s) => s.kind === 'box');
    expect(kept).toHaveLength(1);
  });
});
