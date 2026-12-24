// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 228 step 1 — which drawn item is which reply (`reply_at`). The session
 * list names the newest reply by its row's timestamp; the chat can clear a
 * mark by reading only if exactly one item carries that same time.
 */
import { describe, expect, it } from 'vitest';
import { isReplyRow, transformChatHistory, type DisplayItem } from './chatTransform';
import type { ChatMessage } from '../types';
import fixtures from './replyRowFixtures.json';

const at = (n: number) => `2026-12-24T08:00:${String(n).padStart(2, '0')}.123456+00:00`;
type Row = Partial<ChatMessage> & Record<string, unknown>;
const run = (rows: Row[]) => transformChatHistory(rows as unknown as ChatMessage[]);
const user = (n: number, content = 'go', target?: string): Row =>
  ({ role: 'user', source: 'user', content, timestamp: at(n), ...(target ? { target } : {}) });
const say = (n: number, content: string, over: Row = {}): Row =>
  ({ role: 'assistant', source: 'management', content, timestamp: at(n), ...over });
const call = (id: string, name: string, args: object = {}) =>
  ({ id, type: 'function' as const, function: { name, arguments: JSON.stringify(args) } });
const result = (n: number, id: string): Row =>
  ({ role: 'tool', source: 'management', tool_call_id: id, content: 'ok', timestamp: at(n) });
const sent = (n: number, handle: string, id: string, initiator: string): Row => ({
  role: 'system', source: 'daemon', timestamp: at(n),
  content: `[Sub-agent] Message sent to ${handle}: "do ${id}". Transcript: /t/${id}`,
  _meta: { dispatch_id: id, handle, initiator, ...(initiator === 'management_agent' ? {} : { suppress_wake: true }) },
});
/** The run the /chat endpoint puts after a marker: its times are the send's. */
const joined = (n: number, handle: string, content: string, over: Row = {}): Row => ({
  role: 'assistant', source: 'sub_agent', sub_agent_handle: handle, content, timestamp: at(n),
  sub_agent_tool_rows: [], sub_agent_duration: 3, ...over,
});
const ended = (n: number, handle: string, reply: string, kind = 'completed'): Row => ({
  role: 'system', source: 'daemon', timestamp: at(n),
  content: `[Sub-agent] ${handle} completed. Summary: ${reply}`,
  _meta: { event: 'sub_agent_terminal', kind, handle, reply, display_content: `[Sub-agent] ${handle} completed. Summary: ${reply}` },
});
const stamped = (items: DisplayItem[]) =>
  items.filter((i) => i.reply_at).map((i) => [i.type, 'content' in i ? i.content : '', i.reply_at]);

describe('isReplyRow, the twin of the daemon\'s is_reply_row', () => {
  it.each(fixtures)('$name', ({ row, reply }) => {
    expect(isReplyRow(row as unknown as ChatMessage)).toBe(reply);
  });
  it('a run the chat endpoint adds is not a row of the file', () => {
    expect(isReplyRow(joined(1, 'codex', 'x') as unknown as ChatMessage)).toBe(false);
  });
});

describe('reply_at on the drawn item', () => {
  it('the agent\'s final text, not its steps', () => {
    const items = run([
      user(1),
      say(2, 'Looking.', { tool_calls: [call('c1', 'read')] }), result(3, 'c1'),
      say(4, 'Done.'),
    ]);
    expect(stamped(items)).toEqual([['agent_message', 'Done.', at(4)]]);
  });

  it('a final reply that is only a status is its capsule', () => {
    const items = run([user(1), say(2, '[STATUS: checked]', { reasoning_content: 'hm' })]);
    expect(stamped(items)).toEqual([['agent_run', '', at(2)]]);
  });

  it.each([
    ['an LLM error', { role: 'system', source: 'management', content: 'LLM error after 3 retries: 404. Stopping.' }],
    ['a stop', { role: 'system', source: 'management', content: '[cancelled by user]' }],
    ['a failed start', { role: 'system', source: 'daemon', content: '[The agent could not be started for this message — no key]', _meta: { event: 'start_failed' } }],
    ['a worker\'s failed start', { role: 'system', source: 'daemon', content: '[Sub-agent] codex could not start: gone', _meta: { event: 'sub_agent_dispatch_failed', handle: 'codex' } }],
  ])('%s is the line it draws', (_name, row) => {
    const items = run([user(1), { ...row, timestamp: at(2) } as Row]);
    expect(stamped(items)).toEqual([['sub_agent_activity', '', at(2)]]);
  });

  it('a job group\'s result is its line; a check-in is no reply', () => {
    const job = (n: number, event: string): Row => ({
      role: 'system', source: 'daemon', content: event, timestamp: at(n),
      _meta: { event, display_content: event, job_group: { group_id: 'g', jobs: [] } },
    });
    expect(stamped(run([user(1), job(2, 'job_checkin'), job(3, 'job_terminal')])))
      .toEqual([['fanout_summary', 'job_terminal', at(3)]]);
  });

  it('a pinned worker\'s dropped end row is on the bubble drawn from its transcript', () => {
    const items = run([
      user(1, 'go', 'claude-code'), sent(2, 'claude-code', 'd1', 'user_pinned'),
      joined(2, 'claude-code', 'The answer.', {
        sub_agent_stream: [
          { kind: 'message', content: 'First I look.', timestamp: at(3) },
          { kind: 'tool', name: 'Read', duration_seconds: 1, timestamp: at(4) },
          { kind: 'message', content: 'The answer.', timestamp: at(5) },
        ],
      }),
      ended(9, 'claude-code', 'The answer.'),
    ]);
    expect(stamped(items)).toEqual([['agent_message', 'The answer.', at(9)]]);
  });

  it('a pinned worker that wrote no text: its run row', () => {
    const items = run([
      user(1, 'go', 'codex'), sent(2, 'codex', 'd1', 'user_pinned'),
      joined(2, 'codex', '', { sub_agent_tool_rows: [{ name: 'Edit', duration_seconds: 1, timestamp: at(3) }] }),
      ended(9, 'codex', '(no output)'),
    ]);
    expect(stamped(items)).toEqual([['agent_run', '', at(9)]]);
  });

  it('a worker reply that draws its own bubble', () => {
    expect(stamped(run([user(1, 'go', 'codex'), ended(3, 'codex', 'Hi.')])))
      .toEqual([['agent_message', 'Hi.', at(3)]]);
  });

  it('a worker\'s own later turn never moves the earlier bubble\'s time', () => {
    const items = run([
      user(1, 'go', 'codex'), ended(3, 'codex', 'One.'), ended(6, 'codex', 'Two.', 'continued'),
    ]);
    expect(stamped(items)).toEqual([['agent_message', 'One.', at(3)], ['agent_message', 'Two.', at(6)]]);
  });

  it('"Task completed" is on the bubble of the call it follows: text, or the summary', () => {
    const signal = (n: number): Row =>
      ({ role: 'system', source: 'queue_signal', content: 'Task completed.', timestamp: at(n) });
    expect(stamped(run([
      user(1), say(2, 'All set.', { tool_calls: [call('m', 'mark_task_complete', { summary: 's' })] }),
      result(3, 'm'), signal(4),
    ]))).toEqual([['agent_message', 'All set.', at(4)]]);
    expect(stamped(run([
      user(1), say(2, '', { tool_calls: [call('m', 'mark_task_complete', { summary: 'Did it.' })] }),
      result(3, 'm'), signal(4),
    ]))).toEqual([['agent_message', 'Did it.', at(4)]]);
  });

  it('a row that draws nothing stamps nothing and leaves its neighbours alone', () => {
    const items = run([
      user(1), say(2, 'Earlier.'), user(3),
      say(4, '', { tool_calls: [call('m', 'mark_task_blocked', { reason: 'x' })] }), result(5, 'm'),
      { role: 'system', source: 'queue_signal', content: 'Task blocked: x', timestamp: at(6) },
      { role: 'system', source: 'daemon', content: '[Sub-agent] codex needs input (question): A?', timestamp: at(7),
        _meta: { event: 'interaction_required', answerer: 'user', handle: 'codex' } },
      { role: 'system', source: 'management', content: 'Maximum iteration limit reached.', timestamp: at(8) },
    ]);
    expect(stamped(items)).toEqual([['agent_message', 'Earlier.', at(2)]]);
  });

  it('the record turn moves nothing', () => {
    const items = run([
      user(1), say(2, 'Done.'),
      { role: 'system', source: 'daemon', content: '[MEMORY]', _kind: 'memory_record', timestamp: at(3) },
      say(4, 'nothing to record', { _kind: 'memory_record' }),
    ]);
    expect(stamped(items)).toEqual([['agent_message', 'Done.', at(2)]]);
  });
});

describe('interleaved workers', () => {
  it('two pinned workers: each end row stamps its own worker\'s bubble', () => {
    const items = run([
      user(1, 'go', 'claude-code'),
      sent(2, 'claude-code', 'a', 'user_pinned'), joined(2, 'claude-code', 'From Claude.'),
      sent(3, 'codex', 'b', 'user_pinned'), joined(3, 'codex', 'From Codex.'),
      ended(8, 'claude-code', 'From Claude.'),
      ended(9, 'codex', 'From Codex.'),
    ]);
    expect(stamped(items)).toEqual([
      ['agent_message', 'From Claude.', at(8)], ['agent_message', 'From Codex.', at(9)],
    ]);
  });

  it('a card\'s reply goes beneath it while another worker\'s items follow', () => {
    const items = run([
      user(1),
      sent(2, 'claude-code', 'a', 'management_agent'), joined(2, 'claude-code', 'A says.'),
      sent(3, 'codex', 'b', 'management_agent'), joined(3, 'codex', 'B says.'),
      ended(8, 'claude-code', 'A says.'),
      ended(9, 'codex', 'B says.'),
    ]);
    expect(items.map((i) => i.type)).toEqual([
      'user_message', 'dispatch_card', 'agent_message', 'dispatch_card', 'agent_message',
    ]);
    expect(stamped(items)).toEqual([
      ['agent_message', 'A says.', at(8)], ['agent_message', 'B says.', at(9)],
    ]);
  });

  it('a card with no bubble of its own is the card; an error is its line', () => {
    const folded = run([
      user(1, 'go', 'claude-code'),
      sent(2, 'codex', 'a', 'worker:claude-code'), joined(2, 'codex', 'B says.'),
      sent(3, 'pi', 'b', 'management_agent'),
      ended(8, 'codex', 'B says.'),
    ]);
    expect(stamped(folded)).toEqual([['dispatch_card', '', at(8)]]);
    const failed = run([
      user(1), sent(2, 'codex', 'a', 'management_agent'),
      { role: 'system', source: 'daemon', timestamp: at(5), content: '[Sub-agent] codex stopped with error: boom',
        _meta: { event: 'sub_agent_terminal', kind: 'error', handle: 'codex' } },
    ]);
    expect(stamped(failed)).toEqual([['sub_agent_activity', '', at(5)]]);
  });
});

it('the time is the same after older rows are added above', () => {
  const page = [user(5), say(6, 'New.')];
  const older = [user(1), say(2, 'Old.')];
  expect(stamped(run([...older, ...page]))).toEqual([
    ['agent_message', 'Old.', at(2)], ...stamped(run(page)),
  ]);
});
