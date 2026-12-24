// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later
import { describe, expect, it } from 'vitest';
import { parseSessionRead, parseSessionSearch, sessionToolCall } from './sessionTools';
import { transformChatHistory, type DisplayItem } from './chatTransform';
import type { ChatMessage } from '../types';

describe('sessionToolCall', () => {
  it.each([
    'mcp__orbital__list_sessions',          // Claude Code
    'orbital.list_sessions',                // Codex
    'orbital-list_sessions',                // GitHub Copilot CLI
    'orbital/list_sessions',
    'orbital: list_sessions',
    'orbital__list_sessions',
    'list_sessions',                        // Orbital's own agent
    'list_sessions (orbital MCP Server)',
  ])('%s is a conversation search', (name) => {
    expect(sessionToolCall(name, { grep: ' gift ' })).toEqual({ kind: 'list', term: 'gift' });
  });

  it('reads the conversation a read_session opened', () => {
    expect(sessionToolCall('mcp__orbital__read_session', { session_uuid: 'x_1', limit: 20 }))
      .toEqual({ kind: 'read', uuid: 'x_1' });
    expect(sessionToolCall('orbital.read_session', undefined)).toEqual({ kind: 'read' });
    expect(sessionToolCall('read_session', { session_uuid: 'x_1', project_id: 'p2' }))
      .toEqual({ kind: 'read', uuid: 'x_1', project_id: 'p2' });
  });

  it('finds the arguments inside an ACP agent\'s envelope', () => {
    expect(sessionToolCall('orbital-list_sessions', { toolName: 'list_sessions', args: { grep: 'gift' } }))
      .toEqual({ kind: 'list', term: 'gift' });
    expect(sessionToolCall('orbital-read_session', { arguments: '{"session_uuid":"x_1"}' }))
      .toEqual({ kind: 'read', uuid: 'x_1' });
  });

  it.each([
    'mcp__notion__list_sessions', 'acme.list_sessions', 'orbital/list_sessions.py', 'list_sessions_v2',
    'mcp__orbital__dispatch', 'ToolSearch', 'Read orbital/list_sessions',
  ])('%s is not', (name) => {
    expect(sessionToolCall(name, { grep: 'x' })).toBeUndefined();
  });
});

const ROW = { session_id: 's1', session_uuid: 'x_1', name: 'Add gift wrapping', origin: 'chat', status: 'idle', last_activity_at: '2026-12-19T10:00:00Z' };

describe('parseSessionSearch', () => {
  it('a search, a plain listing and an empty search', () => {
    expect(parseSessionSearch(JSON.stringify({ sessions: [{ ...ROW, match_count: 2, snippets: [] }], matched: 7, returned: 1 })))
      .toEqual({ total: 7, sessions: [{ session_id: 's1', name: 'Add gift wrapping', last_activity_at: ROW.last_activity_at }] });
    expect(parseSessionSearch(JSON.stringify({ sessions: [{ ...ROW, name: null, first_message: 'wrap it' }], total_available: 1, returned: 1 }))!
      .sessions[0].name).toBe('wrap it');
    expect(parseSessionSearch('{"sessions":[],"matched":0,"searched":4,"note":"…"}')).toEqual({ total: 0, sessions: [] });
  });

  it('the MCP envelope an ACP agent may hand on', () => {
    const text = JSON.stringify({ sessions: [ROW], total_available: 1 });
    expect(parseSessionSearch(JSON.stringify({ content: [{ type: 'text', text }] }))!.total).toBe(1);
  });

  it('a match of any project says whose it is; so does a read', () => {
    const whose = { project: 'Trail Notes', project_id: 'p2', agent: 'codex' };
    expect(parseSessionSearch(JSON.stringify({ sessions: [{ ...ROW, ...whose }], matched: 1 }))!.sessions[0])
      .toEqual({ session_id: 's1', name: 'Add gift wrapping', last_activity_at: ROW.last_activity_at, ...whose });
    const read = JSON.stringify({ session_uuid: 'x_1', session_id: 's1', name: 'Add gift wrapping', ...whose, messages: [] });
    expect(parseSessionRead(read)).toEqual({ session_id: 's1', name: 'Add gift wrapping', last_activity_at: null, ...whose });
    expect(parseSessionRead(JSON.stringify({ content: [{ type: 'text', text: read }] }))!.project_id).toBe('p2');
    // Results from before the search covered every project.
    expect(parseSessionRead('{"session_uuid":"x_1","messages":[],"total_matches":0}')).toBeNull();
    expect(parseSessionRead('Error: session is not available')).toBeNull();
  });

  it.each([null, '', 'Error: grep must be a non-empty string', '<persisted-output>\nOut',
    '{"sessions":[{"session_id":"s1","session_uuid":"x_1","na', '{"sessions":[]}', '[]'])('%s says nothing', (content) => {
    expect(parseSessionSearch(content)).toBeNull();
  });
});

describe('session tools in the history transform', () => {
  const rowsOf = (items: DisplayItem[]) => items.flatMap((i) => (i.type === 'agent_run' ? i.items : []));

  it('a pinned worker\'s call carries what it asked for', () => {
    const items = transformChatHistory([
      { role: 'assistant', source: 'sub_agent', sub_agent_handle: 'codex', content: 'done', timestamp: '2026-12-24T10:00:00Z',
        sub_agent_stream: [{ kind: 'tool', name: 'orbital.list_sessions', timestamp: '2026-12-24T10:00:00Z', duration_seconds: 1,
          tool_call_id: 'c1', arguments: { grep: 'gift' }, result_preview: '{"sessions":[],"matched":0}' }] } as unknown as ChatMessage,
    ]);
    expect(rowsOf(items)[0]).toMatchObject({ session_tool: { kind: 'list', term: 'gift' }, result_status: 'received' });
  });

  it('so does Orbital\'s own', () => {
    const items = transformChatHistory([
      { role: 'assistant', source: 'management', content: null, timestamp: '2026-12-24T10:00:00Z',
        tool_calls: [{ id: 'c1', type: 'function', function: { name: 'read_session', arguments: '{"session_uuid":"x_1"}' } }] },
    ] as unknown as ChatMessage[]);
    expect(rowsOf(items)[0]).toMatchObject({ session_tool: { kind: 'read', uuid: 'x_1' } });
  });
});
