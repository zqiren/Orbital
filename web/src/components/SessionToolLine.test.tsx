// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later
import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import SessionToolLine, { SessionLookupContext } from './SessionToolLine';
import type { SessionListEntry } from '../types';

afterEach(cleanup);

const entry = (id: string, name: string, pinned: string | null) =>
  ({ session_id: id, session_uuid: `x_${id}`, status: 'idle', name, pinned_target: pinned, last_terminal_event: null }) as SessionListEntry;
const SESSIONS = [entry('s1', 'Add gift wrapping', 'codex'), entry('s2', 'Shorten the email', null)];
const row = (over: object) => ({
  type: 'tool_call_row' as const, tool_name: 'mcp__orbital__list_sessions', target_description: '', tool_call_id: 'c',
  category: 'tool_use' as const, timestamp: '2026-12-24T10:00:00Z', result_content: null, result_status: 'received' as const, ...over,
});
const show = (over: object, live = false, open: ((id: string) => void) | undefined = vi.fn()) => {
  render(
    <SessionLookupContext.Provider value={{ sessions: SESSIONS, open }}>
      <SessionToolLine row={row(over)} live={live} />
    </SessionLookupContext.Provider>,
  );
  return open;
};
const FOUND = JSON.stringify({ matched: 3, sessions: [
  { session_id: 's1', name: 'Add gift wrapping', last_activity_at: '2026-12-19T10:00:00Z' },
  { session_id: 'gone', name: 'Deleted since', last_activity_at: null },
] });

describe('SessionToolLine', () => {
  it('a search: the term, how many, and the matches behind a click', () => {
    const open = show({ session_tool: { kind: 'list', term: 'gift' }, result_content: FOUND });
    const line = screen.getByTestId('session-tool-list');
    expect(line.textContent).toBe('Searched conversationsgift3 found');
    fireEvent.click(screen.getByRole('button'));
    const rows = screen.getByTestId('session-tool-matches').querySelectorAll('button');
    expect(rows).toHaveLength(2);
    expect(rows[0].querySelector('[data-agent="codex"]')).not.toBeNull();
    expect(rows[0].textContent).toMatch(/^Add gift wrapping.*19/);
    fireEvent.click(rows[0]);
    expect(open).toHaveBeenCalledWith('s1');
    // A conversation that is gone has nowhere to open.
    expect((rows[1] as HTMLButtonElement).disabled).toBe(true);
  });

  it.each([
    ['nothing found', '{"sessions":[],"matched":0}', 'Searched conversationsgift0 found'],
    ['an older transcript\'s cut result', FOUND.slice(0, 60), 'Searched conversationsgift'],
    ['an error', 'Error: unable to list sessions', 'Searched conversationsgift'],
  ])('%s: the line alone, nothing to open', (_n, result_content, text) => {
    show({ session_tool: { kind: 'list', term: 'gift' }, result_content });
    expect(screen.getByTestId('session-tool-list').textContent).toBe(text);
    expect(screen.queryByRole('button')).toBeNull();
  });

  it('reads as going on only while the turn is', () => {
    const pending = { session_tool: { kind: 'list' }, result_status: 'pending' };
    show(pending, true);
    expect(screen.getByTestId('session-tool-list').textContent).toBe('Searching conversations');
    cleanup();
    show(pending, false);
    expect(screen.getByTestId('session-tool-list').textContent).toBe('Searched conversations');
  });

  it('a read names the conversation and opens it', () => {
    const open = show({ session_tool: { kind: 'read', uuid: 'x_s2' } });
    expect(screen.getByTestId('session-tool-read').textContent).toBe('ReadShorten the email');
    expect(document.querySelector('[data-agent="management"], [data-agent="orbital"]')).not.toBeNull();
    fireEvent.click(screen.getByTestId('session-tool-open'));
    expect(open).toHaveBeenCalledWith('s2');
  });

  it('a read of an unknown conversation says only that', () => {
    show({ session_tool: { kind: 'read', uuid: 'nope' } });
    expect(screen.getByTestId('session-tool-read').textContent).toBe('Read a conversation');
    expect(screen.queryByRole('button')).toBeNull();
  });
});
