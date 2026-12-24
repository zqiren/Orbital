// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import SessionHeading from './SessionHeading';
import type { SessionListEntry } from '../types';

function entry(over: Partial<SessionListEntry>): SessionListEntry {
  return {
    session_id: 'proj_sess0001',
    status: 'idle',
    session_uuid: null,
    last_terminal_event: null,
    ...over,
  } as SessionListEntry;
}

// Spec 137 follow-up: the chat beside the project column starts with the
// session's name as a heading — same type as PageHeading, no bar, no line.
describe('SessionHeading', () => {
  it('a named chat: the name as a title-size (15px) heading, nothing above it', () => {
    const { container } = render(<SessionHeading session={entry({ name: '看看tutti的近况' })} />);
    const h1 = screen.getByRole('heading', { level: 1 });
    expect(h1.textContent).toBe('看看tutti的近况');
    // 1122 type scale: `text-title` is the 15px column/section heading step.
    expect(h1.className).toContain('text-title');
    expect(screen.queryByTestId('session-heading-eyebrow')).toBeNull();
    expect(container.innerHTML).not.toMatch(/border/);
  });

  it('an automation run: the automation name, with its kind small above', () => {
    render(<SessionHeading session={entry({ name: "[Triggered by schedule 'index-1027F' (every minute)]\n\nRead orbital/INDEX.md…", origin: 'chat', trigger_type: 'schedule' })} />);
    expect(screen.getByRole('heading', { level: 1 }).textContent).toBe('index-1027F');
    expect(screen.getByTestId('session-heading-eyebrow').textContent).toBe('Scheduled');
  });

  it('an imported native session names the agent it came from', () => {
    render(
      <SessionHeading
        session={entry({
          name: 'Fix the login bug',
          origin: 'imported',
          imported: { agent: 'codex', native_id: 'x', materialized: true, size_bytes: 1 },
        })}
      />,
    );
    expect(screen.getByRole('heading', { level: 1 }).textContent).toBe('Fix the login bug');
    expect(screen.getByTestId('session-heading-eyebrow').textContent).toBe('Imported · codex');
  });

  it('a queue session with no name of its own: the kind is the title', () => {
    render(<SessionHeading session={entry({ name: null, origin: 'queue' })} />);
    expect(screen.getByRole('heading', { level: 1 }).textContent).toBe('Queue task');
    expect(screen.queryByTestId('session-heading-eyebrow')).toBeNull();
  });

  it('a chat with no name yet never shows its raw id', () => {
    render(<SessionHeading session={entry({ name: '', origin: 'chat' })} />);
    expect(screen.getByTestId('session-heading-title').textContent).toBe('New session');
  });

  it('no session yet: "New session"', () => {
    render(<SessionHeading session={undefined} />);
    expect(screen.getByRole('heading', { level: 1 }).textContent).toBe('New session');
  });
});

describe('SessionHeading — "project › session" (2026-12-24)', () => {
  it('the project part opens the project; the title follows it', () => {
    const onOpen = vi.fn();
    render(<SessionHeading session={undefined} pendingName="Fix the map" project={{ name: 'Trail Notes', onOpen }} />);
    const crumb = screen.getByTestId('session-heading-project');
    expect(crumb.textContent).toBe('Trail Notes');
    expect(crumb.compareDocumentPosition(screen.getByTestId('session-heading-title')) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    fireEvent.click(crumb);
    expect(onOpen).toHaveBeenCalledTimes(1);
  });

  it('a session with no project shows only its title', () => {
    render(<SessionHeading session={undefined} pendingName="Fix the map" />);
    expect(screen.queryByTestId('session-heading-project')).toBeNull();
    expect(screen.getByTestId('session-heading').textContent).toBe('Fix the map');
  });
});
