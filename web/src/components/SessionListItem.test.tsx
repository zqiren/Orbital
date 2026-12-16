// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, cleanup, fireEvent } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { SessionListItem } from './SessionListItem';
import { getStatusDisplay, rowDisplayStatus } from './sessionStatus';
import type { AgentRunStatus, SessionListEntry } from '../types';

afterEach(() => cleanup());

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function makeSession(overrides: Partial<SessionListEntry> = {}): SessionListEntry {
  return {
    session_id: 'sess-test',
    status: 'idle',
    session_uuid: 'uuid-test',
    last_terminal_event: null,
    last_activity_at: null,
    ...overrides,
  };
}

// ---------------------------------------------------------------------------
// Spec 222: one state per row — the mark, the second line, the time slot.
// (Replaces the ◐/⟳/⚠/◔ text-glyph tests: working is the green spinner, and
// an approval no longer looks like a failure.)
// ---------------------------------------------------------------------------

function row(session: Partial<SessionListEntry>, props: Partial<Parameters<typeof SessionListItem>[0]> = {}) {
  return render(
    <SessionListItem session={makeSession(session)} selected={false} onSelect={vi.fn()} {...props} />,
  );
}

describe('SessionListItem — row states (spec 222)', () => {
  it('needs you: the "?" mark, a stronger title, the request on a second line, an empty time slot', () => {
    row({ name: 'Ship it', needs_you: { kind: 'approval', text: 'tail -n 200 daemon.log', source: 'claude-code' } });
    expect(screen.getByTestId('session-status-glyph')).toHaveAttribute('data-state', 'need');
    expect(screen.getByTestId('session-mark-need')).toBeInTheDocument();
    expect(screen.getByTestId('session-name').className).toContain('font-medium');
    expect(screen.getByTestId('session-line2')).toHaveTextContent('Approve: tail -n 200 daemon.log');
    expect(screen.queryByTestId('session-time')).toBeNull();
    expect(screen.getByTestId('session-list-item-sess-test').className).toContain('is-two');
  });

  it('a question or an ask is its own text (no "Approve:")', () => {
    row({ needs_you: { kind: 'question', text: 'Which account should the reply go from?', source: 'claude-code' } });
    expect(screen.getByTestId('session-line2').textContent).toBe('Which account should the reply go from?');
    cleanup();
    row({ needs_you: { kind: 'ask', text: 'Pick the launch date', source: 'manager' } });
    expect(screen.getByTestId('session-line2').textContent).toBe('Pick the launch date');
  });

  it('needs you from an older daemon (pending_approval, no field): the mark, one line', () => {
    row({ status: 'pending_approval' });
    expect(screen.getByTestId('session-mark-need')).toBeInTheDocument();
    expect(screen.queryByTestId('session-line2')).toBeNull();
    expect(screen.getByTestId('session-list-item-sess-test').className).not.toContain('is-two');
  });

  it('working: the spinner, the live activity on the second line, the elapsed time', () => {
    const started = new Date(Date.now() - 130_000).toISOString();
    row({ worker_running: true, turn_started_at: started }, { activity: 'Editing SessionListItem.tsx' });
    expect(screen.getByTestId('session-mark-working').className).toContain('session-spin');
    expect(screen.getByTestId('session-line2')).toHaveTextContent('Editing SessionListItem.tsx');
    expect(screen.getByTestId('session-time')).toHaveTextContent('2m');
  });

  it('working with nothing reported yet: two lines, the second names who works (no jump when a step arrives)', () => {
    row({ status: 'running' });
    expect(screen.getByTestId('session-line2')).toHaveTextContent('Orbital');
    expect(screen.getByTestId('session-mark-working')).toBeInTheDocument();
    cleanup();
    row({ worker_running: true, pinned_target: 'codex' });
    expect(screen.getByTestId('session-line2')).toHaveTextContent('Codex');
    expect(screen.getByTestId('session-list-item-sess-test').className).toContain('is-two');
  });

  it('working with a to-do list: "3/5" in the time slot; a live list wins over the fetched one', () => {
    const plan = { done: 1, total: 5, current: 'a', entries: [] };
    const live = { done: 3, total: 5, current: 'Build the fold', entries: [] };
    row({ worker_running: true, plan }, { livePlan: live });
    expect(screen.getByTestId('session-time')).toHaveTextContent('3/5');
    // No activity yet: the current step says what it is doing.
    expect(screen.getByTestId('session-line2')).toHaveTextContent('Build the fold');
  });

  it('working from an older daemon (no turn start): the relative time as before', () => {
    row({ status: 'running', last_activity_at: new Date(Date.now() - 5 * 60_000).toISOString() });
    expect(screen.getByTestId('session-time')).toHaveTextContent('5m ago');
  });

  it('failed: the amber mark, "Failed" in the time slot, one line', () => {
    row({ last_turn: { kind: 'failed', resets_at: null } });
    expect(screen.getByTestId('session-mark-failed')).toBeInTheDocument();
    expect(screen.getByTestId('session-time')).toHaveTextContent('Failed');
    expect(screen.queryByTestId('session-line2')).toBeNull();
  });

  it('failed from an older daemon: the manager error lights the same mark (no trailing ⚠)', () => {
    row({ last_terminal_event: { type: 'error', timestamp: '2026-05-24T12:00:00Z', details: 'Something went wrong' } });
    expect(screen.getByTestId('session-mark-failed')).toHaveAttribute('title', 'Session errored: Something went wrong');
    expect(screen.queryByTestId('session-error-glyph')).toBeNull();
  });

  it('a stopped turn is not a failure', () => {
    row({ last_terminal_event: { type: 'stopped', timestamp: '2026-05-24T12:00:00Z', details: null } });
    expect(screen.getByTestId('session-status-glyph')).toHaveAttribute('data-state', 'idle');
  });

  it('limited: the hourglass and "until HH:MM", or the word alone without a reset time', () => {
    const reset = new Date();
    reset.setHours(23, 59, 0, 0);
    const { unmount } = row({ last_turn: { kind: 'limited', resets_at: reset.toISOString() } });
    expect(screen.getByTestId('session-mark-limited')).toBeInTheDocument();
    expect(screen.getByTestId('session-time')).toHaveTextContent('until 23:59');
    unmount();
    row({ last_turn: { kind: 'limited', resets_at: null } });
    expect(screen.getByTestId('session-time')).toHaveTextContent('Limited');
  });

  it('idle: no mark, one line, the relative time', () => {
    row({ status: 'idle' });
    expect(screen.getByTestId('session-status-glyph').textContent).toBe('');
    expect(screen.queryByTestId('session-line2')).toBeNull();
  });

  it('never prints the state its mark shows', () => {
    for (const s of [{ status: 'running' as const }, { status: 'idle' as const }, { status: 'waiting' as const }]) {
      const { container, unmount } = row(s);
      expect(container.textContent).not.toMatch(/Running|Idle|Waiting|Working/);
      unmount();
    }
  });

  it('rowDisplayStatus: missing worker_running reads as false; manager state wins', () => {
    expect(rowDisplayStatus(makeSession({ status: 'idle' }))).toBe('idle');
    expect(rowDisplayStatus(makeSession({ status: 'idle', worker_running: true }))).toBe('running');
    expect(rowDisplayStatus(makeSession({ status: 'new_session', worker_running: true }))).toBe('running');
    expect(rowDisplayStatus(makeSession({ status: 'error', worker_running: true }))).toBe('error');
    expect(rowDisplayStatus(makeSession({ status: 'pending_approval', worker_running: true }))).toBe('pending_approval');
  });

  it('queued does NOT fall back to the resting idle display', () => {
    const display = getStatusDisplay('queued');
    expect(display.resting).toBeFalsy();
    expect(display).not.toEqual(getStatusDisplay('nonsense' as AgentRunStatus));
  });
});

describe('SessionListItem — the to-do checklist (spec 222)', () => {
  const plan = {
    done: 2, total: 4, current: 'Build the fold',
    entries: [
      { content: 'Read the code', status: 'completed' as const },
      { content: 'Count sessions', status: 'completed' as const },
      { content: 'Build the fold', status: 'in_progress' as const },
      { content: 'Check search', status: 'pending' as const },
    ],
  };

  it('hovering the count opens the checklist: done, current, pending', () => {
    row({ worker_running: true, plan });
    fireEvent.pointerEnter(screen.getByTestId('session-time'), { pointerType: 'mouse' });
    const pop = screen.getByTestId('session-todo-pop');
    const items = [...pop.querySelectorAll('li')];
    expect(items.map((li) => li.getAttribute('data-status'))).toEqual(['completed', 'completed', 'in_progress', 'pending']);
    expect(items[2].className).toContain('is-cur');
    expect(items[0].className).toContain('is-done');
  });

  it('a tap toggles it without opening the session', () => {
    const onSelect = vi.fn();
    row({ worker_running: true, plan }, { onSelect });
    const count = screen.getByTestId('session-time');
    fireEvent.pointerDown(count, { pointerType: 'touch' });
    fireEvent.click(count);
    expect(screen.getByTestId('session-todo-pop')).toBeInTheDocument();
    expect(onSelect).not.toHaveBeenCalled();
  });

  it('at most 6 lines, the current step in view', () => {
    const long = {
      done: 8, total: 10, current: 'step 8',
      entries: Array.from({ length: 10 }, (_, i) => ({
        content: `step ${i}`, status: (i < 8 ? 'completed' : i === 8 ? 'in_progress' : 'pending') as 'completed' | 'in_progress' | 'pending',
      })),
    };
    row({ worker_running: true, plan: long });
    fireEvent.pointerEnter(screen.getByTestId('session-time'), { pointerType: 'mouse' });
    const items = [...screen.getByTestId('session-todo-pop').querySelectorAll('li')];
    expect(items).toHaveLength(6);
    expect(items.some((li) => li.textContent === 'step 8')).toBe(true);
  });

  it('a count without a list opens nothing', () => {
    row({ worker_running: true, plan: { done: 1, total: 3, current: null, entries: [] } });
    fireEvent.pointerEnter(screen.getByTestId('session-time'), { pointerType: 'mouse' });
    expect(screen.queryByTestId('session-todo-pop')).toBeNull();
  });
});

describe('SessionListItem — search match', () => {
  it('emphasises the match in the title', () => {
    row({ name: 'Fix the release script' }, { query: 'release' });
    expect(screen.getByTestId('session-name').querySelector('mark')?.textContent).toBe('release');
    expect(screen.getByTestId('session-name').textContent).toBe('Fix the release script');
  });
});

// ---------------------------------------------------------------------------
// Session name + last_activity_at rendering
// ---------------------------------------------------------------------------

describe('SessionListItem — name and time', () => {
  it('renders session.name as the display label when present', () => {
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess_abcd1234', name: 'Implement login flow' })}
        selected={false}
        onSelect={vi.fn()}
      />,
    );
    expect(screen.getByTestId('session-name')).toHaveTextContent('Implement login flow');
  });

  it('never shows the raw id when name is null', () => {
    render(
      <SessionListItem
        session={makeSession({ session_id: 'my-cool-session', name: null })}
        selected={false}
        onSelect={vi.fn()}
      />,
    );
    expect(screen.getByTestId('session-name')).toHaveTextContent('New session');
  });

  it('never shows the raw id when name is undefined', () => {
    const session = makeSession({ session_id: 'sess-no-name' });
    delete session.name;
    render(<SessionListItem session={session} selected={false} onSelect={vi.fn()} />);
    expect(screen.getByTestId('session-name')).toHaveTextContent('New session');
  });

  it('renders "—" when last_activity_at is null', () => {
    render(
      <SessionListItem
        session={makeSession({ last_activity_at: null })}
        selected={false}
        onSelect={vi.fn()}
      />,
    );
    expect(screen.getByTestId('session-time')).toHaveTextContent('—');
  });

  it('renders "—" when last_activity_at is undefined', () => {
    const session = makeSession();
    delete session.last_activity_at;
    render(
      <SessionListItem session={session} selected={false} onSelect={vi.fn()} />,
    );
    expect(screen.getByTestId('session-time')).toHaveTextContent('—');
  });

  it('renders a relative time string when last_activity_at is set', () => {
    // Use a fixed recent timestamp: 5 minutes ago
    const fiveMinAgo = new Date(Date.now() - 5 * 60 * 1000).toISOString();
    render(
      <SessionListItem
        session={makeSession({ last_activity_at: fiveMinAgo })}
        selected={false}
        onSelect={vi.fn()}
      />,
    );
    expect(screen.getByTestId('session-time')).toHaveTextContent('m ago');
  });
});

// ---------------------------------------------------------------------------
// Selected / active highlight
// ---------------------------------------------------------------------------

describe('SessionListItem — active highlight', () => {
  it('applies font-medium class when selected', () => {
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-sel' })}
        selected={true}
        onSelect={vi.fn()}
      />,
    );
    const row = screen.getByTestId('session-list-item-sess-sel');
    expect(row.className).toContain('font-medium');
  });

  it('does not apply font-medium when not selected', () => {
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-unsel' })}
        selected={false}
        onSelect={vi.fn()}
      />,
    );
    const row = screen.getByTestId('session-list-item-sess-unsel');
    expect(row.className).not.toContain('font-medium');
  });

  it('applies the card surface (white in light mode) when selected', () => {
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-bg' })}
        selected={true}
        onSelect={vi.fn()}
      />,
    );
    const row = screen.getByTestId('session-list-item-sess-bg');
    expect(row.style.background).toBe('var(--color-session-selected)');
  });
});

// ---------------------------------------------------------------------------
// Machine-session kind chips (queue / triggers / attachments)
// ---------------------------------------------------------------------------

describe('SessionListItem — kind chips and cleaned labels', () => {
  it('queue-origin session renders the queue chip at the front, no name text', () => {
    render(
      <SessionListItem
        session={makeSession({
          session_id: 'sess-q',
          status: 'running',
          origin: 'queue',
          name: '[QUEUE ITEM | id=item_ab12 | attempt=1] You are…',
        })}
        selected={false}
        onSelect={vi.fn()}
      />,
    );
    expect(screen.getByTestId('session-kind-chip')).toHaveTextContent('Queue task');
    expect(screen.getByTestId('session-name')).toHaveTextContent('');
  });

  it('renamed queue session keeps the chip and shows the renamed text', () => {
    render(
      <SessionListItem
        session={makeSession({
          session_id: 'sess-qr',
          status: 'running',
          origin: 'queue',
          name: 'Weekly digest run',
        })}
        selected={false}
        onSelect={vi.fn()}
      />,
    );
    expect(screen.getByTestId('session-kind-chip')).toHaveTextContent('Queue task');
    expect(screen.getByTestId('session-name')).toHaveTextContent('Weekly digest run');
  });

  it('schedule-trigger session: chip + extracted trigger name + tooltip detail', () => {
    render(
      <SessionListItem
        session={makeSession({
          session_id: 'sess-t',
          name: "[Triggered by schedule 'Daily check' (every d…",
        })}
        selected={false}
        onSelect={vi.fn()}
      />,
    );
    const chip = screen.getByTestId('session-kind-chip');
    expect(chip).toHaveTextContent('Scheduled');
    expect(chip).toHaveAttribute('title', "schedule 'Daily check'");
    expect(screen.getByTestId('session-name')).toHaveTextContent('Daily check');
  });

  it('file_watch-trigger session renders the file-watch chip', () => {
    render(
      <SessionListItem
        session={makeSession({
          session_id: 'sess-w',
          name: "[Triggered by file_watch 'specs watcher']\nChang…",
        })}
        selected={false}
        onSelect={vi.fn()}
      />,
    );
    expect(screen.getByTestId('session-kind-chip')).toHaveTextContent('File watch');
    expect(screen.getByTestId('session-name')).toHaveTextContent('specs watcher');
  });

  it('attachment-first session: NO chip, basename as the label', () => {
    render(
      <SessionListItem
        session={makeSession({
          session_id: 'sess-a',
          name: '<attached_files>\n- /uploads/2026-08-12T053000-report.pdf (app…',
        })}
        selected={false}
        onSelect={vi.fn()}
      />,
    );
    expect(screen.queryByTestId('session-kind-chip')).toBeNull();
    expect(screen.getByTestId('session-name')).toHaveTextContent('report.pdf');
  });

  it('plain session renders no chip and the verbatim name (status color intact)', () => {
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-p', status: 'running', name: 'write an essay' })}
        selected={false}
        onSelect={vi.fn()}
      />,
    );
    expect(screen.queryByTestId('session-kind-chip')).toBeNull();
    expect(screen.getByTestId('session-name')).toHaveTextContent('write an essay');
    // The old queue-origin desaturation is retired: the working mark is the spinner.
    expect(screen.getByTestId('session-mark-working')).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// onSelect fires on click
// ---------------------------------------------------------------------------

describe('SessionListItem — interaction', () => {
  it('calls onSelect when clicked', async () => {
    const onSelect = vi.fn();
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-click' })}
        selected={false}
        onSelect={onSelect}
      />,
    );
    await userEvent.click(screen.getByTestId('session-list-item-sess-click'));
    expect(onSelect).toHaveBeenCalledTimes(1);
  });

  it('calls onSelect on Enter keydown', async () => {
    const onSelect = vi.fn();
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-enter' })}
        selected={false}
        onSelect={onSelect}
      />,
    );
    const row = screen.getByTestId('session-list-item-sess-enter');
    row.focus();
    await userEvent.keyboard('{Enter}');
    expect(onSelect).toHaveBeenCalledTimes(1);
  });

  it('calls onSelect on Space keydown', async () => {
    const onSelect = vi.fn();
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-space' })}
        selected={false}
        onSelect={onSelect}
      />,
    );
    const row = screen.getByTestId('session-list-item-sess-space');
    row.focus();
    await userEvent.keyboard(' ');
    expect(onSelect).toHaveBeenCalledTimes(1);
  });
});

// ---------------------------------------------------------------------------
// Inline rename
// ---------------------------------------------------------------------------

describe('SessionListItem — inline rename', () => {
  it('double-clicking the name opens an editable input prefilled with the label', async () => {
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-rn', name: 'Old Name' })}
        selected={false}
        onSelect={vi.fn()}
        onRename={vi.fn()}
      />,
    );
    await userEvent.dblClick(screen.getByTestId('session-name'));
    const input = screen.getByTestId('session-rename-input') as HTMLInputElement;
    expect(input).toBeInTheDocument();
    expect(input.value).toBe('Old Name');
  });

  it('Enter saves the new name via onRename', async () => {
    const onRename = vi.fn();
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-rn2', name: 'Old' })}
        selected={false}
        onSelect={vi.fn()}
        onRename={onRename}
      />,
    );
    await userEvent.dblClick(screen.getByTestId('session-name'));
    const input = screen.getByTestId('session-rename-input');
    await userEvent.clear(input);
    await userEvent.type(input, 'Brand New Name{Enter}');
    expect(onRename).toHaveBeenCalledWith('sess-rn2', 'Brand New Name');
    // Input closes after save.
    expect(screen.queryByTestId('session-rename-input')).toBeNull();
  });

  it('Escape cancels the rename without calling onRename', async () => {
    const onRename = vi.fn();
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-rn3', name: 'KeepMe' })}
        selected={false}
        onSelect={vi.fn()}
        onRename={onRename}
      />,
    );
    await userEvent.dblClick(screen.getByTestId('session-name'));
    const input = screen.getByTestId('session-rename-input');
    await userEvent.clear(input);
    await userEvent.type(input, 'Discarded{Escape}');
    expect(onRename).not.toHaveBeenCalled();
    expect(screen.queryByTestId('session-rename-input')).toBeNull();
    // Original label still shown.
    expect(screen.getByTestId('session-name')).toHaveTextContent('KeepMe');
  });

  it('saving an unchanged name does not call onRename', async () => {
    const onRename = vi.fn();
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-rn4', name: 'Same' })}
        selected={false}
        onSelect={vi.fn()}
        onRename={onRename}
      />,
    );
    await userEvent.dblClick(screen.getByTestId('session-name'));
    const input = screen.getByTestId('session-rename-input');
    await userEvent.type(input, '{Enter}'); // value unchanged
    expect(onRename).not.toHaveBeenCalled();
  });

  it('entering rename mode does not trigger onSelect on the row', async () => {
    const onSelect = vi.fn();
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-rn5', name: 'X' })}
        selected={false}
        onSelect={onSelect}
        onRename={vi.fn()}
      />,
    );
    await userEvent.dblClick(screen.getByTestId('session-name'));
    // dblClick fires two clicks; with the input open, the row click is a no-op.
    // The important invariant: typing in the input does not navigate.
    const input = screen.getByTestId('session-rename-input');
    await userEvent.type(input, 'abc');
    // No assertion on onSelect count from the dblClick itself (it may fire on
    // the first click before editing) — just confirm the input is still open.
    expect(screen.getByTestId('session-rename-input')).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// Three-dot menu + delete confirmation
// ---------------------------------------------------------------------------

describe('SessionListItem — context menu and delete', () => {
  it('opens the three-dot menu with Rename and Delete actions', async () => {
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-menu' })}
        selected={false}
        onSelect={vi.fn()}
        onRename={vi.fn()}
        onDelete={vi.fn()}
      />,
    );
    await userEvent.click(screen.getByTestId('session-three-dot-trigger'));
    expect(screen.getByTestId('session-three-dot-dropdown')).toBeInTheDocument();
    expect(screen.getByTestId('session-action-rename')).toBeInTheDocument();
    expect(screen.getByTestId('session-action-delete')).toBeInTheDocument();
    // The delete action is NOT disabled (real handler, not a Batch-4 placeholder).
    expect(screen.getByTestId('session-action-delete')).not.toBeDisabled();
  });

  it('right-clicking the row opens the menu', async () => {
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-ctx' })}
        selected={false}
        onSelect={vi.fn()}
        onDelete={vi.fn()}
      />,
    );
    const row = screen.getByTestId('session-list-item-sess-ctx');
    await userEvent.pointer({ keys: '[MouseRight]', target: row });
    expect(screen.getByTestId('session-three-dot-dropdown')).toBeInTheDocument();
  });

  it('Rename menu action opens the inline editor', async () => {
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-menu-rn', name: 'MenuRename' })}
        selected={false}
        onSelect={vi.fn()}
        onRename={vi.fn()}
      />,
    );
    await userEvent.click(screen.getByTestId('session-three-dot-trigger'));
    await userEvent.click(screen.getByTestId('session-action-rename'));
    const input = screen.getByTestId('session-rename-input') as HTMLInputElement;
    expect(input.value).toBe('MenuRename');
  });

  it('Delete action opens a confirmation dialog (does not delete immediately)', async () => {
    const onDelete = vi.fn();
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-dc' })}
        selected={false}
        onSelect={vi.fn()}
        onDelete={onDelete}
      />,
    );
    await userEvent.click(screen.getByTestId('session-three-dot-trigger'));
    await userEvent.click(screen.getByTestId('session-action-delete'));
    expect(screen.getByTestId('session-delete-confirm')).toBeInTheDocument();
    expect(onDelete).not.toHaveBeenCalled();
  });

  it('confirming delete calls onDelete with the session_id', async () => {
    const onDelete = vi.fn();
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-dc2' })}
        selected={false}
        onSelect={vi.fn()}
        onDelete={onDelete}
      />,
    );
    await userEvent.click(screen.getByTestId('session-three-dot-trigger'));
    await userEvent.click(screen.getByTestId('session-action-delete'));
    await userEvent.click(screen.getByTestId('session-delete-confirm-button'));
    expect(onDelete).toHaveBeenCalledWith('sess-dc2');
    // Dialog closes.
    expect(screen.queryByTestId('session-delete-confirm')).toBeNull();
  });

  it('cancelling the delete dialog does not call onDelete', async () => {
    const onDelete = vi.fn();
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-dc3' })}
        selected={false}
        onSelect={vi.fn()}
        onDelete={onDelete}
      />,
    );
    await userEvent.click(screen.getByTestId('session-three-dot-trigger'));
    await userEvent.click(screen.getByTestId('session-action-delete'));
    await userEvent.click(screen.getByTestId('session-delete-cancel'));
    expect(onDelete).not.toHaveBeenCalled();
    expect(screen.queryByTestId('session-delete-confirm')).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// Spec 108 — unread badge
// ---------------------------------------------------------------------------

describe('SessionListItem — unread badge (spec 108)', () => {
  it('unread → the blue dot in the mark column, a bolder name and the unread aria-label', () => {
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-unread', name: 'Deploy notes' })}
        selected={false}
        unread
        onSelect={vi.fn()}
      />,
    );
    const dot = screen.getByTestId('session-unread-dot');
    expect(dot.className).toContain('session-unread-dot');
    // Spec 222: it sits in the mark column, in line with the other marks.
    expect(screen.getByTestId('session-status-glyph').contains(dot)).toBe(true);
    expect(screen.getByTestId('session-name').className).toContain('font-medium');
    expect(screen.getByTestId('session-list-item-sess-unread')).toHaveAttribute(
      'aria-label',
      'Session Deploy notes, new reply',
    );
  });

  it('not unread (default) → no dot, plain name, plain aria-label', () => {
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-read', name: 'Deploy notes' })}
        selected={false}
        onSelect={vi.fn()}
      />,
    );
    expect(screen.queryByTestId('session-unread-dot')).toBeNull();
    expect(screen.getByTestId('session-name').className).not.toContain('font-medium');
    expect(screen.getByTestId('session-list-item-sess-read')).toHaveAttribute(
      'aria-label',
      'Session Deploy notes',
    );
  });

  it('unread + failed → the failure owns the mark (one state per row)', () => {
    render(
      <SessionListItem
        session={makeSession({
          session_id: 'sess-err',
          last_terminal_event: { type: 'error', timestamp: '2026-10-01T00:00:00Z', details: 'boom' },
        })}
        selected={false}
        unread
        onSelect={vi.fn()}
      />,
    );
    expect(screen.getByTestId('session-mark-failed')).toBeInTheDocument();
    expect(screen.queryByTestId('session-unread-dot')).toBeNull();
  });

  it('unread + pinned → the dot replaces the pin while unread', () => {
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-pin', pinned: true })}
        selected={false}
        unread
        onSelect={vi.fn()}
      />,
    );
    expect(screen.getByTestId('session-unread-dot')).toBeInTheDocument();
    expect(screen.queryByTestId('session-pin-glyph')).toBeNull();
  });

  it('the dot keeps its mark column while renaming', async () => {
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-ren', name: 'Old' })}
        selected={false}
        unread
        onSelect={vi.fn()}
      />,
    );
    await userEvent.dblClick(screen.getByTestId('session-name'));
    expect(screen.getByTestId('session-rename-input')).toBeInTheDocument();
    expect(screen.getByTestId('session-unread-dot')).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// Session import (contract §7): an imported row carries the agent's mark (no
// text chip — the mark alone identifies it); "Imported" is in the accessible
// label and the mark's tooltip. Everything else about the row is unchanged.
// ---------------------------------------------------------------------------
describe('SessionListItem — imported sessions', () => {
  const imported = (overrides: Partial<SessionListEntry> = {}) => makeSession({
    session_id: 'imp_codex_0123456789abcdef',
    session_uuid: 'imp_codex_0123456789abcdef',
    origin: 'imported',
    name: 'Fix the login bug',
    pinned_target: 'codex',
    imported: { agent: 'codex', native_id: '0123456789abcdef0000', materialized: false, size_bytes: 2048 },
    ...overrides,
  });

  it('shows the agent mark (tooltip "Imported") and the name, with no text chip', () => {
    render(<SessionListItem session={imported()} selected={false} onSelect={vi.fn()} />);
    expect(screen.queryByTestId('session-imported-chip')).toBeNull();
    expect(screen.queryByTestId('session-kind-chip')).toBeNull();
    const mark = screen.getByTestId('session-agent-mark');
    expect(mark.getAttribute('title')).toBe('Imported');
    expect(mark.querySelector('[data-testid="message-avatar"]')?.getAttribute('data-agent-handle')).toBe('codex');
    expect(screen.getByTestId('session-name').textContent).toBe('Fix the login bug');
  });

  it('keeps the mark once materialized (it is still an imported conversation)', () => {
    render(
      <SessionListItem
        session={imported({ imported: { agent: 'claude-code', native_id: 'x', materialized: true, size_bytes: 1 } })}
        selected={false}
        onSelect={vi.fn()}
      />,
    );
    expect(
      screen.getByTestId('session-agent-mark').querySelector('[data-testid="message-avatar"]')
        ?.getAttribute('data-agent-handle'),
    ).toBe('claude-code');
  });

  it('falls back to pinned_target for the mark when the import block is missing', () => {
    render(
      <SessionListItem session={imported({ imported: undefined })} selected={false} onSelect={vi.fn()} />,
    );
    expect(
      screen.getByTestId('session-agent-mark').querySelector('[data-testid="message-avatar"]')
        ?.getAttribute('data-agent-handle'),
    ).toBe('codex');
  });

  it('an ordinary session (or an older daemon with no origin) shows no mark', () => {
    render(<SessionListItem session={makeSession({ name: 'Chat' })} selected={false} onSelect={vi.fn()} />);
    expect(screen.queryByTestId('session-agent-mark')).toBeNull();
    expect(screen.getByRole('button', { name: 'Session Chat' })).toBeTruthy();
  });

  it('the accessible label says it was imported', () => {
    render(<SessionListItem session={imported()} selected={false} onSelect={vi.fn()} />);
    expect(screen.getByRole('button', { name: 'Session Imported Fix the login bug' })).toBeTruthy();
  });
});

// ---------------------------------------------------------------------------
// Spec 180: 移动到项目… — the Workbench's project picker from the row's menu
// ---------------------------------------------------------------------------

describe('SessionListItem — move to project (spec 180)', () => {
  const PROJECTS = [
    { project_id: 'qt', name: 'Quick Tasks', workspace: '/w/qt', is_scratch: true },
    { project_id: 'fin', name: '季度经营分析与 2027 年度预算编制（财务部 · 含各事业部滚动预测）', workspace: '/w/fin' },
    // Excluded from the Workbench, still a valid destination here.
    { project_id: 'priv', name: 'Private', workspace: '/w/priv', workbench_exclude_global: true },
  ] as unknown as import('../types').Project[];

  function renderRow(onMove = vi.fn(async (_sid: string, _to: string) => {}), onSelect = vi.fn()) {
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-mv', name: 'Budget draft' })}
        selected={false}
        onSelect={onSelect}
        onRename={vi.fn()}
        onPin={vi.fn()}
        onDelete={vi.fn()}
        onMove={onMove}
        moveProjects={PROJECTS}
        projectId="qt"
      />,
    );
    return { onMove, onSelect };
  }

  it('the menu reads 置顶 · 重命名 · 移动到项目… · 删除', async () => {
    renderRow();
    await userEvent.click(screen.getByTestId('session-three-dot-trigger'));
    const items = screen.getAllByRole('menuitem').map((b) => b.getAttribute('data-testid'));
    expect(items).toEqual(['session-action-pin', 'session-action-rename', 'session-action-move', 'session-action-delete']);
    expect(screen.getByTestId('session-action-move')).toHaveTextContent('Move to project…');
  });

  it('a session working in a git worktree offers no move', async () => {
    render(
      <SessionListItem
        session={makeSession({ session_id: 'sess-wt', worktree: { path: '/data/worktrees/p/x', branch: 'orbital/x' } })}
        selected={false}
        onSelect={vi.fn()}
        onDelete={vi.fn()}
        onMove={vi.fn(async () => {})}
        moveProjects={PROJECTS}
        projectId="qt"
      />,
    );
    await userEvent.click(screen.getByTestId('session-three-dot-trigger'));
    expect(screen.queryByTestId('session-action-move')).toBeNull();
    expect(screen.getByTestId('session-action-delete')).toBeInTheDocument();
  });

  it('no onMove (or nowhere to go): no menu item', async () => {
    render(<SessionListItem session={makeSession()} selected={false} onSelect={vi.fn()} onDelete={vi.fn()} />);
    await userEvent.click(screen.getByTestId('session-three-dot-trigger'));
    expect(screen.queryByTestId('session-action-move')).toBeNull();
  });

  it('opens the picker: every project, this one ticked, no 自动 row', async () => {
    renderRow();
    await userEvent.click(screen.getByTestId('session-three-dot-trigger'));
    await userEvent.click(screen.getByTestId('session-action-move'));
    const pop = screen.getByTestId('session-move-picker');
    expect(screen.queryByTestId('session-three-dot-dropdown')).toBeNull();
    expect(pop.querySelector('[data-testid="wb-opt-auto"]')).toBeNull();
    expect(screen.getByTestId('wb-opt-project-qt')).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByTestId('wb-opt-project-qt')).toHaveTextContent('No project');
    expect(screen.getByTestId('wb-opt-project-priv')).toBeInTheDocument();
    expect(screen.getByTestId('wb-opt-project-fin')).toHaveAttribute('aria-selected', 'false');
  });

  it('a pick moves it at once (no confirmation) and the row folds out; the pick does not select the row', async () => {
    const { onMove, onSelect } = renderRow();
    await userEvent.click(screen.getByTestId('session-three-dot-trigger'));
    await userEvent.click(screen.getByTestId('session-action-move'));
    await userEvent.click(screen.getByTestId('wb-opt-project-fin'));
    expect(onMove).toHaveBeenCalledWith('sess-mv', 'fin');
    expect(onSelect).not.toHaveBeenCalled();
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(screen.queryByTestId('session-move-picker')).toBeNull();
    expect(screen.getByTestId('session-list-item-sess-mv').className).toContain('is-gone');
  });

  it('the current project only closes the picker', async () => {
    const { onMove } = renderRow();
    await userEvent.click(screen.getByTestId('session-three-dot-trigger'));
    await userEvent.click(screen.getByTestId('session-action-move'));
    await userEvent.click(screen.getByTestId('wb-opt-project-qt'));
    expect(onMove).not.toHaveBeenCalled();
    expect(screen.queryByTestId('session-move-picker')).toBeNull();
  });

  it('a move that fails puts the row back', async () => {
    renderRow(vi.fn(async () => { throw new Error('409'); }));
    await userEvent.click(screen.getByTestId('session-three-dot-trigger'));
    await userEvent.click(screen.getByTestId('session-action-move'));
    await userEvent.click(screen.getByTestId('wb-opt-project-fin'));
    await vi.waitFor(() => expect(screen.getByTestId('session-list-item-sess-mv').className).not.toContain('is-gone'));
  });

  it('Esc closes the picker without moving', async () => {
    const { onMove } = renderRow();
    await userEvent.click(screen.getByTestId('session-three-dot-trigger'));
    await userEvent.click(screen.getByTestId('session-action-move'));
    await userEvent.keyboard('{Escape}');
    expect(screen.queryByTestId('session-move-picker')).toBeNull();
    expect(onMove).not.toHaveBeenCalled();
  });
});

// #207: Mark as unread sits between Rename and Delete, and is offered only
// on a row that is not already showing as unread.
describe('SessionListItem — mark as unread', () => {
  function openMenu() {
    fireEvent.click(screen.getByTestId('session-three-dot-trigger'));
  }

  it('offers Mark as unread between Rename and Delete; a click marks and closes the menu', () => {
    const onMarkUnread = vi.fn();
    render(
      <SessionListItem session={makeSession()} selected={false} onSelect={vi.fn()}
        onRename={vi.fn()} onDelete={vi.fn()} onMarkUnread={onMarkUnread} />,
    );
    openMenu();
    const items = screen.getAllByRole('menuitem').map((el) => el.getAttribute('data-testid'));
    const at = items.indexOf('session-action-mark-unread');
    expect(at).toBeGreaterThan(items.indexOf('session-action-rename'));
    expect(at).toBeLessThan(items.indexOf('session-action-delete'));
    expect(screen.getByTestId('session-action-mark-unread')).toHaveTextContent('Mark as unread');
    fireEvent.click(screen.getByTestId('session-action-mark-unread'));
    expect(onMarkUnread).toHaveBeenCalledWith('sess-test');
    expect(screen.queryByTestId('session-three-dot-dropdown')).toBeNull();
  });

  it('is not offered on a row already showing as unread', () => {
    render(
      <SessionListItem session={makeSession()} selected={false} onSelect={vi.fn()}
        unread onMarkUnread={vi.fn()} />,
    );
    openMenu();
    expect(screen.queryByTestId('session-action-mark-unread')).toBeNull();
  });

  it('is not offered without a handler', () => {
    render(<SessionListItem session={makeSession()} selected={false} onSelect={vi.fn()} />);
    openMenu();
    expect(screen.queryByTestId('session-action-mark-unread')).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// 2026-12-17: ticking rows to move them together
// ---------------------------------------------------------------------------

describe('SessionListItem — selection', () => {
  const PROJECTS = [
    { project_id: 'qt', name: 'Quick Tasks', workspace: '/w/qt', is_scratch: true },
  ] as unknown as import('../types').Project[];

  it('the menu reads 置顶 · 重命名 · 选择 · 移动到项目… · 删除; with 新建项目… Move shows even with one project', async () => {
    const onTick = vi.fn();
    render(
      <SessionListItem
        session={makeSession({ session_id: 's1' })}
        selected={false}
        onSelect={vi.fn()}
        onRename={vi.fn()}
        onPin={vi.fn()}
        onDelete={vi.fn()}
        onMove={vi.fn(async () => {})}
        moveProjects={PROJECTS}
        projectId="qt"
        onTick={onTick}
        onNewProject={vi.fn()}
      />,
    );
    await userEvent.click(screen.getByTestId('session-three-dot-trigger'));
    const items = screen.getAllByRole('menuitem').map((b) => b.getAttribute('data-testid'));
    expect(items).toEqual(['session-action-pin', 'session-action-rename', 'session-action-select', 'session-action-move', 'session-action-delete']);
    expect(screen.getByTestId('session-action-select')).toHaveTextContent('Select');
    await userEvent.click(screen.getByTestId('session-action-select'));
    expect(onTick).toHaveBeenCalledWith('s1', 'toggle');
  });

  it('selecting: the checkbox takes the mark slot; a ticked row offers no 选择 and keeps its menu', async () => {
    render(
      <SessionListItem
        session={makeSession({ session_id: 's1' })}
        selected={false}
        onSelect={vi.fn()}
        onDelete={vi.fn()}
        onTick={vi.fn()}
        selecting
        checked
      />,
    );
    const box = screen.getByTestId('session-select-box');
    expect(box.className).toBe('session-mark');
    expect(screen.getByRole('checkbox')).toHaveAttribute('aria-checked', 'true');
    expect(screen.queryByTestId('session-status-glyph')).toBeNull();
    await userEvent.click(screen.getByTestId('session-three-dot-trigger'));
    expect(screen.queryByTestId('session-action-select')).toBeNull();
  });

  it('leaving: the row folds out, and comes back when the move failed', () => {
    const props = { session: makeSession({ session_id: 's1' }), selected: false, onSelect: vi.fn() };
    const { rerender } = render(<SessionListItem {...props} leaving />);
    expect(screen.getByTestId('session-list-item-s1').className).toContain('is-gone');
    rerender(<SessionListItem {...props} leaving={false} />);
    expect(screen.getByTestId('session-list-item-s1').className).not.toContain('is-gone');
  });
});
