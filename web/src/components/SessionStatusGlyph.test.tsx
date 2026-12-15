// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

// Spec 222: the session mark. One colour rule — accent = needs you, grey
// spinner = working, amber = failed, grey hourglass = limited, green 10px dot
// = finished and not seen; a pinned idle row shows its pin, and an unread
// pinned row the dot instead. (Replaces the old ⚠-on-error glyph tests: a
// failure now owns the mark slot instead of a trailing ⚠.)

import { describe, it, expect, afterEach } from 'vitest';
import { render, screen, cleanup } from '@testing-library/react';
import { SessionMark } from './SessionStatusGlyph';

afterEach(() => cleanup());

describe('SessionMark', () => {
  it('needs you: the accent "?" mark', () => {
    render(<SessionMark state={{ kind: 'need', text: 'ls', about: 'approval' }} />);
    const m = screen.getByTestId('session-mark-need');
    expect(m.className).toContain('text-accent');
    expect(m.querySelector('svg')).not.toBeNull();
  });

  it('working: a real spinner element, not a text glyph', () => {
    render(<SessionMark state={{ kind: 'working', plan: null, startedAt: null }} />);
    const m = screen.getByTestId('session-mark-working');
    expect(m.className).toContain('session-spin');
    expect(m.textContent).toBe('');
  });

  it('failed: an amber "!" with the error detail as its tooltip', () => {
    render(<SessionMark state={{ kind: 'failed' }} detail="Provider error 529" />);
    const m = screen.getByTestId('session-mark-failed');
    expect(m.className).toContain('text-warning-text');
    expect(m.getAttribute('title')).toContain('Provider error 529');
  });

  it('limited: a quiet grey hourglass', () => {
    render(<SessionMark state={{ kind: 'limited', resetsAt: null }} />);
    expect(screen.getByTestId('session-mark-limited').className).toContain('text-muted');
  });

  it('unread: the green dot, which replaces the pin on a pinned row', () => {
    render(<SessionMark state={{ kind: 'unread' }} pinned />);
    expect(screen.getByTestId('session-unread-dot').className).toContain('session-unread-dot');
    expect(screen.queryByTestId('session-pin-glyph')).toBeNull();
  });

  it('idle: the pin when pinned, else nothing', () => {
    const { container, rerender } = render(<SessionMark state={{ kind: 'idle' }} pinned />);
    expect(screen.getByTestId('session-pin-glyph')).toBeTruthy();
    rerender(<SessionMark state={{ kind: 'idle' }} />);
    expect(container.innerHTML).toBe('');
  });

  it('a failed pinned row shows the failure, not the pin', () => {
    render(<SessionMark state={{ kind: 'failed' }} pinned />);
    expect(screen.queryByTestId('session-pin-glyph')).toBeNull();
    expect(screen.getByTestId('session-mark-failed')).toBeTruthy();
  });
});
