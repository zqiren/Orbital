// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, act } from '@testing-library/react';

const remote = vi.hoisted(() => ({ value: true }));
vi.mock('../config', async (orig) => ({
  ...(await orig<typeof import('../config')>()),
  get isRemotePhone() {
    return remote.value;
  },
}));

import ComputerAway, { AWAY_AFTER_MS } from './ComputerAway';

describe('"Your computer is not connected" (spec 211)', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    remote.value = true;
  });
  afterEach(() => vi.useRealTimers());

  it('a phone says so once the computer has been unreachable a moment, and recovers by itself', () => {
    const { rerender } = render(<ComputerAway connectionState="connecting" />);
    expect(screen.queryByTestId('computer-away')).toBeNull();
    act(() => vi.advanceTimersByTime(AWAY_AFTER_MS + 10));
    expect(screen.getByTestId('computer-away').textContent).toBe('Your computer is not connected');
    rerender(<ComputerAway connectionState="disconnected" />);
    expect(screen.getByTestId('computer-away')).toBeTruthy();
    rerender(<ComputerAway connectionState="connected" />);
    expect(screen.queryByTestId('computer-away')).toBeNull();
  });

  it('a short drop (Wi-Fi to mobile data) shows nothing', () => {
    const { rerender } = render(<ComputerAway connectionState="connected" />);
    rerender(<ComputerAway connectionState="disconnected" />);
    act(() => vi.advanceTimersByTime(AWAY_AFTER_MS - 500));
    rerender(<ComputerAway connectionState="connected" />);
    act(() => vi.advanceTimersByTime(AWAY_AFTER_MS));
    expect(screen.queryByTestId('computer-away')).toBeNull();
  });

  it('never on the computer itself', () => {
    remote.value = false;
    render(<ComputerAway connectionState="disconnected" />);
    act(() => vi.advanceTimersByTime(AWAY_AFTER_MS * 3));
    expect(screen.queryByTestId('computer-away')).toBeNull();
  });
});
