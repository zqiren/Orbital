// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import ContextStrip from './ContextStrip';
import { LocaleProvider } from '../i18n/LocaleContext';
import type { ContextUsage } from '../hooks/useContextUsage';

/**
 * The context meter, as the ring in the composer's control row (layout 2b,
 * 2026-11-29). Same meaning and thresholds as the strip it replaces; the
 * numbers and the sentence live behind hover / tap, never as visible text.
 */

function usage(over: Partial<ContextUsage> = {}): ContextUsage {
  return {
    used: 0,
    window: 200_000,
    threshold: 160_000,
    provider: 'anthropic',
    model: 'claude-x',
    ...over,
  };
}

function renderRing(u: ContextUsage | null, onNewSession = vi.fn()) {
  return render(
    <LocaleProvider>
      <ContextStrip usage={u} onNewSession={onNewSession} />
    </LocaleProvider>,
  );
}

const ring = () => screen.queryByTestId('context-ring');
const fill = () => screen.getByTestId('context-fill');
const tick = () => screen.getByTestId('context-tick');
const button = () => screen.getByTestId('context-ring-button');

describe('ContextStrip (the ring)', () => {
  it('renders nothing without a measurement', () => {
    // A session that has never called the model is not "0% full" — it is
    // unmeasured. Painting an empty meter would be a claim we cannot make.
    renderRing(null);
    expect(ring()).toBeNull();
  });

  it('renders nothing when used is null', () => {
    renderRing(usage({ used: null }));
    expect(ring()).toBeNull();
  });

  it('stays hidden while the context is nowhere near compaction', () => {
    renderRing(usage({ used: 40_000 }));
    expect(ring()).toBeNull();
  });

  it('appears as the context approaches the compaction point', () => {
    renderRing(usage({ used: 150_000 }));
    expect(ring()).not.toBeNull();
  });

  it('measures the arc against the FULL window, not the threshold', () => {
    renderRing(usage({ used: 150_000 }));
    expect(fill().getAttribute('data-pct')).toBe('75');
  });

  it('puts the tick where the agent will actually compact', () => {
    renderRing(usage({ used: 150_000 }));
    expect(tick().getAttribute('data-pct')).toBe('80');
  });

  it('moves the tick with the threshold the server reports', () => {
    renderRing(usage({ used: 9_000, window: 32_768, threshold: 10_214 }));
    expect(parseFloat(tick().getAttribute('data-pct')!)).toBeCloseTo(31.2, 1);
  });

  it('shows no numbers or sentence until hovered or tapped', () => {
    renderRing(usage({ used: 150_000 }));
    expect(screen.queryByText(/150K/)).toBeNull();
    expect(screen.queryByTestId('context-ring-card')).toBeNull();
    // The accessible name still carries the numbers.
    expect(button().getAttribute('aria-label')).toBe('Context: 150K of 200K used');
  });

  it('hover shows the numbers and the sentence; leaving hides them', () => {
    renderRing(usage({ used: 150_000 }));
    fireEvent.mouseEnter(ring()!);
    const card = screen.getByTestId('context-ring-card');
    expect(screen.getByTestId('context-label').textContent).toBe('150K / 200K');
    expect(card.textContent).toContain('At 160K the agent summarizes earlier messages');
    fireEvent.mouseLeave(ring()!);
    expect(screen.queryByTestId('context-ring-card')).toBeNull();
  });

  it('a tap pins the card open (phones have no hover), a second tap closes it', () => {
    renderRing(usage({ used: 150_000 }));
    fireEvent.click(button());
    expect(screen.getByTestId('context-ring-card')).toBeTruthy();
    expect(button().getAttribute('aria-expanded')).toBe('true');
    fireEvent.click(button());
    expect(screen.queryByTestId('context-ring-card')).toBeNull();
  });

  it('Esc closes a pinned card', () => {
    renderRing(usage({ used: 150_000 }));
    fireEvent.click(button());
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByTestId('context-ring-card')).toBeNull();
  });

  it('offers a new session only in the window where it still helps', () => {
    const onNew = vi.fn();
    const { unmount } = renderRing(usage({ used: 120_000 }), onNew);
    expect(screen.queryByTestId('context-new-session')).toBeNull();
    unmount();
    // Closing on the mark: a fresh session avoids the summarization.
    renderRing(usage({ used: 155_000 }), onNew);
    expect(screen.getByTestId('context-new-session')).toBeTruthy();
  });

  it('the inline offer gives way on a narrow composer; the card still carries it', () => {
    const onNew = vi.fn();
    renderRing(usage({ used: 155_000 }), onNew);
    expect(screen.getByTestId('context-new-session').className).toContain('@max-[520px]/composer:hidden');
    fireEvent.click(button());
    screen.getByTestId('context-new-session-card').click();
    expect(onNew).toHaveBeenCalledTimes(1);
  });

  it('withdraws the offer once compaction has already happened', () => {
    renderRing(usage({ used: 165_000 }));
    expect(screen.queryByTestId('context-new-session')).toBeNull();
    fireEvent.click(button());
    expect(screen.queryByTestId('context-new-session-card')).toBeNull();
  });

  it('calls back when the new-session offer is taken', () => {
    const onNew = vi.fn();
    renderRing(usage({ used: 155_000 }), onNew);
    screen.getByTestId('context-new-session').click();
    expect(onNew).toHaveBeenCalledTimes(1);
  });

  it('warns in colour once the threshold is crossed', () => {
    const { unmount } = renderRing(usage({ used: 150_000 }));
    const before = fill().getAttribute('data-tone');
    unmount();
    renderRing(usage({ used: 165_000 }));
    expect(fill().getAttribute('data-tone')).not.toBe(before);
    expect(fill().getAttribute('data-tone')).toBe('over');
  });

  it('never overflows the ring past 100%', () => {
    renderRing(usage({ used: 400_000 }));
    expect(fill().getAttribute('data-pct')).toBe('100');
  });

  it('survives a zero window without dividing by zero', () => {
    renderRing(usage({ used: 100, window: 0, threshold: 0 }));
    expect(ring()).toBeNull();
  });
});
