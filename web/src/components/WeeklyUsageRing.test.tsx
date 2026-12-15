// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * The composer's weekly usage ring (2026-11-30): what is USED of the week of
 * the agent the message goes to, beside the agent picker. Nothing at all when
 * there is no current weekly reading; the 5-hour limit turns it red; it
 * follows the picker; hover and focus show the pin menu's usage card.
 */

import { render, screen, cleanup, fireEvent, act } from '@testing-library/react';
import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest';

const apiMock = vi.hoisted(() => vi.fn());
vi.mock('../config', () => ({ api: apiMock }));

import WeeklyUsageRing from './WeeklyUsageRing';
import { __resetAgentAvailability, applyQuotaUpdate, setAgentAvailability } from '../hooks/useAgentAvailability';
import { LocaleProvider } from '../i18n/LocaleContext';
import type { AgentAvailability, QuotaSnapshot } from '../types';

const NOW = new Date('2026-11-30T10:00:00');
const inH = (h: number) => new Date(NOW.getTime() + h * 3600_000).toISOString();
const ago = (m: number) => new Date(NOW.getTime() - m * 60_000).toISOString();

/** Used shares, like the daemon reports them. */
function quota(agent: string, fiveUsed: number, weekUsed: number,
  extra: Partial<QuotaSnapshot> = {}): QuotaSnapshot {
  return {
    agent, observed_at: ago(4), plan: null, limited: false,
    windows: [
      { kind: 'five_hour', used_pct: fiveUsed, resets_at: inH(3) },
      { kind: 'weekly', used_pct: weekUsed, resets_at: inH(24 * 3) },
    ],
    ...extra,
  };
}

const claude = (q?: QuotaSnapshot, over: Partial<AgentAvailability> = {}): AgentAvailability => ({
  slug: 'claude-code', name: 'Claude Code', installed: true, ready: true, quota: q, ...over,
});
const codex = (q?: QuotaSnapshot): AgentAvailability => ({
  slug: 'codex', name: 'Codex', installed: true, ready: true, quota: q,
});

beforeEach(() => {
  apiMock.mockReset();
  apiMock.mockRejectedValue(new Error('offline'));
  vi.useFakeTimers({ toFake: ['Date'] });
  vi.setSystemTime(NOW);
});

afterEach(() => {
  cleanup();
  act(() => __resetAgentAvailability());
  vi.useRealTimers();
});

function renderRing(slug: string | null) {
  return render(<LocaleProvider><WeeklyUsageRing slug={slug} /></LocaleProvider>);
}
const ring = () => screen.queryByTestId('usage-ring');
const fill = () => screen.getByTestId('usage-ring-fill');
const button = () => screen.getByTestId('usage-ring-button');

describe('WeeklyUsageRing: when it shows', () => {
  it('renders nothing for Orbital (no slug)', () => {
    act(() => setAgentAvailability([claude(quota('claude-code', 10, 83))]));
    renderRing(null);
    expect(ring()).toBeNull();
  });

  it('renders nothing for an agent with no snapshot', () => {
    act(() => setAgentAvailability([claude(undefined)]));
    renderRing('claude-code');
    expect(ring()).toBeNull();
  });

  it('renders nothing for an agent the feed does not know', () => {
    renderRing('claude-code');
    expect(ring()).toBeNull();
  });

  it('renders nothing for a stale reading (every window has reset since)', () => {
    act(() => setAgentAvailability([claude({
      ...quota('claude-code', 10, 83),
      windows: [
        { kind: 'five_hour', used_pct: 10, resets_at: ago(60) },
        { kind: 'weekly', used_pct: 83, resets_at: ago(30) },
      ],
    })]));
    renderRing('claude-code');
    expect(ring()).toBeNull();
  });

  it('renders nothing when the weekly window has reset, even with a live 5-hour one', () => {
    act(() => setAgentAvailability([claude({
      ...quota('claude-code', 10, 83),
      windows: [
        { kind: 'five_hour', used_pct: 10, resets_at: inH(2) },
        { kind: 'weekly', used_pct: 83, resets_at: ago(5) },
      ],
    })]));
    renderRing('claude-code');
    expect(ring()).toBeNull();
  });

  it('renders nothing with no weekly window at all', () => {
    act(() => setAgentAvailability([claude({
      ...quota('claude-code', 10, 83),
      windows: [{ kind: 'five_hour', used_pct: 10, resets_at: inH(2) }],
    })]));
    renderRing('claude-code');
    expect(ring()).toBeNull();
  });

  it('renders nothing for a not-ready agent', () => {
    act(() => setAgentAvailability([claude(quota('claude-code', 10, 83), { ready: false })]));
    renderRing('claude-code');
    expect(ring()).toBeNull();
  });
});

describe('WeeklyUsageRing: what it shows', () => {
  it('fills with the USED share of the week, in the normal tone', () => {
    act(() => setAgentAvailability([codex(quota('codex', 5, 25))]));
    renderRing('codex');
    expect(fill().dataset.pct).toBe('25');
    expect(fill().dataset.tone).toBe('ok');
    expect(button().getAttribute('aria-label')).toBe('Codex usage this week: 25% used');
  });

  it('amber under LOW_LEFT_PCT left of the week', () => {
    act(() => setAgentAvailability([claude(quota('claude-code', 10, 83))]));
    renderRing('claude-code');
    expect(fill().dataset.pct).toBe('83');
    expect(fill().dataset.tone).toBe('low');
  });

  it('red when the week is out', () => {
    act(() => setAgentAvailability([claude(quota('claude-code', 10, 100))]));
    renderRing('claude-code');
    expect(fill().dataset.pct).toBe('100');
    expect(fill().dataset.tone).toBe('out');
  });

  it('red when the snapshot says limited', () => {
    act(() => setAgentAvailability([claude(quota('claude-code', 40, 50, { limited: true }))]));
    renderRing('claude-code');
    expect(fill().dataset.tone).toBe('out');
  });

  it('limited by the 5-hour window while the week is fine: red, not healthy', () => {
    act(() => setAgentAvailability([claude(quota('claude-code', 100, 30))]));
    renderRing('claude-code');
    // Still the week's share; the colour carries the limit.
    expect(fill().dataset.pct).toBe('30');
    expect(fill().dataset.tone).toBe('out');
    expect(button().getAttribute('aria-label')).toBe('Claude Code usage: limit reached');
  });

  it('a limit whose window has since reset no longer reads as limited', () => {
    act(() => setAgentAvailability([claude({
      ...quota('claude-code', 100, 30, { limited: true }),
      windows: [
        { kind: 'five_hour', used_pct: 100, resets_at: ago(10) },
        { kind: 'weekly', used_pct: 30, resets_at: inH(48) },
      ],
    })]));
    renderRing('claude-code');
    expect(fill().dataset.tone).toBe('ok');
  });
});

describe('WeeklyUsageRing: follows the picker and the feed', () => {
  it('changes at once when the agent changes, and goes for Orbital', () => {
    act(() => setAgentAvailability([
      claude(quota('claude-code', 10, 83)), codex(quota('codex', 5, 25)),
    ]));
    const { rerender } = renderRing('claude-code');
    expect(fill().dataset.pct).toBe('83');
    rerender(<LocaleProvider><WeeklyUsageRing slug="codex" /></LocaleProvider>);
    expect(fill().dataset.pct).toBe('25');
    rerender(<LocaleProvider><WeeklyUsageRing slug={null} /></LocaleProvider>);
    expect(ring()).toBeNull();
  });

  it('a quota push updates it live', () => {
    act(() => setAgentAvailability([codex(quota('codex', 5, 25))]));
    renderRing('codex');
    act(() => applyQuotaUpdate('codex', quota('codex', 5, 40)));
    expect(fill().dataset.pct).toBe('40');
    act(() => applyQuotaUpdate('codex', null));
    expect(ring()).toBeNull();
  });
});

describe('WeeklyUsageRing: hover card', () => {
  it('hover shows the pin menu card with both windows', () => {
    act(() => setAgentAvailability([claude(quota('claude-code', 10, 83))]));
    renderRing('claude-code');
    expect(screen.queryByTestId('pin-quota-card')).toBeNull();
    fireEvent.mouseEnter(ring()!);
    const card = screen.getByTestId('pin-quota-card');
    expect(card.textContent).toContain('Claude Code usage');
    expect(card.textContent).toContain('5-hour window');
    expect(card.textContent).toContain('Weekly');
    expect(card.textContent).toContain('17% left');
    expect(card.textContent).toContain('90% left');
    fireEvent.mouseLeave(ring()!);
    expect(screen.queryByTestId('pin-quota-card')).toBeNull();
  });

  it('keyboard focus opens it, Escape and blur close it', () => {
    act(() => setAgentAvailability([codex(quota('codex', 5, 25))]));
    renderRing('codex');
    fireEvent.focus(button());
    expect(screen.getByTestId('pin-quota-card').textContent).toContain('Codex usage');
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByTestId('pin-quota-card')).toBeNull();
    fireEvent.focus(button());
    fireEvent.blur(button());
    expect(screen.queryByTestId('pin-quota-card')).toBeNull();
  });

  it('a tap pins it open and a second tap closes it', () => {
    act(() => setAgentAvailability([codex(quota('codex', 5, 25))]));
    renderRing('codex');
    fireEvent.click(button());
    expect(screen.getByTestId('pin-quota-card')).toBeTruthy();
    fireEvent.click(button());
    expect(screen.queryByTestId('pin-quota-card')).toBeNull();
  });
});

describe('WeeklyUsageRing: the phone composer (phoneOnlyWhenLow)', () => {
  const renderPhone = () => render(
    <LocaleProvider><WeeklyUsageRing slug="claude-code" phoneOnlyWhenLow /></LocaleProvider>);

  it('a week with room left hides on a phone (max-md), shows on a desktop', () => {
    act(() => setAgentAvailability([claude(quota('claude-code', 10, 40))]));
    renderPhone();
    expect(fill().getAttribute('data-tone')).toBe('ok');
    expect(ring()!.className).toContain('max-md:hidden');
  });

  it('a week running low shows on a phone', () => {
    act(() => setAgentAvailability([claude(quota('claude-code', 10, 90))]));
    renderPhone();
    expect(fill().getAttribute('data-tone')).toBe('low');
    expect(ring()!.className).not.toContain('max-md:hidden');
  });

  it('a limit in force shows on a phone', () => {
    act(() => setAgentAvailability([claude(quota('claude-code', 100, 40, { limited: true }))]));
    renderPhone();
    expect(fill().getAttribute('data-tone')).toBe('out');
    expect(ring()!.className).not.toContain('max-md:hidden');
  });

  it('without the flag (the Workbench) the ring never hides by width', () => {
    act(() => setAgentAvailability([claude(quota('claude-code', 10, 40))]));
    renderRing('claude-code');
    expect(ring()!.className).not.toContain('max-md:hidden');
  });
});
