// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * Spec 074 — the composer "Talking to" pin control and the target-resolution
 * precedence rule.
 *
 * Covers the spec's Vitest list for this surface:
 *  - dropdown renders Orbital + every installed sub-agent, and renders
 *    NOTHING when no sub-agents are installed;
 *  - selection payloads: an agent → its slug, Orbital → null (the unpin);
 *  - target resolution (spec 091): the sticky pin, else management. A
 *    leading `@slug` is plain text — it never picks a target, and `@orbital`
 *    is no longer a one-message aside while pinned.
 */

import { render, screen, cleanup, fireEvent, act, within } from '@testing-library/react';
import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest';

const apiMock = vi.hoisted(() => vi.fn());
vi.mock('../config', () => ({ api: apiMock }));

import PinTargetSelect, { resolveSendTarget } from './PinTargetSelect';
import {
  __resetAgentAvailability,
  applyQuotaUpdate,
  setAgentAvailability,
} from '../hooks/useAgentAvailability';
import { LocaleProvider } from '../i18n/LocaleContext';
import type { AgentAvailability, QuotaSnapshot } from '../types';

beforeEach(() => {
  apiMock.mockReset();
  // Menu open re-fetches availability; by default the daemon is unreachable,
  // which must leave the loaded state alone.
  apiMock.mockRejectedValue(new Error('offline'));
});

afterEach(() => {
  cleanup();
  act(() => __resetAgentAvailability());
  vi.useRealTimers();
});

const AGENTS = [
  { slug: 'claude-code', name: 'Claude Code' },
  { slug: 'codex', name: 'Codex' },
];

describe('resolveSendTarget', () => {
  it('unpinned → management', () => {
    expect(resolveSendTarget('hello there', null)).toEqual({
      target: undefined, content: 'hello there', pinned: false,
    });
  });

  it('pinned → the pinned worker, pinned=true', () => {
    expect(resolveSendTarget('hello there', 'codex')).toEqual({
      target: 'codex', content: 'hello there', pinned: true,
    });
  });

  it('a leading @slug to Orbital is sent verbatim to Orbital (no target)', () => {
    expect(resolveSendTarget('@codex do the thing', null)).toEqual({
      target: undefined, content: '@codex do the thing', pinned: false,
    });
  });

  it('a leading @slug never overrides the pin — the pinned worker gets it verbatim', () => {
    expect(resolveSendTarget('@claude-code do the thing', 'codex')).toEqual({
      target: 'codex', content: '@claude-code do the thing', pinned: true,
    });
  });

  it('@orbital while pinned is plain text to the pinned worker (no aside)', () => {
    expect(resolveSendTarget('@orbital status update please', 'codex')).toEqual({
      target: 'codex', content: '@orbital status update please', pinned: true,
    });
  });
});

describe('PinTargetSelect', () => {
  /** The composer trigger (layout 2b): logo + name + chevron. */
  const trigger = () =>
    screen.getByRole('button', { name: 'Choose who this chat talks to' });

  it('tags a beta agent "Beta" in the menu, and only that one', () => {
    render(
      <PinTargetSelect
        agents={[...AGENTS, { slug: 'qwen-code', name: 'Qwen Code', beta: true }]}
        value={null}
        onChange={() => {}}
      />,
    );
    fireEvent.click(trigger());
    const qwen = screen.getByRole('option', { name: /Qwen Code/ });
    expect(within(qwen).getByTestId('beta-badge')).toHaveTextContent('Beta');
    expect(screen.getAllByTestId('beta-badge')).toHaveLength(1);
  });

  it('renders nothing when no sub-agents are installed', () => {
    const { container } = render(
      <PinTargetSelect agents={[]} value={null} onChange={() => {}} />,
    );
    expect(container.innerHTML).toBe('');
  });

  it('shows the Orbital mark at rest and the pinned agent mark while pinned', () => {
    const { rerender } = render(
      <PinTargetSelect agents={AGENTS} value={null} onChange={() => {}} />,
    );
    // No agentHandle → the avatar resolves to Orbital's own mark.
    const restAvatar = trigger().querySelector('[data-testid="pin-mark"]');
    expect(restAvatar?.getAttribute('data-agent-handle') ?? null).toBeNull();
    expect(trigger().dataset.tip).toBe('Orbital — manager');
    expect(trigger()).not.toHaveAttribute('title');

    rerender(<PinTargetSelect agents={AGENTS} value="codex" onChange={() => {}} />);
    const pinnedAvatar = trigger().querySelector('[data-testid="pin-mark"]');
    expect(pinnedAvatar?.getAttribute('data-agent-handle')).toBe('codex');
    expect(trigger().dataset.tip).toBe('Codex — direct chat, Orbital stays out');
  });

  it('names who the chat talks to beside the logo; Orbital at rest (layout 2b)', () => {
    const { rerender } = render(
      <PinTargetSelect agents={AGENTS} value={null} onChange={() => {}} />,
    );
    expect(screen.getByTestId('pin-name').textContent).toBe('Orbital');
    rerender(<PinTargetSelect agents={AGENTS} value="codex" onChange={() => {}} />);
    expect(screen.getByTestId('pin-name').textContent).toBe('Codex');
    // A narrow composer keeps the logo and drops the name.
    expect(screen.getByTestId('pin-name').className).toContain('@max-[400px]/composer:hidden');
    // A popup trigger: Esc-to-stop yields to it while it is open.
    expect(trigger().getAttribute('aria-haspopup')).toBe('listbox');
  });

  it('shows the other ready agents beside the current one, at most two', () => {
    const agents = ['claude-code', 'codex', 'cursor', 'pi', 'kimi-code'].map((slug) => ({ slug, name: slug }));
    const stack = () => [...(screen.queryByTestId('pin-others')?.children ?? [])].map((e) => e.getAttribute('data-agent'));
    const avail = (over: Record<string, object> = {}) => act(() => setAgentAvailability(
      agents.map((a) => ({ ...a, installed: true, ready: true, ...over[a.slug] }))));
    const { rerender } = render(<PinTargetSelect agents={agents} value="codex" onChange={() => {}} managerReady={false} />);
    // Readiness not known yet: nothing is claimed.
    expect(stack()).toEqual([]);
    avail({ cursor: { ready: false }, pi: { update_needed: true } });
    expect(stack()).toEqual(['claude-code', 'kimi-code']);
    // Orbital, when it has a model, is one of the others.
    rerender(<PinTargetSelect agents={agents} value="codex" onChange={() => {}} managerReady />);
    expect(stack()).toEqual(['claude-code', 'kimi-code']);
    avail({ cursor: { ready: false }, pi: { ready: false }, 'kimi-code': { ready: false } });
    expect(stack()).toEqual(['claude-code', 'orbital']);
    avail();
    expect(stack()).toEqual(['claude-code', 'cursor']);
    // Once the session has a message, the current agent alone.
    rerender(<PinTargetSelect agents={agents} value="codex" onChange={() => {}} managerReady showOthers={false} />);
    expect(stack()).toEqual([]);
    // Nobody else is ready: the control is the current agent alone.
    rerender(<PinTargetSelect agents={[agents[1]]} value="codex" onChange={() => {}} managerReady={false} />);
    expect(screen.queryByTestId('pin-others')).toBeNull();
  });

  it('the standalone control (queue, automations) stays a logo-only pill', () => {
    render(<PinTargetSelect agents={AGENTS} value="codex" onChange={() => {}} variant="standalone" />);
    expect(screen.queryByTestId('pin-name')).toBeNull();
    expect(trigger().querySelector('[data-testid="message-avatar"]')?.getAttribute('data-agent-handle')).toBe('codex');
  });

  it('opens a menu listing Orbital plus every installed agent', () => {
    render(
      <PinTargetSelect agents={AGENTS} value={null} onChange={() => {}} />,
    );
    expect(screen.queryByRole('listbox')).toBeNull();
    fireEvent.click(trigger());
    const options = screen.getAllByRole('option');
    // Spec 099 mockup: "Manager" and a check column on every row. With no
    // availability loaded there is no usage text at all (unknown ≠ fine).
    expect(options.map((o) => o.textContent)).toEqual([
      'OrbitalManager✓', 'Claude Code', 'Codex',
    ]);
  });

  it('selecting an agent fires onChange with its slug and closes the menu', () => {
    const onChange = vi.fn();
    render(
      <PinTargetSelect agents={AGENTS} value={null} onChange={onChange} />,
    );
    fireEvent.click(trigger());
    fireEvent.click(screen.getByRole('option', { name: /Codex/ }));
    expect(onChange).toHaveBeenCalledWith('codex');
    expect(screen.queryByRole('listbox')).toBeNull();
  });

  it('selecting Orbital fires onChange(null) — the unpin', () => {
    const onChange = vi.fn();
    render(
      <PinTargetSelect agents={AGENTS} value="codex" onChange={onChange} />,
    );
    fireEvent.click(trigger());
    fireEvent.click(screen.getByRole('option', { name: /Orbital/ }));
    expect(onChange).toHaveBeenCalledWith(null);
  });

  it('a stale pin (agent no longer installed) still renders so it can be cleared', () => {
    render(
      <PinTargetSelect agents={AGENTS} value="gone-agent" onChange={() => {}} />,
    );
    const avatar = trigger().querySelector('[data-testid="pin-mark"]');
    expect(avatar?.getAttribute('data-agent-handle')).toBe('gone-agent');
    fireEvent.click(trigger());
    // The bare slug is appended as a selectable row.
    expect(screen.getByRole('option', { name: /gone-agent/ })).toBeTruthy();
  });

  it('Escape closes the menu without selecting', () => {
    const onChange = vi.fn();
    render(
      <PinTargetSelect agents={AGENTS} value={null} onChange={onChange} />,
    );
    fireEvent.click(trigger());
    expect(screen.getByRole('listbox')).toBeTruthy();
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('listbox')).toBeNull();
    expect(onChange).not.toHaveBeenCalled();
  });

  describe('in a window too narrow for the menu and its card', () => {
    const place = (left: number, right: number) =>
      vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect')
        .mockReturnValue({ left, right } as DOMRect);
    const width = window.innerWidth;

    beforeEach(() => { window.innerWidth = 929; });
    afterEach(() => {
      window.innerWidth = width;
      vi.restoreAllMocks();
    });

    it('slides left so the card stays on screen', () => {
      place(498, 1106);
      render(<PinTargetSelect agents={AGENTS} value="codex" onChange={() => {}} />);
      fireEvent.click(trigger());
      expect(screen.getByRole('listbox').parentElement!.style.transform).toBe('translateX(-185px)');
    });

    it('never slides past the left edge', () => {
      place(100, 1300);
      render(<PinTargetSelect agents={AGENTS} value="codex" onChange={() => {}} />);
      fireEvent.click(trigger());
      expect(screen.getByRole('listbox').parentElement!.style.transform).toBe('translateX(-92px)');
    });

    it('stays put when everything fits', () => {
      place(258, 866);
      render(<PinTargetSelect agents={AGENTS} value="codex" onChange={() => {}} />);
      fireEvent.click(trigger());
      expect(screen.getByRole('listbox').parentElement!.style.transform).toBe('');
    });
  });

  // Hal's report (2026-12-19): in the Workbench's docked chat pane (500px,
  // overflow hidden) the menu was fitted to the window, not the pane, and the
  // pane cut its left side off: logos and names gone. (`overflowX`, not the
  // `overflow` shorthand: jsdom does not expand it into the computed style.)
  describe('inside a host that clips its overflow (the docked Workbench pane)', () => {
    const width = window.innerWidth;
    beforeEach(() => { window.innerWidth = 2560; });
    afterEach(() => {
      window.innerWidth = width;
      vi.restoreAllMocks();
    });

    const renderInPane = () => {
      render(
        <div data-testid="pane" style={{ overflowX: 'hidden' }}>
          <div data-testid="unclipped">
            <PinTargetSelect agents={AGENTS} value="codex" onChange={() => {}} />
          </div>
        </div>,
      );
      const pane = screen.getByTestId('pane');
      // The pane spans 2060–2560; the menu (+ card) opens at the composer's
      // left (2076) and is 608 wide, so it runs 124px past the pane's right.
      vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
        if (this === pane) return { left: 2060, right: 2560 } as DOMRect;
        if (this.querySelector(':scope > [role="listbox"]')) return { left: 2076, right: 2684 } as DOMRect;
        return { left: 0, right: 0 } as DOMRect;
      });
      fireEvent.click(trigger());
      return screen.getByRole('listbox').parentElement!;
    };

    it('fits the menu to the pane, never past its left edge', () => {
      // 2684 - (2560 - 8) = 132 would fit the right edge, but the left edge
      // allows only 2076 - (2060 + 8) = 8: the left side of every row stays.
      expect(renderInPane().style.transform).toBe('translateX(-8px)');
    });

    it('slides back inside a pane that ends before the window does', () => {
      render(
        <div data-testid="pane" style={{ overflowX: 'hidden' }}>
          <PinTargetSelect agents={AGENTS} value="codex" onChange={() => {}} />
        </div>,
      );
      const pane = screen.getByTestId('pane');
      vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
        if (this === pane) return { left: 1000, right: 1500 } as DOMRect;
        if (this.querySelector(':scope > [role="listbox"]')) return { left: 1116, right: 1540 } as DOMRect;
        return { left: 0, right: 0 } as DOMRect;
      });
      fireEvent.click(trigger());
      // 1540 - (1500 - 8) = 48; the left edge allows 1116 - 1008 = 108.
      expect(screen.getByRole('listbox').parentElement!.style.transform).toBe('translateX(-48px)');
      // Room for the 300px menu: it keeps its own width.
      expect(screen.getByRole('listbox').style.maxWidth).toBe('');
    });

    it('a pane narrower than the menu: the menu takes the room there is', () => {
      render(
        <div data-testid="pane" style={{ overflowX: 'hidden' }}>
          <PinTargetSelect agents={AGENTS} value="codex" onChange={() => {}} />
        </div>,
      );
      const pane = screen.getByTestId('pane');
      vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
        if (this === pane) return { left: 556, right: 792 } as DOMRect;
        if (this.querySelector(':scope > [role="listbox"]')) return { left: 572, right: 792 } as DOMRect;
        return { left: 0, right: 0 } as DOMRect;
      });
      fireEvent.click(trigger());
      const list = screen.getByRole('listbox');
      // 236px pane, 8px clear each side.
      expect(list.style.maxWidth).toBe('220px');
      expect(list.style.minWidth).toBe('220px');
      expect(list.parentElement!.style.transform).toBe('translateX(-8px)');
    });
  });
});


// ---------------------------------------------------------------------------
// Keyless onboarding (contract §4) — no key, so Orbital cannot run
// ---------------------------------------------------------------------------

describe('PinTargetSelect — managerReady=false', () => {
  const trigger = () =>
    screen.getByRole('button', { name: 'Choose who this chat talks to' });

  function captureOpenSettings() {
    const events: CustomEvent[] = [];
    const listener = (e: Event) => events.push(e as CustomEvent);
    window.addEventListener('open-global-settings', listener);
    return { events, stop: () => window.removeEventListener('open-global-settings', listener) };
  }

  it('keeps Orbital first, with an "API key required" pill instead of the role', () => {
    render(
      <PinTargetSelect agents={AGENTS} value="codex" onChange={() => {}} managerReady={false} />,
    );
    fireEvent.click(trigger());
    const options = screen.getAllByRole('option');
    expect(options[0].textContent).toContain('Orbital');
    expect(screen.getByTestId('pin-orbital-key-required').textContent).toBe('API key required');
    expect(options[0].textContent).not.toContain('Manager');
  });

  it('choosing Orbital opens Global Settings at the LLM section and does not unpin', () => {
    const onChange = vi.fn();
    const cap = captureOpenSettings();
    try {
      render(
        <PinTargetSelect agents={AGENTS} value="codex" onChange={onChange} managerReady={false} />,
      );
      fireEvent.click(trigger());
      fireEvent.click(screen.getByRole('option', { name: /Orbital/ }));
      expect(onChange).not.toHaveBeenCalled();
      expect(cap.events).toHaveLength(1);
      expect(cap.events[0].detail).toEqual({ section: 'llm' });
      expect(screen.queryByRole('listbox')).toBeNull();
    } finally {
      cap.stop();
    }
  });

  it('workers stay selectable', () => {
    const onChange = vi.fn();
    render(
      <PinTargetSelect agents={AGENTS} value="codex" onChange={onChange} managerReady={false} />,
    );
    fireEvent.click(trigger());
    fireEvent.click(screen.getByRole('option', { name: /Claude Code/ }));
    expect(onChange).toHaveBeenCalledWith('claude-code');
  });

  it('with a key (the default) Orbital is the ordinary unpin and shows no pill', () => {
    const onChange = vi.fn();
    const cap = captureOpenSettings();
    try {
      render(<PinTargetSelect agents={AGENTS} value="codex" onChange={onChange} />);
      fireEvent.click(trigger());
      expect(screen.queryByTestId('pin-orbital-key-required')).toBeNull();
      fireEvent.click(screen.getByRole('option', { name: /Orbital/ }));
      expect(onChange).toHaveBeenCalledWith(null);
      expect(cap.events).toHaveLength(0);
    } finally {
      cap.stop();
    }
  });

  it('zh pill copy', () => {
    window.localStorage.setItem('orbital.locale', 'zh');
    try {
      render(
        <LocaleProvider>
          <PinTargetSelect agents={AGENTS} value="codex" onChange={() => {}} managerReady={false} />
        </LocaleProvider>,
      );
      fireEvent.click(screen.getAllByRole('button')[0]);
      expect(screen.getByTestId('pin-orbital-key-required').textContent).toBe('需要 API 密钥');
    } finally {
      window.localStorage.removeItem('orbital.locale');
    }
  });
});

// ---------------------------------------------------------------------------
// Spec 099 — availability dot, usage line, hover card
// ---------------------------------------------------------------------------

describe('PinTargetSelect — usage + availability (spec 099)', () => {
  const NOW = new Date('2026-09-27T19:00:00');
  const inH = (h: number) => new Date(NOW.getTime() + h * 3600_000).toISOString();
  const ago = (m: number) => new Date(NOW.getTime() - m * 60_000).toISOString();

  const quota = (agent: string, five: number, week: number,
    extra: Partial<QuotaSnapshot> = {}): QuotaSnapshot => ({
    agent, observed_at: ago(4), plan: null, limited: false,
    windows: [
      { kind: 'five_hour', used_pct: 100 - five, resets_at: inH(3) },
      { kind: 'weekly', used_pct: 100 - week, resets_at: inH(24 * 2 + 22) },
    ],
    ...extra,
  });

  const FOUR: AgentAvailability[] = [
    { slug: 'claude-code', name: 'Claude Code', installed: true, ready: true,
      quota: quota('claude-code', 21, 92) },
    { slug: 'codex', name: 'Codex', installed: true, ready: true,
      quota: quota('codex', 82, 97, { plan: 'plus', observed_at: ago(0) }) },
    { slug: 'cursor', name: 'Cursor', installed: true, ready: true },
    { slug: 'pi', name: 'Pi', installed: true, ready: false,
      missing_credentials: ['pi_auth'] },
  ];
  const ROWS = FOUR.map(({ slug, name }) => ({ slug, name }));

  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(NOW);
  });

  const trigger = () =>
    screen.getByRole('button', { name: 'Choose who this chat talks to' });
  const open = () => fireEvent.click(trigger());
  const line = (slug: string) => screen.getByTestId(`pin-quota-${slug}`);
  const dot = (slug: string) => screen.queryByTestId(`pin-dot-${slug}`);

  it('rows show what is left of the shown window, and no dot when healthy', () => {
    act(() => setAgentAvailability(FOUR));
    render(<PinTargetSelect agents={ROWS} value="claude-code" onChange={() => {}} />);
    open();
    expect(line('claude-code').textContent).toBe('5h · 21% left');
    expect(line('codex').textContent).toBe('5h · 82% left');
    expect(dot('claude-code')).toBeNull();
    expect(dot('codex')).toBeNull();
    // Cursor exposes no usage and its existing probe carries no plan tier.
    expect(screen.queryByTestId('pin-quota-cursor')).toBeNull();
    expect(dot('cursor')).toBeNull();
  });

  it('weekly replaces 5h when it is the tighter window', () => {
    act(() => setAgentAvailability([{ ...FOUR[0], quota: quota('claude-code', 64, 9) }]));
    render(<PinTargetSelect agents={ROWS.slice(0, 1)} value={null} onChange={() => {}} />);
    open();
    expect(line('claude-code').textContent).toBe('Week · 9% left');
    expect(line('claude-code').dataset.tone).toBe('low');
    expect(dot('claude-code')?.dataset.color).toBe('amber');
  });

  it('limit reached is red with the reset time', () => {
    act(() => setAgentAvailability([{ ...FOUR[0],
      quota: quota('claude-code', 0, 71, { limited: true }) }]));
    render(<PinTargetSelect agents={ROWS.slice(0, 1)} value={null} onChange={() => {}} />);
    open();
    expect(line('claude-code').textContent).toBe('Limit reached · 22:00');
    expect(line('claude-code').dataset.tone).toBe('out');
    expect(dot('claude-code')?.dataset.color).toBe('red');
  });

  it('any agent that hit its limit gets the red dot and the reset (spec 197)', () => {
    act(() => setAgentAvailability([
      { slug: 'cursor', name: 'Cursor', installed: true, ready: true,
        quota: { agent: 'cursor', observed_at: ago(1), plan: null, limited: true,
          windows: [], resets_at: inH(3) } },
      { slug: 'kimi-code', name: 'Kimi Code', installed: true, ready: true,
        quota: { agent: 'kimi-code', observed_at: ago(1), plan: null, limited: true,
          windows: [], resets_at: inH(-1) } },
    ]));
    render(<PinTargetSelect agents={[{ slug: 'cursor', name: 'Cursor' }, { slug: 'kimi-code', name: 'Kimi Code' }]}
      value="cursor" onChange={() => {}} />);
    open();
    expect(line('cursor').textContent).toBe('Limit reached · 22:00');
    expect(dot('cursor')?.dataset.color).toBe('red');
    // A passed reset is void: no mark at all.
    expect(screen.queryByTestId('pin-quota-kimi-code')).toBeNull();
    expect(dot('kimi-code')).toBeNull();
  });

  it('claude-code with no snapshot says so; a not-ready agent gets the grey dot', () => {
    act(() => setAgentAvailability([{ ...FOUR[0], quota: undefined }, FOUR[3]]));
    render(<PinTargetSelect agents={[ROWS[0], ROWS[3]]} value={null} onChange={() => {}} />);
    open();
    expect(line('claude-code').textContent).toBe('No reading yet');
    expect(line('pi').textContent).toBe('Needs login');
    expect(dot('pi')?.dataset.color).toBe('grey');
  });

  it('an installed-but-too-old agent reads "Needs update", not "Needs login" (spec 116)', () => {
    act(() => setAgentAvailability([{
      slug: 'claude-code', name: 'Claude Code', installed: true, ready: false,
      version: '2.1.100 (Claude Code)', update_needed: true, min_version: '2.1.114',
      // An old CLI reads signed-out too — the version branch must win.
      missing_credentials: ['claude_auth'],
    }]));
    render(<PinTargetSelect agents={ROWS.slice(0, 1)} value={null} onChange={() => {}} />);
    open();
    expect(line('claude-code').textContent).toBe('Needs update');
    expect(dot('claude-code')?.dataset.color).toBe('grey');
    fireEvent.mouseEnter(screen.getByRole('option', { name: /Claude Code/ }));
    const card = screen.getByTestId('pin-quota-card');
    expect(card.textContent).toContain(
      'Claude Code v2.1.100 is too old; Orbital needs 2.1.114 or newer.');
    expect(card.textContent).not.toContain('not signed in');
  });

  it('a region-refused agent names the region, not a login; the card carries the vendor words (2026-11-25)', () => {
    act(() => setAgentAvailability([{
      slug: 'antigravity', name: 'Antigravity', installed: true, ready: false,
      not_ready: { reason: 'region_unavailable', detail: 'You do not have a valid license of this product. (#3501)' },
    }]));
    render(<PinTargetSelect agents={[{ slug: 'antigravity', name: 'Antigravity' }]} value={null} onChange={() => {}} />);
    open();
    expect(line('antigravity').textContent).toBe('Not available in your region');
    expect(dot('antigravity')?.dataset.color).toBe('grey');
    fireEvent.mouseEnter(screen.getByRole('option', { name: /Antigravity/ }));
    const card = screen.getByTestId('pin-quota-card');
    expect(card.textContent).toContain('Not available in your region');
    expect(card.textContent).toContain('valid license of this product');
    expect(card.textContent).not.toContain('not signed in');
  });

  it('a signed-out reason (or an older daemon with none) still reads "Needs login"', () => {
    act(() => setAgentAvailability([
      { slug: 'codex', name: 'Codex', installed: true, ready: false, not_ready: { reason: 'signed_out', detail: null } },
      { slug: 'pi', name: 'Pi', installed: true, ready: false },
    ]));
    render(<PinTargetSelect agents={[{ slug: 'codex', name: 'Codex' }, { slug: 'pi', name: 'Pi' }]} value={null} onChange={() => {}} />);
    open();
    expect(line('codex').textContent).toBe('Needs login');
    expect(line('pi').textContent).toBe('Needs login');
  });

  /** Every option's accessible name, in menu order (testing-library computes it). */
  const optionNames = (root: HTMLElement) => {
    const names: string[] = [];
    within(root).queryAllByRole('option', { name: (n) => { names.push(n); return true; } });
    return names;
  };

  it('menu rows are named by their display name; the avatar and dot stay silent', () => {
    act(() => setAgentAvailability([
      { slug: 'codex', name: 'Codex', installed: true, ready: false, not_ready: { reason: 'signed_out', detail: null } },
      { slug: 'claude-code', name: 'Claude Code', installed: true, ready: true },
    ]));
    render(<PinTargetSelect agents={[{ slug: 'codex', name: 'Codex' }, { slug: 'claude-code', name: 'Claude Code' }]}
      value={null} onChange={() => {}} />);
    open();
    const listbox = screen.getByRole('listbox', { name: 'Choose who this chat talks to' });
    const codex = within(listbox).getByRole('option', { name: /^Codex/ });
    expect(codex.contains(dot('codex'))).toBe(true);
    within(listbox).getByRole('option', { name: /^Orbital/ });
    within(listbox).getByRole('option', { name: /^Claude Code/ });
    const names = optionNames(listbox);
    expect(names).toHaveLength(3);
    for (const name of names) {
      // No slug (img alt) or monogram ahead of the display name.
      expect(name).not.toMatch(/^[a-z]/);
      expect(name).not.toMatch(/^Orbital Orbital/);
    }
    // The status is read from the row's text, never from the dot image too.
    const codexName = names.find((n) => n.startsWith('Codex'))!;
    expect(codexName).not.toMatch(/^Codex Needs login Codex/);
    expect(codexName.split(/\s+/).filter((w) => w === 'codex')).toHaveLength(0);
  });

  it('an unknown pinned value is named once, without the avatar repeating it', () => {
    render(<PinTargetSelect agents={AGENTS} value="gone-agent" onChange={() => {}} />);
    open();
    const names = optionNames(screen.getByRole('listbox'));
    const gone = names.filter((n) => n.includes('gone-agent'));
    expect(gone).toHaveLength(1);
    expect(gone[0]).toMatch(/^gone-agent/);
    expect(gone[0].match(/gone-agent/g)).toHaveLength(1);
  });

  it('the running worker is the green working spinner, not a dot or a ping ring', () => {
    act(() => setAgentAvailability(FOUR));
    render(<PinTargetSelect agents={ROWS} value="codex" onChange={() => {}}
      runningSlugs={['codex']} />);
    open();
    expect(dot('codex')?.dataset.color).toBe('green');
    expect(dot('codex')?.dataset.pulse).toBe('true');
    // `.session-spin` (index.css) is the green working mark everywhere; it
    // sits in the dot's 13px box (9px dot + its 2px card ring).
    const spin = screen.getByTestId('pin-dot-codex-spin');
    expect(spin.className).toContain('session-spin');
    expect(dot('codex')!.className).toContain('w-[13px]');
    expect(dot('codex')!.className).not.toMatch(/bg-success\b/);
    expect(dot('codex')!.getAttribute('aria-label')).toBe('Running');
    expect(document.body.querySelector('[class*="animate-ping"]')).toBeNull();
    // An idle row keeps no mark at all.
    expect(dot('claude-code')).toBeNull();
  });

  it('collapsed control: a running pinned worker shows the spinner in the 11px corner box', () => {
    act(() => setAgentAvailability(FOUR));
    render(<PinTargetSelect agents={ROWS} value="codex" onChange={() => {}}
      runningSlugs={['codex']} />);
    const control = screen.getByTestId('pin-control-dot');
    expect(control.dataset.pulse).toBe('true');
    expect(control.className).toContain('w-[11px]');
    expect(screen.getByTestId('pin-control-dot-spin').className).toContain('session-spin');
    expect(document.body.querySelector('[class*="animate-ping"]')).toBeNull();
  });

  it('phone rows carry both windows, tighter first', () => {
    act(() => setAgentAvailability([{ ...FOUR[0], quota: quota('claude-code', 64, 9) }]));
    render(<PinTargetSelect agents={ROWS.slice(0, 1)} value={null} onChange={() => {}} />);
    open();
    const stack = screen.getByTestId('pin-quota-stack-claude-code');
    expect(Array.from(stack.children).map((c) => c.textContent))
      .toEqual(['Week · 9% left', '5h · 64% left']);
  });

  it('collapsed control: no dot when healthy, a corner dot when it needs attention', () => {
    act(() => setAgentAvailability(FOUR));
    const { rerender } = render(
      <PinTargetSelect agents={ROWS} value="claude-code" onChange={() => {}} />);
    expect(screen.queryByTestId('pin-control-dot')).toBeNull();
    act(() => applyQuotaUpdate('claude-code', quota('claude-code', 12, 88)));
    rerender(<PinTargetSelect agents={ROWS} value="claude-code" onChange={() => {}} />);
    expect(screen.getByTestId('pin-control-dot').dataset.color).toBe('amber');
    // Orbital (unpinned) never carries a dot.
    rerender(<PinTargetSelect agents={ROWS} value={null} onChange={() => {}} />);
    expect(screen.queryByTestId('pin-control-dot')).toBeNull();
  });

  it('the open menu shows the pinned worker\'s card; hovering a row switches it', () => {
    act(() => setAgentAvailability(FOUR));
    render(<PinTargetSelect agents={ROWS} value="claude-code" onChange={() => {}} />);
    open();
    const card = () => screen.getByTestId('pin-quota-card');
    expect(card().textContent).toContain('Claude Code usage');
    expect(card().textContent).toContain('5-hour window');
    expect(card().textContent).toContain('21% left · resets 22:00 (in 3h)');
    expect(card().textContent).toContain('Weekly');
    expect(card().textContent).toContain('Updated 4 min ago, from its last reply');

    fireEvent.mouseEnter(screen.getByRole('option', { name: /Codex/ }));
    expect(card().textContent).toContain('Codex usage');
    expect(card().textContent).toContain('Plus plan');
    expect(card().textContent).toContain('Updated just now');

    fireEvent.mouseEnter(screen.getByRole('option', { name: /Pi/ }));
    expect(card().textContent).toContain('Pi is installed but not signed in');

    fireEvent.mouseEnter(screen.getByRole('option', { name: /Orbital/ }));
    expect(screen.queryByTestId('pin-quota-card')).toBeNull();
  });

  it('hovering the collapsed control shows no usage card (the weekly ring beside it does); its tooltip names the agent', () => {
    act(() => setAgentAvailability(FOUR));
    render(<PinTargetSelect agents={ROWS} value="codex" onChange={() => {}} />);
    fireEvent.mouseEnter(trigger());
    expect(screen.queryByTestId('pin-quota-card')).toBeNull();
    expect(trigger().dataset.tip).toBe('Codex — direct chat, Orbital stays out');
    fireEvent.mouseLeave(trigger());
    expect(screen.queryByTestId('pin-quota-card')).toBeNull();
  });

  it('a window that reset since the reading shows no number', () => {
    act(() => setAgentAvailability([{ ...FOUR[0], quota: {
      ...quota('claude-code', 21, 92),
      windows: [
        { kind: 'five_hour', used_pct: 79, resets_at: inH(-1) },
        { kind: 'weekly', used_pct: 8, resets_at: inH(-0.5) },
      ] } }]));
    render(<PinTargetSelect agents={ROWS.slice(0, 1)} value="claude-code" onChange={() => {}} />);
    open();
    expect(line('claude-code').textContent).toBe('No current reading');
    expect(screen.getByTestId('pin-quota-card').textContent)
      .toContain('Reset since the last reading');
  });

  it('opening the menu refreshes availability, and a newer quota lands live', async () => {
    act(() => setAgentAvailability(FOUR));
    apiMock.mockResolvedValue(FOUR.map((a) => a.slug === 'codex'
      ? { ...a, quota: quota('codex', 40, 90, { plan: 'plus', observed_at: ago(0) }) } : a));
    render(<PinTargetSelect agents={ROWS} value="codex" onChange={() => {}} />);
    await act(async () => { open(); });
    expect(apiMock).toHaveBeenCalledWith('/api/v2/agents/available');
    expect(line('codex').textContent).toBe('5h · 40% left');
  });

  it('zh copy follows the mockup', () => {
    localStorage.setItem('orbital.locale', 'zh');
    try {
      act(() => setAgentAvailability([{ ...FOUR[0], quota: quota('claude-code', 64, 9) }]));
      render(
        <LocaleProvider>
          <PinTargetSelect agents={ROWS.slice(0, 1)} value={null} onChange={() => {}} />
        </LocaleProvider>,
      );
      fireEvent.click(screen.getByRole('button'));
      expect(line('claude-code').textContent).toBe('本周 · 剩余 9%');
    } finally {
      localStorage.removeItem('orbital.locale');
    }
  });
});

describe('PinTargetSelect — keyboard (2026-12-02)', () => {
  const TWO = [{ slug: 'claude-code', name: 'Claude Code' }, { slug: 'codex', name: 'Codex' }];
  const trigger = () => screen.getByRole('button', { name: 'Choose who this chat talks to' });
  const rows = () => within(screen.getByRole('listbox')).getAllByRole('option');
  const key = (k: string) => fireEvent.keyDown(document.activeElement!, { key: k });

  it('ArrowDown on the trigger opens the menu on the selected row; Up/Down wrap, Home/End jump', () => {
    render(<PinTargetSelect agents={TWO} value="claude-code" onChange={() => {}} />);
    trigger().focus();
    key('ArrowDown');
    expect(rows()).toHaveLength(3);
    expect(document.activeElement).toBe(rows()[1]); // the pinned agent's row
    key('ArrowDown');
    expect(document.activeElement).toBe(rows()[2]);
    key('ArrowDown');
    expect(document.activeElement).toBe(rows()[0]); // wraps
    key('ArrowUp');
    expect(document.activeElement).toBe(rows()[2]);
    key('Home');
    expect(document.activeElement).toBe(rows()[0]);
    key('End');
    expect(document.activeElement).toBe(rows()[2]);
  });

  it('ArrowUp on the trigger opens on the last row', () => {
    render(<PinTargetSelect agents={TWO} value={null} onChange={() => {}} />);
    trigger().focus();
    key('ArrowUp');
    expect(document.activeElement).toBe(rows()[2]);
  });

  it('a click-opened menu leaves the focus alone, and ArrowDown from the trigger then enters it', () => {
    render(<PinTargetSelect agents={TWO} value={null} onChange={() => {}} />);
    trigger().focus();
    fireEvent.click(trigger());
    expect(document.activeElement).toBe(trigger());
    key('ArrowDown');
    expect(document.activeElement).toBe(rows()[0]); // Orbital is selected
  });

  it('a pick from the keyboard closes the menu and returns the focus to the trigger', () => {
    const onChange = vi.fn();
    render(<PinTargetSelect agents={TWO} value={null} onChange={onChange} />);
    trigger().focus();
    key('ArrowDown');
    key('End');
    fireEvent.click(document.activeElement!); // Enter / Space on a button
    expect(onChange).toHaveBeenCalledWith('codex');
    expect(screen.queryByRole('listbox')).toBeNull();
    expect(document.activeElement).toBe(trigger());
  });

  it('Esc closes and returns the focus to the trigger', () => {
    render(<PinTargetSelect agents={TWO} value={null} onChange={() => {}} />);
    trigger().focus();
    key('ArrowDown');
    key('ArrowDown');
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('listbox')).toBeNull();
    expect(document.activeElement).toBe(trigger());
  });
});

// ---------------------------------------------------------------------------
// Spec 212 — several accounts under one agent (layout B)
// ---------------------------------------------------------------------------

describe('PinTargetSelect — accounts (spec 212)', () => {
  const NOW = new Date('2026-12-09T14:00:00');
  const inH = (h: number) => new Date(NOW.getTime() + h * 3600_000).toISOString();
  const q = (fiveLeft: number, extra: Partial<QuotaSnapshot> = {}): QuotaSnapshot => ({
    agent: 'claude-code', observed_at: inH(-0.05), plan: 'max', limited: false,
    windows: [
      { kind: 'five_hour', used_pct: 100 - fiveLeft, resets_at: inH(3) },
      { kind: 'weekly', used_pct: 20, resets_at: inH(50) },
    ],
    ...extra,
  });
  const LIMITED = q(0, { limited: true, resets_at: inH(8) });

  const one: AgentAvailability = {
    slug: 'codex', name: 'Codex', installed: true, ready: true, quota: q(80),
    accounts: [{ id: 'home', label: null, email: 'me@x.com', is_default: true, signed_in: true, avoided: false, quota: q(80) }],
  };
  const two: AgentAvailability = {
    slug: 'claude-code', name: 'Claude Code', installed: true, ready: true, quota: q(62),
    accounts: [
      { id: 'home', label: null, email: 'firstname.lastname@longco.com', is_default: true, signed_in: true, avoided: false, quota: q(62) },
      { id: 'b', label: '林小舟', email: 'lin@gmail.com', is_default: false, signed_in: true, avoided: true, quota: LIMITED },
    ],
  };
  const ROWS = [{ slug: 'claude-code', name: 'Claude Code' }, { slug: 'codex', name: 'Codex' }];

  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(NOW);
    act(() => setAgentAvailability([two, one]));
  });

  const trigger = () => screen.getByRole('button', { name: 'Choose who this chat talks to' });
  const row = (name: RegExp) => screen.getByRole('option', { name });
  const pill = (slug: string) => screen.queryByTestId(`pin-account-pill-${slug}`);

  it('one account: no pill and no account label; a click sends the agent alone', () => {
    const onChange = vi.fn();
    render(<PinTargetSelect agents={ROWS} value="codex" onChange={onChange} sessionAccounts={{}} />);
    expect(screen.getByTestId('pin-name').textContent).toBe('Codex');
    fireEvent.click(trigger());
    expect(pill('codex')).toBeNull();
    fireEvent.click(row(/^Codex/));
    expect(onChange).toHaveBeenCalledWith('codex');
    expect(onChange.mock.calls[0]).toHaveLength(1);
  });

  it('two accounts: the pill and the composer label show the account', () => {
    render(<PinTargetSelect agents={ROWS} value="claude-code" onChange={() => {}} sessionAccounts={{ 'claude-code': 'home' }} />);
    expect(screen.getByTestId('pin-name').textContent).toBe('firstname.lastname');
    fireEvent.click(trigger());
    expect(pill('claude-code')?.textContent).toContain('firstname.lastname');
  });

  it("a row shows the params GET's account — its usage and dot — and a click sends that id", () => {
    const onChange = vi.fn();
    // The session is on Codex; Claude Code's row shows the account this
    // session last used with it (the daemon says b), not the default.
    render(<PinTargetSelect agents={ROWS} value="codex" onChange={onChange} sessionAccounts={{ 'claude-code': 'b' }} />);
    fireEvent.click(trigger());
    expect(pill('claude-code')?.textContent).toContain('林小舟');
    expect(screen.getByTestId('pin-quota-claude-code').textContent).toBe('Limit reached · 22:00');
    expect(screen.getByTestId('pin-dot-claude-code').dataset.color).toBe('red');
    fireEvent.click(row(/^Claude Code/));
    expect(onChange).toHaveBeenCalledWith('claude-code', 'b');
  });

  it('with no answer for the agent the row shows, and sends, the default', () => {
    const onChange = vi.fn();
    render(<PinTargetSelect agents={ROWS} value={null} onChange={onChange} sessionAccounts={{}} />);
    fireEvent.click(trigger());
    expect(pill('claude-code')?.textContent).toContain('firstname.lastname');
    fireEvent.click(row(/^Claude Code/));
    expect(onChange).toHaveBeenCalledWith('claude-code', 'home');
  });

  it('the pill lists every account; an avoided (limited) one is still listed and pickable', () => {
    const onChange = vi.fn();
    render(<PinTargetSelect agents={ROWS} value="claude-code" onChange={onChange} sessionAccounts={{ 'claude-code': 'home' }} />);
    fireEvent.click(trigger());
    fireEvent.click(pill('claude-code')!);
    const list = screen.getByRole('listbox', { name: 'Claude Code accounts' });
    const opts = within(list).getAllByRole('option');
    expect(opts).toHaveLength(2);
    expect(opts[0].getAttribute('aria-selected')).toBe('true');
    expect(opts[0].textContent).toContain('✓');
    expect(opts[1].textContent).toContain('林小舟');
    expect(opts[1].textContent).toContain('Limit reached · 22:00');
    expect(opts[1].textContent).not.toContain('✓');
    fireEvent.click(opts[1]);
    expect(onChange).toHaveBeenCalledWith('claude-code', 'b');
    expect(screen.queryByRole('listbox')).toBeNull();
  });

  it('no ✓ in the list of an agent this session is not on', () => {
    render(<PinTargetSelect agents={ROWS} value={null} onChange={() => {}} sessionAccounts={{ 'claude-code': 'home' }} />);
    fireEvent.click(trigger());
    fireEvent.click(pill('claude-code')!);
    const opts = within(screen.getByRole('listbox', { name: 'Claude Code accounts' })).getAllByRole('option');
    expect(opts.every((o) => o.getAttribute('aria-selected') === 'false')).toBe(true);
  });

  it('the pill turns accent when its account is limited and another one is free', () => {
    act(() => setAgentAvailability([{ ...two, accounts: [two.accounts![1], { ...two.accounts![0], is_default: false }] }, one]));
    render(<PinTargetSelect agents={ROWS} value="claude-code" onChange={() => {}} sessionAccounts={{ 'claude-code': 'b' }} />);
    fireEvent.click(trigger());
    expect(pill('claude-code')?.dataset.way).toBe('true');
  });

  it('keys: → opens the list on this session\'s account, Enter picks, ← goes back to the row', () => {
    const onChange = vi.fn();
    render(<PinTargetSelect agents={ROWS} value="claude-code" onChange={onChange} sessionAccounts={{ 'claude-code': 'b' }} />);
    trigger().focus();
    fireEvent.keyDown(trigger(), { key: 'ArrowDown' });
    const claudeRow = row(/^Claude Code/);
    expect(document.activeElement).toBe(claudeRow);
    fireEvent.keyDown(claudeRow, { key: 'ArrowRight' });
    const list = screen.getByRole('listbox', { name: 'Claude Code accounts' });
    expect(document.activeElement).toBe(within(list).getAllByRole('option')[1]);
    fireEvent.keyDown(document.activeElement!, { key: 'ArrowLeft' });
    expect(screen.queryByRole('listbox', { name: 'Claude Code accounts' })).toBeNull();
    expect(document.activeElement).toBe(row(/^Claude Code/));
    fireEvent.keyDown(document.activeElement!, { key: 'ArrowRight' });
    fireEvent.keyDown(document.activeElement!, { key: 'ArrowUp' });
    fireEvent.click(document.activeElement!);
    expect(onChange).toHaveBeenCalledWith('claude-code', 'home');
  });

  it('Esc in the list closes only the list; a second Esc closes the menu', () => {
    render(<PinTargetSelect agents={ROWS} value="claude-code" onChange={() => {}} sessionAccounts={{}} />);
    fireEvent.click(trigger());
    fireEvent.click(pill('claude-code')!);
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('listbox', { name: 'Claude Code accounts' })).toBeNull();
    expect(screen.getByRole('listbox')).toBeTruthy();
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('listbox')).toBeNull();
  });

  it("the hover card names the row's account", () => {
    render(<PinTargetSelect agents={ROWS} value="claude-code" onChange={() => {}} sessionAccounts={{ 'claude-code': 'b' }} />);
    fireEvent.click(trigger());
    expect(screen.getByTestId('pin-card-account').textContent).toBe('林小舟 · lin@gmail.com');
  });

  it('the standalone control (queue, automations) shows no account surface', () => {
    render(<PinTargetSelect agents={ROWS} value="claude-code" onChange={() => {}} variant="standalone" />);
    fireEvent.click(trigger());
    expect(pill('claude-code')).toBeNull();
  });
});
