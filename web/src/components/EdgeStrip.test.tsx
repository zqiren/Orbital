// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { act, render, screen, cleanup, fireEvent } from '@testing-library/react';
import type { ComponentProps } from 'react';
import type { Project, AgentRunStatus } from '../types';
import EdgeStrip from './EdgeStrip';

afterEach(() => {
  cleanup();
});

function makeProject(id: string): Project {
  return {
    project_id: id,
    name: id,
    workspace: `/tmp/${id}`,
    model: 'claude-3-5-sonnet',
    api_key: '',
    base_url: null,
    autonomy: 'hands_off',
    instructions: '',
  };
}

const projects: Project[] = [makeProject('proj-1'), makeProject('proj-2'), makeProject('proj-3')];

function renderStrip(overrides: Partial<ComponentProps<typeof EdgeStrip>> = {}) {
  const onTogglePin = vi.fn();
  const props: ComponentProps<typeof EdgeStrip> = {
    projects,
    currentProjectId: 'proj-1',
    agentStatuses: {} as Record<string, AgentRunStatus>,
    pendingApprovals: {},
    pinned: false,
    onTogglePin,
    children: (
      <div data-testid="flyout-content">
        <button type="button">Row</button>
      </div>
    ),
    ...overrides,
  };
  const view = render(<EdgeStrip {...props} />);
  return {
    onTogglePin,
    /** Re-render with the owner's new `pinned` value, the way App does after a toggle. */
    setPinned(pinned: boolean) {
      view.rerender(<EdgeStrip {...props} pinned={pinned} />);
    },
  };
}

function getWrapper() {
  return screen.getByTestId('edge-strip-wrapper');
}

function getStrip() {
  return screen.getByRole('button', { name: 'Projects' });
}

function getFlyout() {
  // The flyout wrapper is the direct parent of the children we render into it.
  return screen.getByTestId('flyout-content').parentElement as HTMLElement;
}

describe('EdgeStrip — hover-intent', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it('opens the flyout after 120ms of hover on the strip', () => {
    renderStrip();
    const strip = getStrip();
    expect(strip).toHaveAttribute('aria-expanded', 'false');

    fireEvent.mouseEnter(strip);
    act(() => {
      vi.advanceTimersByTime(119);
    });
    expect(strip).toHaveAttribute('aria-expanded', 'false');

    act(() => {
      vi.advanceTimersByTime(1);
    });
    expect(strip).toHaveAttribute('aria-expanded', 'true');
  });

  it('does not open on a brush-past shorter than the open delay', () => {
    renderStrip();
    const strip = getStrip();

    fireEvent.mouseEnter(strip);
    act(() => {
      vi.advanceTimersByTime(50);
    });
    fireEvent.mouseLeave(strip);
    act(() => {
      vi.advanceTimersByTime(200);
    });

    expect(strip).toHaveAttribute('aria-expanded', 'false');
  });

  it('stays open when the pointer moves from the strip into the flyout', () => {
    renderStrip();
    const strip = getStrip();

    fireEvent.mouseEnter(strip);
    act(() => {
      vi.advanceTimersByTime(120);
    });
    expect(strip).toHaveAttribute('aria-expanded', 'true');

    const flyout = getFlyout();
    fireEvent.mouseLeave(strip);
    fireEvent.mouseEnter(flyout);
    act(() => {
      vi.advanceTimersByTime(300);
    });

    expect(strip).toHaveAttribute('aria-expanded', 'true');
  });

  it('closes 160ms after the pointer has left both the strip and the flyout', () => {
    renderStrip();
    const strip = getStrip();

    fireEvent.mouseEnter(strip);
    act(() => {
      vi.advanceTimersByTime(120);
    });
    const flyout = getFlyout();
    fireEvent.mouseLeave(strip);
    fireEvent.mouseEnter(flyout);
    fireEvent.mouseLeave(flyout);

    act(() => {
      vi.advanceTimersByTime(159);
    });
    expect(strip).toHaveAttribute('aria-expanded', 'true');

    act(() => {
      vi.advanceTimersByTime(1);
    });
    expect(strip).toHaveAttribute('aria-expanded', 'false');
  });

  it('entering the flyout again cancels a pending close', () => {
    renderStrip();
    const strip = getStrip();

    fireEvent.mouseEnter(strip);
    act(() => {
      vi.advanceTimersByTime(120);
    });
    const flyout = getFlyout();
    fireEvent.mouseLeave(strip);
    act(() => {
      vi.advanceTimersByTime(100); // mid-flight through the 160ms close delay
    });
    fireEvent.mouseEnter(flyout);
    act(() => {
      vi.advanceTimersByTime(200); // past where the original close would have fired
    });

    expect(strip).toHaveAttribute('aria-expanded', 'true');
  });
});

/** The pointer leaves the page itself (no element under it any more). React
 *  hears nothing for this; the component listens on the document. */
function leavePage(clientX: number, clientY: number) {
  act(() => {
    document.documentElement.dispatchEvent(new MouseEvent('mouseleave', { clientX, clientY }));
  });
}

function movePointerOver(target: Element) {
  act(() => {
    target.dispatchEvent(new MouseEvent('mousemove', { bubbles: true, clientX: 400, clientY: 300 }));
  });
}

describe('EdgeStrip — the pointer pushed past the left edge', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    Object.defineProperty(window, 'innerHeight', { value: 800, configurable: true });
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it('opens when the pointer crosses the rail and leaves the page at its left edge', () => {
    renderStrip();
    const strip = getStrip();

    // A fast push to the screen edge: on the rail for less than the open
    // delay, then off the page (the window's own resize border, or the
    // desktop beside the window).
    fireEvent.mouseEnter(strip);
    act(() => { vi.advanceTimersByTime(30); });
    fireEvent.mouseLeave(strip);
    leavePage(0, 300);
    act(() => { vi.advanceTimersByTime(120); });

    expect(strip).toHaveAttribute('aria-expanded', 'true');
  });

  it('opens when the pointer leaves at the left edge without ever touching the rail', () => {
    renderStrip();
    leavePage(-2, 300);
    act(() => { vi.advanceTimersByTime(120); });
    expect(getStrip()).toHaveAttribute('aria-expanded', 'true');
  });

  it('stays open while the pointer rests past the edge', () => {
    renderStrip();
    leavePage(0, 300);
    act(() => { vi.advanceTimersByTime(5000); });
    expect(getStrip()).toHaveAttribute('aria-expanded', 'true');
  });

  it('stays open when the pointer comes back onto the rail or the list', () => {
    renderStrip();
    const strip = getStrip();
    leavePage(0, 300);
    act(() => { vi.advanceTimersByTime(120); });

    fireEvent.mouseEnter(getFlyout());
    movePointerOver(getFlyout());
    act(() => { vi.advanceTimersByTime(1000); });
    expect(strip).toHaveAttribute('aria-expanded', 'true');

    fireEvent.mouseLeave(getFlyout());
    act(() => { vi.advanceTimersByTime(160); });
    expect(strip).toHaveAttribute('aria-expanded', 'false');
  });

  it('closes when the pointer comes back somewhere else on the page', () => {
    renderStrip();
    const strip = getStrip();
    leavePage(0, 300);
    act(() => { vi.advanceTimersByTime(120); });
    expect(strip).toHaveAttribute('aria-expanded', 'true');

    movePointerOver(document.body);
    act(() => { vi.advanceTimersByTime(160); });
    expect(strip).toHaveAttribute('aria-expanded', 'false');
  });

  it('closes when the window loses focus while the pointer is past the edge', () => {
    renderStrip();
    const strip = getStrip();
    leavePage(0, 300);
    act(() => { vi.advanceTimersByTime(120); });

    act(() => { window.dispatchEvent(new Event('blur')); });
    act(() => { vi.advanceTimersByTime(160); });
    expect(strip).toHaveAttribute('aria-expanded', 'false');
  });

  it('does not open when the pointer leaves the page anywhere else', () => {
    renderStrip();
    leavePage(10, -1);    // out through the top, above the rail
    leavePage(10, 800);   // out through the bottom
    leavePage(600, 300);  // out of the page far from the rail
    act(() => { vi.advanceTimersByTime(500); });
    expect(getStrip()).toHaveAttribute('aria-expanded', 'false');
  });

  it('pinned, leaving at the left edge changes nothing', () => {
    renderStrip({ pinned: true });
    leavePage(0, 300);
    movePointerOver(document.body);
    act(() => { vi.advanceTimersByTime(500); });
    expect(getStrip()).toHaveAttribute('aria-expanded', 'true');
    expect(getWrapper()).toHaveAttribute('data-pinned', 'true');
  });
});

describe('EdgeStrip — activation', () => {
  it('click asks the owner to toggle the pin — it never navigates', () => {
    const { onTogglePin } = renderStrip();
    fireEvent.click(getStrip());
    expect(onTogglePin).toHaveBeenCalledTimes(1);
  });

  it('Enter and Space toggle the pin', () => {
    const { onTogglePin } = renderStrip();
    const strip = getStrip();
    fireEvent.keyDown(strip, { key: 'Enter' });
    fireEvent.keyDown(strip, { key: ' ' });
    expect(onTogglePin).toHaveBeenCalledTimes(2);
  });

  it('Esc closes the open flyout and returns focus to the strip', () => {
    vi.useFakeTimers();
    renderStrip();
    const strip = getStrip();
    fireEvent.mouseEnter(strip);
    act(() => {
      vi.advanceTimersByTime(120);
    });
    expect(strip).toHaveAttribute('aria-expanded', 'true');

    fireEvent.keyDown(window, { key: 'Escape' });

    expect(strip).toHaveAttribute('aria-expanded', 'false');
    expect(document.activeElement).toBe(strip);
    vi.useRealTimers();
  });
});

describe('EdgeStrip — pinned (docked list)', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it('shows the list without hover, widens the wrapper to the list width, and drops the flyout shadow', () => {
    renderStrip({ pinned: true });
    const strip = getStrip();
    expect(strip).toHaveAttribute('aria-expanded', 'true');
    expect(strip).toHaveAttribute('aria-pressed', 'true');
    // Docked is exactly the 260px column every non-project route draws for
    // the full Sidebar, never 280: the list is 248 at x=12, sharing 8px of
    // its padding under the rail.
    expect(getWrapper()).toHaveClass('w-[260px]');
    expect(getFlyout()).toHaveClass('w-[248px]');
    expect(getWrapper()).toHaveAttribute('data-pinned', 'true');
    const flyout = getFlyout();
    expect(flyout).toHaveClass('opacity-100');
    expect(flyout).not.toHaveClass('shadow-xl');
    expect(flyout).not.toHaveClass('pointer-events-none');
  });

  it('floated, the wrapper is 20px and the strip is not pressed', () => {
    renderStrip();
    expect(getWrapper()).toHaveClass('w-5');
    expect(getStrip()).toHaveAttribute('aria-pressed', 'false');
  });

  it('hover-leave does not close a pinned list', () => {
    renderStrip({ pinned: true });
    const strip = getStrip();
    fireEvent.mouseEnter(strip);
    fireEvent.mouseLeave(strip);
    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(strip).toHaveAttribute('aria-expanded', 'true');
  });

  it('a click inside a pinned list (selecting a project) does not close it', () => {
    renderStrip({ pinned: true });
    fireEvent.click(screen.getByRole('button', { name: 'Row' }));
    expect(getStrip()).toHaveAttribute('aria-expanded', 'true');
  });

  it('Esc never unpins or hides a pinned list', () => {
    renderStrip({ pinned: true });
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(getStrip()).toHaveAttribute('aria-expanded', 'true');
  });

  // Design pass D: the rail is part of the window's chrome — the tint itself
  // is the edge, so it has no fill and no hairline in any state.
  it('the rail paints no fill and no hairline, collapsed or docked', () => {
    vi.useRealTimers();
    const { setPinned } = renderStrip();
    expect(getStrip().className).not.toMatch(/\bborder-r\b|\bbg-nav\b/);
    setPinned(true);
    expect(getStrip().className).not.toMatch(/\bborder-r\b|\bbg-nav\b/);
  });

  it('hides the aggregate dot while pinned — the real per-project dots are on screen', () => {
    renderStrip({ pinned: true, pendingApprovals: { 'proj-2': 1 } });
    expect(screen.queryByTestId('strip-dot')).not.toBeInTheDocument();
  });

  it('unpinning leaves the list floated until the pointer leaves the strip', () => {
    const { onTogglePin, setPinned } = renderStrip({ pinned: true });
    const strip = getStrip();
    // The pointer is on the strip when it is clicked.
    fireEvent.mouseEnter(strip);
    fireEvent.click(strip);
    expect(onTogglePin).toHaveBeenCalledTimes(1);
    setPinned(false);

    expect(strip).toHaveAttribute('aria-expanded', 'true');
    expect(getWrapper()).toHaveClass('w-5');
    // Floated over the sheet it repaints the chrome with the column edge shadow.
    expect(getFlyout()).toHaveClass('edge-flyout-floating');

    fireEvent.mouseLeave(strip);
    act(() => {
      vi.advanceTimersByTime(160);
    });
    expect(strip).toHaveAttribute('aria-expanded', 'false');
  });

  it('pinning from a hovered flyout keeps it visible with no gap', () => {
    const { setPinned } = renderStrip();
    const strip = getStrip();
    fireEvent.mouseEnter(strip);
    act(() => {
      vi.advanceTimersByTime(120);
    });
    expect(strip).toHaveAttribute('aria-expanded', 'true');

    fireEvent.click(strip);
    setPinned(true);
    expect(strip).toHaveAttribute('aria-expanded', 'true');
    expect(getWrapper()).toHaveClass('w-[260px]');
  });

  it('the list sits beside the rail in every state — it never moves between floated and docked', () => {
    const { setPinned } = renderStrip();
    expect(getFlyout()).toHaveClass('left-3');
    setPinned(true);
    expect(getFlyout()).toHaveClass('left-3');
  });

  it('the rail carries no hover tip, collapsed or docked (2026-11-18)', () => {
    const { setPinned } = renderStrip();
    expect(getStrip()).not.toHaveAttribute('title');
    setPinned(true);
    expect(getStrip()).not.toHaveAttribute('title');
  });
});

describe('EdgeStrip — aggregate dot', () => {
  it('shows nothing when no other project needs attention', () => {
    renderStrip({
      agentStatuses: { 'proj-2': 'running', 'proj-3': 'idle' },
      pendingApprovals: {},
    });
    expect(screen.queryByTestId('strip-dot')).not.toBeInTheDocument();
  });

  it('shows accent (needs you, spec 222) when another project has a pending approval', () => {
    renderStrip({
      agentStatuses: {},
      pendingApprovals: { 'proj-2': 1 },
    });
    expect(screen.getByTestId('strip-dot')).toHaveClass('bg-accent');
  });

  it('prefers failed (amber) over needs you (accent) when both are present among other projects', () => {
    renderStrip({
      agentStatuses: { 'proj-2': 'error' },
      pendingApprovals: { 'proj-3': 1 },
    });
    expect(screen.getByTestId('strip-dot')).toHaveClass('bg-warning-text');
  });

  it('excludes the current project from the aggregate', () => {
    renderStrip({
      currentProjectId: 'proj-2',
      agentStatuses: { 'proj-2': 'error' },
      pendingApprovals: {},
    });
    expect(screen.queryByTestId('strip-dot')).not.toBeInTheDocument();
  });

  it('does not surface "running" elsewhere as a dot', () => {
    renderStrip({
      agentStatuses: { 'proj-2': 'running' },
      pendingApprovals: {},
    });
    expect(screen.queryByTestId('strip-dot')).not.toBeInTheDocument();
  });

  it('does not surface a running worker elsewhere as a dot either (spec 095)', () => {
    renderStrip({
      agentStatuses: { 'proj-2': 'idle' },
      subAgentsRunning: { 'proj-2': true },
      pendingApprovals: {},
    });
    expect(screen.queryByTestId('strip-dot')).not.toBeInTheDocument();
  });

  it('keeps a manager error amber when that project also has a worker running', () => {
    renderStrip({
      agentStatuses: { 'proj-2': 'error' },
      subAgentsRunning: { 'proj-2': true },
      pendingApprovals: {},
    });
    expect(screen.getByTestId('strip-dot')).toHaveClass('bg-warning-text');
  });
});

describe('EdgeStrip — accessibility', () => {
  it('exposes aria-label and aria-expanded on the strip button, and no title', () => {
    renderStrip();
    const strip = getStrip();
    expect(strip).toHaveAttribute('aria-label', 'Projects');
    expect(strip).toHaveAttribute('aria-expanded', 'false');
    expect(strip).not.toHaveAttribute('title');
  });

  it('2026-12-19: the rail has a hover label (to the right, ⌘B) only while nothing is beside it', () => {
    const { setPinned } = renderStrip();
    const strip = getStrip();
    expect(strip).toHaveAttribute('data-tip', 'Projects');
    expect(strip).toHaveAttribute('data-tip-keys', 'mod+b');
    expect(strip).toHaveAttribute('data-tip-side', 'right');
    // Docked, the list sits beside the rail: a label there would cover it.
    setPinned(true);
    expect(getStrip()).not.toHaveAttribute('data-tip');
  });

  it('the aggregate dot is named by aria-label, not a hover title', () => {
    renderStrip({ agentStatuses: {}, pendingApprovals: { 'proj-2': 1 } });
    const dot = screen.getByTestId('strip-dot');
    expect(dot).not.toHaveAttribute('title');
    expect(dot).toHaveAttribute('role', 'img');
    expect(dot).toHaveAttribute('aria-label', '1 project needs you');
  });

  it('nothing on the rail has a native title (hover labels are data-tip)', () => {
    renderStrip({ onHome: vi.fn(), waiting: true, pendingApprovals: { 'proj-2': 1 } });
    const wrapper = getWrapper();
    const flyout = getFlyout();
    const titled = Array.from(wrapper.querySelectorAll('[title]')).filter((el) => !flyout.contains(el));
    expect(titled).toEqual([]);
    expect(screen.queryByRole('tooltip')).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// Spec 154 §5.9 — the Workbench glyph at the top of the strip
// ---------------------------------------------------------------------------

describe('EdgeStrip — Workbench glyph (spec 154)', () => {
  it('renders no glyph when the owner passes no onHome', () => {
    renderStrip();
    expect(screen.queryByTestId('strip-workbench')).toBeNull();
  });

  it('is a sibling button above the rail (a button cannot hold a button)', () => {
    renderStrip({ onHome: vi.fn() });
    const glyph = screen.getByTestId('strip-workbench');
    expect(glyph.tagName).toBe('BUTTON');
    expect(getStrip().contains(glyph)).toBe(false);
    expect(getWrapper().contains(glyph)).toBe(true);
  });

  it('click goes home and never toggles the list', () => {
    const onHome = vi.fn();
    const { onTogglePin } = renderStrip({ onHome });
    fireEvent.click(screen.getByTestId('strip-workbench'));
    expect(onHome).toHaveBeenCalledTimes(1);
    expect(onTogglePin).not.toHaveBeenCalled();
  });

  it('shows the blue dot only while something waits on the user', () => {
    const { unmount } = render(
      <EdgeStrip projects={projects} agentStatuses={{}} pendingApprovals={{}} pinned={false}
        onTogglePin={vi.fn()} onHome={vi.fn()} waiting={false}>{null}</EdgeStrip>,
    );
    expect(screen.queryByTestId('strip-workbench-dot')).toBeNull();
    unmount();
    renderStrip({ onHome: vi.fn(), waiting: true });
    const dot = screen.getByTestId('strip-workbench-dot');
    expect(dot.className).toContain('bg-accent');
  });

  it('marks itself current on home, with no current project', () => {
    render(
      <EdgeStrip projects={projects} agentStatuses={{}} pendingApprovals={{}} pinned={false}
        onTogglePin={vi.fn()} onHome={vi.fn()} homeActive>{null}</EdgeStrip>,
    );
    expect(screen.getByTestId('strip-workbench')).toHaveAttribute('aria-current', 'page');
  });

  it('docked, the glyph steps aside: the list\'s own Workbench row sits at the same height', () => {
    const { setPinned } = renderStrip({ onHome: vi.fn(), pinned: false });
    expect(screen.getByTestId('strip-workbench')).toBeInTheDocument();
    setPinned(true);
    expect(screen.queryByTestId('strip-workbench')).toBeNull();
  });

  it('floated by hover, the glyph and its dot step aside (the list shows its own Workbench row)', () => {
    vi.useFakeTimers();
    try {
      renderStrip({ onHome: vi.fn(), pinned: false, waiting: true });
      expect(screen.getByTestId('strip-workbench')).toBeInTheDocument();
      expect(screen.getByTestId('strip-workbench-dot')).toBeInTheDocument();
      fireEvent.mouseEnter(getStrip());
      act(() => { vi.advanceTimersByTime(200); });
      expect(getStrip()).toHaveAttribute('aria-expanded', 'true');
      expect(screen.queryByTestId('strip-workbench')).toBeNull();
      expect(screen.queryByTestId('strip-workbench-dot')).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it('hiding the glyph never closes the floated list as the pointer crosses onto it', () => {
    vi.useFakeTimers();
    try {
      renderStrip({ onHome: vi.fn(), pinned: false, waiting: true });
      const strip = getStrip();
      fireEvent.mouseEnter(strip);
      act(() => { vi.advanceTimersByTime(200); });
      // Rail → list: leave the rail, enter the flyout before the close delay.
      fireEvent.mouseLeave(strip);
      fireEvent.mouseEnter(getFlyout());
      act(() => { vi.advanceTimersByTime(500); });
      expect(strip).toHaveAttribute('aria-expanded', 'true');
      expect(screen.queryByTestId('strip-workbench')).toBeNull();
      // And back onto the rail, where the glyph used to be: still open.
      fireEvent.mouseLeave(getFlyout());
      fireEvent.mouseEnter(strip);
      act(() => { vi.advanceTimersByTime(500); });
      expect(strip).toHaveAttribute('aria-expanded', 'true');
      // Pointer leaves both: the list closes and the glyph (with its dot) returns.
      fireEvent.mouseLeave(strip);
      act(() => { vi.advanceTimersByTime(500); });
      expect(strip).toHaveAttribute('aria-expanded', 'false');
      expect(screen.getByTestId('strip-workbench')).toBeInTheDocument();
      expect(screen.getByTestId('strip-workbench-dot')).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it('unpinning from the docked list keeps it floated, so the glyph stays hidden until the list closes', () => {
    const { setPinned } = renderStrip({ onHome: vi.fn(), pinned: true });
    expect(screen.queryByTestId('strip-workbench')).toBeNull();
    fireEvent.click(getStrip());
    setPinned(false);
    expect(getStrip()).toHaveAttribute('aria-expanded', 'true');
    expect(screen.queryByTestId('strip-workbench')).toBeNull();
  });

  it('has a hover label to the right, no native title, and the shortcut stays declared (2026-12-19)', () => {
    renderStrip({ onHome: vi.fn() });
    expect(screen.queryByRole('tooltip')).toBeNull();
    const glyph = screen.getByTestId('strip-workbench');
    expect(glyph).not.toHaveAttribute('title');
    expect(glyph).toHaveAttribute('data-tip', 'Workbench');
    expect(glyph).toHaveAttribute('data-tip-side', 'right');
    expect(glyph).toHaveAttribute('aria-label', 'Workbench');
    expect(glyph.getAttribute('aria-keyshortcuts')).toMatch(/^(Meta|Control)\+0$/);
  });
});

// 2026-11-18: the chevron is the column's collapse/expand sign — the same
// muted 16px control the session column uses, lit when the rail is hovered.
// Docked, the list's own header carries the collapse chevron, so the rail
// (still the toggle) shows none.
describe('EdgeStrip — the column chevron', () => {
  it('collapsed: a right chevron (expand) in the thin line the compose icon shares (2026-12-17)', () => {
    renderStrip();
    const chevron = screen.getByTestId('strip-chevron');
    const svg = chevron.querySelector('svg');
    expect(svg).not.toBeNull();
    expect(svg).toHaveAttribute('width', '16');
    // 2026-12-21: the app's one icon weight, 1px drawn (24/16 on the grid).
    expect(Number(svg!.getAttribute('stroke-width')) * 16 / 24).toBeCloseTo(1, 5);
    // Design pass D: on the tint, the hover box is the chrome hover (white .6).
    expect(chevron).toHaveClass('rounded-md', 'group-hover:bg-chrome-hover');
    expect(getStrip()).toHaveClass('group');
  });

  it('2026-12-17: the compose icon sits under the chevron, above the Workbench glyph, and steps aside with it', () => {
    const onNewSession = vi.fn();
    const { setPinned } = renderStrip({ onHome: vi.fn(), onNewSession });
    const btn = screen.getByTestId('strip-new-session');
    expect(btn).toHaveAttribute('aria-label', 'New session');
    expect(btn).not.toHaveAttribute('title');
    expect(btn).toHaveAttribute('data-tip', 'New session');
    expect(btn.className).toContain('mt-[52px]');
    const svg = btn.querySelector('svg')!;
    expect(svg).toHaveAttribute('width', '15');
    fireEvent.click(btn);
    expect(onNewSession).toHaveBeenCalledTimes(1);
    setPinned(true);
    expect(screen.queryByTestId('strip-new-session')).toBeNull();
  });

  it('pinned: the rail carries no chevron, and still toggles', () => {
    const { onTogglePin, setPinned } = renderStrip({ pinned: true });
    expect(screen.queryByTestId('strip-chevron')).toBeNull();
    fireEvent.click(getStrip());
    expect(onTogglePin).toHaveBeenCalledTimes(1);
    setPinned(false);
    expect(screen.getByTestId('strip-chevron')).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// Spec 225 — To-do and Artifacts glyphs under the Workbench glyph
// ---------------------------------------------------------------------------

describe('EdgeStrip — To-do and Artifacts glyphs (spec 225)', () => {
  it('absent unless the owner passes their handlers', () => {
    renderStrip({ onHome: vi.fn() });
    expect(screen.queryByTestId('strip-todo')).toBeNull();
    expect(screen.queryByTestId('strip-artifacts')).toBeNull();
  });

  it('sit under the Workbench glyph at the list rows\' 34px pitch, and open their pages', () => {
    const onTodo = vi.fn();
    const onArtifacts = vi.fn();
    const { onTogglePin } = renderStrip({ onHome: vi.fn(), onTodo, onArtifacts });
    const todo = screen.getByTestId('strip-todo');
    const art = screen.getByTestId('strip-artifacts');
    expect(todo).toHaveAccessibleName('To-do');
    expect(art).toHaveAccessibleName('Artifacts');
    expect(screen.getByTestId('strip-workbench').className).toContain('mt-[87px]');
    expect(todo.className).toContain('mt-[121px]');
    expect(art.className).toContain('mt-[155px]');
    expect(todo).not.toHaveAttribute('title');
    expect(todo).toHaveAttribute('data-tip', 'To-do');
    expect(art).toHaveAttribute('data-tip', 'Artifacts');
    fireEvent.click(todo);
    fireEvent.click(art);
    expect(onTodo).toHaveBeenCalledTimes(1);
    expect(onArtifacts).toHaveBeenCalledTimes(1);
    expect(onTogglePin).not.toHaveBeenCalled();
  });

  it('draw their glyphs at the list rows\' weight (14px, 1px drawn), so collapsing moves nothing', () => {
    renderStrip({ onHome: vi.fn(), onTodo: vi.fn(), onArtifacts: vi.fn() });
    for (const id of ['strip-workbench', 'strip-todo', 'strip-artifacts']) {
      const svg = screen.getByTestId(id).querySelector('svg')!;
      expect(svg.getAttribute('width')).toBe('14');
      expect(Number(svg.getAttribute('stroke-width')) * 14 / 24).toBeCloseTo(1, 5);
    }
  });

  it('the To-do dot lights only while a session needs the user, and not on the To-do page', () => {
    renderStrip({ onTodo: vi.fn() });
    expect(screen.queryByTestId('strip-todo-dot')).toBeNull();
    cleanup();
    renderStrip({ onTodo: vi.fn(), todoNeedsYou: true });
    expect(screen.getByTestId('strip-todo-dot').className).toContain('bg-accent');
    cleanup();
    renderStrip({ onTodo: vi.fn(), todoNeedsYou: true, todoActive: true });
    expect(screen.queryByTestId('strip-todo-dot')).toBeNull();
    expect(screen.getByTestId('strip-todo')).toHaveAttribute('aria-current', 'page');
  });

  it('docked, they step aside like the Workbench glyph', () => {
    const { setPinned } = renderStrip({ onTodo: vi.fn(), onArtifacts: vi.fn(), pinned: false });
    expect(screen.getByTestId('strip-todo')).toBeInTheDocument();
    setPinned(true);
    expect(screen.queryByTestId('strip-todo')).toBeNull();
    expect(screen.queryByTestId('strip-artifacts')).toBeNull();
  });
});
