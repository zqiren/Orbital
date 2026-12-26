// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { act, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import HoverLabels, { SHOW_DELAY_MS, formatShortcut, placeLabel, repeatsVisibleText } from './HoverLabels';

function setup(extra?: React.ReactNode) {
  return render(
    <>
      <HoverLabels />
      <button type="button" aria-label="Workbench" data-tip="Workbench" data-tip-keys="mod+0" data-testid="a">A</button>
      <button type="button" aria-label="To-do" data-tip="To-do" data-testid="b">B</button>
      <button type="button" aria-label="New session" data-tip="New session" aria-keyshortcuts="Meta+N" data-testid="c">C</button>
      <button type="button" data-testid="plain">plain</button>
      {extra}
    </>,
  );
}

const label = () => document.querySelector('[data-testid="hover-label"]');

function hover(el: Element, pointerType = 'mouse') {
  fireEvent.pointerOver(el, { pointerType });
}
function leave(el: Element, to: Element | null = null) {
  fireEvent.pointerOut(el, { pointerType: 'mouse', relatedTarget: to });
}

describe('formatShortcut', () => {
  it('names mod as ⌘ on a Mac and Ctrl elsewhere', () => {
    expect(formatShortcut('mod+0', 'mac')).toBe('⌘0');
    expect(formatShortcut('mod+0', 'windows')).toBe('Ctrl+0');
    expect(formatShortcut('mod+shift+b', 'mac')).toBe('⌘⇧B');
    expect(formatShortcut('mod+shift+b', 'windows')).toBe('Ctrl+Shift+B');
    expect(formatShortcut('mod+.', 'mac')).toBe('⌘.');
    expect(formatShortcut('mod+.', 'other')).toBe('Ctrl+.');
    expect(formatShortcut('mod+shift+space', 'mac')).toBe('⌘⇧Space');
    expect(formatShortcut('mod+shift+space', 'windows')).toBe('Ctrl+Shift+Space');
    expect(formatShortcut('escape', 'mac')).toBe('Esc');
  });

  it('reads aria-keyshortcuts values', () => {
    expect(formatShortcut('Meta+N', 'mac')).toBe('⌘N');
    expect(formatShortcut('Control+N', 'windows')).toBe('Ctrl+N');
    expect(formatShortcut('Control+Shift+Space Meta+Shift+Space', 'windows')).toBe('Ctrl+Shift+Space');
  });
});

describe('placeLabel', () => {
  const win = { width: 800, height: 600 };
  const rect = (left: number, top: number, w = 20, h = 20) => ({ left, top, right: left + w, bottom: top + h, width: w, height: h });

  it('sits beside the element, never over it', () => {
    const a = rect(100, 100);
    expect(placeLabel(a, 60, 24, 'bottom', win)).toMatchObject({ side: 'bottom', top: 126 });
    expect(placeLabel(a, 60, 24, 'right', win)).toMatchObject({ side: 'right', left: 126 });
    expect(placeLabel(a, 60, 24, 'top', win)).toMatchObject({ side: 'top', top: 70 });
  });

  it('flips when the window has no room and stays inside it', () => {
    expect(placeLabel(rect(100, 570), 60, 24, 'bottom', win).side).toBe('top');
    expect(placeLabel(rect(770, 100), 60, 24, 'right', win).side).toBe('left');
    expect(placeLabel(rect(100, 4), 60, 24, 'top', win).side).toBe('bottom');
    // Slid along the element at a window edge.
    expect(placeLabel(rect(0, 100, 20, 20), 120, 24, 'bottom', win).left).toBe(8);
    expect(placeLabel(rect(780, 100, 20, 20), 120, 24, 'bottom', win).left).toBe(800 - 8 - 120);
  });
});

describe('repeatsVisibleText', () => {
  const pill = (shown: string, cut = false) => {
    const el = document.createElement('button');
    Object.defineProperty(el, 'innerText', { value: shown, configurable: true });
    Object.defineProperty(el, 'scrollWidth', { value: cut ? 120 : 80, configurable: true });
    Object.defineProperty(el, 'clientWidth', { value: 80, configurable: true });
    return el;
  };
  it('a pill showing the whole name needs no label', () => {
    expect(repeatsVisibleText(pill('Auto'), 'Auto')).toBe(true);
  });
  it('words hidden (narrow composer), cut off, or different: the label shows', () => {
    expect(repeatsVisibleText(pill(''), 'Auto')).toBe(false);
    expect(repeatsVisibleText(pill('Tip rig a — a fairly long name', true), 'Tip rig a — a fairly long name')).toBe(false);
    expect(repeatsVisibleText(pill('Orbital'), 'Orbital — manager')).toBe(false);
  });
});

describe('HoverLabels', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    Object.defineProperty(navigator, 'platform', { value: 'MacIntel', configurable: true });
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it('shows the name and key after a pause on hover', () => {
    setup();
    hover(screen.getByTestId('a'));
    expect(label()).toBeNull();
    act(() => { vi.advanceTimersByTime(SHOW_DELAY_MS - 10); });
    expect(label()).toBeNull();
    act(() => { vi.advanceTimersByTime(20); });
    expect(label()).toHaveTextContent('Workbench⌘0');
    expect(label()?.querySelector('.hover-label-key')).toHaveTextContent('⌘0');
    expect(label()).toHaveAttribute('aria-hidden', 'true');
  });

  it('maps the key for Windows', () => {
    Object.defineProperty(navigator, 'platform', { value: 'Win32', configurable: true });
    setup();
    hover(screen.getByTestId('a'));
    act(() => { vi.advanceTimersByTime(SHOW_DELAY_MS); });
    expect(label()?.querySelector('.hover-label-key')).toHaveTextContent('Ctrl+0');
  });

  it('falls back to aria-keyshortcuts and shows no key when there is none', () => {
    setup();
    hover(screen.getByTestId('c'));
    act(() => { vi.advanceTimersByTime(SHOW_DELAY_MS); });
    expect(label()?.querySelector('.hover-label-key')).toHaveTextContent('⌘N');
    leave(screen.getByTestId('c'));
    act(() => { vi.advanceTimersByTime(1000); });
    hover(screen.getByTestId('b'));
    act(() => { vi.advanceTimersByTime(SHOW_DELAY_MS); });
    expect(label()).toHaveTextContent('To-do');
    expect(label()?.querySelector('.hover-label-key')).toBeNull();
  });

  it('a brush-past that leaves before the pause shows nothing', () => {
    setup();
    hover(screen.getByTestId('a'));
    leave(screen.getByTestId('a'));
    act(() => { vi.advanceTimersByTime(SHOW_DELAY_MS * 2); });
    expect(label()).toBeNull();
  });

  it('hides on leave; the neighbour then shows at once', () => {
    setup();
    const a = screen.getByTestId('a');
    const b = screen.getByTestId('b');
    hover(a);
    act(() => { vi.advanceTimersByTime(SHOW_DELAY_MS); });
    expect(label()).toHaveTextContent('Workbench');
    leave(a, b);
    hover(b);
    expect(label()).toHaveTextContent('To-do');
    leave(b);
    expect(label()).toBeNull();
  });

  it('hides on click and stays hidden until the pointer leaves', () => {
    setup();
    const a = screen.getByTestId('a');
    hover(a);
    act(() => { vi.advanceTimersByTime(SHOW_DELAY_MS); });
    fireEvent.pointerDown(a);
    expect(label()).toBeNull();
    hover(a);
    act(() => { vi.advanceTimersByTime(SHOW_DELAY_MS); });
    expect(label()).toBeNull();
  });

  it('hides on Esc and on scroll', () => {
    setup();
    const a = screen.getByTestId('a');
    hover(a);
    act(() => { vi.advanceTimersByTime(SHOW_DELAY_MS); });
    fireEvent.keyDown(document.body, { key: 'Escape' });
    expect(label()).toBeNull();
    leave(a);
    act(() => { vi.advanceTimersByTime(1000); });
    hover(screen.getByTestId('b'));
    act(() => { vi.advanceTimersByTime(SHOW_DELAY_MS); });
    expect(label()).not.toBeNull();
    fireEvent.scroll(document);
    expect(label()).toBeNull();
  });

  it('a scroll that moves the element hides it; a pane scrolling beside it does not', () => {
    setup(
      <>
        <div data-testid="pane"><button type="button" data-tip="Inside" data-testid="in">in</button></div>
        <div data-testid="other" />
      </>,
    );
    hover(screen.getByTestId('in'));
    act(() => { vi.advanceTimersByTime(SHOW_DELAY_MS); });
    fireEvent.scroll(screen.getByTestId('other'));
    expect(label()).toHaveTextContent('Inside');
    fireEvent.scroll(screen.getByTestId('pane'));
    expect(label()).toBeNull();
  });

  it('shows on keyboard focus and hides on blur', () => {
    setup();
    const a = screen.getByTestId('a');
    const matches = vi.spyOn(Element.prototype, 'matches').mockImplementation(function (this: Element, sel: string) {
      return sel === ':focus-visible' ? true : Element.prototype.closest.call(this, sel) === this;
    });
    act(() => { a.focus(); });
    act(() => { vi.advanceTimersByTime(SHOW_DELAY_MS); });
    expect(label()).toHaveTextContent('Workbench');
    act(() => { a.blur(); });
    expect(label()).toBeNull();
    matches.mockRestore();
  });

  it('never shows for a touch', () => {
    setup();
    hover(screen.getByTestId('a'), 'touch');
    act(() => { vi.advanceTimersByTime(SHOW_DELAY_MS * 2); });
    expect(label()).toBeNull();
  });

  it('never shows on a touch-only device, even for a mouse-typed event', () => {
    const mm = window.matchMedia;
    window.matchMedia = ((q: string) => ({ matches: q.includes('hover: none'), media: q, addEventListener() {}, removeEventListener() {} })) as unknown as typeof window.matchMedia;
    try {
      setup();
      hover(screen.getByTestId('a'));
      act(() => { vi.advanceTimersByTime(SHOW_DELAY_MS * 2); });
      expect(label()).toBeNull();
    } finally {
      window.matchMedia = mm;
    }
  });

  it('follows a name change and goes when the element drops its label', async () => {
    setup();
    const a = screen.getByTestId('a');
    hover(a);
    act(() => { vi.advanceTimersByTime(SHOW_DELAY_MS); });
    await act(async () => { a.setAttribute('data-tip', 'Show list'); });
    expect(label()).toHaveTextContent('Show list');
    await act(async () => { a.removeAttribute('data-tip'); });
    expect(label()).toBeNull();
  });

  it('ignores elements without data-tip and leaves native titles off labelled ones', () => {
    setup();
    hover(screen.getByTestId('plain'));
    act(() => { vi.advanceTimersByTime(SHOW_DELAY_MS * 2); });
    expect(label()).toBeNull();
    for (const el of document.querySelectorAll('[data-tip]')) expect(el).not.toHaveAttribute('title');
  });

  it('puts a note under the name, and the note alone where the name is on screen', () => {
    setup();
    const a = screen.getByTestId('a');
    a.setAttribute('data-tip-note', 'What it does');
    hover(a);
    act(() => { vi.advanceTimersByTime(SHOW_DELAY_MS); });
    expect(label()).toHaveTextContent('Workbench');
    expect(label()!.querySelector('.hover-label-note')).toHaveTextContent('What it does');
    act(() => { fireEvent.pointerDown(a); });
    fireEvent.pointerOut(a, { relatedTarget: document.body });
    Object.defineProperty(a, 'innerText', { value: 'Workbench', configurable: true });
    hover(a);
    act(() => { vi.advanceTimersByTime(SHOW_DELAY_MS); });
    expect(label()).not.toHaveTextContent('Workbench');
    expect(label()).toHaveTextContent('What it does');
  });
});
