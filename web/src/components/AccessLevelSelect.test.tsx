// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * The composer's access level (layout 2b, 2026-11-29): the project's Safe
 * mode (spec 117), the same field Project Settings flips, as a two-option
 * menu inside the composer. It speaks for Orbital's own agent only, so the
 * composer shows it only while Orbital is the target.
 */

import { render, screen, cleanup, fireEvent, act } from '@testing-library/react';
import { describe, it, expect, vi, afterEach } from 'vitest';

import AccessLevelSelect from './AccessLevelSelect';
import { LocaleProvider } from '../i18n/LocaleContext';

afterEach(() => {
  cleanup();
  localStorage.removeItem('orbital.locale');
});

const trigger = () => screen.getByTestId('composer-access');

describe('AccessLevelSelect', () => {
  it('names the current level; the explanation is a hover title, not text', () => {
    const { unmount } = render(<AccessLevelSelect safeMode onChange={vi.fn()} />);
    expect(trigger().textContent).toContain('Safe mode');
    expect(trigger().getAttribute('data-level')).toBe('safe');
    expect(trigger().getAttribute('title')).toContain('On: the agent');
    unmount();
    render(<AccessLevelSelect safeMode={false} onChange={vi.fn()} />);
    expect(trigger().textContent).toContain('Full access');
    expect(trigger().getAttribute('data-level')).toBe('full');
  });

  it('the label collapses to the icon on a narrow composer', () => {
    render(<AccessLevelSelect safeMode onChange={vi.fn()} />);
    const label = screen.getByTestId('composer-access-label');
    expect(label.className).toContain('@max-[600px]/composer:hidden');
  });

  it('full access is quiet at rest and warns on hover, focus and while open', () => {
    render(<AccessLevelSelect safeMode={false} onChange={vi.fn()} />);
    const classes = trigger().className.split(/\s+/);
    expect(classes).toContain('text-muted');
    expect(classes).not.toContain('text-error-text');
    for (const c of ['hover:text-error-text', 'focus-visible:text-error-text', '[&.is-open]:text-error-text']) {
      expect(classes).toContain(c);
    }
    fireEvent.click(trigger());
    expect(trigger().className).toContain('is-open');
    expect(screen.getAllByRole('menuitemradio')[1].className).toContain('text-error-text');
  });

  it('is a popup trigger, so Esc-to-stop yields to it while open', () => {
    render(<AccessLevelSelect safeMode onChange={vi.fn()} />);
    expect(trigger().getAttribute('aria-haspopup')).toBe('menu');
    fireEvent.click(trigger());
    expect(trigger().getAttribute('aria-expanded')).toBe('true');
  });

  it('lists both levels, checks the current one, and reports the pick', async () => {
    const onChange = vi.fn().mockResolvedValue(true);
    render(<AccessLevelSelect safeMode onChange={onChange} />);
    fireEvent.click(trigger());
    const items = screen.getAllByRole('menuitemradio');
    expect(items.map((i) => i.textContent)).toEqual(['Safe mode', 'Full access']);
    expect(items.map((i) => i.getAttribute('aria-checked'))).toEqual(['true', 'false']);
    await act(async () => { fireEvent.click(items[1]); });
    expect(onChange).toHaveBeenCalledWith(false);
    expect(screen.queryByRole('menu')).toBeNull();
  });

  it('picking the current level changes nothing', async () => {
    const onChange = vi.fn().mockResolvedValue(true);
    render(<AccessLevelSelect safeMode={false} onChange={onChange} />);
    fireEvent.click(trigger());
    await act(async () => { fireEvent.click(screen.getAllByRole('menuitemradio')[1]); });
    expect(onChange).not.toHaveBeenCalled();
  });

  it('Esc and a press outside close the menu', () => {
    render(<AccessLevelSelect safeMode onChange={vi.fn()} />);
    fireEvent.click(trigger());
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('menu')).toBeNull();
    fireEvent.click(trigger());
    fireEvent.mouseDown(document.body);
    expect(screen.queryByRole('menu')).toBeNull();
  });

  it('zh copy', () => {
    localStorage.setItem('orbital.locale', 'zh');
    render(
      <LocaleProvider>
        <AccessLevelSelect safeMode={false} onChange={vi.fn()} />
      </LocaleProvider>,
    );
    expect(trigger().textContent).toContain('完全访问');
    fireEvent.click(trigger());
    expect(screen.getAllByRole('menuitemradio').map((i) => i.textContent)).toEqual(['安全模式', '完全访问']);
  });
});

describe('AccessLevelSelect — keyboard (2026-12-02)', () => {
  const items = () => screen.getAllByRole('menuitemradio');
  const key = (k: string) => fireEvent.keyDown(document.activeElement!, { key: k });

  it('ArrowDown on the trigger opens on the checked item; Up/Down wrap, Home/End jump', () => {
    render(<AccessLevelSelect safeMode={false} onChange={vi.fn()} />);
    trigger().focus();
    key('ArrowDown');
    expect(document.activeElement).toBe(items()[1]); // Full access is checked
    key('ArrowDown');
    expect(document.activeElement).toBe(items()[0]);
    key('ArrowUp');
    expect(document.activeElement).toBe(items()[1]);
    key('Home');
    expect(document.activeElement).toBe(items()[0]);
    key('End');
    expect(document.activeElement).toBe(items()[1]);
  });

  it('a pick returns the focus to the trigger and saves', () => {
    const onChange = vi.fn();
    render(<AccessLevelSelect safeMode={false} onChange={onChange} />);
    trigger().focus();
    key('ArrowDown');
    key('Home');
    fireEvent.click(document.activeElement!);
    expect(onChange).toHaveBeenCalledWith(true);
    expect(screen.queryByRole('menu')).toBeNull();
    expect(document.activeElement).toBe(trigger());
  });

  it('Esc closes and returns the focus to the trigger', () => {
    render(<AccessLevelSelect safeMode onChange={vi.fn()} />);
    trigger().focus();
    key('ArrowUp');
    expect(document.activeElement).toBe(items()[1]);
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('menu')).toBeNull();
    expect(document.activeElement).toBe(trigger());
  });
});
