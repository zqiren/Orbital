// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { render, screen, cleanup, fireEvent } from '@testing-library/react';
import { describe, it, expect, vi, afterEach } from 'vitest';

import SupervisorToggle from './SupervisorToggle';
import { LocaleProvider } from '../i18n/LocaleContext';
import { COMPOSER_DD, COMPOSER_ICON_ON } from './composerControls';

afterEach(() => {
  cleanup();
  localStorage.removeItem('orbital.locale');
});

const toggle = () => screen.getByTestId('composer-supervisor');
const icon = () => toggle().querySelector('svg[data-icon="delegate"]');

describe('SupervisorToggle (Delegate only)', () => {
  it('off: the icon and its name, the name going on a narrow composer', () => {
    render(<SupervisorToggle on={false} onChange={vi.fn()} />);
    expect(toggle().getAttribute('aria-pressed')).toBe('false');
    expect(toggle().className).toBe(COMPOSER_DD);
    expect(icon()).not.toBeNull();
    expect(toggle().textContent).toBe('Delegate only');
    expect(screen.getByTestId('composer-supervisor-label').className).toContain('@max-[640px]/composer:hidden');
  });

  it('on: the highlighted icon alone, still named on hover', () => {
    const onChange = vi.fn();
    render(<SupervisorToggle on onChange={onChange} />);
    expect(toggle().getAttribute('aria-pressed')).toBe('true');
    expect(toggle().className).toBe(COMPOSER_ICON_ON);
    expect(icon()).not.toBeNull();
    expect(toggle().textContent).toBe('');
    expect(toggle().getAttribute('aria-label')).toBe('Delegate only');
    expect(toggle().getAttribute('data-tip')).toBe('Delegate only');
    fireEvent.click(toggle());
    expect(onChange).toHaveBeenLastCalledWith(false);
  });

  it('says on hover, in both languages, whose sub-agents do the work', () => {
    const { unmount } = render(<SupervisorToggle on={false} onChange={vi.fn()} />);
    expect(toggle().getAttribute('data-tip-note')).toContain('its own sub-agents');
    unmount();
    localStorage.setItem('orbital.locale', 'zh');
    render(<LocaleProvider><SupervisorToggle on={false} onChange={vi.fn()} /></LocaleProvider>);
    expect(toggle().textContent).toBe('仅派发');
    expect(toggle().getAttribute('data-tip-note')).toContain('它自己的子 Agent');
  });
});
