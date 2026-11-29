// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { afterEach, describe, expect, it } from 'vitest';
import { shouldGoBackOnEscape } from './escapeBack';

afterEach(() => {
  document.body.innerHTML = '';
});

describe('shouldGoBackOnEscape', () => {
  const esc = (init: KeyboardEventInit = {}) => new KeyboardEvent('keydown', { key: 'Escape', cancelable: true, ...init });
  const allVisible = () => true;
  it('a plain Esc goes back', () => {
    expect(shouldGoBackOnEscape(esc(), document, allVisible)).toBe(true);
  });
  it('not another key, not a handled Esc, not while an IME composes', () => {
    expect(shouldGoBackOnEscape(new KeyboardEvent('keydown', { key: 'Enter' }), document, allVisible)).toBe(false);
    const handled = esc();
    handled.preventDefault();
    expect(shouldGoBackOnEscape(handled, document, allVisible)).toBe(false);
    expect(shouldGoBackOnEscape(esc({ isComposing: true }), document, allVisible)).toBe(false);
  });
  it('not while a menu or dialog is open: Esc closes that first', () => {
    document.body.innerHTML = '<div role="menu"></div>';
    expect(shouldGoBackOnEscape(esc(), document, allVisible)).toBe(false);
    expect(shouldGoBackOnEscape(esc(), document, () => false)).toBe(true);
  });
  it('not while typing in a field that has text', () => {
    document.body.innerHTML = '<textarea id="t"></textarea>';
    const ta = document.getElementById('t') as HTMLTextAreaElement;
    ta.focus();
    expect(shouldGoBackOnEscape(esc(), document, allVisible)).toBe(true);
    ta.value = 'half a thought';
    expect(shouldGoBackOnEscape(esc(), document, allVisible)).toBe(false);
  });
});
