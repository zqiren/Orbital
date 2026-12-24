// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import HintSign from './HintSign';

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

describe('HintSign keepInside', () => {
  /** A 374px-wide scrolling box; the bubble's right edge is at `right`. */
  function open(right: number, keepInside: boolean) {
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      return { right: this.getAttribute('role') === 'tooltip' ? right : 374 } as DOMRect;
    });
    render(<div style={{ overflowX: 'auto' }}><HintSign label="l" testId="sign" keepInside={keepInside}>words</HintSign></div>);
    fireEvent.click(screen.getByTestId('sign'));
    return screen.getByRole('tooltip').style.marginLeft;
  }

  it('moves a bubble that the box would cut, and only then', () => {
    expect(open(492, true)).toBe('-126px');
    cleanup();
    expect(open(300, true)).toBe('');
    cleanup();
    expect(open(492, false)).toBe('');
  });
});
