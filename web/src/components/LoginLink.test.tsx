// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, cleanup, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import LoginLink from './LoginLink';

afterEach(() => cleanup());

const URL_ = 'https://claude.ai/oauth/authorize?code=true&client_id=abc&state=xyz';

describe('LoginLink', () => {
  it('renders the sign-in link and a copy button after it', () => {
    // jsdom has no clipboard; without one the copy button renders nothing.
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText: vi.fn(async () => undefined) }, configurable: true, writable: true,
    });
    render(<LoginLink url={URL_} data-testid="the-link" />);
    const link = screen.getByTestId('the-link');
    expect(link.tagName).toBe('A');
    expect(link).toHaveAttribute('href', URL_);
    expect(link).toHaveAttribute('target', '_blank');
    expect(link).toHaveTextContent('Open the sign-in page');
    const copy = screen.getByTestId('the-link-copy');
    expect(copy).toHaveAttribute('aria-label', 'Copy sign-in link');
    // The button sits after the link, and outside it: the Welcome page
    // truncates the link and the icon must never be clipped with it.
    expect(link.contains(copy)).toBe(false);
    expect(link.compareDocumentPosition(copy) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it('clicking the copy button writes exactly the URL', async () => {
    const user = userEvent.setup();
    const writeText = vi.fn(async () => undefined);
    // After setup(): userEvent installs its own clipboard stub.
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText }, configurable: true, writable: true,
    });
    render(<LoginLink url={URL_} data-testid="the-link" />);
    await user.click(screen.getByTestId('the-link-copy'));
    expect(writeText).toHaveBeenCalledTimes(1);
    expect(writeText).toHaveBeenCalledWith(URL_);
    await waitFor(() =>
      expect(screen.getByTestId('the-link-copy')).toHaveAttribute('data-copied', 'true'),
    );
  });

  it('keeps the link when the clipboard API is missing (plain-http LAN dev)', () => {
    Object.defineProperty(navigator, 'clipboard', {
      value: undefined, configurable: true, writable: true,
    });
    render(<LoginLink url={URL_} data-testid="the-link" />);
    expect(screen.getByTestId('the-link')).toHaveAttribute('href', URL_);
    expect(screen.queryByTestId('the-link-copy')).toBeNull();
  });
});
