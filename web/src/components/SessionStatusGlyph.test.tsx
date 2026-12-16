// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

// Spec 222: the session mark. One colour rule — green spinner = working,
// accent "?" = needs you, blue 10px dot = finished and not seen, amber =
// failed, grey hourglass = limited; a pinned idle row shows its pin, and an
// unread pinned row the dot instead. (Replaces the old ⚠-on-error glyph tests: a
// failure now owns the mark slot instead of a trailing ⚠.)

import { describe, it, expect, afterEach } from 'vitest';
import { render, screen, cleanup } from '@testing-library/react';
import { SessionMark } from './SessionStatusGlyph';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

afterEach(() => cleanup());

describe('SessionMark', () => {
  it('needs you: the accent "?" mark', () => {
    render(<SessionMark state={{ kind: 'need', text: 'ls', about: 'approval' }} />);
    const m = screen.getByTestId('session-mark-need');
    expect(m.className).toContain('text-accent');
    expect(m.querySelector('svg')).not.toBeNull();
  });

  it('working: a real spinner element, not a text glyph', () => {
    render(<SessionMark state={{ kind: 'working', plan: null, startedAt: null }} />);
    const m = screen.getByTestId('session-mark-working');
    expect(m.className).toContain('session-spin');
    expect(m.textContent).toBe('');
  });

  // jsdom does not load the stylesheet, so the colour contract is pinned on
  // the CSS itself: every "working" spinner draws in the green `-text` token
  // (3:1 on small marks in both themes), never grey; the unread dot (the
  // session column's and the Workbench card's) is a still dot in the accent
  // blue, the needs-you mark's colour (they differ by shape); the spinner
  // stops under reduced motion.
  // (Read from disk: vitest runs with `css: false`, so a `?raw` CSS import is
  // empty.)
  it('working marks are the green -text token on every surface; the unread dot is the accent blue', () => {
    const indexCss = readFileSync(resolve(process.cwd(), 'src/index.css'), 'utf8');
    const workbenchCss = readFileSync(resolve(process.cwd(), 'src/components/workbench/workbench.css'), 'utf8');
    const rule = (css: string, selector: string) => {
      const at = css.indexOf(`${selector} {`);
      expect(at, selector).toBeGreaterThanOrEqual(0);
      return css.slice(at, css.indexOf('}', at));
    };
    for (const [css, selector] of [
      [indexCss, '.session-spin'],
      [indexCss, '.project-dot-working'],
      [workbenchCss, '.wb-dot.is-run'],
    ] as const) {
      const body = rule(css, selector);
      expect(body, selector).toContain('color: var(--color-success-text)');
      expect(body, selector).not.toContain('--color-secondary');
      expect(body, selector).toContain('animation: session-spin');
    }
    for (const [css, selector] of [
      [indexCss, '.session-unread-dot'],
      [workbenchCss, '.wb-dot.is-new'],
    ] as const) {
      const body = rule(css, selector);
      expect(body, selector).toContain('background: var(--color-accent)');
      expect(body, selector).not.toContain('success');
      expect(body, selector).not.toContain('animation');
    }
    // No separate unread token is left behind in either theme.
    expect(indexCss).not.toContain('--color-unread-dot');
    expect(workbenchCss).not.toContain('--color-unread-dot');
    // The Workbench needs-you mark is the "?" in the accent, not a plain dot.
    expect(rule(workbenchCss, '.wb-dot.is-need')).toContain('color: var(--color-accent)');
    expect(rule(workbenchCss, '.wb-dot.is-need')).toContain('background: transparent');
    expect(indexCss).toMatch(/@media \(prefers-reduced-motion: reduce\) \{\s*\.session-spin \{ animation: none; \}/);
    expect(indexCss).toContain('@media (prefers-reduced-motion: reduce) { .project-dot-working { animation: none; } }');
    expect(workbenchCss).toMatch(/\.wb-dot\.is-run[^{]*\{ animation: none !important; \}/);
  });

  it('failed: an amber "!" with the error detail as its tooltip', () => {
    render(<SessionMark state={{ kind: 'failed' }} detail="Provider error 529" />);
    const m = screen.getByTestId('session-mark-failed');
    expect(m.className).toContain('text-warning-text');
    expect(m.getAttribute('title')).toContain('Provider error 529');
  });

  it('limited: a quiet grey hourglass', () => {
    render(<SessionMark state={{ kind: 'limited', resetsAt: null }} />);
    expect(screen.getByTestId('session-mark-limited').className).toContain('text-muted');
  });

  it('unread: the blue dot, which replaces the pin on a pinned row', () => {
    render(<SessionMark state={{ kind: 'unread' }} pinned />);
    expect(screen.getByTestId('session-unread-dot').className).toContain('session-unread-dot');
    expect(screen.queryByTestId('session-pin-glyph')).toBeNull();
  });

  it('idle: the pin when pinned, else nothing', () => {
    const { container, rerender } = render(<SessionMark state={{ kind: 'idle' }} pinned />);
    expect(screen.getByTestId('session-pin-glyph')).toBeTruthy();
    rerender(<SessionMark state={{ kind: 'idle' }} />);
    expect(container.innerHTML).toBe('');
  });

  it('a failed pinned row shows the failure, not the pin', () => {
    render(<SessionMark state={{ kind: 'failed' }} pinned />);
    expect(screen.queryByTestId('session-pin-glyph')).toBeNull();
    expect(screen.getByTestId('session-mark-failed')).toBeTruthy();
  });
});
