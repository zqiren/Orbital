// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * The pinned worker's permission mode pill (2026-12-09, variant A): the
 * agent's own mode names, untranslated; the riskiest in the warning tone;
 * the agent's description only as a hover title.
 */

import { render, screen, cleanup, fireEvent } from '@testing-library/react';
import { describe, it, expect, vi, afterEach } from 'vitest';

import WorkerModeSelect from './WorkerModeSelect';
import { LocaleProvider } from '../i18n/LocaleContext';

afterEach(() => {
  cleanup();
  localStorage.removeItem('orbital.locale');
});

const MODES = [
  { id: 'read-only', name: 'Read Only', hint: 'Codex can read files in the current workspace.' },
  { id: 'workspace', name: 'Default' },
  { id: 'auto-review', name: 'Approve for me' },
  { id: 'full', name: 'Full Access', risky: true },
];
const trigger = () => screen.getByTestId('composer-worker-mode');

describe('WorkerModeSelect', () => {
  it('is one shield, whatever the mode; the name and the agent’s hint are on hover', () => {
    const { rerender } = render(<WorkerModeSelect modes={MODES} value={MODES[0]} onChange={vi.fn()} />);
    const icon = trigger().innerHTML;
    expect(trigger().textContent).toBe('');
    expect(trigger().getAttribute('data-tip')).toBe('Permission mode: Read Only');
    expect(trigger().getAttribute('data-tip-note')).toContain('Codex can read');
    rerender(<WorkerModeSelect modes={MODES} value={MODES[2]} onChange={vi.fn()} />);
    expect(trigger().innerHTML).toBe(icon);
    fireEvent.click(trigger());
    expect(trigger().getAttribute('data-tip')).toBeNull();
    // No icon beside a row but the tick of the checked one.
    expect(screen.getAllByRole('menuitemradio').map((r) => r.querySelectorAll('svg').length)).toEqual([0, 0, 1, 0]);
  });

  it('is highlighted only away from the mode the agent starts in, never in the warning tone', () => {
    const { rerender } = render(<WorkerModeSelect modes={MODES} value={MODES[2]} initial="auto-review" onChange={vi.fn()} />);
    expect(trigger().className).not.toContain('text-accent-text');
    for (const mode of [MODES[0], MODES[3]]) {
      rerender(<WorkerModeSelect modes={MODES} value={mode} initial="auto-review" onChange={vi.fn()} />);
      expect(trigger().className).toContain('text-accent-text');
      expect(trigger().className).not.toContain('text-error-text');
    }
    // An older daemon does not say where the agent starts: nothing is claimed.
    rerender(<WorkerModeSelect modes={MODES} value={MODES[3]} initial={null} onChange={vi.fn()} />);
    expect(trigger().className).not.toContain('text-accent-text');
  });

  it('lists every mode; the hint is a title, not text; a pick calls back', () => {
    const onChange = vi.fn();
    render(<WorkerModeSelect modes={MODES} value={MODES[2]} onChange={onChange} />);
    fireEvent.click(trigger());
    const rows = screen.getAllByRole('menuitemradio');
    expect(rows.map((r) => r.textContent)).toEqual(['Read Only', 'Default', 'Approve for me', 'Full Access']);
    expect(rows[0].getAttribute('title')).toContain('Codex can read');
    expect(screen.queryByText(/Codex can read/)).toBeNull();
    expect(rows[2].getAttribute('aria-checked')).toBe('true');
    expect(rows[3].className).toContain('text-error-text');
    fireEvent.click(rows[3]);
    expect(onChange).toHaveBeenCalledWith('full');
    expect(screen.queryByRole('menu')).toBeNull();
  });

  it('picking the shown mode changes nothing', () => {
    const onChange = vi.fn();
    render(<WorkerModeSelect modes={MODES} value={MODES[1]} onChange={onChange} />);
    fireEvent.click(trigger());
    fireEvent.click(screen.getAllByRole('menuitemradio')[1]);
    expect(onChange).not.toHaveBeenCalled();
  });

  it('mode names stay the agent’s in Chinese; only the label is translated', () => {
    localStorage.setItem('orbital.locale', 'zh');
    render(<LocaleProvider><WorkerModeSelect modes={MODES} value={MODES[0]} onChange={vi.fn()} /></LocaleProvider>);
    expect(trigger().getAttribute('aria-label')).toBe('权限模式: Read Only');
    fireEvent.click(trigger());
    expect(screen.getByRole('menu').getAttribute('aria-label')).toBe('权限模式');
    expect(screen.getAllByRole('menuitemradio')[3].textContent).toBe('Full Access');
  });

  // Orbital's own entries (an ACP agent with no never-ask mode of its own,
  // or no list): the only names in the pill not the agent's, so translated.
  const AGY = [
    { id: 'default', name: 'Default' },
    { id: 'accept-edits', name: 'Accept edits' },
    { id: 'plan', name: 'Plan' },
    { id: 'orbital-allow-all', name: 'Allow all', risky: true },
  ];
  const NO_LIST = [
    { id: 'orbital-ask', name: 'Ask' },
    { id: 'orbital-allow-all', name: 'Allow all', risky: true },
  ];

  it('Allow all is the last row, in Orbital’s words and the warning tone', () => {
    render(<WorkerModeSelect modes={AGY} value={AGY[3]} onChange={vi.fn()} />);
    expect(trigger().getAttribute('data-tip')).toBe('Permission mode: Allow all');
    fireEvent.click(trigger());
    const rows = screen.getAllByRole('menuitemradio');
    expect(rows.map((r) => r.textContent)).toEqual(['Default', 'Accept edits', 'Plan', 'Allow all']);
    expect(rows[3].getAttribute('aria-checked')).toBe('true');
    expect(rows[3].className).toContain('text-error-text');
  });

  it('Orbital’s entries are translated; the agent’s names are not', () => {
    localStorage.setItem('orbital.locale', 'zh');
    const { unmount } = render(
      <LocaleProvider><WorkerModeSelect modes={AGY} value={AGY[3]} onChange={vi.fn()} /></LocaleProvider>,
    );
    expect(trigger().getAttribute('aria-label')).toBe('权限模式: 全部允许');
    fireEvent.click(trigger());
    expect(screen.getAllByRole('menuitemradio').map((r) => r.textContent))
      .toEqual(['Default', 'Accept edits', 'Plan', '全部允许']);
    unmount();
    render(<LocaleProvider><WorkerModeSelect modes={NO_LIST} value={NO_LIST[0]} onChange={vi.fn()} /></LocaleProvider>);
    expect(trigger().getAttribute('data-tip')).toBe('权限模式: 询问');
    fireEvent.click(trigger());
    expect(screen.getAllByRole('menuitemradio').map((r) => r.textContent)).toEqual(['询问', '全部允许']);
  });
});
