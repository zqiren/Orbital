// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { cleanup, fireEvent, render } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { TurnFile, TurnFiles } from '../../types';
import { LocaleProvider } from '../../i18n/LocaleContext';
import TurnChangedLine, { MAX_FILE_CHIPS } from './TurnChangedLine';

const file = (path: string): TurnFile => ({
  path,
  kind: 'modify',
  added: 1,
  removed: 0,
  lines: 3,
  before_sha: 'a',
  turn_sha: 'b',
  current_sha: 'b',
  before_size: 1,
  turn_size: 2,
  clean: true,
  later_editor: null,
  ambiguous: false,
  whole_file_only: false,
  first_v: 1,
  last_v: 2,
  editor: { v: 2, ts: '2026-12-01T00:00:00Z', kind: 'tool', agents: ['management'], ambiguous: false, session_id: 's1', session_name: null, neutral: false },
});

const turn = (n: number): TurnFiles => ({
  status: 'watching',
  session_id: 's1',
  files: Array.from({ length: n }, (_, i) => file(`src/f${String(i).padStart(2, '0')}.md`)),
  no_history: 0,
});

const chips = (c: HTMLElement) => Array.from(c.querySelectorAll('button[title]')).map((b) => b.textContent);
const more = (c: HTMLElement) => c.querySelector('[data-testid="turn-changed-more"]') as HTMLElement | null;
const less = (c: HTMLElement) => c.querySelector('[data-testid="turn-changed-less"]') as HTMLElement | null;

afterEach(() => {
  cleanup();
  localStorage.removeItem('orbital.locale');
});

describe('TurnChangedLine: "+N more" shows the hidden files in place', () => {
  it.each([3, MAX_FILE_CHIPS])('%i files: every chip, nothing to expand', (n) => {
    const { container } = render(<TurnChangedLine turn={turn(n)} onUndo={() => {}} />);
    expect(chips(container)).toHaveLength(n);
    expect(more(container)).toBeNull();
    expect(less(container)).toBeNull();
  });

  it.each([[6, 1], [40, 35]])('%i files: 5 chips and "+%i more"; a click shows them all and never opens undo', (n, hidden) => {
    const onUndo = vi.fn();
    const { container } = render(<TurnChangedLine turn={turn(n)} onUndo={onUndo} />);
    expect(chips(container)).toHaveLength(MAX_FILE_CHIPS);
    const btn = more(container)!;
    expect(btn.tagName).toBe('BUTTON');
    expect(btn.textContent).toBe(`+${hidden} more`);
    expect(btn.getAttribute('aria-expanded')).toBe('false');

    fireEvent.click(btn);
    expect(onUndo).not.toHaveBeenCalled();
    expect(chips(container)).toHaveLength(n);
    expect(chips(container)[n - 1]).toBe(`f${String(n - 1).padStart(2, '0')}.md`);
    expect(more(container)).toBeNull();
    expect(less(container)!.textContent).toBe('Show less');
    expect(less(container)!.getAttribute('aria-expanded')).toBe('true');
    expect(container.textContent).toContain(`Changed ${n} files`);

    fireEvent.click(less(container)!);
    expect(chips(container)).toHaveLength(MAX_FILE_CHIPS);
    expect(more(container)!.textContent).toBe(`+${hidden} more`);
    expect(onUndo).not.toHaveBeenCalled();
  });

  it('with no undo handler the hidden files can still be seen', () => {
    const { container } = render(<TurnChangedLine turn={turn(12)} />);
    expect(container.querySelector('[data-testid="turn-undo"]')).toBeNull();
    const btn = more(container)!;
    expect(btn.tagName).toBe('BUTTON');
    fireEvent.click(btn);
    expect(chips(container)).toHaveLength(12);
  });

  it('a revealed chip opens its file like the first five', () => {
    const onOpenFile = vi.fn();
    const { container } = render(<TurnChangedLine turn={turn(8)} onOpenFile={onOpenFile} />);
    fireEvent.click(more(container)!);
    fireEvent.click(container.querySelectorAll('button[title]')[7]);
    expect(onOpenFile).toHaveBeenCalledWith('src/f07.md', 2);
  });

  it('the undo glyph is still the one way into the undo sheet', () => {
    const onUndo = vi.fn();
    const { container } = render(<TurnChangedLine turn={turn(40)} onUndo={onUndo} />);
    fireEvent.click(container.querySelector('[data-testid="turn-undo"]')!);
    expect(onUndo).toHaveBeenCalledTimes(1);
  });

  it('zh labels', () => {
    localStorage.setItem('orbital.locale', 'zh');
    const { container } = render(
      <LocaleProvider>
        <TurnChangedLine turn={turn(40)} />
      </LocaleProvider>,
    );
    expect(more(container)!.textContent).toBe('还有 35 个');
    fireEvent.click(more(container)!);
    expect(less(container)!.textContent).toBe('收起');
  });
});
