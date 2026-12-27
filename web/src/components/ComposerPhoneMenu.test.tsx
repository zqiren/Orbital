// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * The composer's `+` on a phone (2026-12-15): one menu with attach, the
 * model, the access level and the new-worktree toggle (2026-12-16). Each row
 * shows under the same condition as its desktop pill; Model and Access open
 * the pill's own choices, Worktree flips in place.
 */

import { render, screen, cleanup, fireEvent, act } from '@testing-library/react';
import { describe, it, expect, vi, afterEach } from 'vitest';

import ComposerPhoneMenu, { type ComposerPhoneMenuProps } from './ComposerPhoneMenu';
import type { ComposerModels } from './ComposerModelPicker';
import type { WorkerModelInfo } from '../hooks/useConversationModels';
import { LocaleProvider } from '../i18n/LocaleContext';
import type { WorktreeOptions } from '../types';

afterEach(() => {
  cleanup();
  localStorage.removeItem('orbital.locale');
});

const CLAUDE: WorkerModelInfo = {
  slug: 'claude-code',
  models: [{ value: 'sonnet', label: 'Sonnet 5.5' }, { value: 'opus', label: 'Opus 5.5' }],
  levels: ['low', 'high'],
  settingsModel: 'sonnet', settingsEffort: null, model: null, effort: null,
};

function models(over: Partial<ComposerModels> = {}): ComposerModels {
  return {
    workers: { 'claude-code': CLAUDE },
    onWorkerChange: vi.fn().mockResolvedValue(true),
    manager: {
      cards: [
        { id: 'c1', name: 'DeepSeek v4.1 · OpenCode Go', provider: 'opencode-go' },
        { id: 'c2', name: 'Kimi K2.5', provider: 'moonshot' },
      ],
      cardId: null,
      defaultName: 'DeepSeek v4.1 · OpenCode Go',
      defaultProvider: 'opencode-go',
      onChange: vi.fn().mockResolvedValue(true),
    },
    onMenuOpen: vi.fn(),
    ...over,
  };
}

const OPTS: WorktreeOptions = { available: true, can_create: true };

function props(over: Partial<ComposerPhoneMenuProps> = {}): ComposerPhoneMenuProps {
  return {
    onAttach: vi.fn(),
    model: { target: null, models: models() },
    access: { safeMode: true, onChange: vi.fn() },
    folder: { options: OPTS, on: false, onChange: vi.fn() },
    branch: null,
    ...over,
  };
}

function renderMenu(p: ComposerPhoneMenuProps = props()) {
  return render(<LocaleProvider><ComposerPhoneMenu {...p} /></LocaleProvider>);
}

const plus = () => screen.getByTestId('composer-phone-plus');
const menu = () => screen.queryByTestId('composer-phone-menu');
const row = (id: string) => screen.queryByTestId(`composer-phone-${id}`);
const value = (id: string) => screen.getByTestId(`composer-phone-${id}-value`).textContent;

describe('ComposerPhoneMenu', () => {
  it('+ opens the menu (not the file chooser): attach, model, access, worktree', () => {
    const p = props();
    renderMenu(p);
    expect(menu()).toBeNull();
    fireEvent.click(plus());
    expect(p.onAttach).not.toHaveBeenCalled();
    expect(menu()).not.toBeNull();
    expect(plus().getAttribute('aria-expanded')).toBe('true');
    const order = Array.from(menu()!.querySelectorAll('[role="menuitem"], [role="menuitemcheckbox"]'))
      .map((el) => el.getAttribute('data-testid'));
    expect(order).toEqual(['composer-phone-attach', 'composer-phone-model', 'composer-phone-access', 'composer-phone-folder']);
    expect(value('model')).toBe('DeepSeek v4.1 · OpenCode Go');
    expect(value('access')).toBe('Safe mode');
    // Single-word labels.
    expect(row('model')!.textContent).toContain('Model');
    expect(row('access')!.textContent).toContain('Access');
    expect(row('folder')!.textContent).toBe('Worktree');
    expect(row('folder')!.getAttribute('role')).toBe('menuitemcheckbox');
    expect(row('folder')!.getAttribute('aria-checked')).toBe('false');
  });

  it('Supervisor is an on/off row like Worktree, last, and absent with nobody to hand work to', () => {
    const onChange = vi.fn();
    const { rerender } = renderMenu(props({ supervisor: { on: false, onChange } }));
    fireEvent.click(plus());
    const r = row('supervisor')!;
    expect(r.textContent).toBe('Delegate only');
    expect(r.className).toBe(row('folder')!.className);
    expect(r.previousElementSibling).toBe(row('folder'));
    fireEvent.click(r);
    expect(onChange).toHaveBeenCalledWith(true);
    expect(menu()).not.toBeNull();
    rerender(<LocaleProvider><ComposerPhoneMenu {...props({ supervisor: { on: true, onChange } })} /></LocaleProvider>);
    expect(row('supervisor')!.getAttribute('aria-checked')).toBe('true');
    rerender(<LocaleProvider><ComposerPhoneMenu {...props({ supervisor: null })} /></LocaleProvider>);
    expect(row('supervisor')).toBeNull();
  });

  it('Attach files runs the attach action and closes the menu', () => {
    const p = props();
    renderMenu(p);
    fireEvent.click(plus());
    fireEvent.click(row('attach')!);
    expect(p.onAttach).toHaveBeenCalledTimes(1);
    expect(menu()).toBeNull();
  });

  it('a second tap on + closes it; so does a tap outside; Esc steps back, then closes', () => {
    renderMenu();
    fireEvent.click(plus());
    fireEvent.click(plus());
    expect(menu()).toBeNull();
    fireEvent.click(plus());
    act(() => { fireEvent.mouseDown(document.body); });
    expect(menu()).toBeNull();
    fireEvent.click(plus());
    fireEvent.click(row('access')!);
    act(() => { fireEvent.keyDown(document, { key: 'Escape' }); });
    expect(menu()!.getAttribute('data-panel')).toBe('root');
    act(() => { fireEvent.keyDown(document, { key: 'Escape' }); });
    expect(menu()).toBeNull();
  });

  it('a tap inside a choice list does not count as outside (the row it swapped out is gone)', () => {
    renderMenu();
    fireEvent.click(plus());
    const accessRow = row('access')!;
    fireEvent.mouseDown(accessRow);
    fireEvent.click(accessRow);
    // The tapped row has unmounted; a tap on the new panel keeps it open.
    fireEvent.mouseDown(screen.getByTestId('composer-phone-back'));
    expect(menu()!.getAttribute('data-panel')).toBe('access');
  });

  it('Model opens the model picker\'s own choices; a pick saves and closes', async () => {
    const m = models();
    renderMenu(props({ model: { target: null, models: m } }));
    fireEvent.click(plus());
    fireEvent.click(row('model')!);
    expect(m.onMenuOpen).toHaveBeenCalled();
    expect(menu()!.getAttribute('data-panel')).toBe('model');
    expect(screen.getByTestId('pin-model-panel-orbital')).toBeTruthy();
    await act(async () => { fireEvent.click(screen.getByTestId('pin-model-card-c2')); });
    expect(m.manager!.onChange).toHaveBeenCalledWith('c2');
    expect(menu()).toBeNull();
  });

  it('a worker target: its model and thinking; a thinking pick stays open', async () => {
    const m = models();
    renderMenu(props({ model: { target: 'claude-code', targetName: 'Claude Code', models: m }, access: null }));
    fireEvent.click(plus());
    expect(value('model')).toBe('Sonnet 5.5');
    fireEvent.click(row('model')!);
    await act(async () => { fireEvent.click(screen.getByTestId('pin-model-level-high')); });
    expect(m.onWorkerChange).toHaveBeenCalledWith('claude-code', { effort: 'high' });
    expect(menu()).not.toBeNull();
    await act(async () => { fireEvent.click(screen.getByTestId('pin-model-opt-opus')); });
    expect(m.onWorkerChange).toHaveBeenCalledWith('claude-code', { model: 'opus' });
    expect(menu()).toBeNull();
  });

  it('a failed model save keeps the list open and says so', async () => {
    const m = models();
    m.manager!.onChange = vi.fn().mockResolvedValue(false);
    renderMenu(props({ model: { target: null, models: m } }));
    fireEvent.click(plus());
    fireEvent.click(row('model')!);
    await act(async () => { fireEvent.click(screen.getByTestId('pin-model-card-c2')); });
    expect(menu()!.getAttribute('data-panel')).toBe('model');
    expect(screen.getByTestId('pin-model-error')).toBeTruthy();
  });

  it('Access opens the two levels; Full access keeps its warning tone', () => {
    const onChange = vi.fn();
    renderMenu(props({ access: { safeMode: true, onChange } }));
    fireEvent.click(plus());
    fireEvent.click(row('access')!);
    const full = Array.from(menu()!.querySelectorAll('[role="menuitemradio"]'))
      .find((el) => el.textContent === 'Full access') as HTMLElement;
    expect(full.className).toContain('text-error-text');
    fireEvent.click(full);
    expect(onChange).toHaveBeenCalledWith(false);
    expect(menu()).toBeNull();
  });

  it('in full access the Access row itself is in the warning tone', () => {
    renderMenu(props({ access: { safeMode: false, onChange: vi.fn() } }));
    fireEvent.click(plus());
    expect(value('access')).toBe('Full access');
    expect(screen.getByTestId('composer-phone-access-value').className).toContain('text-error-text');
  });

  it('picking the current level saves nothing', () => {
    const onChange = vi.fn();
    renderMenu(props({ access: { safeMode: true, onChange } }));
    fireEvent.click(plus());
    fireEvent.click(row('access')!);
    const safe = Array.from(menu()!.querySelectorAll('[role="menuitemradio"]'))
      .find((el) => el.textContent === 'Safe mode') as HTMLElement;
    fireEvent.click(safe);
    expect(onChange).not.toHaveBeenCalled();
  });

  it('Worktree flips the toggle in place and the menu stays open', () => {
    const onChange = vi.fn();
    const { rerender } = renderMenu(props({ folder: { options: OPTS, on: false, onChange } }));
    fireEvent.click(plus());
    fireEvent.click(row('folder')!);
    expect(onChange).toHaveBeenCalledWith(true);
    expect(menu()).not.toBeNull();
    rerender(<LocaleProvider><ComposerPhoneMenu {...props({ folder: { options: OPTS, on: true, onChange } })} /></LocaleProvider>);
    expect(row('folder')!.getAttribute('aria-checked')).toBe('true');
    fireEvent.click(row('folder')!);
    expect(onChange).toHaveBeenLastCalledWith(false);
  });

  it('rows hide under their pills\' conditions', () => {
    // No model choice (DSH), a pinned worker (no access), no git repository.
    renderMenu(props({
      model: { target: 'dsh', models: models() },
      access: null,
      folder: { options: { available: false }, on: false, onChange: vi.fn() },
    }));
    fireEvent.click(plus());
    expect(row('attach')).not.toBeNull();
    expect(row('model')).toBeNull();
    expect(row('access')).toBeNull();
    expect(row('folder')).toBeNull();
  });

  it('Orbital with no model picker (no cards data) has no Model row', () => {
    renderMenu(props({ model: { target: null, models: models({ manager: undefined }) } }));
    fireEvent.click(plus());
    expect(row('model')).toBeNull();
  });

  it('no new worktree possible (a repository without a commit): no Worktree row', () => {
    renderMenu(props({
      folder: { options: { available: true, can_create: false }, on: true, onChange: vi.fn() },
    }));
    fireEvent.click(plus());
    expect(row('folder')).toBeNull();
  });

  it('a started session in a worktree shows its branch, not a choice', () => {
    renderMenu(props({
      folder: null,
      branch: { path: '/repo-feature', branch: 'feature/login' } as ComposerPhoneMenuProps['branch'],
    }));
    fireEvent.click(plus());
    expect(row('folder')).toBeNull();
    expect(row('branch')!.textContent).toContain('feature/login');
    expect(row('branch')!.tagName).toBe('DIV');
  });

  it('every button is type="button" (never submits an enclosing form)', () => {
    const onSubmit = vi.fn((e: Event) => e.preventDefault());
    const { container } = render(
      <LocaleProvider>
        <form onSubmit={(e) => onSubmit(e.nativeEvent)}>
          <ComposerPhoneMenu {...props()} />
        </form>
      </LocaleProvider>);
    fireEvent.click(plus());
    fireEvent.click(row('access')!);
    fireEvent.click(screen.getByTestId('composer-phone-back'));
    for (const b of Array.from(container.querySelectorAll('button'))) expect(b.getAttribute('type')).toBe('button');
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it('Chinese labels', () => {
    localStorage.setItem('orbital.locale', 'zh');
    renderMenu(props({ access: { safeMode: false, onChange: vi.fn() } }));
    fireEvent.click(plus());
    expect(row('attach')!.textContent).toBe('添加附件');
    expect(row('model')!.textContent).toContain('模型');
    expect(row('access')!.textContent).toContain('权限');
    expect(value('access')).toBe('完全访问');
    expect(row('folder')!.textContent).toBe('Worktree');
  });
});
