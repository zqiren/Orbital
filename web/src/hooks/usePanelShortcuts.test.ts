// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/** 2026-12-19: ⌘B / ⌘⇧B / ⌘. toggle the three panels, ⌘K the project search. */
import { describe, it, expect, vi, afterEach } from 'vitest';
import { renderHook, cleanup } from '@testing-library/react';
import { appShortcutAria, appShortcutLabel, matchAppShortcut, useAppShortcut } from './usePanelShortcuts';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  document.body.innerHTML = '';
});

function onPlatform(p: string) {
  vi.spyOn(navigator, 'platform', 'get').mockReturnValue(p);
}

function press(init: KeyboardEventInit & { keyCode?: number }, target: EventTarget = document.body) {
  const e = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init });
  if (init.keyCode !== undefined) Object.defineProperty(e, 'keyCode', { value: init.keyCode });
  target.dispatchEvent(e);
  return e;
}

function kd(init: KeyboardEventInit) {
  return new KeyboardEvent('keydown', init);
}

describe('matchAppShortcut', () => {
  it('maps each key on a Mac (⌘) and elsewhere (Ctrl)', () => {
    expect(matchAppShortcut(kd({ key: 'b', metaKey: true }), 'mac')).toBe('projects');
    expect(matchAppShortcut(kd({ key: 'B', metaKey: true, shiftKey: true }), 'mac')).toBe('sessions');
    expect(matchAppShortcut(kd({ key: '.', metaKey: true }), 'mac')).toBe('panel');
    expect(matchAppShortcut(kd({ key: 'k', metaKey: true }), 'mac')).toBe('search');
    expect(matchAppShortcut(kd({ key: 'b', ctrlKey: true }), 'windows')).toBe('projects');
    expect(matchAppShortcut(kd({ key: 'B', ctrlKey: true, shiftKey: true }), 'windows')).toBe('sessions');
    expect(matchAppShortcut(kd({ key: '.', ctrlKey: true }), 'windows')).toBe('panel');
    expect(matchAppShortcut(kd({ key: 'k', ctrlKey: true }), 'windows')).toBe('search');
  });

  it('takes only the platform modifier: Ctrl+B stays the Mac text field’s, ⌘B is not Windows’', () => {
    expect(matchAppShortcut(kd({ key: 'b', ctrlKey: true }), 'mac')).toBeNull();
    expect(matchAppShortcut(kd({ key: 'b', metaKey: true }), 'windows')).toBeNull();
    expect(matchAppShortcut(kd({ key: 'b', metaKey: true, ctrlKey: true }), 'mac')).toBeNull();
  });

  it('ignores extra modifiers and a Shift the key does not name', () => {
    expect(matchAppShortcut(kd({ key: 'b', metaKey: true, altKey: true }), 'mac')).toBeNull();
    expect(matchAppShortcut(kd({ key: '∫', code: 'KeyB', metaKey: true, altKey: true }), 'mac')).toBeNull();
    expect(matchAppShortcut(kd({ key: '>', code: 'Period', metaKey: true, shiftKey: true }), 'mac')).toBeNull();
    expect(matchAppShortcut(kd({ key: 'K', metaKey: true, shiftKey: true }), 'mac')).toBeNull();
    expect(matchAppShortcut(kd({ key: 'b' }), 'mac')).toBeNull();
  });

  it('never during input-method composition', () => {
    expect(matchAppShortcut(kd({ key: 'b', metaKey: true, isComposing: true }), 'mac')).toBeNull();
    const e = kd({ key: 'Process', metaKey: true });
    Object.defineProperty(e, 'keyCode', { value: 229 });
    expect(matchAppShortcut(e, 'mac')).toBeNull();
  });

  it('reads the physical key on a non-Latin layout', () => {
    expect(matchAppShortcut(kd({ key: 'и', code: 'KeyB', ctrlKey: true }), 'windows')).toBe('projects');
    expect(matchAppShortcut(kd({ key: 'л', code: 'KeyK', ctrlKey: true }), 'windows')).toBe('search');
  });

  it('labels and aria values follow the platform', () => {
    expect(appShortcutLabel('sessions', 'mac')).toBe('⌘⇧B');
    expect(appShortcutLabel('sessions', 'windows')).toBe('Ctrl+Shift+B');
    expect(appShortcutLabel('panel', 'mac')).toBe('⌘.');
    expect(appShortcutAria('projects', 'mac')).toBe('Meta+B');
    expect(appShortcutAria('sessions', 'windows')).toBe('Control+Shift+B');
    expect(appShortcutAria('panel', 'windows')).toBe('Control+.');
  });
});

describe('useAppShortcut', () => {
  it('runs each key’s handler from anywhere, a text field included, and takes the default', () => {
    onPlatform('MacIntel');
    const projects = vi.fn();
    const sessions = vi.fn();
    const panel = vi.fn();
    const search = vi.fn();
    renderHook(() => {
      useAppShortcut('projects', projects);
      useAppShortcut('sessions', sessions);
      useAppShortcut('panel', panel);
      useAppShortcut('search', search);
    });
    const field = document.createElement('textarea');
    document.body.appendChild(field);
    expect(press({ key: 'b', metaKey: true }, field).defaultPrevented).toBe(true);
    press({ key: 'B', metaKey: true, shiftKey: true }, field);
    press({ key: '.', metaKey: true });
    press({ key: 'k', metaKey: true });
    expect([projects, sessions, panel, search].map((f) => f.mock.calls.length)).toEqual([1, 1, 1, 1]);
  });

  it('uses Ctrl off the Mac', () => {
    onPlatform('Win32');
    const projects = vi.fn();
    renderHook(() => useAppShortcut('projects', projects));
    press({ key: 'b', metaKey: true });
    expect(projects).not.toHaveBeenCalled();
    press({ key: 'b', ctrlKey: true });
    expect(projects).toHaveBeenCalledTimes(1);
  });

  it('does nothing with extra modifiers or while composing', () => {
    onPlatform('MacIntel');
    const projects = vi.fn();
    renderHook(() => useAppShortcut('projects', projects));
    press({ key: 'b', metaKey: true, altKey: true });
    press({ key: 'b', metaKey: true, ctrlKey: true });
    press({ key: 'b', metaKey: true, isComposing: true });
    press({ key: 'Process', metaKey: true, keyCode: 229 });
    expect(projects).not.toHaveBeenCalled();
  });

  it('a page without the panel: nothing runs, no error', () => {
    onPlatform('MacIntel');
    const search = vi.fn();
    renderHook(() => {
      useAppShortcut('search', search);
      useAppShortcut('sessions', undefined);
    });
    expect(() => press({ key: 'B', metaKey: true, shiftKey: true })).not.toThrow();
    expect(search).not.toHaveBeenCalled();
  });

  it('skips the live browser view and keys another handler took', () => {
    onPlatform('MacIntel');
    const panel = vi.fn();
    renderHook(() => useAppShortcut('panel', panel));
    const live = document.createElement('div');
    live.setAttribute('data-browser-live', 'true');
    const inner = document.createElement('canvas');
    live.appendChild(inner);
    document.body.appendChild(live);
    expect(press({ key: '.', metaKey: true }, inner).defaultPrevented).toBe(false);
    const el = document.createElement('div');
    document.body.appendChild(el);
    el.addEventListener('keydown', (ev) => ev.preventDefault());
    press({ key: '.', metaKey: true }, el);
    expect(panel).not.toHaveBeenCalled();
  });

  it('the newest registration wins, the earlier one returns on unmount, and all stop on unmount', () => {
    onPlatform('MacIntel');
    const first = vi.fn();
    const second = vi.fn();
    const a = renderHook(() => useAppShortcut('sessions', first));
    const b = renderHook(() => useAppShortcut('sessions', second));
    press({ key: 'B', metaKey: true, shiftKey: true });
    expect(second).toHaveBeenCalledTimes(1);
    expect(first).not.toHaveBeenCalled();
    b.unmount();
    press({ key: 'B', metaKey: true, shiftKey: true });
    expect(first).toHaveBeenCalledTimes(1);
    a.unmount();
    expect(press({ key: 'B', metaKey: true, shiftKey: true }).defaultPrevented).toBe(false);
  });

  it('calls the latest handler without re-registering', () => {
    onPlatform('MacIntel');
    const one = vi.fn();
    const two = vi.fn();
    const { rerender } = renderHook(({ fn }) => useAppShortcut('projects', fn), { initialProps: { fn: one } });
    rerender({ fn: two });
    press({ key: 'b', metaKey: true });
    expect(one).not.toHaveBeenCalled();
    expect(two).toHaveBeenCalledTimes(1);
  });
});
