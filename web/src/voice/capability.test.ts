// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from 'vitest';
import { canRecord, isDictationShortcut, shortcutLabel } from './capability';
import { formatModelSize } from './voiceStore';

const gum = { mediaDevices: { getUserMedia: () => Promise.resolve() } };

describe('canRecord', () => {
  it('a secure page with getUserMedia can record', () => {
    expect(canRecord({ isSecureContext: true }, gum)).toBe(true);
  });

  it('plain-http LAN access (not a secure context) cannot', () => {
    expect(canRecord({ isSecureContext: false }, gum)).toBe(false);
  });

  it('a web view without mediaDevices cannot', () => {
    expect(canRecord({ isSecureContext: true }, {})).toBe(false);
    expect(canRecord({ isSecureContext: true }, { mediaDevices: {} })).toBe(false);
  });
});

const key = (o: Partial<KeyboardEvent>) => ({
  code: 'Space', key: ' ', metaKey: false, ctrlKey: false, shiftKey: true, altKey: false,
  isComposing: false, ...o,
}) as KeyboardEvent;

describe('isDictationShortcut', () => {
  it('Cmd+Shift+Space on a Mac', () => {
    expect(isDictationShortcut(key({ metaKey: true }), 'mac')).toBe(true);
    expect(isDictationShortcut(key({ ctrlKey: true }), 'mac')).toBe(false);
  });

  it('Ctrl+Shift+Space elsewhere', () => {
    expect(isDictationShortcut(key({ ctrlKey: true }), 'windows')).toBe(true);
    expect(isDictationShortcut(key({ metaKey: true }), 'windows')).toBe(false);
  });

  it('never while an input method is composing, never with Alt, never without Shift', () => {
    expect(isDictationShortcut(key({ metaKey: true, isComposing: true }), 'mac')).toBe(false);
    expect(isDictationShortcut(key({ metaKey: true, altKey: true }), 'mac')).toBe(false);
    expect(isDictationShortcut(key({ metaKey: true, shiftKey: false }), 'mac')).toBe(false);
    expect(isDictationShortcut(key({ metaKey: true, code: 'KeyS' }), 'mac')).toBe(false);
  });

  it('labels follow the platform', () => {
    expect(shortcutLabel('mac', false)).toBe('⌘⇧Space');
    expect(shortcutLabel('windows', false)).toBe('Ctrl+Shift+Space');
  });

  it('no shortcut on a touch-only device (a phone has no keyboard chord)', () => {
    expect(shortcutLabel('other', true)).toBeNull();
    expect(shortcutLabel('mac', true)).toBeNull(); // an iPad reporting MacIntel
  });
});

describe('formatModelSize', () => {
  it('decimal units, as Finder and the model hosts show them', () => {
    expect(formatModelSize(1036613791)).toBe('1.0 GB');
    expect(formatModelSize(239549735)).toBe('240 MB');
  });
});
