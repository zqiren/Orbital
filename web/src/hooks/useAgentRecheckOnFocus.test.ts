// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/** 1202: coming back to the window asks the daemon for an agent check. */
import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest';
import { renderHook, cleanup } from '@testing-library/react';

const apiMock = vi.fn((..._args: unknown[]) => Promise.resolve({ started: true }));
vi.mock('../config', () => ({ api: (...args: unknown[]) => apiMock(...args) }));

import { FOCUS_CHECK_PATH, useAgentRecheckOnFocus } from './useAgentRecheckOnFocus';

let visibility: DocumentVisibilityState = 'visible';

function setVisibility(state: DocumentVisibilityState) {
  visibility = state;
  document.dispatchEvent(new Event('visibilitychange'));
}

beforeEach(() => {
  apiMock.mockClear();
  visibility = 'visible';
  Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => visibility });
});

afterEach(() => {
  cleanup();
});

describe('useAgentRecheckOnFocus', () => {
  it('asks nothing at mount, or on a focus that follows no absence', () => {
    renderHook(() => useAgentRecheckOnFocus());
    window.dispatchEvent(new Event('focus'));
    setVisibility('visible');
    expect(apiMock).not.toHaveBeenCalled();
  });

  it('asks once when the window regains focus after losing it', () => {
    renderHook(() => useAgentRecheckOnFocus());
    window.dispatchEvent(new Event('blur'));
    expect(apiMock).not.toHaveBeenCalled();
    window.dispatchEvent(new Event('focus'));
    expect(apiMock).toHaveBeenCalledTimes(1);
    expect(apiMock).toHaveBeenCalledWith(FOCUS_CHECK_PATH, { method: 'POST' });
    window.dispatchEvent(new Event('focus'));
    expect(apiMock).toHaveBeenCalledTimes(1);
  });

  it('asks once when a hidden page becomes visible, even if focus fires too', () => {
    renderHook(() => useAgentRecheckOnFocus());
    window.dispatchEvent(new Event('blur'));
    setVisibility('hidden');
    setVisibility('visible');
    window.dispatchEvent(new Event('focus'));
    expect(apiMock).toHaveBeenCalledTimes(1);
  });

  it('asks again after each absence', () => {
    renderHook(() => useAgentRecheckOnFocus());
    for (let i = 0; i < 3; i += 1) {
      window.dispatchEvent(new Event('blur'));
      window.dispatchEvent(new Event('focus'));
    }
    expect(apiMock).toHaveBeenCalledTimes(3);
  });

  it('a daemon that does not answer breaks nothing', async () => {
    apiMock.mockImplementationOnce(() => Promise.reject(new Error('offline')));
    renderHook(() => useAgentRecheckOnFocus());
    window.dispatchEvent(new Event('blur'));
    expect(() => window.dispatchEvent(new Event('focus'))).not.toThrow();
    await Promise.resolve();
  });

  it('does nothing while disabled, and stops listening when unmounted', () => {
    const off = renderHook(() => useAgentRecheckOnFocus(false));
    window.dispatchEvent(new Event('blur'));
    window.dispatchEvent(new Event('focus'));
    off.unmount();
    const on = renderHook(() => useAgentRecheckOnFocus());
    on.unmount();
    window.dispatchEvent(new Event('blur'));
    window.dispatchEvent(new Event('focus'));
    expect(apiMock).not.toHaveBeenCalled();
  });
});
