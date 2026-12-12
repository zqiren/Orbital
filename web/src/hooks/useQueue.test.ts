// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { renderHook, act, waitFor } from '@testing-library/react';

vi.mock('./useWebSocket', () => ({
  useWebSocket: () => ({
    on: vi.fn(),
    off: vi.fn(),
    connectionState: 'connected',
    subscribe: vi.fn(),
  }),
}));

let apiFn = vi.fn();
vi.mock('../config', () => ({
  api: (...args: unknown[]) => apiFn(...args),
  ApiError: class ApiError extends Error {},
  isRemotePhone: false,
  BASE_URL: 'http://localhost:8000',
  WS_URL: 'ws://localhost:8000/ws',
}));

import { useQueue } from './useQueue';

/** The POST body of the last /queue/items call, parsed. */
function lastAddItemBody(): Record<string, unknown> {
  const call = apiFn.mock.calls.find(
    ([path, init]) =>
      typeof path === 'string' &&
      path.endsWith('/queue/items') &&
      (init as RequestInit | undefined)?.method === 'POST',
  );
  if (!call) throw new Error('no POST /queue/items call recorded');
  return JSON.parse((call[1] as RequestInit).body as string);
}

describe('useQueue.addItem', () => {
  beforeEach(() => {
    apiFn = vi.fn().mockResolvedValue({
      version: 1,
      state: 'idle',
      items: [],
      chat_session_id: null,
    });
  });

  it('sends file_refs from the composer through to the POST body', async () => {
    const { result } = renderHook(() => useQueue('p1'));
    await waitFor(() => expect(result.current.snapshot).not.toBeNull());

    await act(async () => {
      await result.current.addItem('crop this', {
        priority: 1,
        review: true,
        fileRefs: ['uploads/2026-08-11T101010-shot.png'],
      });
    });

    expect(lastAddItemBody()).toEqual({
      content: 'crop this',
      file_refs: ['uploads/2026-08-11T101010-shot.png'],
      priority: 1,
      review_before_advance: true,
      // Spec 079: an unassigned item posts an explicit null — the route reads
      // presence, so omitting the key would mean "leave it alone" instead.
      agent: null,
    });
  });

  it('defaults file_refs to an empty list for a text-only item', async () => {
    const { result } = renderHook(() => useQueue('p1'));
    await waitFor(() => expect(result.current.snapshot).not.toBeNull());

    await act(async () => {
      await result.current.addItem('text only');
    });

    expect(lastAddItemBody()).toEqual({
      content: 'text only',
      file_refs: [],
      priority: 0,
      review_before_advance: false,
      agent: null,
    });
  });
});

// Spec 079 — reassigning who runs an already-queued item.
describe('useQueue.editItem — agent', () => {
  beforeEach(() => {
    apiFn = vi.fn().mockResolvedValue({
      version: 1,
      state: 'idle',
      items: [],
      chat_session_id: null,
    });
  });

  /** The PATCH body of the last /queue/items/{id} call, parsed. */
  function lastEditBody(): Record<string, unknown> {
    const call = apiFn.mock.calls.find(
      ([path, init]) =>
        typeof path === 'string' &&
        path.includes('/queue/items/') &&
        (init as RequestInit | undefined)?.method === 'PATCH',
    );
    if (!call) throw new Error('no PATCH /queue/items/{id} call recorded');
    return JSON.parse((call[1] as RequestInit).body as string);
  }

  it('sends the new slug when reassigning', async () => {
    const { result } = renderHook(() => useQueue('p1'));
    await waitFor(() => expect(result.current.snapshot).not.toBeNull());

    await act(async () => {
      await result.current.editItem('item_1', { agent: 'codex' });
    });

    expect(lastEditBody()).toEqual({ agent: 'codex' });
  });

  it('sends an explicit null to hand the item back to Orbital', async () => {
    const { result } = renderHook(() => useQueue('p1'));
    await waitFor(() => expect(result.current.snapshot).not.toBeNull());

    await act(async () => {
      await result.current.editItem('item_1', { agent: null });
    });

    // Presence is what the route reads, so the null has to survive
    // serialization — an omitted key means "leave the agent alone".
    const body = lastEditBody();
    expect('agent' in body).toBe(true);
    expect(body.agent).toBeNull();
  });

  it('omits the field entirely when only the text changes', async () => {
    const { result } = renderHook(() => useQueue('p1'));
    await waitFor(() => expect(result.current.snapshot).not.toBeNull());

    await act(async () => {
      await result.current.editItem('item_1', { content: 'new text' });
    });

    expect('agent' in lastEditBody()).toBe(false);
  });
});
