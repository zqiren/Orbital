// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { act, renderHook } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { createElement, type ReactNode } from 'react';
import { FilesSessionContext } from './filesSession';
import { RELAY_UPLOAD_BYTES } from '../lib/attachment-upload';
import { useWorkspaceUpload } from './useWorkspaceUpload';

afterEach(() => { vi.unstubAllGlobals(); delete window.__ORBITAL_ANYWHERE__; });

function fileOfSize(size: number, name = 'notes.md'): File {
  const f = new File(['x'], name);
  Object.defineProperty(f, 'size', { value: size });
  return f;
}

describe('useWorkspaceUpload', () => {
  it('POSTs the file to the project upload route and reports success', async () => {
    const fetchMock = vi.fn(async () => new Response('{}', { status: 200 }));
    vi.stubGlobal('fetch', fetchMock);
    const { result } = renderHook(() => useWorkspaceUpload('proj 1'));
    let ok = false;
    await act(async () => {
      ok = await result.current.upload(fileOfSize(10));
    });
    expect(ok).toBe(true);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toContain('/api/v2/projects/proj%201/files/upload');
    expect(init.method).toBe('POST');
    expect(init.body).toBeInstanceOf(FormData);
    expect(result.current.error).toBeNull();
    expect(result.current.uploading).toBe(false);
  });

  it('a direct page has no cap', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('{}', { status: 200 })));
    const { result } = renderHook(() => useWorkspaceUpload('p'));
    let ok = false;
    await act(async () => { ok = await result.current.upload(fileOfSize(RELAY_UPLOAD_BYTES + 1)); });
    expect(ok).toBe(true);
  });

  it('through the relay: refuses a file over the cap without a request', async () => {
    window.__ORBITAL_ANYWHERE__ = true;
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    const { result } = renderHook(() => useWorkspaceUpload('p'));
    let ok = true;
    await act(async () => {
      ok = await result.current.upload(fileOfSize(RELAY_UPLOAD_BYTES + 1));
    });
    expect(ok).toBe(false);
    expect(fetchMock).not.toHaveBeenCalled();
    expect(result.current.error).toMatch(/10\.0 MB/);
  });

  it('surfaces the daemon\'s detail on an HTTP error', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ detail: 'Disk full' }), { status: 500 })));
    const { result } = renderHook(() => useWorkspaceUpload('p'));
    await act(async () => {
      await result.current.upload(fileOfSize(10));
    });
    expect(result.current.error).toBe('Disk full');
    act(() => result.current.clearError());
    expect(result.current.error).toBeNull();
  });
});

describe('useWorkspaceUpload — a worktree session (session worktree)', () => {
  async function urlOf(hook: () => ReturnType<typeof useWorkspaceUpload>, wrap?: string) {
    const fetchMock = vi.fn(async () => new Response('{}', { status: 200 }));
    vi.stubGlobal('fetch', fetchMock);
    const wrapper = wrap
      ? ({ children }: { children: ReactNode }) => createElement(FilesSessionContext.Provider, { value: wrap }, children)
      : undefined;
    const { result } = renderHook(hook, { wrapper });
    await act(async () => {
      await result.current.upload(fileOfSize(10));
    });
    return String((fetchMock.mock.calls[0] as unknown as [string])[0]);
  }

  it('no session: the URL is unchanged', async () => {
    expect(await urlOf(() => useWorkspaceUpload('p'))).toMatch(/\/api\/v2\/projects\/p\/files\/upload$/);
  });

  it('inside a worktree session the file goes where its tree is', async () => {
    expect(await urlOf(() => useWorkspaceUpload('p'), 'wt_1')).toMatch(/\/files\/upload\?session_id=wt_1$/);
  });

  it('an explicit session wins (ChatTab sits above its own provider)', async () => {
    expect(await urlOf(() => useWorkspaceUpload('p', 'wt_2'))).toMatch(/\/files\/upload\?session_id=wt_2$/);
  });
});
