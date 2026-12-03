// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { act, renderHook, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createElement, type ReactNode } from 'react';
import { ApiError } from '../config';
import { FilesSessionContext } from './filesSession';
import { fileContentPath, listRecent, openInBrowser, revealPath, useFileBytes, useFiles, useRecentFiles } from './useFiles';

const URL_A = '/api/v2/projects/p1/files/preview?path=a.pdf';
const URL_B = '/api/v2/projects/p1/files/preview?path=b.pdf';

const fetchMock = vi.fn();

beforeEach(() => {
  fetchMock.mockReset();
  vi.stubGlobal('fetch', fetchMock);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

/** A fetch that never settles on its own and rejects when aborted. */
function pendingUntilAborted(_url: string, init?: RequestInit): Promise<Response> {
  return new Promise((_resolve, reject) => {
    init?.signal?.addEventListener('abort', () =>
      reject(new DOMException('Aborted', 'AbortError')),
    );
  });
}

describe('file content requests opt in to the document envelope (spec 090)', () => {
  it('fileContentPath encodes both segments and adds document_preview=1', () => {
    expect(fileContentPath('p 1', 'docs/a b.pdf')).toBe(
      '/api/v2/projects/p%201/files/content?path=docs%2Fa%20b.pdf&document_preview=1',
    );
  });

  it('useFiles().getFileContent sends the flag', async () => {
    fetchMock.mockResolvedValue(
      new Response(
        JSON.stringify({ path: 'docs/a.pdf', type: 'document', format: 'pdf', content: '', size: 1, truncated: false }),
        { status: 200, headers: { 'content-type': 'application/json' } },
      ),
    );
    const { result } = renderHook(() => useFiles());
    let data: Awaited<ReturnType<typeof result.current.getFileContent>> = null;
    await act(async () => {
      data = await result.current.getFileContent('p1', 'docs/a.pdf');
    });
    const url = String(fetchMock.mock.calls[0][0]);
    expect(url).toContain('/api/v2/projects/p1/files/content?path=docs%2Fa.pdf');
    expect(url).toContain('document_preview=1');
    expect(data).toMatchObject({ type: 'document', format: 'pdf' });
  });
});

describe('conditional re-read (spec 103)', () => {
  it('fileContentPath appends if_revision only when a revision is given', () => {
    expect(fileContentPath('p1', 'a.md')).not.toContain('if_revision');
    expect(fileContentPath('p1', 'a.md', '1a2b-3c')).toBe(
      '/api/v2/projects/p1/files/content?path=a.md&document_preview=1&if_revision=1a2b-3c',
    );
  });

  it('useFiles().getFileContent forwards the revision and returns the unchanged envelope as-is', async () => {
    fetchMock.mockResolvedValue(
      new Response(JSON.stringify({ path: 'a.md', revision: '1a2b-3c', unchanged: true }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      }),
    );
    const { result } = renderHook(() => useFiles());
    let data: Awaited<ReturnType<typeof result.current.getFileContent>> = null;
    await act(async () => {
      data = await result.current.getFileContent('p1', 'a.md', '1a2b-3c');
    });
    expect(String(fetchMock.mock.calls[0][0])).toContain('&if_revision=1a2b-3c');
    expect(data).toEqual({ path: 'a.md', revision: '1a2b-3c', unchanged: true });
  });

  it('a first read never sends if_revision', async () => {
    fetchMock.mockResolvedValue(
      new Response(JSON.stringify({ path: 'a.md', content: 'x', size: 1, truncated: false }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      }),
    );
    const { result } = renderHook(() => useFiles());
    await act(async () => {
      await result.current.getFileContent('p1', 'a.md');
    });
    expect(String(fetchMock.mock.calls[0][0])).not.toContain('if_revision');
  });
});

describe('revealPath (spec 093)', () => {
  it('POSTs the workspace-relative path to the reveal route', async () => {
    fetchMock.mockResolvedValue(
      new Response(JSON.stringify({ revealed: true, path: 'docs/a b.md' }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      }),
    );
    await expect(revealPath('p 1', 'docs/a b.md')).resolves.toBe(true);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toContain('/api/v2/projects/p%201/files/reveal');
    expect(init.method).toBe('POST');
    expect(JSON.parse(String(init.body))).toEqual({ path: 'docs/a b.md' });
  });

  it('sends "" for the project folder itself', async () => {
    fetchMock.mockResolvedValue(new Response('{"revealed":true,"path":""}', { status: 200 }));
    await revealPath('p1', '');
    expect(JSON.parse(String((fetchMock.mock.calls[0] as [string, RequestInit])[1].body))).toEqual({ path: '' });
  });

  it('resolves false instead of throwing when the daemon refuses', async () => {
    fetchMock.mockResolvedValue(new Response('{"detail":"Path not found"}', { status: 404 }));
    await expect(revealPath('p1', 'gone.md')).resolves.toBe(false);
  });

  it('is exposed on useFiles() for the panel, scoped to a worktree session', async () => {
    fetchMock.mockImplementation(async () => new Response('{"revealed":true}', { status: 200 }));
    const { result } = renderHook(() => useFiles());
    await result.current.revealPath('p1', 'a.md');
    expect(JSON.parse(String((fetchMock.mock.calls[0] as [string, RequestInit])[1].body))).toEqual({ path: 'a.md' });
    const wrapper = ({ children }: { children: ReactNode }) =>
      createElement(FilesSessionContext.Provider, { value: 'wt_1' }, children);
    const scoped = renderHook(() => useFiles(), { wrapper });
    await scoped.result.current.revealPath('p1', 'a.md');
    expect(JSON.parse(String((fetchMock.mock.calls[1] as [string, RequestInit])[1].body)))
      .toEqual({ path: 'a.md', session_id: 'wt_1' });
  });
});

describe('openInBrowser', () => {
  it('POSTs the workspace-relative path to the open-in-browser route', async () => {
    fetchMock.mockResolvedValue(
      new Response(JSON.stringify({ opened: true, path: '报告 草稿/首页.html' }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      }),
    );
    await expect(openInBrowser('p 1', '报告 草稿/首页.html')).resolves.toBe(true);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toContain('/api/v2/projects/p%201/files/open-in-browser');
    expect(init.method).toBe('POST');
    expect(JSON.parse(String(init.body))).toEqual({ path: '报告 草稿/首页.html' });
  });

  it('resolves false instead of throwing when the daemon refuses', async () => {
    fetchMock.mockResolvedValue(new Response('{"detail":"Only HTML files open in the browser"}', { status: 400 }));
    await expect(openInBrowser('p1', 'notes.md')).resolves.toBe(false);
  });

  it('is exposed on useFiles() for the panel, scoped to a worktree session', async () => {
    fetchMock.mockImplementation(async () => new Response('{"opened":true}', { status: 200 }));
    const { result } = renderHook(() => useFiles());
    await result.current.openInBrowser('p1', 'a.html');
    expect(JSON.parse(String((fetchMock.mock.calls[0] as [string, RequestInit])[1].body))).toEqual({ path: 'a.html' });
    const wrapper = ({ children }: { children: ReactNode }) =>
      createElement(FilesSessionContext.Provider, { value: 'wt_1' }, children);
    const scoped = renderHook(() => useFiles(), { wrapper });
    await scoped.result.current.getFileContent('p1', 'a.html');
    expect(String(fetchMock.mock.calls[1][0])).toContain('&session_id=wt_1');
  });
});

describe('useFileBytes (spec 090)', () => {
  it('stays idle and fetches nothing for a null URL', () => {
    const { result } = renderHook(() => useFileBytes(null));
    expect(result.current.status).toBe('idle');
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('fetches the preview URL as bytes', async () => {
    fetchMock.mockResolvedValue(
      new Response(new Uint8Array([37, 80, 68, 70]), {
        status: 200,
        headers: { 'content-type': 'application/pdf' },
      }),
    );
    const { result } = renderHook(() => useFileBytes(URL_A));
    expect(result.current.status).toBe('loading');
    await waitFor(() => expect(result.current.status).toBe('ready'));
    expect(new Uint8Array(result.current.bytes!)).toEqual(new Uint8Array([37, 80, 68, 70]));
    expect(String(fetchMock.mock.calls[0][0])).toMatch(/\/api\/v2\/projects\/p1\/files\/preview\?path=a\.pdf$/);
  });

  it('decodes the base64 envelope a relayed request gets', async () => {
    fetchMock.mockResolvedValue(
      new Response(
        JSON.stringify({ encoding: 'base64', content: btoa(String.fromCharCode(0, 128, 255)) }),
        { status: 200, headers: { 'content-type': 'application/json' } },
      ),
    );
    const { result } = renderHook(() => useFileBytes(URL_A));
    await waitFor(() => expect(result.current.status).toBe('ready'));
    expect(new Uint8Array(result.current.bytes!)).toEqual(new Uint8Array([0, 128, 255]));
  });

  it('reports an HTTP failure with its status and detail', async () => {
    fetchMock.mockResolvedValue(
      new Response(JSON.stringify({ detail: 'preview_unavailable: too_large' }), {
        status: 413,
        headers: { 'content-type': 'application/json' },
      }),
    );
    const { result } = renderHook(() => useFileBytes(URL_A));
    await waitFor(() => expect(result.current.status).toBe('error'));
    const error = result.current.error as ApiError;
    expect(error).toBeInstanceOf(ApiError);
    expect(error.status).toBe(413);
    expect(error.message).toBe('preview_unavailable: too_large');
  });

  it('aborts the in-flight fetch when the URL changes and on unmount', () => {
    fetchMock.mockImplementation(pendingUntilAborted);
    const { result, rerender, unmount } = renderHook(({ url }) => useFileBytes(url), {
      initialProps: { url: URL_A },
    });
    const first = fetchMock.mock.calls[0][1].signal as AbortSignal;
    expect(first.aborted).toBe(false);

    rerender({ url: URL_B });
    expect(first.aborted).toBe(true);
    expect(result.current.status).toBe('loading');

    const second = fetchMock.mock.calls[1][1].signal as AbortSignal;
    unmount();
    expect(second.aborted).toBe(true);
  });

  it('never shows the previous file’s bytes for a new URL', async () => {
    fetchMock.mockResolvedValueOnce(
      new Response(new Uint8Array([1]), { status: 200, headers: { 'content-type': 'application/pdf' } }),
    );
    const { result, rerender } = renderHook(({ url }) => useFileBytes(url), {
      initialProps: { url: URL_A },
    });
    await waitFor(() => expect(result.current.status).toBe('ready'));

    fetchMock.mockImplementation(pendingUntilAborted);
    rerender({ url: URL_B });
    expect(result.current.status).toBe('loading');
    expect(result.current.bytes).toBeNull();
  });
});

describe('Recent follows a worktree session (session worktree)', () => {
  const ok = () => new Response('{"files":[{"path":"greet.py","modified_at":1}]}', {
    status: 200, headers: { 'content-type': 'application/json' },
  });

  it('listRecent adds session_id only when given', async () => {
    fetchMock.mockImplementation(async () => ok());
    await listRecent('p1');
    await listRecent('p1', 'wt_1');
    expect(String(fetchMock.mock.calls[0][0])).toMatch(/\/api\/v2\/projects\/p1\/files\/recent$/);
    expect(String(fetchMock.mock.calls[1][0])).toMatch(/\/files\/recent\?session_id=wt_1$/);
  });

  it('useRecentFiles reads the worktree inside a worktree session, the project folder elsewhere', async () => {
    fetchMock.mockImplementation(async () => ok());
    const plain = renderHook(() => useRecentFiles('p1', 0, true));
    await waitFor(() => expect(plain.result.current).toHaveLength(1));
    expect(String(fetchMock.mock.calls[0][0])).not.toContain('session_id');
    const wrapper = ({ children }: { children: ReactNode }) =>
      createElement(FilesSessionContext.Provider, { value: 'wt_1' }, children);
    const scoped = renderHook(() => useRecentFiles('p1', 0, true), { wrapper });
    await waitFor(() => expect(scoped.result.current).toHaveLength(1));
    expect(String(fetchMock.mock.calls[1][0])).toContain('/files/recent?session_id=wt_1');
  });
});
