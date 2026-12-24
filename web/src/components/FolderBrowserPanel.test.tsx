// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * FolderBrowserPanel unit tests (backlog #25) — the browsing UI embedded
 * inline in CreateProject's workspace picker. Covers: browse-once-on-mount
 * (the sole remaining regression guard for the infinite re-fetch loop, now
 * that backlog #26 deleted the standalone-wrapper test that also covered it),
 * leaf click selects, "Use this folder" selects the currently-browsed
 * directory regardless of children, and the "New folder" affordance (create
 * -> POST /api/v2/platform/mkdir -> navigate into + select the created path;
 * a mkdir error surfaces inline, never as a toast).
 */

import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest';
import { render, cleanup, act, screen, fireEvent, waitFor } from '@testing-library/react';

afterEach(() => {
  cleanup();
});

const { apiFn, MockApiError } = vi.hoisted(() => {
  class MockApiError extends Error {
    constructor(public status: number, public detail: string) {
      super(detail);
      this.name = 'ApiError';
    }
  }
  return { apiFn: vi.fn(), MockApiError };
});
vi.mock('../config', () => ({
  api: (...args: unknown[]) => apiFn(...args),
  ApiError: MockApiError,
  isRemotePhone: false,
  BASE_URL: 'http://localhost:8000',
}));

import FolderBrowserPanel from './FolderBrowserPanel';

function mockBrowseResponses() {
  apiFn.mockImplementation(async (path: string, init?: { method?: string; body?: string }) => {
    if (typeof path === 'string' && path.startsWith('/api/v2/platform/browse')) {
      return {
        path: '/home/user',
        parent: '/home',
        display_name: 'user',
        entries: [
          { name: 'projects', path: '/home/user/projects', has_children: true },
          { name: 'leaf', path: '/home/user/leaf', has_children: false },
        ],
      };
    }
    if (path === '/api/v2/platform/folders') {
      return { status: 'ok', folders: [] };
    }
    if (path === '/api/v2/platform/mkdir' && init?.method === 'POST') {
      const body = JSON.parse(init.body || '{}');
      return { status: 'ok', path: `${body.parent}/${body.name}` };
    }
    throw new Error(`unexpected path: ${path}`);
  });
}

async function settle(rounds = 4) {
  for (let i = 0; i < rounds; i++) {
    await act(async () => {
      await new Promise((r) => setTimeout(r, 0));
    });
  }
}

function browseCallCount() {
  return apiFn.mock.calls.filter(
    (c) => typeof c[0] === 'string' && c[0].startsWith('/api/v2/platform/browse'),
  ).length;
}

beforeEach(() => {
  apiFn.mockClear();
  mockBrowseResponses();
});

describe('FolderBrowserPanel', () => {
  it('browses the default folder exactly once on mount (no re-fetch loop)', async () => {
    render(<FolderBrowserPanel onSelect={() => {}} />);
    await settle();
    expect(browseCallCount()).toBe(1);
  });

  it('a cloud drive is a shortcut under its own name; one that may not be read says so', async () => {
    const drive = '/home/user/Library/Mobile Documents/com~apple~CloudDocs';
    const base = apiFn.getMockImplementation()!;
    apiFn.mockImplementation(async (path: string, init?: { method?: string; body?: string }) => {
      if (path === '/api/v2/platform/folders') {
        return { status: 'ok', folders: [{ path: drive, display_name: 'iCloud Drive', accessible: true, access_note: null }] };
      }
      if (path === `/api/v2/platform/browse?path=${encodeURIComponent(drive)}`) throw new MockApiError(403, 'x');
      return base(path, init);
    });
    render(<FolderBrowserPanel onSelect={() => {}} />);
    await settle();
    fireEvent.click(screen.getByText('iCloud Drive'));
    await settle();
    expect(screen.getByText("Can't open this folder")).toBeTruthy();
  });

  it('selects a leaf folder (no children) directly on click', async () => {
    const onSelect = vi.fn();
    render(<FolderBrowserPanel onSelect={onSelect} />);
    await settle();

    fireEvent.click(screen.getByText('leaf'));
    expect(onSelect).toHaveBeenCalledWith('/home/user/leaf');
  });

  it('navigates (does not select) into a folder that has children', async () => {
    const onSelect = vi.fn();
    render(<FolderBrowserPanel onSelect={onSelect} />);
    await settle();

    fireEvent.click(screen.getByText('projects'));
    await settle();
    expect(onSelect).not.toHaveBeenCalled();
    expect(browseCallCount()).toBe(2);
  });

  it('"Use this folder" selects the currently-browsed directory regardless of children', async () => {
    const onSelect = vi.fn();
    render(<FolderBrowserPanel onSelect={onSelect} />);
    await settle();

    fireEvent.click(screen.getByText('Use this folder'));
    expect(onSelect).toHaveBeenCalledWith('/home/user');
  });

  it('creates a new folder, navigates into it, and selects it', async () => {
    const onSelect = vi.fn();
    render(<FolderBrowserPanel onSelect={onSelect} />);
    await settle();

    fireEvent.click(screen.getByText('New folder'));
    const input = screen.getByPlaceholderText('Folder name');
    fireEvent.change(input, { target: { value: 'my-app' } });
    fireEvent.click(screen.getByText('Create'));
    await settle();

    expect(apiFn).toHaveBeenCalledWith('/api/v2/platform/mkdir', {
      method: 'POST',
      body: JSON.stringify({ parent: '/home/user', name: 'my-app' }),
    });
    // Navigated into the new folder...
    expect(browseCallCount()).toBe(2);
    expect(apiFn.mock.calls.some(
      (c) => typeof c[0] === 'string' && c[0].includes(encodeURIComponent('/home/user/my-app')),
    )).toBe(true);
    // ...and selected it.
    expect(onSelect).toHaveBeenCalledWith('/home/user/my-app');
  });

  it('does not render any <form> elements (the panel is embedded inline inside CreateProject\'s own <form>; a nested <form> is invalid HTML)', async () => {
    const { container } = render(<FolderBrowserPanel onSelect={() => {}} />);
    await settle();
    expect(container.querySelectorAll('form')).toHaveLength(0);
  });

  it('Enter in the manual-path input navigates', async () => {
    render(<FolderBrowserPanel onSelect={() => {}} />);
    await settle();

    const manualInput = screen.getByPlaceholderText('Type a path and press Enter...');
    fireEvent.change(manualInput, { target: { value: '/home/user/projects' } });
    fireEvent.keyDown(manualInput, { key: 'Enter' });
    await settle();

    expect(browseCallCount()).toBe(2);
    expect(apiFn.mock.calls.some(
      (c) => typeof c[0] === 'string' && c[0].includes(encodeURIComponent('/home/user/projects')),
    )).toBe(true);
  });

  it('Enter in the new-folder input creates the folder', async () => {
    const onSelect = vi.fn();
    render(<FolderBrowserPanel onSelect={onSelect} />);
    await settle();

    fireEvent.click(screen.getByText('New folder'));
    const input = screen.getByPlaceholderText('Folder name');
    fireEvent.change(input, { target: { value: 'my-app' } });
    fireEvent.keyDown(input, { key: 'Enter' });
    await settle();

    expect(apiFn).toHaveBeenCalledWith('/api/v2/platform/mkdir', {
      method: 'POST',
      body: JSON.stringify({ parent: '/home/user', name: 'my-app' }),
    });
    expect(onSelect).toHaveBeenCalledWith('/home/user/my-app');
  });

  it('prefills the new-folder name from suggestedFolderName, still editable before Create', async () => {
    const onSelect = vi.fn();
    render(<FolderBrowserPanel onSelect={onSelect} suggestedFolderName="Copenhagen Trip" />);
    await settle();

    fireEvent.click(screen.getByText('New folder'));
    const input = screen.getByPlaceholderText('Folder name') as HTMLInputElement;
    expect(input.value).toBe('Copenhagen Trip');

    fireEvent.click(screen.getByText('Create'));
    await settle();

    expect(apiFn).toHaveBeenCalledWith('/api/v2/platform/mkdir', {
      method: 'POST',
      body: JSON.stringify({ parent: '/home/user', name: 'Copenhagen Trip' }),
    });
    expect(onSelect).toHaveBeenCalledWith('/home/user/Copenhagen Trip');
  });

  it('opens the new-folder input empty when no suggestion is given', async () => {
    render(<FolderBrowserPanel onSelect={() => {}} />);
    await settle();

    fireEvent.click(screen.getByText('New folder'));
    expect((screen.getByPlaceholderText('Folder name') as HTMLInputElement).value).toBe('');
  });

  describe('a late answer for an older listing request', () => {
    // The first (home) listing is held open until the test releases it, so
    // the user's typed path is answered first and the home answer lands late.
    function holdFirstListing() {
      let release!: (outcome: { ok: true } | { ok: false; error: unknown }) => void;
      let first = true;
      apiFn.mockImplementation(async (path: string) => {
        if (typeof path === 'string' && path.startsWith('/api/v2/platform/browse')) {
          if (first) {
            first = false;
            const outcome = await new Promise<{ ok: true } | { ok: false; error: unknown }>((r) => { release = r; });
            if (!outcome.ok) throw outcome.error;
            return { path: '/home/user', parent: '/home', display_name: 'user', entries: [
              { name: 'home-child', path: '/home/user/home-child', has_children: true },
            ] };
          }
          return { path: '/home/user/projects', parent: '/home/user', display_name: 'projects', entries: [
            { name: 'app', path: '/home/user/projects/app', has_children: true },
          ] };
        }
        if (path === '/api/v2/platform/folders') return { status: 'ok', folders: [] };
        throw new Error(`unexpected path: ${path}`);
      });
      return (outcome: { ok: true } | { ok: false; error: unknown }) => release(outcome);
    }

    async function typePath(value: string) {
      const manualInput = screen.getByPlaceholderText('Type a path and press Enter...');
      fireEvent.change(manualInput, { target: { value } });
      fireEvent.keyDown(manualInput, { key: 'Enter' });
      await settle();
    }

    it('does not send the picker back to home when the first listing arrives after a typed path', async () => {
      const onSelect = vi.fn();
      const releaseFirst = holdFirstListing();
      render(<FolderBrowserPanel onSelect={onSelect} />);
      await settle();

      await typePath('/home/user/projects');
      expect(screen.getByText('app')).toBeTruthy();

      await act(async () => { releaseFirst({ ok: true }); });
      await settle();

      const manualInput = screen.getByPlaceholderText('Type a path and press Enter...') as HTMLInputElement;
      expect(manualInput.value).toBe('/home/user/projects');
      expect(screen.getByText('app')).toBeTruthy();
      expect(screen.queryByText('home-child')).toBeNull();

      fireEvent.click(screen.getByText('Use this folder'));
      expect(onSelect).toHaveBeenCalledWith('/home/user/projects');
    });

    it('ignores an error from the older listing too', async () => {
      const releaseFirst = holdFirstListing();
      render(<FolderBrowserPanel onSelect={() => {}} />);
      await settle();

      await typePath('/home/user/projects');
      await act(async () => { releaseFirst({ ok: false, error: new MockApiError(403, 'Home is not readable') }); });
      await settle();

      expect(screen.queryByText('Home is not readable')).toBeNull();
      expect(screen.getByText('app')).toBeTruthy();
    });
  });

  it('shows a mkdir error inline instead of a toast, and does not select', async () => {
    const onSelect = vi.fn();
    apiFn.mockImplementation(async (path: string, init?: { method?: string }) => {
      if (typeof path === 'string' && path.startsWith('/api/v2/platform/browse')) {
        return {
          path: '/home/user',
          parent: '/home',
          display_name: 'user',
          entries: [],
        };
      }
      if (path === '/api/v2/platform/folders') return { status: 'ok', folders: [] };
      if (path === '/api/v2/platform/mkdir' && init?.method === 'POST') {
        throw new MockApiError(409, 'A folder with that name already exists');
      }
      throw new Error(`unexpected path: ${path}`);
    });

    render(<FolderBrowserPanel onSelect={onSelect} />);
    await settle();

    fireEvent.click(screen.getByText('New folder'));
    fireEvent.change(screen.getByPlaceholderText('Folder name'), { target: { value: 'dup' } });
    fireEvent.click(screen.getByText('Create'));

    await waitFor(() => {
      expect(screen.getByText('A folder with that name already exists')).toBeTruthy();
    });
    expect(onSelect).not.toHaveBeenCalled();
  });
});
