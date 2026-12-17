// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// A markdown image that points at a workspace file is drawn inline in chat,
// from the file-content route's base64 envelope (the relay-safe path the side
// panel's image preview uses), and opens the side panel on click.

import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { ReactNode } from 'react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const { apiMock } = vi.hoisted(() => ({ apiMock: vi.fn() }));
vi.mock('../config', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../config')>();
  return { ...actual, api: apiMock };
});

import MarkdownContent from './MarkdownContent';
import { ChatProjectContext, PathProjectContext, PathSessionContext } from './filePreviewContext';
import { FilesSessionContext } from '../hooks/filesSession';
import { clearWorkspaceImageCache, INLINE_IMAGE_MAX_BYTES } from '../hooks/useWorkspaceImage';

const WS = '/Users/you/repo';
const PNG_B64 = 'iVBORw0KGgo=';

function imageEnvelope(over: Record<string, unknown> = {}) {
  return { path: 'x', type: 'image', mime: 'image/png', content: PNG_B64, size: 8, revision: 'r1', ...over };
}

function inChat(node: ReactNode, projectId: string | null = 'p1', session?: string) {
  return (
    <ChatProjectContext.Provider value={projectId ?? undefined}>
      <FilesSessionContext.Provider value={session}>{node}</FilesSessionContext.Provider>
    </ChatProjectContext.Provider>
  );
}

beforeEach(() => {
  apiMock.mockReset();
  clearWorkspaceImageCache();
});

describe('MarkdownContent — workspace images in chat', () => {
  it('draws a workspace-relative image as a data URL from the file-content route', async () => {
    apiMock.mockResolvedValue(imageEnvelope());
    const onOpenPath = vi.fn();
    render(inChat(<MarkdownContent content="![组件原型](docs/design/shot.png)" workspace={WS} onOpenPath={onOpenPath} />));

    expect(screen.getByTestId('workspace-image-placeholder')).toBeTruthy();
    const img = await screen.findByRole('img', { name: '组件原型' });
    expect(img.getAttribute('src')).toBe(`data:image/png;base64,${PNG_B64}`);
    expect(apiMock).toHaveBeenCalledTimes(1);
    expect(apiMock).toHaveBeenCalledWith(
      '/api/v2/projects/p1/files/content?path=docs%2Fdesign%2Fshot.png&document_preview=1',
    );

    // A click opens the file in the side panel, like its card.
    fireEvent.click(screen.getByRole('button', { name: 'Open docs/design/shot.png in the preview panel' }));
    expect(onOpenPath).toHaveBeenCalledWith('docs/design/shot.png');
  });

  it('decodes a CJK path and carries the worktree session', async () => {
    apiMock.mockResolvedValue(imageEnvelope());
    render(inChat(<MarkdownContent content="![](prototypes/小橘.png)" workspace={WS} onOpenPath={vi.fn()} />, 'p1', 's9'));
    await screen.findByRole('button', { name: 'Open prototypes/小橘.png in the preview panel' });
    await waitFor(() => expect(document.querySelector('img')).not.toBeNull());
    expect(apiMock).toHaveBeenCalledWith(
      `/api/v2/projects/p1/files/content?path=${encodeURIComponent('prototypes/小橘.png')}&document_preview=1&session_id=s9`,
    );
  });

  it('does not fetch again when the message re-renders', async () => {
    apiMock.mockResolvedValue(imageEnvelope());
    const onOpenPath = vi.fn();
    const { rerender } = render(inChat(<MarkdownContent content="![a](a.png)" workspace={WS} onOpenPath={onOpenPath} />));
    await screen.findByRole('img', { name: 'a' });
    rerender(inChat(<MarkdownContent content={'![a](a.png)\n\nmore text'} workspace={WS} onOpenPath={onOpenPath} />));
    rerender(inChat(<MarkdownContent content={'![a](a.png)\n\nmore text, more'} workspace={WS} onOpenPath={onOpenPath} />));
    expect(screen.getByRole('img', { name: 'a' })).toBeTruthy();
    expect(apiMock).toHaveBeenCalledTimes(1);
  });

  it('a later mount revalidates by revision and keeps the held picture when unchanged', async () => {
    apiMock.mockResolvedValueOnce(imageEnvelope());
    const first = render(inChat(<MarkdownContent content="![a](a.png)" workspace={WS} onOpenPath={vi.fn()} />));
    await screen.findByRole('img', { name: 'a' });
    first.unmount();

    apiMock.mockResolvedValueOnce({ path: 'a.png', revision: 'r1', unchanged: true });
    render(inChat(<MarkdownContent content="![a](a.png)" workspace={WS} onOpenPath={vi.fn()} />));
    // Shown at once from the cache while the revalidation runs.
    expect(screen.getByRole('img', { name: 'a' }).getAttribute('src')).toBe(`data:image/png;base64,${PNG_B64}`);
    await waitFor(() => expect(apiMock).toHaveBeenCalledTimes(2));
    expect(apiMock.mock.calls[1][0]).toContain('&if_revision=r1');
    await act(async () => {});
    expect(screen.getByRole('img', { name: 'a' })).toBeTruthy();
  });

  it('falls back to the file card when the fetch fails', async () => {
    apiMock.mockRejectedValue(new Error('404 File not found'));
    const onOpenPath = vi.fn();
    render(inChat(<MarkdownContent content="![Shot](docs/shot.png)" workspace={WS} onOpenPath={onOpenPath} />));
    await waitFor(() => expect(screen.queryByTestId('workspace-image-placeholder')).toBeNull());
    expect(document.querySelector('img')).toBeNull();
    const card = screen.getByRole('button', { name: 'Open docs/shot.png in the preview panel' });
    expect(card.textContent).toContain('Shot');
    expect(card.textContent).toContain('shot.png');
    fireEvent.click(card);
    expect(onOpenPath).toHaveBeenCalledWith('docs/shot.png');
  });

  it('falls back to the card for a non-image answer or a file above the inline cap', async () => {
    apiMock.mockResolvedValueOnce({ path: 'a.png', type: 'binary', content: '', size: 3 });
    apiMock.mockResolvedValueOnce(imageEnvelope({ size: INLINE_IMAGE_MAX_BYTES + 1 }));
    render(inChat(<MarkdownContent content={'![](a.png)\n\n![](b.png)'} workspace={WS} onOpenPath={vi.fn()} />));
    await waitFor(() => expect(screen.queryAllByTestId('workspace-image-placeholder')).toHaveLength(0));
    expect(document.querySelector('img')).toBeNull();
    expect(screen.getByRole('button', { name: 'Open a.png in the preview panel' }).textContent).toContain('a.png');
    expect(screen.getByRole('button', { name: 'Open b.png in the preview panel' }).textContent).toContain('b.png');
  });

  it('shows the card, without a request, when no project is known', () => {
    render(inChat(<MarkdownContent content="![Shot](shot.png)" workspace={WS} onOpenPath={vi.fn()} />, null));
    expect(document.querySelector('img')).toBeNull();
    expect(screen.getByRole('button', { name: 'Open shot.png in the preview panel' }).textContent).toContain('Shot');
    expect(apiMock).not.toHaveBeenCalled();
  });

  it('keeps an external https image a plain capped img', () => {
    render(inChat(<MarkdownContent content="![logo](https://example.com/logo.png)" workspace={WS} onOpenPath={vi.fn()} />));
    const img = screen.getByRole('img', { name: 'logo' });
    expect(img.getAttribute('src')).toBe('https://example.com/logo.png');
    expect(img.className).toContain('max-w-full');
    expect(img.closest('button')).toBeNull();
    expect(apiMock).not.toHaveBeenCalled();
  });

  it('renders an out-of-workspace path as inert text, no img', () => {
    render(inChat(<MarkdownContent content="![tmp shot](/tmp/x.png)" workspace={WS} onOpenPath={vi.fn()} />));
    expect(document.querySelector('img')).toBeNull();
    expect(screen.getByTitle('/tmp/x.png').textContent).toBe('tmp shot');
    expect(screen.queryByRole('button')).toBeNull();
    expect(apiMock).not.toHaveBeenCalled();
  });

  it('an outside image the chat names and the daemon confirms is a read-only card, never fetched as a picture', async () => {
    apiMock.mockImplementation(async (url: string, opts?: { body?: string }) => {
      if (url.endsWith('/files/check-paths')) {
        const body = JSON.parse(opts?.body ?? '{}') as { paths: string[] };
        return {
          results: Object.fromEntries(body.paths.map((p) => [p, { status: 'outside', matches: [p] }])),
        };
      }
      throw new Error(`unexpected request ${url}`);
    });
    const onOpenPath = vi.fn();
    render(
      <PathProjectContext.Provider value="p-outside-image">
        <PathSessionContext.Provider value="sess-1">
          {inChat(<MarkdownContent content="![tmp shot](/tmp/x.png)" workspace={WS} onOpenPath={onOpenPath} />)}
        </PathSessionContext.Provider>
      </PathProjectContext.Provider>,
    );
    // Inert text until the daemon answers.
    expect(screen.getByTitle('/tmp/x.png').textContent).toBe('tmp shot');
    const card = await screen.findByRole('button', { name: 'Open /tmp/x.png in the preview panel' });
    expect(document.querySelector('img')).toBeNull();
    expect(apiMock.mock.calls.every(([url]) => String(url).endsWith('/files/check-paths'))).toBe(true);
    fireEvent.click(card);
    expect(onOpenPath).toHaveBeenCalledWith('/tmp/x.png');
  });

  it('non-chat mode keeps the bare img, with no request', () => {
    render(inChat(<MarkdownContent content="![a](docs/a.png)" />));
    const img = screen.getByRole('img', { name: 'a' });
    expect(img.getAttribute('src')).toBe('docs/a.png');
    expect(img.className).toBe('');
    expect(apiMock).not.toHaveBeenCalled();
  });
});
