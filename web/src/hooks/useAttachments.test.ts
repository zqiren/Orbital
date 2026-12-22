// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

// Guards the state machine both composers share: caps, the too-big
// pre-flagging, retry, and the object-URL lifetime of image thumbnails.

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { renderHook, act, waitFor } from '@testing-library/react';
import type React from 'react';

vi.mock('../lib/attachment-upload', async (importOriginal) => {
  const actual =
    await importOriginal<typeof import('../lib/attachment-upload')>();
  return { ...actual, uploadFile: vi.fn() };
});

import { RELAY_UPLOAD_BYTES, uploadFile } from '../lib/attachment-upload';
import {
  useAttachments,
  pastedTexts,
  MAX_ATTACHMENTS,
} from './useAttachments';
import { PASTE_CHIP_MIN_CHARS, PASTE_CHIP_MIN_LINES } from '../lib/pasted-text';

const uploadMock = vi.mocked(uploadFile);

function textFile(name: string, size = 4) {
  const f = new File(['x'.repeat(size)], name, { type: 'text/plain' });
  return f;
}

function imageFile(name = 'shot.png') {
  return new File(['png'], name, { type: 'image/png' });
}

/** A File that reports an arbitrary size without allocating it. */
function hugeFile(name: string, size: number) {
  const f = new File(['x'], name, { type: 'application/pdf' });
  Object.defineProperty(f, 'size', { value: size });
  return f;
}

beforeEach(() => {
  uploadMock.mockReset();
  uploadMock.mockResolvedValue({ path: 'uploads/uploaded', size: 4 });
  vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:mock-url');
  vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
});

afterEach(() => { vi.restoreAllMocks(); delete window.__ORBITAL_ANYWHERE__; });

describe('useAttachments', () => {
  it('uploads an added file and records the returned path', async () => {
    uploadMock.mockResolvedValue({ path: 'uploads/notes.txt', size: 4 });
    const { result } = renderHook(() => useAttachments('p1'));

    act(() => result.current.addAttachments([textFile('notes.txt')]));

    await waitFor(() => expect(result.current.attachments[0].status).toBe('done'));
    expect(result.current.attachments[0].uploadedPath).toBe('uploads/notes.txt');
    expect(result.current.anyDone).toBe(true);
    expect(result.current.anyUploading).toBe(false);
    expect(uploadMock.mock.calls[0][0].projectId).toBe('p1');
  });

  it('a direct page has no size cap: a 50 MB file uploads', async () => {
    const { result } = renderHook(() => useAttachments('p1'));
    act(() => result.current.addAttachments([hugeFile('huge.pdf', 50 * 1024 * 1024)]));
    await waitFor(() => expect(result.current.attachments[0].status).toBe('done'));
    expect(uploadMock).toHaveBeenCalledTimes(1);
  });

  it('through the relay: flags an over-size file as an error without uploading it', async () => {
    window.__ORBITAL_ANYWHERE__ = true;
    const { result } = renderHook(() => useAttachments('p1'));

    act(() =>
      result.current.addAttachments([
        hugeFile('huge.pdf', RELAY_UPLOAD_BYTES + 1),
      ]),
    );

    expect(result.current.attachments[0].status).toBe('error');
    expect(result.current.attachments[0].errorMessage).toBe(
      'File exceeds 10 MB limit',
    );
    expect(result.current.anyError).toBe(true);
    // Give the deferred upload kick a tick to prove it never fires.
    await new Promise((r) => setTimeout(r, 5));
    expect(uploadMock).not.toHaveBeenCalled();
  });

  it('caps the staged set and reports the cap through onError', async () => {
    const onError = vi.fn();
    const { result } = renderHook(() => useAttachments('p1', { onError }));

    act(() =>
      result.current.addAttachments(
        Array.from({ length: MAX_ATTACHMENTS + 2 }, (_, i) =>
          textFile(`f${i}.txt`),
        ),
      ),
    );

    await waitFor(() =>
      expect(result.current.attachments).toHaveLength(MAX_ATTACHMENTS),
    );
    expect(onError).toHaveBeenCalledWith(
      `Only ${MAX_ATTACHMENTS} attachments allowed per message.`,
    );

    onError.mockClear();
    act(() => result.current.addAttachments([textFile('one-more.txt')]));
    expect(result.current.attachments).toHaveLength(MAX_ATTACHMENTS);
    expect(onError).toHaveBeenCalledWith(
      `Maximum of ${MAX_ATTACHMENTS} attachments per message.`,
    );
  });

  it('marks a failed upload with its message and retries on demand', async () => {
    uploadMock.mockRejectedValueOnce(new Error('Upload failed (500): boom'));
    const { result } = renderHook(() => useAttachments('p1'));

    act(() => result.current.addAttachments([textFile('notes.txt')]));
    await waitFor(() => expect(result.current.attachments[0].status).toBe('error'));
    expect(result.current.attachments[0].errorMessage).toBe(
      'Upload failed (500): boom',
    );

    uploadMock.mockResolvedValueOnce({ path: 'uploads/notes.txt', size: 4 });
    act(() => result.current.retryAttachment(result.current.attachments[0].id));

    await waitFor(() => expect(result.current.attachments[0].status).toBe('done'));
    expect(result.current.attachments[0].errorMessage).toBeUndefined();
    expect(uploadMock).toHaveBeenCalledTimes(2);
  });

  it('revokes an image thumbnail on remove and on clear', async () => {
    const revoke = vi.mocked(URL.revokeObjectURL);
    const { result } = renderHook(() => useAttachments('p1'));

    act(() => result.current.addAttachments([imageFile('a.png')]));
    await waitFor(() => expect(result.current.attachments[0].status).toBe('done'));
    expect(result.current.attachments[0].thumbnailUrl).toBe('blob:mock-url');

    act(() => result.current.removeAttachment(result.current.attachments[0].id));
    expect(result.current.attachments).toHaveLength(0);
    expect(revoke).toHaveBeenCalledWith('blob:mock-url');

    revoke.mockClear();
    act(() => result.current.addAttachments([imageFile('b.png')]));
    await waitFor(() => expect(result.current.attachments).toHaveLength(1));
    act(() => result.current.clearAttachments());
    expect(result.current.attachments).toHaveLength(0);
    expect(revoke).toHaveBeenCalledWith('blob:mock-url');
  });
});

describe('useAttachments — deferUpload (the Workbench stages, uploads at send)', () => {
  const opts = { deferUpload: true };

  it('stages added files as pending and uploads nothing', async () => {
    const { result } = renderHook(() => useAttachments('', opts));
    act(() => result.current.addAttachments([textFile('a.txt'), textFile('b.txt')]));
    await new Promise((r) => setTimeout(r, 5));
    expect(result.current.attachments.map((a) => a.status)).toEqual(['pending', 'pending']);
    expect(uploadMock).not.toHaveBeenCalled();
  });

  it('uploadAll uploads the staged ones in order into the given project and returns the payload', async () => {
    uploadMock
      .mockResolvedValueOnce({ path: 'uploads/a.txt', size: 4 })
      .mockResolvedValueOnce({ path: 'uploads/b.txt', size: 4 });
    const { result } = renderHook(() => useAttachments('', opts));
    act(() => result.current.addAttachments([textFile('a.txt'), textFile('b.txt')]));
    let payload: unknown;
    await act(async () => { payload = await result.current.uploadAll('proj-b'); });
    expect(payload).toEqual([
      { path: 'uploads/a.txt', mime: 'text/plain', size: 4 },
      { path: 'uploads/b.txt', mime: 'text/plain', size: 4 },
    ]);
    expect(uploadMock.mock.calls.map((c) => c[0].projectId)).toEqual(['proj-b', 'proj-b']);
    expect(result.current.attachments.map((a) => a.status)).toEqual(['done', 'done']);
  });

  it('uploadAll throws when one fails; the chips stay, the failed one in error', async () => {
    uploadMock
      .mockResolvedValueOnce({ path: 'uploads/a.txt', size: 4 })
      .mockRejectedValueOnce(new Error('disk full'));
    const { result } = renderHook(() => useAttachments('', opts));
    act(() => result.current.addAttachments([textFile('a.txt'), textFile('b.txt')]));
    await act(async () => {
      await expect(result.current.uploadAll('proj-b')).rejects.toThrow('disk full');
    });
    expect(result.current.attachments.map((a) => a.status)).toEqual(['done', 'error']);
    expect(result.current.attachments[1].errorMessage).toBe('disk full');
  });

  it('a retry goes back to staged, and the next uploadAll skips what that project already has', async () => {
    uploadMock
      .mockResolvedValueOnce({ path: 'uploads/a.txt', size: 4 })
      .mockRejectedValueOnce(new Error('boom'))
      .mockResolvedValueOnce({ path: 'uploads/b.txt', size: 4 });
    const { result } = renderHook(() => useAttachments('', opts));
    act(() => result.current.addAttachments([textFile('a.txt'), textFile('b.txt')]));
    await act(async () => { await result.current.uploadAll('proj-b').catch(() => {}); });
    act(() => result.current.retryAttachment(result.current.attachments[1].id));
    expect(result.current.attachments[1].status).toBe('pending');
    let payload: unknown;
    await act(async () => { payload = await result.current.uploadAll('proj-b'); });
    expect(uploadMock).toHaveBeenCalledTimes(3);
    expect(payload).toEqual([
      { path: 'uploads/a.txt', mime: 'text/plain', size: 4 },
      { path: 'uploads/b.txt', mime: 'text/plain', size: 4 },
    ]);
  });

  it('uploadAll with ids sends only those, and skips a file over the relay cap', async () => {
    window.__ORBITAL_ANYWHERE__ = true;
    const { result } = renderHook(() => useAttachments('', opts));
    act(() => result.current.addAttachments([
      textFile('a.txt'), textFile('b.txt'), hugeFile('big.pdf', RELAY_UPLOAD_BYTES + 1),
    ]));
    const [, b, big] = result.current.attachments;
    await act(async () => { await result.current.uploadAll('proj-a', [b.id, big.id]); });
    expect(uploadMock).toHaveBeenCalledTimes(1);
    expect(uploadMock.mock.calls[0][0].file.name).toBe('b.txt');
  });
});

// Attach by local path (desktop app, 2026-11-07): the native bridge picks
// files by absolute path; nothing is uploaded and there is no size cap.
describe('useAttachments — desktop app attach by path', () => {
  const entry = (name: string, size = 4) => ({
    path: `/Users/me/files/${name}`, name, size, mime: 'text/plain',
  });
  type Win = { pywebview?: unknown; __orbitalNativeDrop?: boolean };

  function desktop(pick = vi.fn(async () => [entry('a.txt'), entry('big.bin', 50 * 1024 * 1024)])) {
    (window as unknown as Win).pywebview = { api: { pick_folder: vi.fn(), pick_files: pick } };
    return pick;
  }

  afterEach(() => {
    delete (window as unknown as Win).pywebview;
    delete (window as unknown as Win).__orbitalNativeDrop;
  });

  it('the picker adds ready path chips, uploads nothing, no size cap', async () => {
    const pick = desktop();
    const browse = vi.fn();
    const { result } = renderHook(() => useAttachments('p1', { localPaths: true }));
    await act(async () => { await result.current.openPicker(browse); });
    expect(pick).toHaveBeenCalledTimes(1);
    expect(browse).not.toHaveBeenCalled();
    const [a, b] = result.current.attachments;
    expect(a).toMatchObject({ localPath: '/Users/me/files/a.txt', filename: 'a.txt', status: 'done' });
    expect(b).toMatchObject({ size: 50 * 1024 * 1024, status: 'done' });
    expect(result.current.anyDone).toBe(true);
    await new Promise((r) => setTimeout(r, 5));
    expect(uploadMock).not.toHaveBeenCalled();
  });

  it('uploadAll passes path chips straight through, marked local', async () => {
    desktop();
    const { result } = renderHook(() => useAttachments('', { localPaths: true, deferUpload: true }));
    await act(async () => { await result.current.openPicker(vi.fn()); });
    let out: unknown;
    await act(async () => { out = await result.current.uploadAll('proj-x'); });
    expect(out).toEqual([
      { path: '/Users/me/files/a.txt', mime: 'text/plain', size: 4, local: true },
      { path: '/Users/me/files/big.bin', mime: 'text/plain', size: 50 * 1024 * 1024, local: true },
    ]);
    expect(uploadMock).not.toHaveBeenCalled();
  });

  it('not the desktop app: the picker opens the page file input', async () => {
    const browse = vi.fn();
    const { result } = renderHook(() => useAttachments('p1', { localPaths: true }));
    await act(async () => { await result.current.openPicker(browse); });
    expect(browse).toHaveBeenCalledTimes(1);
    expect(result.current.attachments).toEqual([]);
  });

  it('a composer without localPaths (queue) keeps the file input even in the desktop app', async () => {
    const pick = desktop();
    const browse = vi.fn();
    const { result } = renderHook(() => useAttachments('p1'));
    await act(async () => { await result.current.openPicker(browse); });
    expect(browse).toHaveBeenCalledTimes(1);
    expect(pick).not.toHaveBeenCalled();
  });

  function dropEvent(files: File[]) {
    return {
      preventDefault: vi.fn(),
      dataTransfer: { files },
    } as unknown as React.DragEvent<HTMLElement>;
  }

  it('drop in the desktop app: files the shell sends a path for become path chips, the rest upload', async () => {
    desktop();
    (window as unknown as Win).__orbitalNativeDrop = true;
    const { result } = renderHook(() => useAttachments('p1', { localPaths: true }));
    act(() => result.current.handleDrop(dropEvent([textFile('a.txt'), textFile('web.txt')])));
    act(() => {
      window.dispatchEvent(new CustomEvent('orbital:native-drop', { detail: [entry('a.txt')] }));
    });
    await waitFor(() => expect(result.current.attachments).toHaveLength(2));
    const local = result.current.attachments.find((x) => x.localPath);
    expect(local).toMatchObject({ filename: 'a.txt', localPath: '/Users/me/files/a.txt' });
    await waitFor(() => expect(uploadMock).toHaveBeenCalledTimes(1));
    expect(uploadMock.mock.calls[0][0].file.name).toBe('web.txt');
  });

  it('drop with no native drop support uploads as before', async () => {
    desktop();
    const { result } = renderHook(() => useAttachments('p1', { localPaths: true }));
    act(() => result.current.handleDrop(dropEvent([textFile('a.txt')])));
    await waitFor(() => expect(uploadMock).toHaveBeenCalledTimes(1));
    expect(result.current.attachments[0].localPath).toBeUndefined();
  });

  it('paste uploads when the shell cannot read the clipboard (Windows, older shell)', async () => {
    desktop();
    (window as unknown as Win).__orbitalNativeDrop = true;
    const { result } = renderHook(() => useAttachments('p1', { localPaths: true }));
    const file = imageFile();
    act(() => result.current.handlePaste({
      preventDefault: vi.fn(),
      clipboardData: { items: [{ kind: 'file', getAsFile: () => file }] },
    } as unknown as React.ClipboardEvent<HTMLElement>));
    await waitFor(() => expect(uploadMock).toHaveBeenCalledTimes(1));
  });
});

describe('long text paste → chip', () => {
  function pasteEvent(text: string, files: File[] = []) {
    const preventDefault = vi.fn();
    const e = {
      preventDefault,
      clipboardData: {
        items: [
          ...files.map((f) => ({ kind: 'file', getAsFile: () => f })),
          { kind: 'string', getAsFile: () => null },
        ],
        getData: (type: string) => (type === 'text/plain' ? text : ''),
      },
    } as unknown as React.ClipboardEvent<HTMLElement>;
    return { e, preventDefault };
  }

  it('a short paste lands in the field as before', () => {
    const { result } = renderHook(() => useAttachments('p1'));
    const { e, preventDefault } = pasteEvent('just a line');
    act(() => result.current.handlePaste(e));
    expect(preventDefault).not.toHaveBeenCalled();
    expect(result.current.attachments).toHaveLength(0);
  });

  it('a long paste becomes a ready chip, nothing uploaded', async () => {
    const { result } = renderHook(() => useAttachments('p1'));
    const text = Array(PASTE_CHIP_MIN_LINES).fill('row').join('\r\n');
    const { e, preventDefault } = pasteEvent(text);
    act(() => result.current.handlePaste(e));
    expect(preventDefault).toHaveBeenCalled();
    expect(result.current.attachments).toHaveLength(1);
    const chip = result.current.attachments[0];
    expect(chip.pastedText).toBe(text.replace(/\r\n/g, '\n'));
    expect(chip.status).toBe('done');
    expect(chip.file).toBeUndefined();
    expect(result.current.anyDone).toBe(true);
    expect(pastedTexts(result.current.attachments)).toEqual([chip.pastedText]);
    await new Promise((r) => setTimeout(r, 5));
    expect(uploadMock).not.toHaveBeenCalled();
  });

  it('a long text paste of 2,000+ characters on one line is a chip too', () => {
    const { result } = renderHook(() => useAttachments('p1'));
    act(() => result.current.handlePaste(pasteEvent('y'.repeat(PASTE_CHIP_MIN_CHARS)).e));
    expect(result.current.attachments[0].pastedText).toHaveLength(PASTE_CHIP_MIN_CHARS);
  });

  it('files on the clipboard win over its text', async () => {
    const { result } = renderHook(() => useAttachments('p1'));
    act(() => result.current.handlePaste(pasteEvent('z'.repeat(5000), [imageFile()]).e));
    expect(result.current.attachments).toHaveLength(1);
    expect(result.current.attachments[0].pastedText).toBeUndefined();
    await waitFor(() => expect(uploadMock).toHaveBeenCalledTimes(1));
  });

  it('a pasted chip counts against MAX_ATTACHMENTS', () => {
    const onError = vi.fn();
    const { result } = renderHook(() => useAttachments('p1', { onError }));
    act(() => {
      for (let i = 0; i < MAX_ATTACHMENTS; i++) result.current.addPastedText(`t${i}`);
    });
    expect(result.current.attachments).toHaveLength(MAX_ATTACHMENTS);
    act(() => result.current.handlePaste(pasteEvent('w'.repeat(PASTE_CHIP_MIN_CHARS)).e));
    expect(result.current.attachments).toHaveLength(MAX_ATTACHMENTS);
    expect(onError).toHaveBeenCalled();
  });

  it('uploadAll skips pasted chips (deferUpload)', async () => {
    const { result } = renderHook(() => useAttachments('', { deferUpload: true }));
    act(() => {
      result.current.addPastedText('a'.repeat(3000));
      result.current.addAttachments([textFile('n.txt')]);
    });
    let out: Awaited<ReturnType<typeof result.current.uploadAll>> = [];
    await act(async () => { out = await result.current.uploadAll('p9'); });
    expect(uploadMock).toHaveBeenCalledTimes(1);
    expect(out).toHaveLength(1);
  });

  it('restoreAttachments brings a pasted chip back as itself', () => {
    const { result } = renderHook(() => useAttachments('p1'));
    act(() => result.current.restoreAttachments([
      { filename: 'Pasted text', mime: 'text/plain', size: 3, pastedText: 'abc' },
    ]));
    expect(result.current.attachments[0]).toMatchObject({ pastedText: 'abc', status: 'done' });
  });
});

/** A paste as the web view shows it. */
function pasteOf(o: { text?: string; files?: File[]; types?: string[] }) {
  const preventDefault = vi.fn();
  const files = o.files ?? [];
  const e = {
    preventDefault,
    clipboardData: {
      types: o.types ?? [...(files.length ? ['Files'] : []), ...(o.text ? ['text/plain'] : [])],
      files,
      items: files.map((f) => ({ kind: 'file', getAsFile: () => f })),
      getData: (type: string) => (type === 'text/plain' ? o.text ?? '' : ''),
    },
  } as unknown as React.ClipboardEvent<HTMLElement>;
  return { e, preventDefault };
}

function dropOf(o: { files?: File[]; types?: string[]; html?: string; token?: string }) {
  return {
    preventDefault: vi.fn(),
    dataTransfer: {
      types: o.types ?? (o.files?.length ? ['Files'] : []), files: o.files ?? [], items: [],
      getData: (type: string) => (type === 'text/html' ? o.html ?? '' : ''),
    },
    nativeEvent: { orbitalDrop: o.token },
  } as unknown as React.DragEvent<HTMLElement>;
}

const FAILED = "Couldn't attach that file. Save it to this computer first, then add it with +";

describe('never silent: a file-like paste or drop with no chip shows an error', () => {
  function setup() {
    const onError = vi.fn();
    const { result } = renderHook(() => useAttachments('p1', { onError, localPaths: true }));
    return { onError, result };
  }

  it.each([
    ['nothing readable at all (WebKit, raw image)', {}],
    ['a file type but no file', { types: ['Files'] }],
    ['a web image as HTML', { types: ['text/uri-list', 'text/html'], html: '<img src="a.png">' }],
  ])('drop: %s', (_name, o) => {
    const { onError, result } = setup();
    act(() => result.current.handleDrop(dropOf(o)));
    expect(onError).toHaveBeenCalledWith(FAILED);
  });

  it('drop of plain text or a link says nothing', () => {
    const { onError, result } = setup();
    act(() => result.current.handleDrop(dropOf({ types: ['text/plain'] })));
    act(() => result.current.handleDrop(dropOf({ types: ['text/uri-list', 'text/html'], html: '<a href="x">x</a>' })));
    expect(onError).not.toHaveBeenCalled();
  });

  it('paste with a file type but no readable file', () => {
    const { onError, result } = setup();
    act(() => result.current.handlePaste(pasteOf({ types: ['Files'] }).e));
    expect(onError).toHaveBeenCalledWith(FAILED);
  });

  it('a plain text paste says nothing', () => {
    const { onError, result } = setup();
    const { e, preventDefault } = pasteOf({ text: 'hi' });
    act(() => result.current.handlePaste(e));
    expect(onError).not.toHaveBeenCalled();
    expect(preventDefault).not.toHaveBeenCalled();
  });
});

describe('macOS app: the shell reads pastes and pathless drops', () => {
  const pathFile = { path: '/Users/me/报告.pdf', name: '报告.pdf', size: 50 * 1024 * 1024, mime: 'application/pdf' };
  const staged = { path: '/tmp/stage/1/image.png', name: 'image.png', size: 9, mime: 'image/png', staged: true };
  const bridge = {
    pick_folder: vi.fn(), pick_files: vi.fn(),
    paste_files: vi.fn(), take_drop: vi.fn(), save_staged: vi.fn(),
  };
  type Win = { pywebview?: unknown };

  beforeEach(() => {
    for (const f of Object.values(bridge)) f.mockReset();
    bridge.paste_files.mockResolvedValue({ files: [], failed: 0 });
    bridge.save_staged.mockResolvedValue({ path: 'uploads/ts-image.png', size: 9 });
    (window as unknown as Win).pywebview = { api: bridge };
  });
  afterEach(() => { delete (window as unknown as Win).pywebview; });

  function setup(opts: Parameters<typeof useAttachments>[1] = { localPaths: true }) {
    const onError = vi.fn();
    const { result } = renderHook(() => useAttachments('p1', { onError, ...opts }));
    return { onError, result };
  }

  it('a copied Finder file is one path chip, never also the web view\'s File', async () => {
    bridge.paste_files.mockResolvedValue({ files: [pathFile], failed: 0 });
    const { onError, result } = setup();
    const { e, preventDefault } = pasteOf({ files: [textFile('报告.pdf')] });
    act(() => result.current.handlePaste(e));
    expect(preventDefault).toHaveBeenCalled();
    expect(result.current.anyUploading).toBe(true); // Send waits for the shell
    await waitFor(() => expect(result.current.attachments).toHaveLength(1));
    expect(result.current.attachments[0]).toMatchObject({ localPath: pathFile.path, status: 'done' });
    expect(result.current.anyUploading).toBe(false);
    expect(uploadMock).not.toHaveBeenCalled();
    expect(onError).not.toHaveBeenCalled();
  });

  it('an image the web view hides is saved into the project by the shell', async () => {
    bridge.paste_files.mockResolvedValue({ files: [staged], failed: 0 });
    const { result } = setup();
    act(() => result.current.handlePaste(pasteOf({}).e));
    await waitFor(() => expect(result.current.attachments[0]?.status).toBe('done'));
    expect(result.current.attachments[0]).toMatchObject({ uploadedPath: 'uploads/ts-image.png', size: 9 });
    expect(bridge.save_staged).toHaveBeenCalledTimes(1);
    const [path, pid, name] = bridge.save_staged.mock.calls[0];
    expect([path, pid]).toEqual([staged.path, 'p1']);
    expect(name).toMatch(/^\d{4}-\d{2}-\d{2}T\d{6}-image\.png$/);
    expect(uploadMock).not.toHaveBeenCalled();
  });

  it('a pasted image keeps its thumbnail when the web view shows it too', async () => {
    bridge.paste_files.mockResolvedValue({ files: [staged], failed: 0 });
    const { result } = setup();
    act(() => result.current.handlePaste(pasteOf({ files: [imageFile()] }).e));
    await waitFor(() => expect(result.current.attachments[0]?.status).toBe('done'));
    expect(result.current.attachments).toHaveLength(1);
    expect(result.current.attachments[0].thumbnailUrl).toBe('blob:mock-url');
    expect(uploadMock).not.toHaveBeenCalled();
  });

  it('text is pasted as text without asking the shell, long or short', () => {
    const { result } = setup();
    const short = pasteOf({ text: 'hi' });
    act(() => result.current.handlePaste(short.e));
    expect(short.preventDefault).not.toHaveBeenCalled();
    act(() => result.current.handlePaste(pasteOf({ text: 'y'.repeat(PASTE_CHIP_MIN_CHARS) }).e));
    expect(result.current.attachments[0].pastedText).toHaveLength(PASTE_CHIP_MIN_CHARS);
    expect(bridge.paste_files).not.toHaveBeenCalled();
  });

  it('the shell fails: the web view\'s File is uploaded instead', async () => {
    bridge.paste_files.mockRejectedValue(new Error('no answer'));
    const { onError, result } = setup();
    act(() => result.current.handlePaste(pasteOf({ files: [imageFile()] }).e));
    await waitFor(() => expect(uploadMock).toHaveBeenCalledTimes(1));
    expect(result.current.attachments).toHaveLength(1);
    expect(onError).not.toHaveBeenCalled();
  });

  it('nothing could be read: an error; an empty clipboard: silence', async () => {
    const { onError, result } = setup();
    await act(async () => { result.current.handlePaste(pasteOf({}).e); });
    expect(onError).not.toHaveBeenCalled();
    bridge.paste_files.mockResolvedValue({ files: [], failed: 1 });
    await act(async () => { result.current.handlePaste(pasteOf({}).e); });
    expect(onError).toHaveBeenCalledWith(FAILED);
  });

  it('some items failed: the good ones attach and the error shows', async () => {
    bridge.paste_files.mockResolvedValue({ files: [pathFile], failed: 1 });
    const { onError, result } = setup();
    await act(async () => { result.current.handlePaste(pasteOf({ types: ['Files'] }).e); });
    expect(result.current.attachments).toHaveLength(1);
    expect(onError).toHaveBeenCalledWith(FAILED);
  });

  it('a drop the shell took is collected by its token', async () => {
    bridge.take_drop.mockResolvedValue({ files: [staged, { ...staged, path: '/tmp/stage/2/image.png' }], failed: 0 });
    const { onError, result } = setup();
    act(() => result.current.handleDrop(dropOf({ token: 'tok' })));
    expect(result.current.anyUploading).toBe(true);
    await waitFor(() => expect(result.current.attachments.map((a) => a.status)).toEqual(['done', 'done']));
    expect(bridge.take_drop).toHaveBeenCalledWith('tok', false);
    expect(onError).not.toHaveBeenCalled();
  });

  it('a taken drop with nothing in it shows the error', async () => {
    bridge.take_drop.mockResolvedValue({ files: [], failed: 0 });
    const { onError, result } = setup();
    await act(async () => { result.current.handleDrop(dropOf({ token: 'tok' })); });
    expect(onError).toHaveBeenCalledWith(FAILED);
    expect(result.current.anyUploading).toBe(false);
  });

  it('a failed save is an error chip, and retry saves it again', async () => {
    bridge.paste_files.mockResolvedValue({ files: [staged], failed: 0 });
    bridge.save_staged.mockRejectedValueOnce(new Error('disk full'));
    const { result } = setup();
    act(() => result.current.handlePaste(pasteOf({}).e));
    await waitFor(() => expect(result.current.anyError).toBe(true));
    expect(result.current.attachments[0].errorMessage).toBe('disk full');
    act(() => result.current.retryAttachment(result.current.attachments[0].id));
    await waitFor(() => expect(result.current.attachments[0].status).toBe('done'));
  });

  it('Workbench: staged until the project is known, then saved there', async () => {
    bridge.paste_files.mockResolvedValue({ files: [staged], failed: 0 });
    const { result } = setup({ localPaths: true, deferUpload: true });
    await act(async () => { result.current.handlePaste(pasteOf({}).e); });
    expect(result.current.attachments[0].status).toBe('pending');
    expect(bridge.save_staged).not.toHaveBeenCalled();
    let out: unknown;
    await act(async () => { out = await result.current.uploadAll('proj-9'); });
    expect(out).toEqual([{ path: 'uploads/ts-image.png', mime: 'image/png', size: 9 }]);
    expect(bridge.save_staged.mock.calls[0][1]).toBe('proj-9');
  });

  it('the queue composer asks for copies: its items hold project files only', async () => {
    const { result } = setup({});
    await act(async () => { result.current.handlePaste(pasteOf({ types: ['Files'] }).e); });
    expect(bridge.paste_files).toHaveBeenCalledWith(true);
  });

  it('keeps to the attachment limit', async () => {
    bridge.paste_files.mockResolvedValue({
      files: Array.from({ length: MAX_ATTACHMENTS + 1 }, () => pathFile), failed: 0,
    });
    const { onError, result } = setup();
    await act(async () => { result.current.handlePaste(pasteOf({}).e); });
    expect(result.current.attachments).toHaveLength(MAX_ATTACHMENTS);
    expect(onError).toHaveBeenCalledTimes(1);
  });
});
