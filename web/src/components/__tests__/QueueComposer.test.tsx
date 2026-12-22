// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, cleanup } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

// The composer uploads through the shared attachment hook. Stub only the
// network call — humanSize/timestampedName stay real (AttachmentChip uses
// humanSize to render the chip's size line).
vi.mock('../../lib/attachment-upload', async (importOriginal) => {
  const actual =
    await importOriginal<typeof import('../../lib/attachment-upload')>();
  return { ...actual, uploadFile: vi.fn() };
});

import { uploadFile } from '../../lib/attachment-upload';
import QueueComposer from '../QueueComposer';
import { appendPastedBlocks } from '../../lib/pasted-text';

const uploadMock = vi.mocked(uploadFile);

beforeEach(() => {
  uploadMock.mockReset();
  vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:mock-url');
  vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function pngFile(name = 'shot.png') {
  return new File(['binary'], name, { type: 'image/png' });
}

describe('QueueComposer', () => {
  it('submit is disabled when input is empty', () => {
    render(<QueueComposer projectId="p1" onSubmit={() => {}} />);
    const submit = screen.getByTestId('queue-composer-submit') as HTMLButtonElement;
    expect(submit.disabled).toBe(true);
  });

  it('submits with default priority and review flags', async () => {
    const onSubmit = vi.fn(() => Promise.resolve());
    render(<QueueComposer projectId="p1" onSubmit={onSubmit} />);
    const input = screen.getByTestId('queue-composer-input');
    fireEvent.change(input, { target: { value: 'task one' } });
    const submit = screen.getByTestId('queue-composer-submit');
    fireEvent.click(submit);
    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit).toHaveBeenCalledWith('task one', {
      priority: 0,
      review: false,
      fileRefs: [],
      agent: null,
    });
  });

  it('pin toggle sets priority=1 on submit', async () => {
    const onSubmit = vi.fn(() => Promise.resolve());
    render(<QueueComposer projectId="p1" onSubmit={onSubmit} />);
    const input = screen.getByTestId('queue-composer-input');
    fireEvent.change(input, { target: { value: 'urgent' } });
    // Click "Pin to top"
    fireEvent.click(screen.getByLabelText(/Pin to top/));
    fireEvent.click(screen.getByTestId('queue-composer-submit'));
    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit).toHaveBeenCalledWith('urgent', {
      priority: 1,
      review: false,
      fileRefs: [],
      agent: null,
    });
  });

  it('review toggle sets review=true on submit', async () => {
    const onSubmit = vi.fn(() => Promise.resolve());
    render(<QueueComposer projectId="p1" onSubmit={onSubmit} />);
    const input = screen.getByTestId('queue-composer-input');
    fireEvent.change(input, { target: { value: 'thing' } });
    fireEvent.click(screen.getByLabelText(/Review before advance/));
    fireEvent.click(screen.getByTestId('queue-composer-submit'));
    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit).toHaveBeenCalledWith('thing', {
      priority: 0,
      review: true,
      fileRefs: [],
      agent: null,
    });
  });

  it('Enter submits without Shift', async () => {
    const onSubmit = vi.fn(() => Promise.resolve());
    render(<QueueComposer projectId="p1" onSubmit={onSubmit} />);
    const input = screen.getByTestId('queue-composer-input');
    fireEvent.change(input, { target: { value: 'enter-key' } });
    fireEvent.keyDown(input, { key: 'Enter', shiftKey: false });
    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit).toHaveBeenCalledWith('enter-key', {
      priority: 0,
      review: false,
      fileRefs: [],
      agent: null,
    });
  });

  it('Shift+Enter does NOT submit', () => {
    const onSubmit = vi.fn(() => Promise.resolve());
    render(<QueueComposer projectId="p1" onSubmit={onSubmit} />);
    const input = screen.getByTestId('queue-composer-input');
    fireEvent.change(input, { target: { value: 'multiline' } });
    fireEvent.keyDown(input, { key: 'Enter', shiftKey: true });
    expect(onSubmit).not.toHaveBeenCalled();
  });

  // Enter that commits an IME (e.g. Pinyin) candidate must not submit the
  // message — it belongs to the input method, not to us.
  it('Enter does NOT submit while an IME is composing (isComposing)', () => {
    const onSubmit = vi.fn(() => Promise.resolve());
    render(<QueueComposer projectId="p1" onSubmit={onSubmit} />);
    const input = screen.getByTestId('queue-composer-input');
    fireEvent.change(input, { target: { value: '你好' } });
    fireEvent.keyDown(input, { key: 'Enter', shiftKey: false, isComposing: true });
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it('Enter does NOT submit while an IME is composing (legacy keyCode 229)', () => {
    const onSubmit = vi.fn(() => Promise.resolve());
    render(<QueueComposer projectId="p1" onSubmit={onSubmit} />);
    const input = screen.getByTestId('queue-composer-input');
    fireEvent.change(input, { target: { value: '你好' } });
    fireEvent.keyDown(input, { key: 'Enter', shiftKey: false, keyCode: 229 });
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it('renders hint text when provided', () => {
    render(
      <QueueComposer
        projectId="p1"
        onSubmit={() => {}}
        hint="Chat freely — queue is stopped"
      />,
    );
    expect(screen.getByText(/Chat freely/)).toBeTruthy();
  });
});

type SubmitFn = (
  content: string,
  opts: { priority: number; review: boolean; fileRefs: string[] },
) => Promise<void>;

describe('QueueComposer — attachments', () => {
  it('a picked file uploads, shows a chip, and submits as bare content + fileRefs', async () => {
    uploadMock.mockResolvedValue({
      path: 'uploads/2026-08-11T101010-shot.png',
      size: 6,
    });
    const onSubmit = vi.fn<SubmitFn>(async () => {});
    render(<QueueComposer projectId="p1" onSubmit={onSubmit} />);

    await userEvent.upload(
      screen.getByTestId('queue-attachment-file-input'),
      pngFile(),
    );

    // Chip appears and reaches the uploaded state.
    expect(await screen.findByTestId('attachment-chip')).toBeTruthy();
    await screen.findByTestId('chip-check');
    expect(uploadMock).toHaveBeenCalledTimes(1);
    expect(uploadMock.mock.calls[0][0].projectId).toBe('p1');

    fireEvent.change(screen.getByTestId('queue-composer-input'), {
      target: { value: 'crop this and add it to the deck' },
    });
    fireEvent.click(screen.getByTestId('queue-composer-submit'));

    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit).toHaveBeenCalledWith('crop this and add it to the deck', {
      priority: 0,
      review: false,
      fileRefs: ['uploads/2026-08-11T101010-shot.png'],
      agent: null,
    });
    // The dispatcher builds the <attached_files> block server-side; a
    // client-built one here would be delivered twice.
    expect(onSubmit.mock.calls[0][0]).not.toContain('attached_files');

    // Chips clear once the item is queued.
    await waitFor(() => expect(screen.queryByTestId('attachment-chip')).toBeNull());
  });

  it('pasting an image stages it as an attachment', async () => {
    uploadMock.mockResolvedValue({ path: 'uploads/pasted.png', size: 6 });
    const onSubmit = vi.fn(() => Promise.resolve());
    render(<QueueComposer projectId="p1" onSubmit={onSubmit} />);

    const file = pngFile('pasted.png');
    fireEvent.paste(screen.getByTestId('queue-composer-input'), {
      clipboardData: {
        items: [{ kind: 'file', type: 'image/png', getAsFile: () => file }],
      },
    });

    expect(await screen.findByTestId('attachment-chip')).toBeTruthy();
    await screen.findByTestId('chip-check');

    fireEvent.change(screen.getByTestId('queue-composer-input'), {
      target: { value: 'describe this screenshot' },
    });
    fireEvent.click(screen.getByTestId('queue-composer-submit'));

    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit).toHaveBeenCalledWith('describe this screenshot', {
      priority: 0,
      review: false,
      fileRefs: ['uploads/pasted.png'],
      agent: null,
    });
  });

  it('blocks submit while an upload is still in flight', async () => {
    // Never resolves — the chip stays in the uploading state.
    uploadMock.mockReturnValue(new Promise(() => {}));
    const onSubmit = vi.fn(() => Promise.resolve());
    render(<QueueComposer projectId="p1" onSubmit={onSubmit} />);

    fireEvent.change(screen.getByTestId('queue-composer-input'), {
      target: { value: 'wait for me' },
    });
    await userEvent.upload(
      screen.getByTestId('queue-attachment-file-input'),
      pngFile(),
    );
    await screen.findByTestId('chip-spinner');

    const submit = screen.getByTestId('queue-composer-submit') as HTMLButtonElement;
    await waitFor(() => expect(submit.disabled).toBe(true));
    fireEvent.click(submit);
    expect(onSubmit).not.toHaveBeenCalled();

    // Enter is gated by the same rule.
    fireEvent.keyDown(screen.getByTestId('queue-composer-input'), {
      key: 'Enter',
      shiftKey: false,
    });
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it('a failed upload offers retry and blocks the add until it is removed', async () => {
    uploadMock.mockRejectedValueOnce(new Error('Upload failed (500): boom'));
    const onSubmit = vi.fn(() => Promise.resolve());
    render(<QueueComposer projectId="p1" onSubmit={onSubmit} />);

    await userEvent.upload(
      screen.getByTestId('queue-attachment-file-input'),
      pngFile('broken.png'),
    );

    const retry = await screen.findByLabelText('Retry upload');
    expect(retry).toBeTruthy();

    fireEvent.change(screen.getByTestId('queue-composer-input'), {
      target: { value: 'still a valid task' },
    });
    const submit = screen.getByTestId('queue-composer-submit');
    expect(submit).toBeDisabled();
    expect(submit).toHaveAttribute('title', 'A file failed to attach. Remove it or retry');
    fireEvent.keyDown(screen.getByTestId('queue-composer-input'), { key: 'Enter' });
    expect(onSubmit).not.toHaveBeenCalled();

    fireEvent.click(screen.getByLabelText('Remove attachment'));
    fireEvent.click(submit);
    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit).toHaveBeenCalledWith('still a valid task', {
      priority: 0,
      review: false,
      fileRefs: [],
      agent: null,
    });
  });

  it('retry re-uploads the failed chip', async () => {
    uploadMock.mockRejectedValueOnce(new Error('Upload failed (500): boom'));
    render(<QueueComposer projectId="p1" onSubmit={() => {}} />);

    await userEvent.upload(
      screen.getByTestId('queue-attachment-file-input'),
      pngFile('broken.png'),
    );
    const retry = await screen.findByLabelText('Retry upload');

    uploadMock.mockResolvedValueOnce({ path: 'uploads/broken.png', size: 6 });
    fireEvent.click(retry);

    await screen.findByTestId('chip-check');
    expect(uploadMock).toHaveBeenCalledTimes(2);
  });
});

// Spec 079 — choosing which agent runs the item.
describe('QueueComposer — agent picker', () => {
  const AGENTS = [
    { slug: 'codex', name: 'Codex' },
    { slug: 'claude-code', name: 'Claude Code' },
  ];

  /** Typed so the assertions below can index into the recorded opts object;
   *  a bare `vi.fn()` infers a zero-length argument tuple. */
  type SubmitOpts = Parameters<
    React.ComponentProps<typeof QueueComposer>['onSubmit']
  >[1];
  const submitSpy = () => vi.fn<(content: string, opts: SubmitOpts) => Promise<void>>(
    () => Promise.resolve(),
  );

  it('is absent when no sub-agents are installed', () => {
    render(<QueueComposer projectId="p1" onSubmit={() => {}} />);
    expect(screen.queryByTestId('queue-composer-agent')).toBeNull();
  });

  it('defaults to Orbital, so an untouched composer queues an unassigned item', async () => {
    const onSubmit = submitSpy();
    render(<QueueComposer projectId="p1" onSubmit={onSubmit} agents={AGENTS} />);

    expect(screen.getByTestId('queue-composer-agent')).toBeInTheDocument();
    fireEvent.change(screen.getByTestId('queue-composer-input'), {
      target: { value: 'task one' },
    });
    fireEvent.click(screen.getByTestId('queue-composer-submit'));

    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit.mock.calls[0][1]).toMatchObject({ agent: null });
  });

  // 2026-09-05, from the installer: in the option row under the input the
  // menu opened downward, off the bottom of the app window — invisible and
  // unclickable. It lives where chat's does now: fused to the input row,
  // opening upward over the queue.
  it('sits in the input row and opens its menu upward', async () => {
    const user = userEvent.setup();
    render(<QueueComposer projectId="p1" onSubmit={() => {}} agents={AGENTS} />);

    const picker = screen.getByTestId('queue-composer-agent');
    expect(picker.parentElement).toContainElement(
      screen.getByTestId('queue-composer-input'),
    );

    await user.click(picker.querySelector('button')!);
    // Spec 099: the listbox and its usage card share one positioned wrapper.
    const menu = screen.getByRole('listbox').parentElement!;
    expect(menu.className).toContain('bottom-full');
    expect(menu.className).not.toContain('top-full');
  });

  it('submits the chosen worker and resets to Orbital afterwards', async () => {
    const user = userEvent.setup();
    const onSubmit = submitSpy();
    render(<QueueComposer projectId="p1" onSubmit={onSubmit} agents={AGENTS} />);

    await user.click(
      screen.getByTestId('queue-composer-agent').querySelector('button')!,
    );
    await user.click(screen.getByRole('option', { name: /Codex/ }));

    fireEvent.change(screen.getByTestId('queue-composer-input'), {
      target: { value: 'task one' },
    });
    fireEvent.click(screen.getByTestId('queue-composer-submit'));
    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit.mock.calls[0][1]).toMatchObject({ agent: 'codex' });

    // Per item, never sticky — the next item starts back at Orbital, the same
    // way Pin-to-top and Review reset.
    fireEvent.change(screen.getByTestId('queue-composer-input'), {
      target: { value: 'task two' },
    });
    fireEvent.click(screen.getByTestId('queue-composer-submit'));
    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(2));
    expect(onSubmit.mock.calls[1][1]).toMatchObject({ agent: null });
  });
});

describe('QueueComposer — a long paste', () => {
  it('becomes a chip; a paste-only item submits its text as content, no file refs', async () => {
    const onSubmit = vi.fn(() => Promise.resolve());
    render(<QueueComposer projectId="p1" onSubmit={onSubmit} />);
    const input = screen.getByTestId('queue-composer-input');
    const long = 'p'.repeat(2500);
    fireEvent.paste(input, { clipboardData: { items: [], getData: () => long } });
    expect(screen.getByTestId('queue-chip-strip').querySelector('[data-pasted="true"]')).not.toBeNull();
    const submit = screen.getByTestId('queue-composer-submit') as HTMLButtonElement;
    expect(submit.disabled).toBe(false);
    fireEvent.click(submit);
    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit).toHaveBeenCalledWith(appendPastedBlocks('', [long]), {
      priority: 0, review: false, fileRefs: [], agent: null,
    });
    expect(uploadMock).not.toHaveBeenCalled();
  });

  it('the typed words come first, the paste after', async () => {
    const onSubmit = vi.fn(() => Promise.resolve());
    render(<QueueComposer projectId="p1" onSubmit={onSubmit} />);
    const input = screen.getByTestId('queue-composer-input');
    const long = Array(45).fill('x').join('\n');
    fireEvent.paste(input, { clipboardData: { items: [], getData: () => long } });
    fireEvent.change(input, { target: { value: ' check this ' } });
    fireEvent.click(screen.getByTestId('queue-composer-submit'));
    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect((onSubmit.mock.calls[0] as unknown[])[0]).toBe(appendPastedBlocks('check this', [long]));
  });
});
