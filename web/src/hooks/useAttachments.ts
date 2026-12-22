// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useCallback, useRef, useState } from 'react';
import type { ChangeEvent, ClipboardEvent, DragEvent } from 'react';
import { BASE_URL } from '../config';
import { uploadCap, uploadFile } from '../lib/attachment-upload';
import {
  canPasteNative, canPickLocalFiles, carriesFile, nativeDropAvailable, nativeDropToken,
  pasteNative, pickLocalFiles, saveStagedFile, splitDrop, takeNativeDrop, waitForNativeDrop,
} from '../lib/localFiles';
import type { LocalFileEntry, NativeFiles } from '../lib/localFiles';
import { isLongPaste, normalizePastedText, pastedByteSize } from '../lib/pasted-text';
import { useT } from '../i18n/useT';

export const MAX_ATTACHMENTS = 10;

export interface PendingAttachment {
  id: string;
  /** The bytes to upload; absent on a local-path chip. */
  file?: File;
  /** Desktop app: the file's absolute path. Nothing is uploaded, no size
   *  cap; the chip is ready (`done`) the moment it appears. */
  localPath?: string;
  /** macOS app: the shell saved this pasted or dropped item in its own
   *  folder; "uploading" it moves it into the project's `uploads/`. */
  stagedPath?: string;
  filename: string;
  mime: string;
  size: number;
  status: 'pending' | 'uploading' | 'done' | 'error';
  uploadedPath?: string;
  /** deferUpload: the project `uploadedPath` lives in (a later send may
   *  route elsewhere, and then the file goes up again). */
  uploadedProject?: string;
  thumbnailUrl?: string;
  errorMessage?: string;
  /** A long text paste (lib/pasted-text.ts): no file, nothing uploaded; the
   *  text goes into the message as a `<pasted_text>` block. Ready at once. */
  pastedText?: string;
}

/** A chip that is a pasted text, not a file. */
export function isPastedChip(a: Pick<PendingAttachment, 'pastedText'>): a is { pastedText: string } {
  return typeof a.pastedText === 'string';
}

/** The pasted texts among the chips, in chip order. */
export function pastedTexts(list: readonly Pick<PendingAttachment, 'pastedText'>[]): string[] {
  return list.filter(isPastedChip).map((a) => a.pastedText);
}

function genId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

export interface UseAttachmentsOptions {
  /**
   * Where cap-exceeded copy goes. Chat routes it into its inject-error banner;
   * the queue composer keeps its own line. Messages arrive already localized.
   */
  onError?: (message: string) => void;
  /**
   * Stage only: added files stay `pending` (no upload) until `uploadAll`
   * sends them to a project. The Workbench composer knows its project only
   * after routing, so it uploads at send time.
   */
  deferUpload?: boolean;
  /**
   * Desktop app: the attach button and drag and drop attach files by their
   * absolute local path instead of uploading (chat and Workbench), and so
   * does a file pasted in the macOS app. Ignored in any other client.
   */
  localPaths?: boolean;
}

export interface UploadedAttachment {
  path: string;
  mime: string;
  size: number;
  /** A local-path attachment (desktop app): `path` is absolute. */
  local?: boolean;
}

/** Over the upload cap? Only a page that came through the mobile relay has
 *  one, and there only a file it uploads counts. */
export function overUploadCap(
  a: Pick<PendingAttachment, 'size' | 'localPath' | 'stagedPath' | 'pastedText'>,
): boolean {
  return !a.localPath && !a.stagedPath && a.pastedText === undefined && a.size > uploadCap();
}

function pastedChip(text: string, name: string): PendingAttachment {
  return {
    id: genId(),
    filename: name,
    mime: 'text/plain',
    size: pastedByteSize(text),
    status: 'done',
    pastedText: text,
  };
}

/**
 * Composer attachment state: staged chips, their uploads, retry, and the
 * object-URL lifetime of image thumbnails.
 *
 * Shared by the chat composer and the queue composer so the caps, the error
 * copy and the thumbnail cleanup are defined once. The hook deliberately knows
 * nothing about how the resulting paths are sent — chat inlines an
 * `<attached_files>` block into the message, the queue sends bare `file_refs`
 * and lets the dispatcher build that block at dispatch time. The Workbench
 * composer stages with `deferUpload` and calls `uploadAll` once routing has
 * picked the project.
 *
 * A long text paste (lib/pasted-text.ts thresholds) becomes a chip with
 * `pastedText` and no file: ready at once, never uploaded (`uploadAll` skips
 * it), and every composer puts its text into the message content itself.
 */
export function useAttachments(
  projectId: string,
  options?: UseAttachmentsOptions,
) {
  const t = useT();
  const [attachments, setAttachments] = useState<PendingAttachment[]>([]);

  // `t` and `onError` get a fresh identity on every render. Holding them in
  // refs keeps the callbacks below stable, so consuming components can pass
  // them straight to event handlers and effect deps.
  const tRef = useRef(t);
  tRef.current = t;
  const onErrorRef = useRef(options?.onError);
  onErrorRef.current = options?.onError;
  const defer = options?.deferUpload === true;
  // The committed list, for `uploadAll` (called from an event handler, after
  // the chips it sends have rendered).
  const attachmentsRef = useRef(attachments);
  // Pastes and drops the desktop shell is still reading. No chip shows them
  // yet, so they count as uploading: a send must not leave without them.
  const [reading, setReading] = useState(0);
  attachmentsRef.current = attachments;

  /** Upload one chip into `pid`, marking it uploading → done / error.
   *  Throws on failure (after marking the chip). */
  const uploadInto = useCallback(
    async (att: PendingAttachment, pid: string): Promise<UploadedAttachment> => {
      setAttachments((prev) =>
        prev.map((a) =>
          a.id === att.id ? { ...a, status: 'uploading' as const, errorMessage: undefined } : a,
        ),
      );
      try {
        if (!att.stagedPath && !att.file) throw new Error(tRef.current('chat.uploadError'));
        const { path, size } = att.stagedPath
          ? await saveStagedFile(att.stagedPath, pid, att.filename)
          : await uploadFile({ projectId: pid, file: att.file!, baseUrl: BASE_URL });
        setAttachments((prev) =>
          prev.map((a) =>
            a.id === att.id
              ? { ...a, status: 'done' as const, uploadedPath: path, uploadedProject: pid, size }
              : a,
          ),
        );
        return { path, mime: att.mime, size };
      } catch (err) {
        const message =
          err instanceof Error ? err.message : tRef.current('chat.uploadError');
        setAttachments((prev) =>
          prev.map((a) =>
            a.id === att.id
              ? { ...a, status: 'error' as const, errorMessage: message }
              : a,
          ),
        );
        throw err instanceof Error ? err : new Error(message);
      }
    },
    [],
  );

  const uploadAttachment = useCallback(
    async (att: PendingAttachment) => {
      try {
        await uploadInto(att, projectId);
      } catch {
        // The chip shows the error and offers retry.
      }
    },
    [projectId, uploadInto],
  );

  /**
   * deferUpload: upload the staged chips (all of them, or the ids given)
   * into `pid`, one after another, and return their payload in chip order.
   * A chip already uploaded into `pid` is not sent again; one over the size
   * cap is skipped. Throws when any upload fails; the chips stay, the failed
   * one in its error state.
   */
  const uploadAll = useCallback(
    async (pid: string, ids?: readonly string[]): Promise<UploadedAttachment[]> => {
      const want = ids ? new Set(ids) : null;
      const list = attachmentsRef.current.filter(
        (a) => (!want || want.has(a.id)) && !overUploadCap(a) && !isPastedChip(a),
      );
      const out: UploadedAttachment[] = [];
      for (const a of list) {
        if (a.localPath) {
          // Local path: passes straight through, whatever the project.
          out.push({ path: a.localPath, mime: a.mime, size: a.size, local: true });
          continue;
        }
        if (a.status === 'done' && a.uploadedPath && a.uploadedProject === pid) {
          out.push({ path: a.uploadedPath, mime: a.mime, size: a.size });
          continue;
        }
        out.push(await uploadInto(a, pid));
      }
      return out;
    },
    [uploadInto],
  );

  const addAttachments = useCallback(
    (files: File[]) => {
      if (files.length === 0) return;
      setAttachments((prev) => {
        const room = MAX_ATTACHMENTS - prev.length;
        if (room <= 0) {
          onErrorRef.current?.(
            tRef.current('chat.maxAttachments', { n: MAX_ATTACHMENTS }),
          );
          return prev;
        }
        const usable = files.slice(0, room);
        if (files.length > usable.length) {
          onErrorRef.current?.(
            tRef.current('chat.onlyNAllowed', { n: MAX_ATTACHMENTS }),
          );
        }
        const additions: PendingAttachment[] = usable.map((file) => {
          const id = genId();
          const isImage = file.type.startsWith('image/');
          const thumbnailUrl = isImage ? URL.createObjectURL(file) : undefined;
          const tooBig = file.size > uploadCap();
          const att: PendingAttachment = {
            id,
            file,
            filename: file.name,
            mime: file.type || 'application/octet-stream',
            size: file.size,
            status: tooBig ? 'error' : 'pending',
            thumbnailUrl,
            errorMessage: tooBig
              ? tRef.current('chat.fileTooLarge')
              : undefined,
          };
          return att;
        });

        // Kick off uploads for the valid ones on the next tick so React has
        // committed the new chip state. Deferred: they wait for uploadAll.
        if (!defer) setTimeout(() => {
          for (const a of additions) {
            if (a.status === 'pending') {
              uploadAttachment(a);
            }
          }
        }, 0);

        return [...prev, ...additions];
      });
    },
    [uploadAttachment, defer],
  );

  /** Desktop app: chips for files attached by their local path. Ready at
   *  once, no upload, no size cap. */
  const addLocalFiles = useCallback((entries: readonly LocalFileEntry[]) => {
    if (entries.length === 0) return;
    setAttachments((prev) => {
      const room = MAX_ATTACHMENTS - prev.length;
      if (room <= 0) {
        onErrorRef.current?.(tRef.current('chat.maxAttachments', { n: MAX_ATTACHMENTS }));
        return prev;
      }
      const usable = entries.slice(0, room);
      if (entries.length > usable.length) {
        onErrorRef.current?.(tRef.current('chat.onlyNAllowed', { n: MAX_ATTACHMENTS }));
      }
      return [
        ...prev,
        ...usable.map((e): PendingAttachment => ({
          id: genId(),
          localPath: e.path,
          filename: e.name,
          mime: e.mime || 'application/octet-stream',
          size: e.size,
          status: 'done',
        })),
      ];
    });
  }, []);

  /** Chips for what the desktop shell read from a paste or a drop: a file
   *  with a path is a path chip, a staged one is moved into the project like
   *  an upload. `webFiles` are the web view's own copies of the same items,
   *  used only for the image thumbnail. */
  const addNativeFiles = useCallback((
    entries: readonly LocalFileEntry[], webFiles: readonly File[],
  ) => {
    const room = MAX_ATTACHMENTS - attachmentsRef.current.length;
    if (entries.length > room) {
      onErrorRef.current?.(tRef.current(
        room <= 0 ? 'chat.maxAttachments' : 'chat.onlyNAllowed', { n: MAX_ATTACHMENTS }));
    }
    const paired = webFiles.length === entries.length;
    const chips = entries.slice(0, Math.max(0, room)).map((e, i): PendingAttachment => {
      const base = {
        id: genId(), filename: e.name, mime: e.mime || 'application/octet-stream', size: e.size,
      };
      if (!e.staged) return { ...base, localPath: e.path, status: 'done' };
      const web = paired && webFiles[i].type.startsWith('image/') ? webFiles[i] : undefined;
      return {
        ...base,
        stagedPath: e.path,
        status: 'pending',
        ...(web && { file: web, thumbnailUrl: URL.createObjectURL(web) }),
      };
    });
    if (chips.length === 0) return;
    attachmentsRef.current = [...attachmentsRef.current, ...chips];
    setAttachments((prev) => [...prev, ...chips]);
    if (!defer) for (const c of chips) if (c.status === 'pending') void uploadAttachment(c);
  }, [uploadAttachment, defer]);

  /** Attach what the shell read. Never silent: items that could not be
   *  attached show the error line. `webFiles`: attached instead when the
   *  shell has nothing (never as well: one item, one chip). */
  const attachNative = useCallback(async (
    read: Promise<NativeFiles>, webFiles: File[], fileLike: boolean,
  ) => {
    setReading((n) => n + 1);
    try {
      const { files, failed } = await read;
      if (files.length > 0) addNativeFiles(files, webFiles);
      else if (webFiles.length > 0) addAttachments(webFiles);
      if ((files.length > 0 || webFiles.length === 0)
        && (failed > 0 || (fileLike && files.length === 0))) {
        onErrorRef.current?.(tRef.current('chat.attachFailed'));
      }
    } finally {
      setReading((n) => n - 1);
    }
  }, [addNativeFiles, addAttachments]);

  /** A long text paste becomes a chip (counts against MAX_ATTACHMENTS like
   *  any chip). Nothing is uploaded: the text rides in the message. */
  const addPastedText = useCallback((text: string) => {
    setAttachments((prev) => {
      if (prev.length >= MAX_ATTACHMENTS) {
        onErrorRef.current?.(tRef.current('chat.maxAttachments', { n: MAX_ATTACHMENTS }));
        return prev;
      }
      return [...prev, pastedChip(text, tRef.current('paste.chip.name'))];
    });
  }, []);

  /** The composer queue block (2026-11-24): an edited queued message gets
   *  its attachments back as finished chips (the files are already in the
   *  workspace, or attached by path), with a fresh thumbnail when this
   *  client still has the picked image. Nothing is uploaded again. A pasted
   *  text comes back as its chip. */
  const restoreAttachments = useCallback((chips: readonly {
    filename: string; mime: string; size: number;
    uploadedPath?: string; localPath?: string; file?: File; pastedText?: string;
  }[]) => {
    if (chips.length === 0) return;
    setAttachments((prev) => {
      const room = MAX_ATTACHMENTS - prev.length;
      if (room <= 0) return prev;
      const restored = chips.slice(0, room).map((c): PendingAttachment => (isPastedChip(c)
        ? pastedChip(c.pastedText, c.filename || tRef.current('paste.chip.name'))
        : {
          id: genId(),
          ...(c.file && { file: c.file }),
          ...(c.localPath ? { localPath: c.localPath } : { uploadedPath: c.uploadedPath, uploadedProject: projectId }),
          filename: c.filename,
          mime: c.mime,
          size: c.size,
          status: 'done',
          thumbnailUrl: c.file && c.mime.startsWith('image/') ? URL.createObjectURL(c.file) : undefined,
        }));
      return [...prev, ...restored];
    });
  }, [projectId]);

  const localMode = options?.localPaths === true;

  /**
   * The attach button. In the desktop app (with `localPaths`) the native
   * dialog picks files by path; anywhere else `browse()` opens the page's
   * file input, as before.
   */
  const openPicker = useCallback(
    async (browse: () => void) => {
      if (!localMode || !canPickLocalFiles()) {
        browse();
        return;
      }
      addLocalFiles(await pickLocalFiles());
    },
    [localMode, addLocalFiles],
  );

  const removeAttachment = useCallback((id: string) => {
    setAttachments((prev) => {
      const target = prev.find((a) => a.id === id);
      if (target?.thumbnailUrl) {
        try {
          URL.revokeObjectURL(target.thumbnailUrl);
        } catch {
          // ignore
        }
      }
      return prev.filter((a) => a.id !== id);
    });
  }, []);

  const retryAttachment = useCallback(
    (id: string) => {
      setAttachments((prev) => {
        const target = prev.find((a) => a.id === id);
        if (!target) return prev;
        const reset: PendingAttachment = {
          ...target,
          status: 'pending',
          errorMessage: undefined,
        };
        // Deferred: back to staged; the next send uploads it.
        if (!defer) setTimeout(() => uploadAttachment(reset), 0);
        return prev.map((a) => (a.id === id ? reset : a));
      });
    },
    [uploadAttachment, defer],
  );

  const clearAttachments = useCallback(() => {
    setAttachments((prev) => {
      for (const a of prev) {
        if (a.thumbnailUrl) {
          try {
            URL.revokeObjectURL(a.thumbnailUrl);
          } catch {
            // ignore
          }
        }
      }
      return [];
    });
  }, []);

  const handleFilePickerChange = useCallback(
    (e: ChangeEvent<HTMLInputElement>) => {
      const files = Array.from(e.target.files ?? []);
      if (files.length > 0) addAttachments(files);
      e.target.value = '';
    },
    [addAttachments],
  );

  const handlePaste = useCallback(
    (e: ClipboardEvent<HTMLElement>) => {
      const items = Array.from(e.clipboardData?.items ?? []);
      const files = items
        .filter((it) => it.kind === 'file')
        .map((it) => it.getAsFile())
        .filter((f): f is File => f !== null);
      const raw = e.clipboardData?.getData?.('text/plain') ?? '';
      const fileLike = carriesFile(e.clipboardData);
      // macOS app: the shell reads the clipboard itself, so a file or an
      // image attaches whatever the web view shows of it. Text the web view
      // shows, with no file beside it, is pasted as text, as anywhere.
      const native = canPasteNative() && (fileLike || !raw);
      if (native) {
        void attachNative(pasteNative(!localMode), files, fileLike);
        if (files.length > 0 || !raw) {
          if (fileLike) e.preventDefault();
          return;
        }
      }
      if (files.length > 0) {
        e.preventDefault();
        addAttachments(files);
        return;
      }
      if (fileLike && !native) onErrorRef.current?.(tRef.current('chat.attachFailed'));
      // A long text paste becomes a chip; a short one lands in the field.
      if (!raw) return;
      const text = normalizePastedText(raw);
      if (!isLongPaste(text)) return;
      e.preventDefault();
      addPastedText(text);
    },
    [addAttachments, addPastedText, attachNative, localMode],
  );

  const handleDrop = useCallback(
    (e: DragEvent<HTMLElement>) => {
      e.preventDefault();
      // macOS app: a drop with no lasting path, taken over by the shell.
      const token = nativeDropToken(e.nativeEvent);
      if (token) {
        void attachNative(takeNativeDrop(token, !localMode), [], true);
        return;
      }
      const files = Array.from(e.dataTransfer?.files ?? []);
      if (files.length === 0) {
        if (carriesFile(e.dataTransfer, true)) {
          onErrorRef.current?.(tRef.current('chat.attachFailed'));
        }
        return;
      }
      if (!localMode || !nativeDropAvailable()) {
        addAttachments(files);
        return;
      }
      // Desktop app: the shell sends the dropped files' real paths right
      // after this event. Those become path chips; any file it has no path
      // for (or all of them, if nothing arrives) is uploaded as before.
      setReading((n) => n + 1);
      void waitForNativeDrop().then((entries) => {
        setReading((n) => n - 1);
        const { local, upload } = splitDrop(files, entries);
        addLocalFiles(local);
        if (upload.length > 0) addAttachments(upload);
      });
    },
    [addAttachments, addLocalFiles, attachNative, localMode],
  );

  const anyUploading = reading > 0 || attachments.some(
    // Not deferred, `pending` is the moment before its upload starts.
    (a) => a.status === 'uploading' || (!defer && a.status === 'pending'),
  );
  const anyDone = attachments.some((a) => a.status === 'done');
  // A failed chip blocks the send until it is removed or retried: a message
  // never leaves without a file the user attached.
  const anyError = attachments.some((a) => a.status === 'error');

  return {
    attachments,
    anyUploading,
    anyDone,
    anyError,
    addAttachments,
    addLocalFiles,
    addPastedText,
    openPicker,
    removeAttachment,
    retryAttachment,
    clearAttachments,
    restoreAttachments,
    uploadAll,
    handleFilePickerChange,
    handlePaste,
    handleDrop,
  };
}
