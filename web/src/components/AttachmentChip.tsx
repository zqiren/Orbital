// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useRef, useState } from 'react';
import { Check, ClipboardList, FileText, Loader2, RotateCw, X } from './icons';
import { humanSize } from '../lib/attachment-upload';
import { pastedLineCount } from '../lib/pasted-text';
import { useT } from '../i18n/useT';
import AttachmentPreview, { type PreviewSource } from './AttachmentPreview';
import { isTextLike } from '../lib/text-like';

export interface AttachmentChipProps {
  filename: string;
  mime: string;
  size: number;
  status?: 'pending' | 'uploading' | 'done' | 'error';
  thumbnailUrl?: string;
  errorMessage?: string;
  /** Desktop app: the file's absolute path. Shown on hover; no upload, so
   *  no uploaded check either. */
  localPath?: string;
  /** A long text paste: the chip shows its line count, and a click opens
   *  the text. */
  pastedText?: string;
  /** Staged in a composer: the picked File, so a text file can be previewed
   *  from the page. */
  file?: File;
  /** A sent attachment: a click opens it (the bubble's open-path handler). */
  onOpen?: () => void;
  onRemove?: () => void;
  onRetry?: () => void;
}

function truncate(name: string, max = 30): string {
  if (name.length <= max) return name;
  return name.slice(0, max - 1) + '…';
}

export default function AttachmentChip({
  filename,
  mime,
  size,
  status,
  thumbnailUrl,
  errorMessage,
  localPath,
  pastedText,
  file,
  onOpen,
  onRemove,
  onRetry,
}: AttachmentChipProps) {
  const t = useT();
  const [previewOpen, setPreviewOpen] = useState(false);
  const openerRef = useRef<HTMLButtonElement>(null);
  const isPasted = typeof pastedText === 'string';
  const isImage = !isPasted && mime.startsWith('image/');
  const isError = status === 'error';
  const isPendingOrUploading = status === 'pending' || status === 'uploading';
  const isDone = status === 'done' && !localPath && !isPasted;
  const name = isPasted ? t('paste.chip.name') : filename;

  // What a click shows: the pasted text, the image, a text file's content.
  // Anything else the page has no bytes for, so the chip is not clickable.
  let preview: PreviewSource | null = null;
  if (isPasted) preview = { kind: 'text', title: name, text: pastedText };
  else if (isImage && thumbnailUrl) preview = { kind: 'image', title: name, url: thumbnailUrl };
  else if (file && isTextLike(mime, filename)) preview = { kind: 'file', title: name, file };
  const clickable = onOpen !== undefined || preview !== null;
  const lines = isPasted ? pastedLineCount(pastedText) : 0;
  const meta = isPasted
    ? `${lines === 1 ? t('paste.chip.lines.one') : t('paste.chip.lines.other', { n: lines })} · ${humanSize(size)}`
    : humanSize(size);

  const baseClass = [
    'inline-flex items-center gap-2 rounded-md border px-2 py-1 text-caption',
    'max-w-[260px]',
    isError ? 'border-red-500 bg-red-500/10' : 'border-border bg-card-hover',
    isPendingOrUploading ? 'opacity-80' : '',
  ]
    .filter(Boolean)
    .join(' ');

  const truncated = truncate(name);

  const face = (
    <>
      {isImage && thumbnailUrl ? (
        <img
          src={thumbnailUrl}
          alt=""
          className="w-8 h-8 rounded object-cover shrink-0"
        />
      ) : isPasted ? (
        <ClipboardList size={16} className="w-4 h-4 shrink-0" aria-hidden="true" />
      ) : (
        <FileText size={16}
          className={`w-4 h-4 shrink-0 ${isPendingOrUploading ? 'opacity-50' : ''}`}
          aria-hidden="true"
        />
      )}

      <span className="flex flex-col min-w-0">
        <span
          className="truncate max-w-[140px] font-medium"
          title={localPath ?? name}
        >
          {truncated}
        </span>
        <span className="text-micro text-secondary" data-testid="chip-meta">{meta}</span>
      </span>
    </>
  );

  return (
    <div
      className={baseClass}
      data-testid="attachment-chip"
      data-local={localPath ? 'true' : undefined}
      data-pasted={isPasted ? 'true' : undefined}
      title={isError && errorMessage ? errorMessage : (localPath ?? name)}
    >
      {clickable ? (
        <button
          ref={openerRef}
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            if (onOpen) onOpen();
            else setPreviewOpen(true);
          }}
          aria-label={onOpen
            ? t('attachmentChip.openAria', { name })
            : t('attachmentChip.previewAria', { name })}
          data-testid="chip-open"
          className="flex items-center gap-2 min-w-0 text-left cursor-pointer rounded hover:text-primary focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
        >
          {face}
        </button>
      ) : (
        <span className="flex items-center gap-2 min-w-0">{face}</span>
      )}

      {isPendingOrUploading && (
        <Loader2 size={16}
          className="w-4 h-4 shrink-0 animate-spin"
          data-testid="chip-spinner"
          aria-label={t('attachmentChip.uploadingAria')}
        />
      )}

      {isDone && (
        <Check size={16}
          className="w-4 h-4 shrink-0 text-green-500"
          data-testid="chip-check"
          aria-label={t('attachmentChip.uploadedAria')}
        />
      )}

      {isError && onRetry ? (
        <button
          type="button"
          onClick={onRetry}
          aria-label={t('attachmentChip.retryAria')}
          // title="": the chip's own title (its path) must not show over
          // the hover label.
          title=""
          data-tip={t('attachmentChip.retryAria')}
          className="shrink-0 p-1 hover:text-foreground text-red-500 max-md:min-h-[44px] max-md:min-w-[44px] max-md:flex max-md:items-center max-md:justify-center"
        >
          <RotateCw size={16} className="w-4 h-4" />
        </button>
      ) : null}

      {onRemove && (
        <button
          type="button"
          onClick={onRemove}
          aria-label={t('attachmentChip.removeAria')}
          title=""
          data-tip={t('attachmentChip.removeAria')}
          className="shrink-0 p-1 text-muted-foreground hover:text-foreground rounded max-md:min-h-[44px] max-md:min-w-[44px] max-md:flex max-md:items-center max-md:justify-center"
        >
          <X size={16} className="w-4 h-4" />
        </button>
      )}

      {previewOpen && preview && (
        <AttachmentPreview
          source={preview}
          onClose={() => {
            setPreviewOpen(false);
            openerRef.current?.focus({ preventScroll: true });
          }}
        />
      )}
    </div>
  );
}
