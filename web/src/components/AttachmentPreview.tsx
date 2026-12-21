// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The preview an attachment chip opens (2026-12): a pasted text, an image at
 * full size, or a text file read from the page's own File. Portalled to
 * <body> like the other dialogs (spec 169 C: inside an overflow box the
 * packaged app's WKWebView clipped a fixed backdrop to that box). Esc, the
 * close button and a click on the backdrop close it.
 */

import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { X } from './icons';
import { useT } from '../i18n/useT';
import { PREVIEW_MAX_BYTES } from '../lib/text-like';

export type PreviewSource =
  | { kind: 'text'; title: string; text: string }
  | { kind: 'image'; title: string; url: string }
  | { kind: 'file'; title: string; file: File };

function readText(file: File): Promise<string> {
  const blob = file.size > PREVIEW_MAX_BYTES ? file.slice(0, PREVIEW_MAX_BYTES) : file;
  if (typeof blob.text === 'function') return blob.text();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ''));
    reader.onerror = () => reject(reader.error);
    reader.readAsText(blob);
  });
}

const PRE_CLASS =
  'm-0 font-mono text-micro text-primary whitespace-pre-wrap break-words';

function FileText({ file }: { file: File }) {
  const [text, setText] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    readText(file).then(
      (s) => { if (live) setText(s); },
      () => { if (live) setText(''); },
    );
    return () => { live = false; };
  }, [file]);
  if (text === null) return null;
  return <pre className={PRE_CLASS} data-testid="attachment-preview-text">{text}</pre>;
}

interface Props {
  source: PreviewSource;
  onClose: () => void;
}

export default function AttachmentPreview({ source, onClose }: Props) {
  const t = useT();
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    closeRef.current?.focus({ preventScroll: true });
  }, []);

  useEffect(() => {
    // Capture phase, consumed: Esc here closes the preview only (not a
    // composer's stop, not a maximised pane).
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      e.preventDefault();
      e.stopPropagation();
      onClose();
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [onClose]);

  return createPortal(
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4"
      data-testid="attachment-preview-backdrop"
      // React events bubble out of a portal along the component tree: the
      // chip's composer or bubble must not see clicks made in here.
      onMouseDown={(e) => {
        e.stopPropagation();
        if (e.target === e.currentTarget) onClose();
      }}
      onClick={(e) => e.stopPropagation()}
      onKeyDown={(e) => e.stopPropagation()}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={source.title}
        data-testid="attachment-preview"
        className="w-full max-w-3xl max-h-[85vh] flex flex-col surface-float-pop"
      >
        <div className="flex items-center gap-2 px-4 pt-3 pb-2">
          <h2 className="flex-1 min-w-0 truncate text-body font-medium text-primary" title={source.title}>
            {source.title}
          </h2>
          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            aria-label={t('attachmentPreview.close')}
            title={t('attachmentPreview.close')}
            data-testid="attachment-preview-close"
            className="shrink-0 p-1 rounded text-secondary hover:text-primary hover:bg-card-hover focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50 max-md:min-h-[44px] max-md:min-w-[44px] max-md:flex max-md:items-center max-md:justify-center"
          >
            <X size={16} className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>
        <div className="px-4 pb-4 overflow-auto flex-1 min-h-0">
          {source.kind === 'text' && (
            <pre className={PRE_CLASS} data-testid="attachment-preview-text">{source.text}</pre>
          )}
          {source.kind === 'image' && (
            <img
              src={source.url}
              alt={source.title}
              data-testid="attachment-preview-image"
              className="block max-w-full h-auto mx-auto rounded"
            />
          )}
          {source.kind === 'file' && <FileText file={source.file} />}
        </div>
      </div>
    </div>,
    document.body,
  );
}
