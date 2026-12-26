// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * 新建项目… from the Move picker (2026-12-17): a small sheet where the picker
 * was. A folder (chosen with the create dialog's own folder browser; empty
 * until chosen, never a default), a name (the folder's, until the user types
 * one), and — only for sessions with no project that created files — one
 * ticked box 带上 N 个文件. One button, 创建. Enter creates, Esc closes.
 *
 * It lives in a portal: a <form> of its own (never nested in another), its
 * events stopped from reaching the row or the column under it; a press
 * outside is tested with composedPath(), which still names the sheet when a
 * click inside re-rendered (and detached) its target.
 */

import { useCallback, useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from 'react';
import { createPortal } from 'react-dom';
import { Check, ICON_STROKE_STRONG } from '../icons';
import FolderBrowserPanel from '../FolderBrowserPanel';
import { canPickFolder, pickFolder } from '../../lib/pickFolder';
import { placePopover, type Placement } from '../workbench/ProjectPicker';
import { ApiError } from '../../config';
import { useT } from '../../i18n/useT';
import type { StringKey } from '../../i18n/strings';
import { SameProjectError } from './toProject';
import './sessionSelect.css';

export interface NewProjectValues {
  folder: string;
  name: string;
  bring: boolean;
}

export interface NewProjectSheetProps {
  anchor: HTMLElement | null;
  placement?: Placement;
  /** Files the sessions created (sessions with no project only); 0 = no box. */
  fileCount: number;
  /** Resolves when done (the sheet is closed by the caller); rejects to show
   *  why in the sheet. */
  onCreate: (values: NewProjectValues) => Promise<void>;
  onClose: () => void;
}

/** Last path segment, cross-platform (CreateProject's rule). */
export function folderName(path: string): string {
  const parts = path.trim().replace(/[\\/]+$/, '').split(/[\\/]/).filter(Boolean);
  return parts[parts.length - 1] || '';
}

function splitPath(path: string): { dir: string; base: string } {
  const trimmed = path.replace(/[\\/]+$/, '');
  const i = Math.max(trimmed.lastIndexOf('/'), trimmed.lastIndexOf('\\'));
  return i < 0 ? { dir: '', base: trimmed } : { dir: trimmed.slice(0, i + 1), base: trimmed.slice(i + 1) };
}

export default function NewProjectSheet({ anchor, placement = 'side', fileCount, onCreate, onClose }: NewProjectSheetProps) {
  const t = useT();
  const [folder, setFolder] = useState('');
  const [name, setName] = useState('');
  const autoNameRef = useRef<string | null>(null);
  const [bring, setBring] = useState(true);
  const [browsing, setBrowsing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<{ key: StringKey; on: 'name' | 'form' } | null>(null);
  const hostRef = useRef<HTMLDivElement>(null);
  const sheetRef = useRef<HTMLFormElement>(null);
  const browserRef = useRef<HTMLDivElement>(null);
  const chooseRef = useRef<HTMLButtonElement>(null);
  const nameRef = useRef<HTMLInputElement>(null);
  const [pos, setPos] = useState<{ left: number; top: number } | null>(null);
  const closeRef = useRef(onClose);
  useLayoutEffect(() => { closeRef.current = onClose; });
  const browsingRef = useRef(browsing);
  browsingRef.current = browsing;

  const place = useCallback(() => {
    const el = sheetRef.current;
    if (!anchor || !el) return;
    const p = placePopover(
      anchor.getBoundingClientRect(), { w: el.offsetWidth, h: el.offsetHeight },
      { w: window.innerWidth, h: window.innerHeight }, placement);
    setPos({ left: p.left, top: p.top });
  }, [anchor, placement]);
  useLayoutEffect(() => { place(); }, [place, browsing, fileCount, error, folder]);

  // First focus: the folder's 选择… (the field starts empty).
  useEffect(() => {
    const id = requestAnimationFrame(() => chooseRef.current?.focus({ preventScroll: true }));
    return () => cancelAnimationFrame(id);
  }, []);

  useLayoutEffect(() => {
    const onPointer = (e: Event) => {
      const path = e.composedPath();
      if (hostRef.current && path.includes(hostRef.current)) return;
      if (anchor && path.includes(anchor)) return;
      closeRef.current();
    };
    // Capture: before the column's own Esc (which clears the selection) and
    // before anything under the sheet sees it.
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape' || e.isComposing) return;
      const path = e.composedPath();
      const inBrowser = browserRef.current && path.includes(browserRef.current);
      // The folder browser's own fields take Esc (its New folder editor).
      if (inBrowser && e.target instanceof HTMLInputElement) return;
      e.preventDefault();
      if (browsingRef.current) setBrowsing(false);
      else closeRef.current();
    };
    const onResize = () => place();
    document.addEventListener('pointerdown', onPointer);
    window.addEventListener('keydown', onKey, true);
    window.addEventListener('resize', onResize);
    return () => {
      document.removeEventListener('pointerdown', onPointer);
      window.removeEventListener('keydown', onKey, true);
      window.removeEventListener('resize', onResize);
    };
  }, [anchor, place]);

  function chooseFolder(path: string) {
    setFolder(path);
    setBrowsing(false);
    setError(null);
    const derived = folderName(path);
    if (derived && (name.trim() === '' || name === autoNameRef.current)) {
      autoNameRef.current = derived;
      setName(derived);
    }
    // The name is next: focused and selected, so typing replaces it and
    // Enter creates.
    requestAnimationFrame(() => {
      nameRef.current?.focus({ preventScroll: true });
      nameRef.current?.select();
    });
  }

  async function openPicker() {
    if (browsing || !canPickFolder()) { setBrowsing((v) => !v); return; }
    const pick = await pickFolder(folder);
    if (pick.kind === 'picked') chooseFolder(pick.path);
    else if (pick.kind === 'unavailable') setBrowsing(true);
  }

  const canCreate = folder !== '' && name.trim() !== '' && !busy;

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!canCreate) return;
    setBusy(true);
    setError(null);
    try {
      await onCreate({ folder, name: name.trim(), bring: fileCount > 0 && bring });
    } catch (err) {
      if (err instanceof SameProjectError) setError({ key: 'sessionSelect.sameProject', on: 'form' });
      else if (err instanceof ApiError && err.status === 409) setError({ key: 'sessionSelect.nameTaken', on: 'name' });
      else setError({ key: 'sessionSelect.createFailed', on: 'form' });
      setBusy(false);
    }
  }

  const style: CSSProperties = pos ? { left: pos.left, top: pos.top } : { left: -9999, top: -9999 };
  const { dir, base } = splitPath(folder);
  return createPortal(
    <div
      ref={hostRef}
      className="wb-pophost"
      onClick={(e) => e.stopPropagation()}
      onMouseDown={(e) => e.stopPropagation()}
      onKeyDown={(e) => e.stopPropagation()}
      onContextMenu={(e) => e.stopPropagation()}
    >
      <form
        ref={sheetRef}
        role="dialog"
        aria-label={t('sessionSelect.sheetTitle')}
        data-testid="new-project-sheet"
        className={`np-sheet${browsing ? ' is-browsing' : ''}`}
        style={style}
        onSubmit={submit}
        noValidate
      >
        <h3>{t('sessionSelect.sheetTitle')}</h3>
        <div className="np-fld">
          <span className="np-lbl" id="np-folder-lbl">{t('sessionSelect.folder')}</span>
          <div className="np-path" data-testid="new-project-folder">
            <span className="np-pth" title={folder || undefined} aria-labelledby="np-folder-lbl">
              {folder && <span className="np-dir">{dir}</span>}
              {folder && <span className="np-base">{base}</span>}
            </span>
            <button
              ref={chooseRef}
              type="button"
              data-testid="new-project-choose"
              aria-expanded={browsing}
              onClick={() => { void openPicker(); }}
            >
              {t('sessionSelect.folderChoose')}
            </button>
          </div>
        </div>
        {browsing && (
          <div ref={browserRef} className="np-fld np-browser" data-testid="new-project-browser">
            <FolderBrowserPanel compact onSelect={chooseFolder} suggestedFolderName={name} />
          </div>
        )}
        <label className="np-fld">
          <span className="np-lbl">{t('sessionSelect.name')}</span>
          <input
            ref={nameRef}
            className="np-inp"
            data-testid="new-project-name"
            value={name}
            spellCheck={false}
            autoComplete="off"
            aria-invalid={error?.on === 'name' || undefined}
            onChange={(e) => {
              autoNameRef.current = null;
              setName(e.target.value);
              if (error?.on === 'name') setError(null);
            }}
            onKeyDown={(e) => {
              // Enter that commits an IME candidate is not a submit.
              if (e.nativeEvent.isComposing || e.keyCode === 229) e.preventDefault();
            }}
          />
          {error?.on === 'name' && <span className="np-err" data-testid="new-project-error">{t(error.key)}</span>}
        </label>
        {fileCount > 0 && (
          <label className="np-chk" data-testid="new-project-bring">
            <input type="checkbox" checked={bring} onChange={(e) => setBring(e.target.checked)} />
            <span className="np-bx" aria-hidden="true"><Check strokeWidth={ICON_STROKE_STRONG} size={10} /></span>
            <span>{t(fileCount === 1 ? 'sessionSelect.bring.one' : 'sessionSelect.bring.other', { n: fileCount })}</span>
          </label>
        )}
        {error?.on === 'form' && <p className="np-err m-0 mt-2" data-testid="new-project-error">{t(error.key)}</p>}
        <div className="np-foot">
          <button type="submit" className="np-primary" data-testid="new-project-create" disabled={!canCreate}>
            {t('sessionSelect.create')}
          </button>
        </div>
      </form>
    </div>,
    document.body,
  );
}
