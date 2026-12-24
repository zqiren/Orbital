// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/** A session's name, edited in its row: Enter or leaving the field saves,
 *  Escape does not. The row shows it in the title's place. */

import { useEffect, useRef, useState } from 'react';

export interface SessionRenameInputProps {
  /** The name the row shows. */
  name: string;
  /** A new, non-empty name was entered. */
  onRename: (name: string) => void;
  onClose: () => void;
  className?: string;
}

export default function SessionRenameInput({ name, onRename, onClose, className }: SessionRenameInputProps) {
  const [draft, setDraft] = useState(name);
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => {
    ref.current?.focus();
    ref.current?.select();
  }, []);

  function commit() {
    const trimmed = draft.trim();
    onClose();
    if (trimmed && trimmed !== name) onRename(trimmed);
  }

  return (
    <input
      ref={ref}
      type="text"
      data-testid="session-rename-input"
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      onClick={(e) => e.stopPropagation()}
      onBlur={commit}
      onKeyDown={(e) => {
        e.stopPropagation();
        // Enter that commits an IME (e.g. Pinyin) candidate must not
        // commit the rename — it belongs to the input method.
        if (e.nativeEvent.isComposing || e.keyCode === 229) return;
        if (e.key === 'Enter') {
          e.preventDefault();
          commit();
        } else if (e.key === 'Escape') {
          e.preventDefault();
          onClose();
        }
      }}
      className={className}
    />
  );
}
