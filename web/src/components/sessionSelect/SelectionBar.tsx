// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The selection bar (2026-12-17): at the foot of the session column while at
 * least one row is ticked. 已选 N 个 · 移动到… · ✕. The raised New session
 * surface, inset like the rows; the list pads its foot so it never covers
 * the last rows (`.session-list.has-selbar`).
 */

import { forwardRef } from 'react';
import { X } from 'lucide-react';
import { useT } from '../../i18n/useT';
import './sessionSelect.css';

export interface SelectionBarProps {
  count: number;
  /** The picker opened from this bar is showing. */
  moving: boolean;
  onMove: () => void;
  onClear: () => void;
}

const SelectionBar = forwardRef<HTMLDivElement, SelectionBarProps>(function SelectionBar(
  { count, moving, onMove, onClear }, ref,
) {
  const t = useT();
  return (
    <div ref={ref} className="session-selbar text-caption" data-testid="session-selbar" role="toolbar">
      <span className="sb-count" data-testid="session-selbar-count" aria-live="polite">
        {t(count === 1 ? 'sessionSelect.selected.one' : 'sessionSelect.selected.other', { n: count })}
      </span>
      <button
        type="button"
        className={`sb-move${moving ? ' is-on' : ''}`}
        data-testid="session-selbar-move"
        aria-haspopup="listbox"
        aria-expanded={moving}
        onClick={onMove}
      >
        {t('sessionSelect.moveTo')}
      </button>
      <button
        type="button"
        className="sb-x"
        data-testid="session-selbar-clear"
        aria-label={t('sessionSelect.clear')}
        title={t('sessionSelect.clear')}
        onClick={onClear}
      >
        <X size={14} aria-hidden="true" />
      </button>
    </div>
  );
});

export default SelectionBar;
