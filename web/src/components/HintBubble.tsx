// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The bubble that holds one hint: under the ⓘ of HintSign, above the buttons
 * of the memory cards. Whoever shows it decides when it opens and where it
 * sits (`className`, against a `relative` parent); Escape always closes it.
 */

import { useEffect, type ComponentPropsWithRef } from 'react';

interface HintBubbleProps extends ComponentPropsWithRef<'span'> {
  /** Escape was pressed. */
  onClose: () => void;
}

export default function HintBubble({ onClose, className = '', ...rest }: HintBubbleProps) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        onClose();
      }
    };
    document.addEventListener('keydown', onKey, true);
    return () => document.removeEventListener('keydown', onKey, true);
  }, [onClose]);

  return (
    <span
      {...rest}
      role="tooltip"
      className={`absolute z-30 w-max max-w-[220px] whitespace-normal rounded-lg border border-border bg-sidebar px-2.5 py-1.5 text-left text-caption font-normal text-secondary shadow-lg ${className}`}
    />
  );
}
