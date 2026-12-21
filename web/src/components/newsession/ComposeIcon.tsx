// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The compose icon and the thin chevrons beside it (2026-12-17, the approved
 * prototype's icon 4): an open rounded square whose top-right corner gives
 * way to a small plus — the page you are about to write on. Drawn on the
 * 24-grid with the stroke set in RENDERED pixels, so the header's icon (17px),
 * the strip's (15px) and the chevrons (16px) carry exactly the same line.
 */

import { ICON_STROKE, svgStroke } from '../icons';

/** The line every thin icon carries, in rendered pixels: the app's one icon
 *  weight (components/icons), so these match every lucide icon. */
export const THIN_PX = ICON_STROKE;

function Thin({ size, children, className }: { size: number; children: React.ReactNode; className?: string }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeLinecap="round"
      strokeLinejoin="round"
      strokeWidth={svgStroke(size, 24, THIN_PX)}
      aria-hidden="true"
      focusable="false"
      className={className}
      style={{ overflow: 'visible', flexShrink: 0, display: 'block' }}
    >
      {children}
    </svg>
  );
}

export function ComposeIcon({ size = 17 }: { size?: number }) {
  return (
    <Thin size={size}>
      <path d="M11.5 3.5H7A3.5 3.5 0 0 0 3.5 7v10A3.5 3.5 0 0 0 7 20.5h10a3.5 3.5 0 0 0 3.5-3.5v-4.5" />
      <path d="M18.5 2.5v6" />
      <path d="M15.5 5.5h6" />
    </Thin>
  );
}

export function ThinChevron({ dir, size = 16 }: { dir: 'left' | 'right'; size?: number }) {
  return (
    <Thin size={size}>
      <path d={dir === 'left' ? 'm14.5 17-5-5 5-5' : 'm9.5 17 5-5-5-5'} />
    </Thin>
  );
}
