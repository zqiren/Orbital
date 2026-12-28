// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/** "Delegate only": one point branching into three. Hand-drawn on lucide's 24
 *  grid at the app's line width (icons.ts). */

import { svgStroke } from './icons';

export default function DelegateIcon({ size = 15, className }: { size?: number; className?: string }) {
  return (
    <svg
      width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth={svgStroke(size)} strokeLinecap="round" strokeLinejoin="round"
      aria-hidden="true" data-icon="delegate" className={className}
    >
      <circle cx="4.5" cy="12" r="2.5" />
      <path d="M7 12H21.5" />
      <path d="M7 12c5.5 0 4-8 9.5-8h5" />
      <path d="M7 12c5.5 0 4 8 9.5 8h5" />
    </svg>
  );
}
