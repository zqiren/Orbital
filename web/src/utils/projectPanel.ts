// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * projectPanel — is the project panel open beside the session column?
 * (2026-11-29)
 *
 * Wide windows: open unless the user folded it; the fold is remembered per
 * device. Narrow windows (below PANEL_OVERLAY_BELOW): always start folded;
 * opening floats the list over the session column for this visit only, and
 * never touches the wide window's remembered fold. A document maximized over
 * the window shows the panel folded meanwhile (it would cover the document's
 * left edge), without changing the choice.
 */

const FOLDED_KEY = 'orbital:projectPanel.folded';

export function readPanelFolded(): boolean {
  try {
    return localStorage.getItem(FOLDED_KEY) === '1';
  } catch {
    return false;
  }
}

export function writePanelFolded(folded: boolean): void {
  try {
    localStorage.setItem(FOLDED_KEY, folded ? '1' : '0');
  } catch {
    /* storage unavailable — still folds for this visit */
  }
}

/** What the panel shows: `open` (the list on screen) and `overlay` (it
 *  floats rather than taking room). Off a project (工作台, Settings) there
 *  is no session column to float over, so the narrow-window rule does not
 *  apply: the panel docks unless folded, as the shipped list did there. */
export function panelView(opts: {
  wide: boolean;
  folded: boolean;
  overlayOpen: boolean;
  covered: boolean;
  projectRoute?: boolean;
}): { open: boolean; overlay: boolean } {
  if (!opts.wide && opts.projectRoute !== false) return { open: opts.overlayOpen, overlay: true };
  if (opts.covered) return { open: false, overlay: false };
  return { open: !opts.folded, overlay: false };
}
