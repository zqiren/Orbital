// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { afterEach, describe, expect, it } from 'vitest';
import { panelView, readPanelFolded, writePanelFolded } from './projectPanel';

afterEach(() => localStorage.clear());

describe('projectPanel', () => {
  it('a wide window shows the panel docked unless it was folded', () => {
    expect(panelView({ wide: true, folded: false, overlayOpen: false, covered: false })).toEqual({ open: true, overlay: false });
    expect(panelView({ wide: true, folded: true, overlayOpen: true, covered: false })).toEqual({ open: false, overlay: false });
  });

  it('a narrow window starts folded and opens as an overlay, whatever the wide fold says', () => {
    expect(panelView({ wide: false, folded: false, overlayOpen: false, covered: false })).toEqual({ open: false, overlay: true });
    expect(panelView({ wide: false, folded: true, overlayOpen: true, covered: false })).toEqual({ open: true, overlay: true });
  });

  it('off a project (工作台, Settings) a narrow window docks the panel too, folding as the user left it', () => {
    expect(panelView({ wide: false, folded: false, overlayOpen: false, covered: false, projectRoute: false })).toEqual({ open: true, overlay: false });
    expect(panelView({ wide: false, folded: true, overlayOpen: false, covered: false, projectRoute: false })).toEqual({ open: false, overlay: false });
  });

  it('a maximized document shows a wide panel folded meanwhile', () => {
    expect(panelView({ wide: true, folded: false, overlayOpen: false, covered: true })).toEqual({ open: false, overlay: false });
  });

  it('remembers the fold per device', () => {
    expect(readPanelFolded()).toBe(false);
    writePanelFolded(true);
    expect(readPanelFolded()).toBe(true);
    writePanelFolded(false);
    expect(readPanelFolded()).toBe(false);
  });
});
