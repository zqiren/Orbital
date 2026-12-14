// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import type { Route } from '../route';

/**
 * The app-wide phone header (spec 154 §5.9): the Orbital mark goes home (the
 * Workbench), the right button opens the project list. Shown on the phone's
 * content pane for every route except an open project: a project draws its own
 * single row (mark, name with the session sheet, +, panel, gear) and its pages
 * have a toolbar with Back, so a second row there only repeated the name
 * (batch 1214).
 */
export function appPhoneHeaderShown(
  isMobile: boolean,
  mobileView: 'sidebar' | 'content',
  route: Route,
  projectOpen: boolean,
): boolean {
  if (!isMobile || mobileView !== 'content') return false;
  return !(route.name === 'project' && projectOpen);
}
