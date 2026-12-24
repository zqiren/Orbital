// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * What the project hands to the chat's top line on desktop (2026-12-24).
 * ProjectDetail knows the queue, the automations, the budget and the way to
 * the project's page; ChatTab draws the line they sit on.
 */

import { createContext, type ReactNode } from 'react';

export interface ProjectHeader {
  /** The breadcrumb's project part; null for a session with no project. */
  projectName: string | null;
  onOpenProject?: () => void;
  /** At the right of a conversation's title. */
  sessionActions: ReactNode;
  /** At the top right of the project's page. */
  pageActions: ReactNode;
}

/** null on the phone, which has a header of its own. */
export const ProjectHeaderContext = createContext<ProjectHeader | null>(null);
