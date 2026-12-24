// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Every project of the app and the way into any conversation of any of them,
 * for a chat that names conversations outside its own project (the search
 * line, SessionToolLine). Provided once, by App.
 */

import { createContext } from 'react';
import type { Project } from '../types';

export interface AllProjects {
  projects: readonly Project[];
  /** Absent = conversations of other projects are plain text. */
  openSession?: (projectId: string, sessionId: string) => void;
}

export const AllProjectsContext = createContext<AllProjects>({ projects: [] });
