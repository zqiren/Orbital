// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/** Puts the caret in the open chat's composer (the context page's "+",
 *  2026-11-29). ChatView listens. */
export const FOCUS_COMPOSER_EVENT = 'orbital:focus-composer';

/** Puts the caret in the Workbench composer: the "+" of the session panel
 *  while 工作台 shows the sessions with no project (2026-11-29). */
export const FOCUS_WORKBENCH_COMPOSER_EVENT = 'orbital:focus-workbench-composer';
