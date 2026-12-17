// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { createContext } from 'react';

/**
 * Carries the "open this workspace-relative path in the preview drawer" handler
 * down to the chat's MarkdownContent (spec 002 §3.3). Provided by
 * `ProjectDetail` — which owns `setRoute` — and consumed by `ChatView`, so the
 * handler reaches the deeply-nested renderer without prop-drilling through the
 * out-of-scope `ChatTab`. Default `null` keeps non-chat consumers inert.
 */
export const OpenPathContext = createContext<((path: string) => void) | null>(null);

/**
 * Spec 213: the project a chat path link is checked against (the daemon's
 * batch check) and opened in. Provided beside `OpenPathContext` by the
 * surfaces that open chat paths (ProjectDetail, the Workbench pane). With no
 * project, nothing in chat is linked.
 */
export const PathProjectContext = createContext<string | null>(null);

/**
 * 2026-12-16: the chat session whose transcript names a path outside the
 * project. The daemon serves such a path only when this session's own rows
 * name it. Provided by the surfaces that show one session's chat (ChatTab,
 * the Workbench pane). With none, nothing outside the project is linked.
 */
export const PathSessionContext = createContext<string | undefined>(undefined);

/**
 * The project whose files the chat's MarkdownContent reads, for a workspace
 * image (`![alt](docs/shot.png)`) drawn inline. Provided by `ChatView`; the
 * worktree session, when there is one, comes from `FilesSessionContext`.
 * Default `undefined`: the image falls back to its file card.
 */
export const ChatProjectContext = createContext<string | undefined>(undefined);
