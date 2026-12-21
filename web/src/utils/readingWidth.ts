// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The reading width (2026-12-19, "the text spans the full width of the
 * screen"). On a pane wider than this, a conversation's messages and its
 * composer sit in one centred column this wide, and the New session page's
 * column (its composer and the list under it) is the same width, so the
 * input does not change size when a session starts or opens. A narrower
 * pane keeps its usual edges. The one value to change to try another width.
 */
export const CHAT_READING_WIDTH_PX = 820;

/** Dev server only: `?readw=<px>` tries another width by eye. A build
 *  replaces `import.meta.env.DEV` with false, so none of this ships. */
export const chatReadingWidth: number = (() => {
  if (!import.meta.env.DEV || typeof window === 'undefined') return CHAT_READING_WIDTH_PX;
  const asked = Number(new URLSearchParams(window.location.search).get('readw'));
  return Number.isFinite(asked) && asked >= 320 ? asked : CHAT_READING_WIDTH_PX;
})();
