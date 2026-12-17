// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * 2026-12-17 — the New session page lists the sessions the user started:
 * typed in a composer, in any project or none, 自动 sends included. What came
 * in by itself — a task source's task, an automation run — belongs on the
 * Workbench page instead.
 *
 * Told from what the feed already carries: a row's `source` (the task source
 * it came from) and `trigger_type` (an automation run). 最近 rows carry
 * `source` since 2026-12-17 and never list automation runs. An older daemon
 * sends no `source` on 最近, so its source tasks still show there.
 *
 * Pure: the store in, the same store shape out, so the page's existing
 * builders (buildFeedGroups, buildRecent) run on it unchanged. The App-level
 * feed (the strip dot, the project counts, the session tree) is not filtered.
 */

import type { WorkbenchFeedRow, WorkbenchRecentRow } from '../../types';
import type { FeedState } from '../../hooks/useWorkbenchFeed';

export function isOwnRow(row: Pick<WorkbenchFeedRow, 'source' | 'trigger_type'>): boolean {
  return !row.source && !row.trigger_type;
}

export function isOwnRecent(row: Pick<WorkbenchRecentRow, 'source'>): boolean {
  return !row.source;
}

/** The feed with only the user's own sessions in it. */
export function ownFeed(feed: FeedState): FeedState {
  const held = new Map([...feed.held].filter(([, h]) => isOwnRow(h.row)));
  return {
    ...feed,
    rows: feed.rows.filter(isOwnRow),
    recent: feed.recent.filter(isOwnRecent),
    held,
  };
}
