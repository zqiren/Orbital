// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * 2026-11-29 "fold": set by an open report item to the lead's handle
 * (`management` for Orbital, else the pinned worker's). The item draws the
 * lead's mark beside its words and the time in its header, so the lead's own
 * messages inside drop their avatar and "name · time" line; every other
 * speaker keeps theirs.
 */
import { createContext, useContext, type ReactNode } from 'react';

export const ReportLeadContext = createContext<string | null>(null);

/** This message is the lead's own, inside an open report item. */
export function useIsReportLead(source: string | undefined): boolean {
  const lead = useContext(ReportLeadContext);
  if (lead === null) return false;
  const isManagement = !source || source === 'management';
  return lead === 'management' ? isManagement : source === lead;
}

/** The lead's small mark, drawn by an open report item for its words. */
export const ReportLeadMarkContext = createContext<ReactNode>(null);

