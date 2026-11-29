// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The agents' fixed order and places on the context page (after the Orbit
 * plugin's web/src/shared/agents.ts; same owner, GPL-3.0-or-later): every
 * agent keeps one slot whichever agents a project has, so adding one never
 * moves or recolours another. Orbital's own manager takes the slot the
 * plugin leaves free. Names come from the app's agent names.
 */

import { agentName as historyAgentName } from '../history/historyModel';

export interface AgentSlot { slot: number }

export const AGENT_INFO: Record<string, AgentSlot> = {
  'claude-code': { slot: 1 },
  codex: { slot: 2 },
  cursor: { slot: 3 },
  'kimi-code': { slot: 4 },
  'minimax-code': { slot: 5 },
  orbital: { slot: 6 },
  pi: { slot: 7 },
  dsh: { slot: 8 },
};

/** The slot every agent with no entry here shares: after the known ones. */
export const OTHER_SLOT = Math.max(...Object.values(AGENT_INFO).map((a) => a.slot)) + 1;

export const agentName = (a: string): string => historyAgentName(a);

export const slotOf = (a: string): number => AGENT_INFO[a]?.slot ?? OTHER_SLOT;

/** The agents, once each, in slot order; those with no entry after, by slug. */
export const inSlotOrder = (agents: Iterable<string>): string[] =>
  [...new Set(agents)].sort((x, y) => slotOf(x) - slotOf(y) || (x < y ? -1 : x > y ? 1 : 0));

export const monogram = (a: string): string => {
  const n = agentName(a).replace(/[^\p{L}\p{N} ]/gu, '').trim();
  const w = n.split(/\s+/);
  return (w.length > 1 ? w[0][0] + w[1][0] : n.slice(0, 2) || a.slice(0, 2)).toUpperCase();
};
