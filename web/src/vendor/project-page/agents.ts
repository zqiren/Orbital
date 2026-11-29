// SPDX-License-Identifier: GPL-3.0-or-later
//
// The agents' fixed places on the project page: every agent keeps one slot
// whichever agents a project has, so adding one never moves or recolours
// another (the plugin's shared/agents.ts AGENT_INFO slots, with Orbital's own
// manager in slot 6, which the plugin leaves free). Names and marks are the
// host's (ProjectPageProps.agentName / agentMark).

export const SLOTS: Record<string, number> = {
  'claude-code': 1,
  codex: 2,
  cursor: 3,
  'kimi-code': 4,
  'minimax-code': 5,
  orbital: 6,
  pi: 7,
  dsh: 8,
};

/** The slot every agent with no entry here shares: after the known ones. */
export const OTHER_SLOT = Math.max(...Object.values(SLOTS)) + 1;

export const slotOf = (a: string): number => SLOTS[a] ?? OTHER_SLOT;

/** The agents, once each, in slot order; those with no entry after, by slug. */
export const inSlotOrder = (agents: Iterable<string>): string[] =>
  [...new Set(agents)].sort((x, y) => slotOf(x) - slotOf(y) || (x < y ? -1 : x > y ? 1 : 0));

/** Two letters for an agent with no mark (from its name). */
export const monogram = (name: string, slug: string): string => {
  const n = name.replace(/[^\p{L}\p{N} ]/gu, '').trim();
  const w = n.split(/\s+/);
  return (w.length > 1 ? w[0][0] + w[1][0] : n.slice(0, 2) || slug.slice(0, 2)).toUpperCase();
};
