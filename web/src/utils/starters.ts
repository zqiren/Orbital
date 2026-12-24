// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later
import type { AgentAvailability } from '../types';

/** The sentences offered to a user who has nothing typed. Each is the i18n key
 *  of the sentence itself: a click puts exactly those words in the composer. */
export type StarterKey = 'starter.hi' | 'starter.lastWeek' | 'starter.here';

/** Installed, signed in and new enough to run now. */
export function isAgentReady(info: AgentAvailability | undefined): boolean {
  return info?.ready === true && !info.update_needed;
}

/**
 * Which starters show.
 *
 * "Ask every agent to say hi" needs two ready agents and a recipient that can
 * hand work on: Orbital with a model (`recipient` null), or a ready agent.
 * Whether an agent gets the dispatch tool is known only once it has started at
 * the top of a conversation; the daemon then says so (`can_dispatch`), and
 * until it does the starter shows.
 *
 * A project with no conversation in it has nothing to look back on.
 */
export function startersFor(o: {
  place: 'home' | 'project';
  /** The agent the next message goes to; null = Orbital. */
  recipient: string | null;
  managerReady: boolean;
  /** The agents offered there. */
  agents: readonly string[];
  availability: Record<string, AgentAvailability | undefined>;
  hasHistory?: boolean;
}): StarterKey[] {
  const { recipient, availability } = o;
  const canHandOn = recipient === null
    ? o.managerReady
    : isAgentReady(availability[recipient]) && availability[recipient]?.can_dispatch !== false;
  const keys: StarterKey[] = [];
  if (canHandOn && o.agents.filter((slug) => isAgentReady(availability[slug])).length >= 2) keys.push('starter.hi');
  if (o.place === 'home') keys.push('starter.lastWeek');
  else if (o.hasHistory) keys.push('starter.here');
  return keys;
}
