// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later
import type { AgentAvailability } from '../types';

/** The sentences offered before the user's first message. Each is the i18n key
 *  of the sentence itself: a click puts exactly those words in the composer. */
export type StarterKey = 'starter.hi' | 'starter.lastWeek' | 'starter.here' | 'starter.review' | 'starter.goals' | 'starter.first';

export interface Starter {
  key: StarterKey;
  /** The agent named in the sentence (`starter.review`, `starter.first`). */
  agent?: string;
}

/** Installed, signed in and new enough to run now. */
export function isAgentReady(info: AgentAvailability | undefined): boolean {
  return info?.ready === true && !info.update_needed;
}

/** Claude Code and Codex name each other first. */
const COUNTERPART: Record<string, string> = { 'claude-code': 'codex', codex: 'claude-code' };

/**
 * The three starters: looking back, every agent at once, and one agent asking
 * another. The last names an agent that is ready and is not the recipient; the
 * recipient has to be able to hand work on: Orbital with a model (`recipient`
 * null), or a ready agent. Whether an agent gets the dispatch tool is known
 * only once it has started at the top of a conversation; the daemon then says
 * so (`can_dispatch`), and until it does it counts as able. With no such pair
 * the other look-back takes its place, so there are always three.
 *
 * A project nobody has worked in yet (`new`) has nothing to look back on or
 * review: its goals and a first step take those two places.
 */
export function startersFor(o: {
  place: 'home' | 'project' | 'new';
  /** The agent the next message goes to; null = Orbital. */
  recipient: string | null;
  managerReady: boolean;
  /** The agents offered there, in the switcher's order. */
  agents: ReadonlyArray<{ slug: string; name: string }>;
  availability: Record<string, AgentAvailability | undefined>;
}): Starter[] {
  const { recipient, availability } = o;
  const canHandOn = recipient === null
    ? o.managerReady
    : isAgentReady(availability[recipient]) && availability[recipient]?.can_dispatch !== false;
  const others = canHandOn
    ? o.agents.filter((a) => a.slug !== recipient && isAgentReady(availability[a.slug])) : [];
  const other = others.find((a) => recipient !== null && a.slug === COUNTERPART[recipient]) ?? others[0];
  if (o.place === 'new') {
    return [
      { key: 'starter.goals' },
      { key: 'starter.hi' },
      ...(other ? [{ key: 'starter.first' as const, agent: other.name }] : []),
    ];
  }
  const [back, otherBack]: StarterKey[] = o.place === 'home'
    ? ['starter.lastWeek', 'starter.here'] : ['starter.here', 'starter.lastWeek'];
  return [
    { key: back },
    { key: 'starter.hi' },
    other ? { key: 'starter.review', agent: other.name } : { key: otherBack },
  ];
}

/** The sentence itself, in the UI's language. */
export function starterText(s: Starter, t: (key: StarterKey, vars?: Record<string, string>) => string): string {
  return t(s.key, s.agent === undefined ? undefined : { agent: s.agent });
}
