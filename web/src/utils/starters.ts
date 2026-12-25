// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later
import type { AgentAvailability } from '../types';

/** The sentences offered before the user's first message. Each is the i18n key
 *  of the sentence itself: a click puts exactly those words in the composer. */
export type StarterKey = 'starter.hi' | 'starter.lastWeek' | 'starter.here' | 'starter.review' | 'starter.goals'
  | 'starter.files' | 'starter.notes';

export interface Starter {
  key: StarterKey;
  /** The agent named in the sentence (`starter.review`). */
  agent?: string;
}

/** Installed, signed in and new enough to run now. */
export function isAgentReady(info: AgentAvailability | undefined): boolean {
  return info?.ready === true && !info.update_needed;
}

/** Claude Code and Codex name each other first. */
const COUNTERPART: Record<string, string> = { 'claude-code': 'codex', codex: 'claude-code' };

/** Where the starters stand: the New session page, or a project: one with
 *  sessions (before the first message, another agent's, imported), one whose
 *  folder holds files but no session, or one with nothing yet. */
export type StarterPlace = 'home' | 'project' | 'files' | 'empty';

/** A project's own, each one it can answer: something to make of what is
 *  there, every agent at once, and a look back through past sessions (its own,
 *  or, with files and no session here, every project's). An empty project has
 *  nothing to look back on: two. */
const IN_PROJECT: Record<Exclude<StarterPlace, 'home'>, StarterKey[]> = {
  project: ['starter.notes', 'starter.hi', 'starter.here'],
  files: ['starter.files', 'starter.hi', 'starter.lastWeek'],
  empty: ['starter.goals', 'starter.hi'],
};

/**
 * The starters. On the New session page, three: looking back, every agent at
 * once, and one agent asking another. The last names an agent that is ready
 * and is not the recipient; the recipient has to be able to hand work on:
 * Orbital with a model (`recipient` null), or a ready agent. Whether an agent
 * gets the dispatch tool is known only once it has started at the top of a
 * conversation; the daemon then says so (`can_dispatch`), and until it does it
 * counts as able. With no such pair the other look-back takes its place, so
 * there are always three.
 */
export function startersFor(o: {
  place: StarterPlace;
  /** The agent the next message goes to; null = Orbital. */
  recipient: string | null;
  managerReady: boolean;
  /** The agents offered there, in the switcher's order. */
  agents: ReadonlyArray<{ slug: string; name: string }>;
  availability: Record<string, AgentAvailability | undefined>;
}): Starter[] {
  if (o.place !== 'home') return IN_PROJECT[o.place].map((key) => ({ key }));
  const { recipient, availability } = o;
  const canHandOn = recipient === null
    ? o.managerReady
    : isAgentReady(availability[recipient]) && availability[recipient]?.can_dispatch !== false;
  const others = canHandOn
    ? o.agents.filter((a) => a.slug !== recipient && isAgentReady(availability[a.slug])) : [];
  const other = others.find((a) => recipient !== null && a.slug === COUNTERPART[recipient]) ?? others[0];
  return [
    { key: 'starter.lastWeek' },
    { key: 'starter.hi' },
    other ? { key: 'starter.review', agent: other.name } : { key: 'starter.here' },
  ];
}

/** The sentence itself, in the UI's language. */
export function starterText(s: Starter, t: (key: StarterKey, vars?: Record<string, string>) => string): string {
  return t(s.key, s.agent === undefined ? undefined : { agent: s.agent });
}
