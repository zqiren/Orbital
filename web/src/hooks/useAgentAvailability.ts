// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Spec 099 — readiness + subscription quota per agent, from
// GET /api/v2/agents/available, kept live by `agent.quota_updated`.
//
// A module-level store rather than props: the pin control is mounted three
// levels under App (ChatView, QueueComposer, AutomationForm) and the data is
// account-wide, not per project. App owns the fetch-at-mount and the WS
// subscription; the pin menu re-fetches on open (one backend-cached REST
// hit, which also starts the codex read-through refresh).

import { useSyncExternalStore } from 'react';
import { api } from '../config';
import type { AgentAvailability, AvailableAccount, QuotaSnapshot } from '../types';

/** `beta`: the manifest marks the integration partly verified (the pin menu
 *  tags the name "Beta"); present only when true. */
export interface InstalledAgent { slug: string; name: string; beta?: boolean }

let bySlug: Record<string, AgentAvailability> = {};
// The pin menu's rows. Null until the first answer; a new array only when the
// set changes, so quota pushes don't re-render the app root.
let installedAgents: InstalledAgent[] | null = null;
const listeners = new Set<() => void>();
let inflight: Promise<AgentAvailability[]> | null = null;

function emit() {
  listeners.forEach((l) => l());
}

function observedMs(q: QuotaSnapshot | null | undefined): number {
  const t = q ? Date.parse(q.observed_at) : NaN;
  return Number.isNaN(t) ? -Infinity : t;
}

/** Spec 212: each account's reading, kept like the agent's below. */
function keepNewerAccounts(
  prev: AvailableAccount[] | undefined, next: AvailableAccount[] | undefined,
): AvailableAccount[] | undefined {
  if (!prev || !next) return next;
  return next.map((a) => {
    const old = prev.find((p) => p.id === a.id)?.quota;
    return old && observedMs(old) > observedMs(a.quota) ? { ...a, quota: old } : a;
  });
}

/** Replace the list. A quota that a WS push delivered after this response
 *  was produced is newer than the response's, so it is kept. */
export function setAgentAvailability(list: AgentAvailability[]): void {
  const next: Record<string, AgentAvailability> = {};
  for (const entry of list) {
    const prev = bySlug[entry.slug]?.quota;
    const keep = prev && observedMs(prev) > observedMs(entry.quota);
    const merged = keep ? { ...entry, quota: prev } : entry;
    const accounts = keepNewerAccounts(bySlug[entry.slug]?.accounts, entry.accounts);
    next[entry.slug] = accounts && accounts !== entry.accounts ? { ...merged, accounts } : merged;
  }
  bySlug = next;
  const installed = list
    .filter((a) => a.slug !== 'built-in' && a.installed)
    .map((a) => (a.beta === true
      ? { slug: a.slug, name: a.name, beta: true }
      : { slug: a.slug, name: a.name }));
  if (JSON.stringify(installed) !== JSON.stringify(installedAgents)) {
    installedAgents = installed;
  }
  emit();
}

/** Apply `agent.quota_updated` (null = the daemon cleared it). Spec 212:
 *  `account` names whose reading it is (absent = `home`, the normal login).
 *  That account's entry takes it; the agent's own `quota` (the default
 *  account's, for old clients) takes it only when that account is the
 *  default, or when the agent lists no accounts at all. */
export function applyQuotaUpdate(agent: string, snapshot: QuotaSnapshot | null, account?: string): void {
  const prev = bySlug[agent];
  if (!prev && !snapshot) return;
  const id = account ?? 'home';
  const base = prev ?? { slug: agent, name: agent };
  const list = base.accounts;
  const listed = list?.some((a) => a.id === id) ?? false;
  const isDefault = list?.find((a) => a.id === id)?.is_default ?? false;
  let next: AgentAvailability = base;
  if (!list || list.length === 0 || isDefault || (!listed && id === 'home')) {
    const rest = { ...base };
    delete rest.quota;
    next = snapshot ? { ...rest, quota: snapshot } : rest;
  }
  if (listed) {
    next = { ...next, accounts: list!.map((a) => (a.id === id ? { ...a, quota: snapshot } : a)) };
  }
  if (next === base) return;
  bySlug = { ...bySlug, [agent]: next };
  emit();
}

// Spec 212: `agent.accounts_updated` (an account added, signed in again,
// removed or made the default). The agent list is refetched here; the open
// conversation's params (which account each agent is on) re-read when this
// counter moves (useConversationModels), so no hook needs the socket.
let accountsGeneration = 0;
const generationListeners = new Set<() => void>();

export function noteAccountsUpdated(): void {
  accountsGeneration += 1;
  generationListeners.forEach((l) => l());
  refreshAgentAvailability();
}

export function useAccountsGeneration(): number {
  return useSyncExternalStore(
    (fn) => { generationListeners.add(fn); return () => { generationListeners.delete(fn); }; },
    () => accountsGeneration,
    () => accountsGeneration,
  );
}

/** Fetch the list (single-flight) and update the store. Rejects on failure
 *  so a caller can tell a first-load failure from an empty list. */
export function fetchAgentAvailability(): Promise<AgentAvailability[]> {
  if (inflight) return inflight;
  inflight = api<AgentAvailability[]>('/api/v2/agents/available')
    .then((list) => {
      const safe = Array.isArray(list) ? list : [];
      setAgentAvailability(safe);
      return safe;
    })
    .finally(() => { inflight = null; });
  return inflight;
}

/** Fire-and-forget refresh (pin menu open). Failures keep the last state. */
export function refreshAgentAvailability(): void {
  fetchAgentAvailability().catch(() => { /* keep the last good state */ });
}

function subscribe(fn: () => void) {
  listeners.add(fn);
  return () => { listeners.delete(fn); };
}

const getSnapshot = () => bySlug;

export function useAgentAvailability(): Record<string, AgentAvailability> {
  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
}

/** The installed agents, refreshed by every fetch: the pin menu opening, the
 *  settings page changing one, the daemon's sweep finding a change. Null until
 *  the first answer. */
export function useInstalledAgents(): InstalledAgent[] | null {
  const get = () => installedAgents;
  return useSyncExternalStore(subscribe, get, get);
}

/** The installed agents this project offers: minus the ones unchecked for it
 *  (`disabled_sub_agents`). Not-ready workers stay, so the pin menu can show
 *  what they need. No project (自动): the full list. */
export function projectAgents<A extends { slug: string }>(
  agents: A[],
  project: { disabled_sub_agents?: string[] } | null | undefined,
): A[] {
  const off = project?.disabled_sub_agents;
  if (!off || off.length === 0) return agents;
  return agents.filter((a) => !off.includes(a.slug));
}

/** A first load that failed settles on empty; a failed refetch keeps the list. */
export function settleInstalledAgents(): void {
  if (installedAgents !== null) return;
  installedAgents = [];
  emit();
}

/** Test seam: reset module state between tests. */
export function __resetAgentAvailability(): void {
  bySlug = {};
  installedAgents = null;
  inflight = null;
  emit();
}
