// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 149 — the pin menu's model + thinking per worker, and Orbital's card.
 *
 * Three existing reads, layered:
 *  - `GET /settings/sub-agents`: each agent's choices (`param_schema`, with
 *    the live model lists and their labels) and its Settings values (`config`);
 *  - `GET /agents/{pid}/sessions/{sid}/sub-agent-params`: this conversation's
 *    overrides (`PATCH` the same path to set/clear one). With no session yet
 *    (a fresh install's Quick Tasks) `/agents/{pid}/sub-agent-params`: the
 *    project's pick, which the first send's session starts on (1125);
 *  - `GET /settings`: the credential cards Orbital's own row offers.
 * Layout 2b (2026-11-29): the composer's model picker shows its label all the
 * time, so the first mount reads all three (later mounts start from the
 * module cache), and every opening of the picker re-reads them (`refresh`).
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { api } from '../config';
import { useAccountsGeneration } from './useAgentAvailability';
import type { CredentialCard } from '../types';
import { workerModeInfo, type WorkerModeInfo } from '../utils/workerMode';

interface ParamSchemaLite {
  allowed: string[] | null;
  default?: string | null;
  labels?: Record<string, string> | null;
}

export interface SubAgentModelEntry {
  slug: string;
  config?: Record<string, string> | null;
  param_schema?: Record<string, ParamSchemaLite> | null;
  /** The agent's own permission modes (2026-12-09); absent from an older
   *  daemon (no pill). */
  permission_modes?: unknown;
}

/** One worker's permission modes and this conversation's pick. */
export interface WorkerModes { info: WorkerModeInfo; pick: string | null }

export interface ModelChoice { value: string; label: string }

/** What the menu needs about one worker. */
export interface WorkerModelInfo {
  slug: string;
  /** Listed models, or null when the model is free text. */
  models: ModelChoice[] | null;
  /** Thinking levels the agent supports, or null (no thinking control). */
  levels: string[] | null;
  /** The Settings values the conversation falls back to (null = CLI default). */
  settingsModel: string | null;
  settingsEffort: string | null;
  /** This conversation's overrides (null = follow Settings). */
  model: string | null;
  effort: string | null;
}

export type ParamsPatch = { model?: string | null; effort?: string | null; mode?: string | null };
type Overrides = Record<string, { model?: string; effort?: string; mode?: string }>;
/** Spec 212: which account each agent with two or more accounts is on in
 *  this conversation (the params GET's `accounts`). */
type SessionAccounts = Record<string, string>;
/** Where a new worker starts in this folder, for an agent whose agent-wide
 *  default is wrong here (the params GET's `start_modes`): label only. */
type StartModes = Record<string, string>;
interface SessionParams { sid: string | undefined; params: Overrides; startModes?: StartModes }

export function labelFor(info: WorkerModelInfo, value: string): string {
  return info.models?.find((m) => m.value === value)?.label ?? value;
}

/** Fold one Settings entry and the conversation's override into the menu's
 *  view of that worker; null for an agent with neither model nor thinking. */
export function workerModelInfo(
  entry: SubAgentModelEntry,
  override: { model?: string; effort?: string } | undefined,
): WorkerModelInfo | null {
  const schema = entry.param_schema ?? {};
  if (!schema.model && !schema.effort) return null;
  const labels = schema.model?.labels ?? {};
  const allowed = schema.model?.allowed ?? null;
  return {
    slug: entry.slug,
    models: allowed ? allowed.map((v) => ({ value: v, label: labels[v] ?? v })) : null,
    levels: schema.effort?.allowed ?? null,
    settingsModel: entry.config?.model || schema.model?.default || null,
    settingsEffort: entry.config?.effort || schema.effort?.default || null,
    model: override?.model || null,
    effort: override?.effort || null,
  };
}

/** The row's second line: "<model> · <thinking>", the effective values. */
export function modelLineText(
  info: WorkerModelInfo,
  defaultLabel: string,
  /** How a thinking level reads (the chat composer translates it); the raw
   *  value when absent. */
  effortText: (level: string) => string = (level) => level,
): string {
  const model = info.model ?? info.settingsModel;
  const effort = info.effort ?? info.settingsEffort;
  const head = model ? labelFor(info, model) : defaultLabel;
  return effort ? `${head} · ${effortText(effort)}` : head;
}

/** The project's picks (held while no session is open) seed the session
 *  opened next; a session's picks never seed another session. */
function seedsSession(from: string | undefined, to: string | undefined): boolean {
  return from === undefined && to !== undefined;
}

// Choices and Settings values change rarely: one copy for every chat view, so
// a second open shows the lines at once while a refresh runs behind it.
let entriesCache: SubAgentModelEntry[] | null = null;
const NO_OVERRIDES: Overrides = {};
const NO_ACCOUNTS: SessionAccounts = {};
const NO_CARDS: CredentialCard[] = [];
let cardsCache: { cards: CredentialCard[]; defaultCardId: string | null } | null = null;

/** Test seam. */
export function __resetConversationModels(): void {
  entriesCache = null;
  cardsCache = null;
}

export interface ConversationModels {
  workers: Record<string, WorkerModelInfo>;
  /** Workers with permission modes Orbital can name (no entry: no pill). */
  modes: Record<string, WorkerModes>;
  cards: CredentialCard[];
  defaultCardId: string | null;
  /** Re-read all three sources (call when the menu opens). */
  refresh: () => void;
  /** Set / clear (null) a worker's model or thinking for this conversation. */
  setWorkerParams: (slug: string, patch: ParamsPatch) => Promise<boolean>;
  /** Spec 212: the params GET's `accounts` — the account the switcher shows
   *  and sends for each agent with two or more (absent agent = its default). */
  accounts: SessionAccounts;
  /** Show a pick at once; the session PATCH that carries it and the next
   *  read settle it. */
  setSessionAccount: (slug: string, accountId: string) => void;
}

export function useConversationModels(
  projectId: string,
  sessionId: string | undefined,
): ConversationModels {
  const [entries, setEntries] = useState<SubAgentModelEntry[] | null>(entriesCache);
  const [cards, setCards] = useState(cardsCache);
  const [overrides, setOverrides] = useState<SessionParams>({ sid: sessionId, params: {} });
  const [accounts, setAccounts] = useState<{ sid: string | undefined; map: SessionAccounts }>(
    { sid: sessionId, map: NO_ACCOUNTS },
  );
  const accountsGeneration = useAccountsGeneration();
  // The conversation on screen now: an answer for another one is dropped.
  const currentSid = useRef(sessionId);
  useEffect(() => { currentSid.current = sessionId; }, [sessionId]);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => { alive.current = false; };
  }, []);

  const paramsPath = sessionId
    ? `/api/v2/agents/${encodeURIComponent(projectId)}/sessions/${encodeURIComponent(sessionId)}/sub-agent-params`
    : `/api/v2/agents/${encodeURIComponent(projectId)}/sub-agent-params`;

  const loadOverrides = useCallback(() => {
    api<{ params?: Overrides; accounts?: SessionAccounts; start_modes?: StartModes }>(paramsPath)
      .then((r) => {
        if (alive.current) {
          setOverrides((cur) => (cur.sid === sessionId
            ? { sid: sessionId, params: r.params ?? {}, startModes: r.start_modes } : cur));
          const map = r.accounts && typeof r.accounts === 'object' ? r.accounts : NO_ACCOUNTS;
          if (currentSid.current === sessionId) setAccounts({ sid: sessionId, map });
        }
      })
      .catch(() => {});
  }, [paramsPath, sessionId]);

  // A different conversation has its own overrides. One case keeps what is
  // on screen (2026-12-02): a session opened from the project's pick (no
  // session before: the project page's first send, a row opened from there)
  // starts on that pick (item 158), so it stays as the seed until the
  // session's own answer lands, instead of reading "Default" for a moment.
  // Between two sessions nothing carries over.
  // The first run leaves the read to the mount's refresh when one is due;
  // every later conversation reads its own (spec 212: it also says which
  // account the switcher shows — a session opened while the agent list was
  // still loading used to never read it).
  const firstSessionRun = useRef(true);
  useEffect(() => {
    setOverrides((cur) => {
      if (cur.sid === sessionId) return cur;
      return seedsSession(cur.sid, sessionId)
        ? { ...cur, sid: sessionId } : { sid: sessionId, params: {} };
    });
    const first = firstSessionRun.current;
    firstSessionRun.current = false;
    if (entriesCache !== null || !first) loadOverrides();
  }, [sessionId, loadOverrides]);

  const refresh = useCallback(() => {
    const first = entriesCache === null;
    api<SubAgentModelEntry[]>('/api/v2/settings/sub-agents')
      .then((list) => {
        entriesCache = Array.isArray(list) ? list : [];
        // This read waits for the daemon's first look at the agents; the
        // params read below does not, and `startModes` needs its answer.
        if (first && alive.current) loadOverrides();
        if (alive.current) setEntries(entriesCache);
      })
      .catch(() => {});
    api<{ credential_cards?: CredentialCard[]; default_card_id?: string | null }>('/api/v2/settings')
      .then((s) => {
        cardsCache = { cards: s.credential_cards ?? [], defaultCardId: s.default_card_id ?? null };
        if (alive.current) setCards(cardsCache);
      })
      .catch(() => {});
    loadOverrides();
  }, [loadOverrides]);

  // Spec 212: an account was added, removed or made the default somewhere —
  // which account this conversation shows may have changed.
  const seenGeneration = useRef(accountsGeneration);
  useEffect(() => {
    if (seenGeneration.current === accountsGeneration) return;
    seenGeneration.current = accountsGeneration;
    loadOverrides();
  }, [accountsGeneration, loadOverrides]);

  const setSessionAccount = useCallback((slug: string, accountId: string) => {
    setAccounts((cur) => ({
      sid: sessionId,
      map: { ...(cur.sid === sessionId ? cur.map : NO_ACCOUNTS), [slug]: accountId },
    }));
  }, [sessionId]);

  // The label is always on screen: read once when nothing is cached yet.
  useEffect(() => {
    if (entriesCache === null || cardsCache === null) refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const setWorkerParams = useCallback(async (slug: string, patch: ParamsPatch) => {
    const before = overrides.params;
    // Applied at once; the daemon's answer (or a failure) settles it.
    const optimistic = { ...(before[slug] ?? {}) };
    for (const k of ['model', 'effort', 'mode'] as const) {
      if (!(k in patch)) continue;
      const v = patch[k];
      if (v) optimistic[k] = v; else delete optimistic[k];
    }
    const { startModes } = overrides;
    setOverrides({ sid: sessionId, params: { ...before, [slug]: optimistic }, startModes });
    try {
      const r = await api<{ params: { model?: string; effort?: string; mode?: string } }>(
        paramsPath,
        { method: 'PATCH', body: JSON.stringify({ slug, ...patch }) },
      );
      if (alive.current) {
        setOverrides((cur) => (cur.sid === sessionId
          ? { ...cur, params: { ...cur.params, [slug]: r.params ?? {} } }
          : cur));
      }
      return true;
    } catch {
      if (alive.current) setOverrides({ sid: sessionId, params: before, startModes });
      return false;
    }
  }, [paramsPath, sessionId, overrides]);

  // The render before the effect above runs already shows the seed.
  const shown = overrides.sid === sessionId || seedsSession(overrides.sid, sessionId);
  const params = shown ? overrides.params : NO_OVERRIDES;
  const startModes = shown ? overrides.startModes : undefined;
  const workers = useMemo(() => {
    const out: Record<string, WorkerModelInfo> = {};
    for (const entry of entries ?? []) {
      const info = workerModelInfo(entry, params[entry.slug]);
      if (info) out[entry.slug] = info;
    }
    return out;
  }, [entries, params]);
  const modes = useMemo(() => {
    const out: Record<string, WorkerModes> = {};
    for (const entry of entries ?? []) {
      const info = workerModeInfo(entry);
      if (!info) continue;
      const start = startModes?.[entry.slug];
      out[entry.slug] = {
        info: typeof start === 'string' ? { ...info, default: start } : info,
        pick: params[entry.slug]?.mode || null,
      };
    }
    return out;
  }, [entries, params, startModes]);
  return {
    workers,
    modes,
    cards: cards?.cards ?? NO_CARDS,
    defaultCardId: cards?.defaultCardId ?? null,
    refresh,
    setWorkerParams,
    accounts: accounts.sid === sessionId ? accounts.map : NO_ACCOUNTS,
    setSessionAccount,
  };
}
