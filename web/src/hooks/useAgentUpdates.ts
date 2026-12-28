// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The agent update card's state (spec 232): what the daemon offers or runs
 * (GET /settings/agent-updates, read again on every change event), plus what
 * only this window knows: the card is closed, the list is open, and until
 * when the offer stays away.
 *
 * Everything the card does follows from one reducer, so a run that ends while
 * the card is closed, or a failure that has to bring it back, is one
 * transition and not a race between effects.
 */
import { useCallback, useEffect, useMemo, useReducer, useRef } from 'react';
import { api } from '../config';
import { useWebSocket } from './useWebSocket';

export interface AgentUpdateRow {
  slug: string;
  name: string;
  from: string | null;
  to: string;
  state: 'idle' | 'waiting' | 'running' | 'done' | 'failed';
  /** `manual`: Orbital does not run this one; `command` is what the user runs. */
  kind: 'auto' | 'manual';
  /** Manual: the command. Failed: the way back when the CLI is gone. */
  command?: string;
  /** Failed: the installer's last lines. */
  error?: string;
  /** Failed: `could_not_stop` has no installer output. */
  reason?: string | null;
}

/** How long the offer stays away after the user closed it, or after an
 *  update has finished. */
export const QUIET_DAYS = 7;
export const HELD_KEY = 'orbital.agentUpdatesHeldUntil';
const PATH = '/api/v2/settings/agent-updates';

export interface CardState {
  rows: AgentUpdateRow[];
  /** The offer stays away until then (ms since the epoch). */
  heldUntil: number;
  /** ... which was still ahead at the last read. */
  quiet: boolean;
  /** A run was seen going on in this window: its end is worth a word. */
  ran: boolean;
  /** The user closed the card while the run goes on. */
  hidden: boolean;
  /** The list under the title. */
  open: boolean;
}

export type CardAction =
  | { type: 'rows'; rows: AgentUpdateRow[]; now: number }
  | { type: 'started'; rows: AgentUpdateRow[]; now: number }
  | { type: 'toggle' }
  | { type: 'close'; now: number }
  | { type: 'reopen' };

export type CardView = 'offer' | 'updating' | 'waiting' | 'failed' | 'done' | null;

const count = (rows: AgentUpdateRow[], state: AgentUpdateRow['state']) =>
  rows.filter((r) => r.state === state).length;
const canUpdate = (r: AgentUpdateRow) => r.state === 'idle' && r.kind === 'auto';

export function cardView(s: CardState): CardView {
  if (count(s.rows, 'running')) return 'updating';
  if (count(s.rows, 'failed')) return 'failed';
  if (count(s.rows, 'waiting')) return 'waiting';
  if (s.ran && count(s.rows, 'done')) return 'done';
  return !s.quiet && count(s.rows, 'idle') ? 'offer' : null;
}

/** Where the run is: the `i` of `n` in "Updating 1 of 2" and "1/2". */
export function runProgress(rows: AgentUpdateRow[]): { i: number; n: number } {
  const settled = count(rows, 'done') + count(rows, 'failed');
  const running = count(rows, 'running');
  return { i: settled + running, n: settled + running + count(rows, 'waiting') };
}

function hold(s: CardState, now: number): CardState {
  return { ...s, heldUntil: now + QUIET_DAYS * 24 * 3600 * 1000, quiet: true };
}

export function cardReducer(s: CardState, a: CardAction): CardState {
  switch (a.type) {
    case 'started':
      return { ...cardReducer(s, { ...a, type: 'rows' }), hidden: false, open: true };
    case 'rows': {
      const { rows, now } = a;
      let next: CardState = { ...s, rows, quiet: s.heldUntil > now };
      if (count(rows, 'failed') > count(s.rows, 'failed')) {
        next = { ...next, hidden: false, open: true };
      }
      if (count(rows, 'running') || count(rows, 'waiting')) return { ...next, ran: true };
      if (!s.ran || count(rows, 'failed')) return next;
      // The run is over. The quiet days count from here, unless something
      // the user has not been asked about is still on offer.
      if (count(rows, 'done') && !rows.some(canUpdate)) next = hold(next, now);
      const seen = !s.hidden && count(rows, 'done') > 0;
      return { ...next, ran: seen, hidden: false, open: seen ? false : next.open };
    }
    case 'toggle':
      return { ...s, open: !s.open };
    case 'reopen':
      return { ...s, hidden: false, open: true };
    case 'close':
      switch (cardView(s)) {
        case 'updating':
        case 'waiting':
          return { ...s, hidden: true };
        case 'done':
          return { ...s, ran: false };
        case 'failed':
          return hold({
            ...s, ran: false, open: false,
            rows: s.rows.filter((r) => r.state !== 'failed' && r.state !== 'done'),
          }, a.now);
        default:
          return hold({ ...s, open: false }, a.now);
      }
  }
}

function readHeldUntil(): number {
  try {
    return Date.parse(localStorage.getItem(HELD_KEY) ?? '') || 0;
  } catch {
    return 0;
  }
}

export interface AgentUpdates extends CardState {
  view: CardView;
  /** Start every offered agent, or the failed ones again. */
  start: () => void;
  toggle: () => void;
  close: () => void;
  reopen: () => void;
}

export function useAgentUpdates(enabled: boolean): AgentUpdates {
  const ws = useWebSocket();
  const [state, dispatch] = useReducer(cardReducer, undefined, (): CardState => ({
    rows: [], heldUntil: readHeldUntil(), quiet: false, ran: false, hidden: false, open: false,
  }));
  // Answers can overtake each other; only the newest question's counts.
  const asked = useRef(0);
  const ask = useCallback(async (type: 'rows' | 'started', path: string, body?: unknown) => {
    const mine = ++asked.current;
    try {
      const rows = await api<AgentUpdateRow[]>(path, body === undefined ? undefined
        : { method: 'POST', body: JSON.stringify(body) });
      if (mine === asked.current && Array.isArray(rows)) dispatch({ type, rows, now: Date.now() });
    } catch {
      // Unreachable or older daemon: the next event asks again.
    }
  }, []);

  // Also after a reconnect: a restarted daemon has forgotten the run.
  const connected = ws.connectionState === 'connected';
  useEffect(() => {
    if (!enabled || !connected) return;
    const read = () => { void ask('rows', PATH); };
    read();
    ws.on('agent_updates.changed', read);
    // A Manual row goes once the user has run its command.
    ws.on('sub_agents.updated', read);
    return () => {
      ws.off('agent_updates.changed', read);
      ws.off('sub_agents.updated', read);
    };
  }, [ws, enabled, connected, ask]);

  const { heldUntil } = state;
  useEffect(() => {
    if (!heldUntil) return;
    try {
      localStorage.setItem(HELD_KEY, new Date(heldUntil).toISOString());
    } catch {
      /* per-device convenience only */
    }
  }, [heldUntil]);

  const view = cardView(state);
  return useMemo(() => ({
    ...state,
    view,
    start: () => {
      const slugs = state.rows
        .filter((r) => (view === 'failed' ? r.state === 'failed' : canUpdate(r)))
        .map((r) => r.slug);
      void ask('started', `${PATH}/start`, { slugs });
    },
    toggle: () => dispatch({ type: 'toggle' }),
    close: () => {
      dispatch({ type: 'close', now: Date.now() });
      if (view === 'failed') void ask('rows', `${PATH}/dismiss`, {});
    },
    reopen: () => dispatch({ type: 'reopen' }),
  }), [state, view, ask]);
}
