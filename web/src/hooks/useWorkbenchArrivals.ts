// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * useWorkbenchArrivals (2026-12-17) — the Workbench page's rows:
 * `GET /api/v2/workbench/arrivals`, what arrived without the user.
 *
 * Read only while the page is open. It rides the App-level feed's own
 * refetches instead of listening to events itself: whenever the feed store
 * takes new rows (a session started, ran, waited, finished, was checked) or
 * the task sources changed, the arrivals are read again — one request in
 * flight, one trailing request after it.
 */

import { useEffect, useRef, useState } from 'react';
import { api } from '../config';
import type { WorkbenchArrivalRow } from '../types';
import { useWorkbenchFeed } from './useWorkbenchFeed';
import { useSources } from '../components/sources/sourcesStore';

export interface ArrivalsState {
  rows: WorkbenchArrivalRow[];
  loaded: boolean;
  error: boolean;
}

export function useWorkbenchArrivals(): ArrivalsState {
  const feed = useWorkbenchFeed();
  const sources = useSources();
  const [state, setState] = useState<ArrivalsState>({ rows: [], loaded: false, error: false });
  const inFlight = useRef(false);
  const queued = useRef(false);
  const alive = useRef(true);

  useEffect(() => {
    alive.current = true;
    return () => { alive.current = false; };
  }, []);

  useEffect(() => {
    async function load(): Promise<void> {
      if (inFlight.current) {
        queued.current = true;
        return;
      }
      inFlight.current = true;
      try {
        const body = await api<{ rows?: WorkbenchArrivalRow[] }>('/api/v2/workbench/arrivals');
        if (alive.current) setState({ rows: Array.isArray(body?.rows) ? body.rows : [], loaded: true, error: false });
      } catch {
        if (alive.current) setState((s) => ({ ...s, loaded: true, error: true }));
      } finally {
        inFlight.current = false;
        if (queued.current && alive.current) {
          queued.current = false;
          void load();
        }
      }
    }
    void load();
  }, [feed.rows, sources.list]);

  return state;
}
