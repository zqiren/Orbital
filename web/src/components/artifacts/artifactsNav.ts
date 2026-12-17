// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/** Spec 225 — small navigation helpers the Artifacts page and the session's
 *  document pill share. */

import { useEffect, useState } from 'react';
import type { Dispatch, SetStateAction } from 'react';
import type { Route } from '../../route';
import { OPEN_PROJECT_EVENT } from '../../utils/launchProject';

/** Open a session: the shell's route when given, else the app's event. */
export function openSessionVia(
  setRoute: Dispatch<SetStateAction<Route>> | undefined,
  projectId: string,
  sessionId: string,
) {
  if (setRoute) setRoute({ name: 'project', projectId, sessionId });
  else window.dispatchEvent(new CustomEvent(OPEN_PROJECT_EVENT, { detail: { projectId, sessionId } }));
}

export function usePhone(given: boolean | undefined): boolean {
  const [phone, setPhone] = useState(() =>
    given ?? (typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      ? window.matchMedia('(max-width: 767px)').matches : false));
  useEffect(() => {
    if (given !== undefined || typeof window.matchMedia !== 'function') return;
    const mq = window.matchMedia('(max-width: 767px)');
    const on = () => setPhone(mq.matches);
    mq.addEventListener('change', on);
    return () => mq.removeEventListener('change', on);
  }, [given]);
  return given ?? phone;
}

