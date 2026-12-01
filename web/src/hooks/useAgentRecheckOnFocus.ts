// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * 1202: ask the daemon to look at the agents again when the app window comes
 * back from being away.
 *
 * Since spec 200 nothing re-checks the agents on a timer, and a sign-in
 * changed outside Orbital (`claude auth logout` in a terminal) is invisible to
 * the daemon's file lookups — the composer kept saying "ready" until Settings
 * was opened. Coming back to the window is the event: the user was somewhere
 * else, which is where such a change happens.
 *
 * "Away" is the window losing focus or the page being hidden. The first
 * focus / visible after that sends one POST; the daemon decides whether a
 * check is due (at most one background sweep every few minutes, however many
 * windows ask) and announces changes as `sub_agents.updated`, which App
 * already listens to. Nothing is asked at mount (the daemon's start sweep and
 * the mount fetch cover it), and there is no timer here.
 */
import { useEffect } from 'react';
import { api } from '../config';

export const FOCUS_CHECK_PATH = '/api/v2/settings/sub-agents/focus-check';

export function useAgentRecheckOnFocus(enabled = true): void {
  useEffect(() => {
    if (!enabled) return;
    let away = false;
    const leave = () => { away = true; };
    const back = () => {
      if (!away) return;
      away = false;
      // Best-effort: an unreachable or older daemon changes nothing.
      api(FOCUS_CHECK_PATH, { method: 'POST' }).catch(() => {});
    };
    const onVisibility = () => {
      if (document.visibilityState === 'hidden') leave();
      else back();
    };
    window.addEventListener('blur', leave);
    window.addEventListener('focus', back);
    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      window.removeEventListener('blur', leave);
      window.removeEventListener('focus', back);
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, [enabled]);
}
