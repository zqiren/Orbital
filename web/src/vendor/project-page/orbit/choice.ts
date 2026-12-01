// SPDX-License-Identifier: GPL-3.0-or-later
//
// What a click and Esc do (pure). The picture opens the real thing; it shows
// no cards of its own:
//
// * a swarm, its name, or a star of a folder that is not chosen: choose that
//   folder (the page's artifact list filters to it, the rest steps back);
// * a star inside the chosen folder, or a loose file at the top: open it;
// * a memory point, the core, or a memory word: open that memory file;
// * a session point: open that session (only where the host can; else it is
//   only pointed at, and a click does nothing);
// * an agent's mark: keep its work lit until it is clicked again, something
//   else is chosen, or Esc;
// * empty sky: let the choice go.
//
// Esc steps back one level at a time: the kept agent or the chosen folder
// goes, then the view glides back to its default.

import type { GCluster, GModel } from './galaxyData.ts';
import type { Hit } from './hit.ts';

export interface Choice {
  chosen: GCluster | null;
  /** the agent whose work is kept lit (its index), -1 none */
  keep: number;
}

export type Open =
  | { kind: 'file'; path: string }
  | { kind: 'memory'; path: string; key: string; entry: number | null }
  | { kind: 'session'; id: string };

export function act(h: Hit | null, st: Choice, M: GModel, canOpenSession: boolean): { next: Choice; open: Open | null } {
  if (!h) return { next: { chosen: null, keep: -1 }, open: null };
  switch (h.kind) {
    case 'agent': return { next: { chosen: null, keep: st.keep === h.k ? -1 : h.k }, open: null };
    case 'cluster': return { next: { chosen: h.c.field ? null : h.c, keep: -1 }, open: null };
    case 'star': {
      const f = h.f;
      if (f.c.field) return { next: { chosen: null, keep: -1 }, open: { kind: 'file', path: f.path } };
      if (st.chosen === f.c) return { next: st, open: { kind: 'file', path: f.path } };
      return { next: { chosen: f.c, keep: -1 }, open: null };
    }
    case 'mem': {
      const m = M.mem.find((x) => x.key === h.key);
      return { next: { chosen: null, keep: -1 }, open: m ? { kind: 'memory', path: m.path, key: m.key, entry: h.ent } : null };
    }
    case 'sess': {
      const s = M.sessions[h.j];
      if (!s || !s.listed || !canOpenSession) return { next: st, open: null };
      return { next: { chosen: null, keep: -1 }, open: { kind: 'session', id: s.id } };
    }
  }
}

/** Esc: one level back; `home` when the view should glide back; null when Esc is not the picture's (nothing to undo). */
export function escape(st: Choice, atHome: boolean): { next: Choice; home: boolean } | null {
  if (st.keep >= 0) return { next: { chosen: st.chosen, keep: -1 }, home: false };
  if (st.chosen) return { next: { chosen: null, keep: -1 }, home: false };
  if (!atHome) return { next: st, home: true };
  return null;
}
