// SPDX-License-Identifier: GPL-3.0-or-later
//
// The galaxy's tooltip and its text alternative: words only, through the
// page's catalog (strings.ts). A file: its path, its edits per agent with
// their marks, when it was written, its folder. A swarm: its name and counts.
// An edit grain: its file. A memory point: the entry's text. A session: its
// title, its agent, its date.

import { esc, markHtml } from '../bits.ts';
import type { AgentMark } from '../host.ts';
import { fmtN, when } from '../model.ts';
import type { Key, T } from '../strings.ts';
import type { GModel } from './galaxyData.ts';
import type { Hit } from './hit.ts';

const MEM_NAME: Record<string, Key> = { goals: 'mem.goals', state: 'mem.state', decisions: 'mem.decisions', lessons: 'mem.lessons' };
export const memLabel = (key: string, t: T) => (MEM_NAME[key] ? t(MEM_NAME[key]) : key);

const iso = (ms: number) => (Number.isFinite(ms) ? new Date(ms).toISOString() : null);
const clip = (s: string, n: number) => { const ch = [...s]; return ch.length > n ? ch.slice(0, n - 1).join('') + '…' : s; };
const plural = (t: T, base: 'tree.files' | 'orbit.edits' | 'tree.sessions' | 'galaxy.folders' | 'galaxy.agents' | 'galaxy.here', n: number) =>
  t(`${base}.${n === 1 ? 'one' : 'other'}` as Key, { n: fmtN(n) });

export interface TipWords { t: T; mark: (slug: string) => AgentMark; name: (slug: string) => string }

function marks(M: GModel, ed: number[], w: TipWords) {
  return M.agents.filter((a) => ed[a.k]).map((a) => `<span>${markHtml(w.mark(a.slug))}${fmtN(ed[a.k])}</span>`).join('');
}

export function tipHtml(h: Hit, M: GModel, w: TipWords): string {
  const t = w.t;
  switch (h.kind) {
    case 'star': {
      const f = h.f; let s = `<div class="d">${esc(f.path)}</div>`;
      if (f.tot) {
        s += `<div class="r"><span>${esc(plural(t, 'orbit.edits', f.tot))}</span>${f.recent ? `<span>${esc(t('orbit.recent', { n: fmtN(f.recent) }))}</span>` : ''}</div>`;
        s += `<div class="r">${marks(M, f.ed, w)}</div>`;
      }
      return s + `<div class="r mut"><span>${esc(when(iso(f.at), t))}</span>${f.c.name ? `<span>${esc(f.c.name)}</span>` : ''}</div>`;
    }
    case 'cluster': {
      const c = h.c;
      let s = `<div class="d">${esc(c.name ?? c.path)}</div><div class="r"><span>${esc(plural(t, 'tree.files', c.N))}</span>${c.edits ? `<span>${esc(plural(t, 'orbit.edits', c.edits))}</span>` : ''}</div>`;
      if (c.edits) s += `<div class="r">${marks(M, c.ed, w)}</div>`;
      return s + `<div class="r mut"><span>${esc(when(iso(c.last), t))}</span></div>`;
    }
    case 'mem': {
      const m = M.mem.find((x) => x.key === h.key); if (!m) return '';
      const e = h.ent !== null ? m.entries[h.ent] : null, label = memLabel(m.key, t);
      if (e) {
        const who = e.by ? w.name(e.by) : null;
        return `<div class="d">${esc(clip(e.text.replace(/\*\*/g, ''), 140))}</div><div class="r"><span>${esc(t('galaxy.entry', { file: label, i: fmtN(h.ent! + 1), n: fmtN(m.count ?? m.entries.length) }))}</span></div>`
          + `<div class="r mut">${who ? `<span>${esc(who)}</span>` : ''}${e.created ? `<span>${esc(e.created)}</span>` : ''}</div>`;
      }
      return `<div class="d">${esc(label)}</div><div class="r"><span>${esc(m.count === null ? t('galaxy.tokens', { n: fmtN(m.tokens) }) : t(m.count === 1 ? 'mem.entries.one' : 'mem.entries.other', { n: fmtN(m.count) }))}</span></div>`;
    }
    case 'sess': {
      const s = M.sessions[h.j]; if (!s) return '';
      const a = s.k >= 0 ? M.agents[s.k] : null, n = s.anchors.length;
      return `<div class="d">${esc(clip(s.title || t('galaxy.session'), 90))}</div>`
        + `<div class="r">${a ? `<span>${markHtml(w.mark(a.slug))}${esc(w.name(a.slug))}</span>` : ''}<span>${esc(n ? plural(t, 'galaxy.here', n) : t('galaxy.here.none'))}</span></div>`
        + `<div class="r mut"><span>${esc(when(s.at, t))}</span></div>`;
    }
    case 'agent': {
      const a = M.agents[h.k]; if (!a) return '';
      return `<div class="d">${esc(w.name(a.slug))}</div><div class="r"><span>${esc(plural(t, 'tree.sessions', a.sessions))}</span>`
        + `<span>${esc(plural(t, 'tree.files', a.files))} · ${esc(plural(t, 'orbit.edits', a.edits))}</span></div>`;
    }
  }
}

/** The picture's text alternative: the project, its files, folders and agents. */
export function galaxyLabel(M: GModel, t: T): string {
  return t('galaxy.label', { name: M.name, files: plural(t, 'tree.files', M.files.length), folders: plural(t, 'galaxy.folders', M.clusters.length), agents: plural(t, 'galaxy.agents', M.agents.length) });
}
