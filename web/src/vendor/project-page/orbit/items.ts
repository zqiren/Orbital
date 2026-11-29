// SPDX-License-Identifier: GPL-3.0-or-later
//
// The Orbit view's data: one item per main folder the Tree names, then one per
// file under none of them. A folder has no token figure, so its size is the
// writes the agents made to its files, split by agent; the pale layer is the
// writes made in the last 7 days. Nothing is invented: edits and times are
// the answer's.

import { buildScene, treeUnits, type CNode, type TreeIn } from '../canopy/scene.ts';
import type { PageArtifact } from '../data.ts';

export interface OrbitItem {
  id: string;
  /** the path inside the project: a folder's, or a file's */
  cpath: string;
  name: string;
  big: boolean;
  file: boolean;
  /** edits per agent slug; tokT the total, as the sphere drawing reads it */
  tok: Record<string, number>;
  tokT: number;
  /** edits in the last 7 days (the pale layer) */
  tokNewT: number;
  /** last written (ms), NaN when unknown */
  t: number;
  key: string;
}

const ms = (s: string | null | undefined) => (s ? Date.parse(s) : NaN);

export function orbitItems(tree: TreeIn, agents: string[], artifacts: PageArtifact[], since: number | null) {
  const sc = buildScene([tree], 'project', agents.length);
  const byPath = new Map(artifacts.filter((a) => a.rel != null).map((a) => [a.rel as string, a]));
  const units = treeUnits(sc);
  const items: OrbitItem[] = [];
  const of = new Map<CNode, OrbitItem>();
  const mk = (cpath: string, name: string, big: boolean, file: boolean): OrbitItem =>
    ({ id: (file ? 'f:' : 'd:') + cpath, cpath, name, big, file, tok: Object.fromEntries(agents.map((a) => [a, 0])), tokT: 0, tokNewT: 0, t: NaN, key: (file ? 'f:' : 'd:') + cpath });
  for (const u of units) { const it = mk(u.node.path, u.name, !!u.big, false); items.push(it); of.set(u.node, it); }
  const holder = (n: CNode) => { for (let k: CNode | undefined = n; k; k = k.parent) { const it = of.get(k); if (it) return it; } return null; };
  const itemOfPath = new Map<string, OrbitItem>();
  for (const f of sc.L.file) {
    let it = holder(f.folder);
    if (!it) { it = mk(f.path, f.path.slice(f.path.lastIndexOf('/') + 1), false, true); items.push(it); }
    itemOfPath.set(f.path, it);
    const a = byPath.get(f.path);
    agents.forEach((s, i) => { it!.tok[s] += f.ed[i]; it!.tokT += f.ed[i]; });
    if (a) {
      const t = ms(a.at); if (Number.isFinite(t) && !(t <= it.t)) it.t = t;
      if (since != null) for (const r of a.lineage) if (ms(r.at) >= since) for (const g of agents) it.tokNewT += r.agents[g] ?? 0;
    }
  }
  for (const it of items) it.tokNewT = Math.min(it.tokNewT, it.tokT);
  return { items, itemOf: (path: string) => itemOfPath.get(path) ?? null };
}
