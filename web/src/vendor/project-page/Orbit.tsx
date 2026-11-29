// SPDX-License-Identifier: GPL-3.0-or-later
//
// The project's Orbit: the project at the centre, its main folders as spheres
// around it, sized by the agents' writes to their files and split by agent,
// the pale outer layer the writes of the last 7 days; nearer the centre,
// written more recently. A sphere clicked chooses its folder (the page shows
// its artifacts), a loose file opens; the centre or empty space chooses
// nothing. What is chosen stays lit.

import { useEffect, useLayoutEffect, useMemo, useRef } from 'react';
import type { ProjectPageData } from './data.ts';
import type { AgentMark } from './host.ts';
import { esc, escapeIsFree, markHtml } from './bits.ts';
import { fmtN, recentSince, serverNow, treeInput, when } from './model.ts';
import type { T } from './strings.ts';
import { orbitItems, type OrbitItem } from './orbit/items.ts';
import { ProjectOrbit } from './orbit/projectOrbit.ts';

const inFolder = (path: string, c: string) => !c || path === c || path.startsWith(c + '/');

export interface OrbitProps {
  data: ProjectPageData;
  agents: string[];
  t: T;
  dark: boolean;
  agentMark: (slug: string) => AgentMark;
  /** The folder chosen now (null: nothing). */
  chosen: string | null;
  onChoose: (folder: string | null) => void;
  openFile: (rel: string) => void;
  reserve?: () => { left: number; top: number };
  layoutKey?: string;
}

export default function Orbit({ data, agents, t, dark, agentMark, chosen, onChoose, openFile, reserve, layoutKey }: OrbitProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const tipRef = useRef<HTMLDivElement>(null);
  const orbitRef = useRef<ProjectOrbit | null>(null);
  const now = serverNow(data);
  const model = useMemo(() => orbitItems(treeInput(data, agents), agents, data.artifacts, recentSince(data)), [data, agents]);
  // What the picture's callbacks read, always the latest (written after each render, read only by them).
  const live = useRef({ model, t, onChoose, openFile, chosen, data, reserve, agentMark });
  useLayoutEffect(() => { live.current = { model, t, onChoose, openFile, chosen, data, reserve, agentMark }; });

  const lit = (c: string | null): Set<OrbitItem> | null => {
    if (c === null) return null;
    const m = live.current.model;
    const out = m.items.filter((b) => (c && inFolder(b.cpath, c)) || (!b.file && inFolder(c, b.cpath)));
    return out.length ? new Set(out) : null;
  };

  useEffect(() => {
    const canvas = canvasRef.current!, stage = canvas.parentElement as HTMLElement;
    const L = () => live.current;
    const motion = typeof matchMedia === 'undefined' || !matchMedia('(prefers-reduced-motion: reduce)').matches;
    const o = new ProjectOrbit({
      root: stage.closest('.cx') ?? document.documentElement, stage, canvas, tip: tipRef.current!, motion, key: data.project.id,
      reserve: () => L().reserve?.() ?? { left: 0, top: 0 },
      onChoose: (p) => {
        if (p && p.file) { L().openFile(p.cpath); return; }
        L().onChoose(p ? p.cpath : null);
      },
      tipHtml: (p) => {
        const { t: tt, data: d, model: m } = L();
        const it = p ?? { cpath: d.project.name, tok: Object.fromEntries(agents.map((s) => [s, m.items.reduce((x, b) => x + (b.tok[s] ?? 0), 0)])),
          tokT: m.items.reduce((x, b) => x + b.tokT, 0), tokNewT: m.items.reduce((x, b) => x + b.tokNewT, 0),
          t: Math.max(...m.items.map((b) => b.t).filter(Number.isFinite)) };
        const who = agents.filter((s) => it.tok[s]);
        let h = `<div class="d">${esc(p ? p.cpath : d.project.name)}</div>`;
        h += `<div class="r"><span>${esc(tt(it.tokT === 1 ? 'orbit.edits.one' : 'orbit.edits.other', { n: fmtN(it.tokT) }))}</span>`
          + `${it.tokNewT ? `<span>${esc(tt('orbit.recent', { n: fmtN(it.tokNewT) }))}</span>` : ''}</div>`;
        if (who.length) h += `<div class="r">${who.map((s) => `<span>${markHtml(L().agentMark(s))}${fmtN(it.tok[s])}</span>`).join('')}</div>`;
        if (Number.isFinite(it.t)) h += `<div class="r mut"><span>${esc(when(new Date(it.t).toISOString(), tt))}</span></div>`;
        return h;
      },
    });
    orbitRef.current = o;
    o.setData(live.current.model.items, agents, now);
    o.chosen = lit(live.current.chosen);
    o.draw(); o.run();
    let gone = false;
    void (document.fonts?.ready ?? Promise.resolve()).then(() => { if (gone) return; o.build(); o.draw(); });
    return () => { gone = true; o.dispose(); orbitRef.current = null; };
  }, [agents.join(','), data.project.id]);   // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => { const o = orbitRef.current; if (!o) return; o.setData(model.items, agents, now); o.setChosen(lit(live.current.chosen)); }, [model]);   // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { orbitRef.current?.setChosen(lit(chosen)); }, [chosen]);
  useEffect(() => { const o = orbitRef.current; if (o) { o.build(); o.draw(); } }, [layoutKey]);
  // Theme: the colours are read again (after the page's variables changed).
  useEffect(() => { const id = requestAnimationFrame(() => orbitRef.current?.recolour()); return () => cancelAnimationFrame(id); }, [dark]);
  // Esc: what is chosen lets go.
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (!escapeIsFree(e) || live.current.chosen === null) return;
      e.preventDefault(); live.current.onChoose(null);
    };
    document.addEventListener('keydown', key);
    return () => document.removeEventListener('keydown', key);
  }, []);

  return (
    <div className="cx-orbit" data-testid="context-orbit">
      <canvas className="cx-disc" ref={canvasRef} role="img" aria-label={t('orbit.label')} data-testid="context-orbit-canvas" />
      <div className="cx-otip" ref={tipRef} />
    </div>
  );
}
