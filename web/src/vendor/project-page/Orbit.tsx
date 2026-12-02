// SPDX-License-Identifier: GPL-3.0-or-later
//
// The project's Orbit: the project as a galaxy (orbit/). Every file in the
// project folder is a star; the files of one main folder are a swarm with a
// dense heart and a long thin tail, its subfolders soft clumps; distance from
// the core = how recently the folder was written; the memory entries are the
// core; each recorded agent edit is a faint grain by its file and each session
// a faint point by the files it wrote. Nothing else is drawn: dense places
// glow because the points' own halos add up.
//
// A click chooses a folder (the page's artifact list filters to it), opens a
// file of the chosen folder or a loose one, opens a memory file or a session,
// or keeps an agent's work lit; empty sky or Esc lets the choice go. A drag
// tilts and turns the disc; a double-click glides it back.

import { useEffect, useLayoutEffect, useRef } from 'react';
import type { ProjectPageData } from './data.ts';
import type { AgentMark } from './host.ts';
import type { T } from './strings.ts';
import { Galaxy } from './orbit/galaxy.ts';
import type { Open } from './orbit/choice.ts';

export interface OrbitProps {
  /** the page's whole answer: the folder's own files are stars too */
  data: ProjectPageData;
  agents: string[];
  t: T;
  dark: boolean;
  agentMark: (slug: string) => AgentMark;
  agentName?: (slug: string) => string;
  /** The folder chosen now (null: nothing). */
  chosen: string | null;
  /** `own`: only the folder's own files are the swarm (a folder the Tree opens into its parts) */
  onChoose: (folder: string | null, own?: boolean) => void;
  openFile: (rel: string) => void;
  /** open one of the project's sessions; absent: a session point is only pointed at */
  openSession?: (id: string) => void;
  reserve?: () => { left: number; top: number };
  layoutKey?: string;
  /** true while the host shows something over the page */
  covered?: () => boolean;
}

export default function Orbit(props: OrbitProps) {
  const { data, agents, t, dark, chosen, layoutKey } = props;
  const haloRef = useRef<HTMLCanvasElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const tipRef = useRef<HTMLDivElement>(null);
  const gRef = useRef<Galaxy | null>(null);
  // What the picture's callbacks read, always the latest (written after each render, read only by them).
  const live = useRef(props);
  useLayoutEffect(() => { live.current = props; });

  useEffect(() => {
    const canvas = canvasRef.current!, stage = canvas.parentElement as HTMLElement, L = () => live.current;
    const motion = typeof matchMedia === 'undefined' || !matchMedia('(prefers-reduced-motion: reduce)').matches;
    const open = (o: Open) => {
      if (o.kind === 'session') L().openSession?.(o.id);
      else L().openFile(o.path);
    };
    const g = new Galaxy({
      root: stage.closest('.cx') ?? document.documentElement, stage, halo: haloRef.current!, canvas, tip: tipRef.current!, motion,
      reserve: () => L().reserve?.() ?? { left: 0, top: 0 },
      covered: () => !!L().covered?.(),
      // what the page's sheet covers of the picture's foot while it is up (a folder chosen here raises it): its own
      // height, as laid out (it rises from the stage's foot; its opening slide does not count)
      cover: () => stage.closest('.cx-hero')?.querySelector<HTMLElement>('.cx-sheet[data-open="true"]')?.offsetHeight ?? 0,
      mark: (s) => L().agentMark(s),
      name: (s) => L().agentName?.(s) ?? s,
      canOpenSession: () => !!L().openSession,
      onChoose: (c) => L().onChoose(c ? c.path : null, c ? c.own : undefined),
      onOpen: open,
    }, L().t, L().dark);
    gRef.current = g;
    g.setChosen(L().chosen);
    g.setData(L().data, L().agents);
    let gone = false;
    void (document.fonts?.ready ?? Promise.resolve()).then(() => { if (!gone) g.refont(); });
    return () => { gone = true; g.dispose(); gRef.current = null; };
  }, [data.project.id]);   // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => { gRef.current?.setData(data, agents); }, [data, agents]);
  // The choice the page holds; and a frame after it, once the sheet it raised (or lowered) is in the page.
  useEffect(() => { gRef.current?.setChosen(chosen); gRef.current?.wake(); }, [chosen]);
  useEffect(() => { gRef.current?.relayout(); }, [layoutKey]);
  useEffect(() => { gRef.current?.setWords(t); }, [t]);
  // Theme: the colours are read again once the page's variables have changed.
  useEffect(() => { const id = requestAnimationFrame(() => gRef.current?.setDark(dark)); return () => cancelAnimationFrame(id); }, [dark]);

  return (
    <div className="cx-orbit" data-testid="context-orbit">
      <canvas className="cx-halo" ref={haloRef} aria-hidden="true" />
      <canvas className="cx-disc" ref={canvasRef} role="img" data-testid="context-orbit-canvas" />
      <div className="cx-otip" ref={tipRef} />
    </div>
  );
}
