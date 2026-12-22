// SPDX-License-Identifier: GPL-3.0-or-later
//
// The project's tree: Canopy's drawing of the folders as the agents wrote in
// them, seen from about 30° above. It stands still; a drag turns it. Each agent's mark sits
// around the picture, its thin curves into the files it wrote. A folder
// clicked opens it; a file clicked shows a small card whose Open opens the
// file. Out again: a click on empty space, Esc, or the folder line at the
// picture's foot. Under the trunk the four memory files are its roots
// (canopy/roots.ts), each opening its file. The leaves are the artifacts
// inside the project folder: a file an agent wrote in its agent's colour
// (first written in the last 7 days, a fine outline); a file the folder holds
// that no agent is recorded writing a smaller, quiet stone leaf, the ground
// the agents' work grows among. With `intro` the tree grows in once, in the order the
// project wrote its files (not under reduced motion). With `saveImage` a
// quiet icon saves the picture (wide or square; file names never appear).

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { ProjectPageData } from './data.ts';
import type { AgentMark } from './host.ts';
import { fmtN, rootsInput, serverNow, sinceDay, treeInput } from './model.ts';
import { esc, escapeIsFree, markHtml } from './bits.ts';
import type { Key, Locale, T } from './strings.ts';
import { treeAgents } from './canopy/agents.ts';
import type { Words } from './canopy/render.ts';
import { Canopy, type Counts } from './canopy/view.ts';

/** Seen from about 30° above, so the whole crown shows. */
const PITCH = 0.52;
/** A small project grows most of the way toward filling the picture (not a few dots in an empty page). */
const FILL = 0.85;

export interface TreeProps {
  data: ProjectPageData;
  /** The agents drawn, in slot order. */
  agents: string[];
  t: T;
  locale: Locale;
  dark: boolean;
  agentName: (slug: string) => string;
  agentMark: (slug: string) => AgentMark;
  openFile: (rel: string) => void;
  /** Asked once, when the picture is first built: grow in, with each file's place in the story (0..1), or not. */
  intro?: () => ((rel: string) => number) | undefined;
  /** The growth was used: the picture really drew (a mount the dev StrictMode discards does not count). */
  onGrown?: () => void;
  /** The corner the page's figures hold, in the picture's pixels. */
  reserve?: () => { left: number; top: number };
  /** Changes when that corner changes: the picture is framed again. */
  layoutKey?: string;
  saveImage?: { icon: string; name: string };
}

const MEM_WORD: Record<string, Key> = { goals: 'mem.goals', state: 'mem.state', decisions: 'mem.decisions', lessons: 'mem.lessons' };

export default function Tree({ data, agents, t, locale, dark, agentName, agentMark, openFile, intro, onGrown, reserve, layoutKey, saveImage }: TreeProps) {
  const rootRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const tipRef = useRef<HTMLDivElement>(null);
  const pinRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const viewRef = useRef<Canopy | null>(null);
  // the files as its crown, the memory files as its roots
  const tree = useMemo(() => ({ ...treeInput(data, agents), roots: rootsInput(data, agents) }), [data, agents]);
  // What the picture's callbacks read, always the latest (written after each render, read only by them).
  const live = useRef({ data, t, locale, openFile, tree, intro, onGrown, reserve, dark, agentName, agentMark });
  useLayoutEffect(() => { live.current = { data, t, locale, openFile, tree, intro, onGrown, reserve, dark, agentName, agentMark }; });
  // The folder open now (null: the whole project), for the way back out.
  const [folder, setFolder] = useState<string | null>(null);
  // The growth plays once per mount, never again when the picture is rebuilt.
  const grown = useRef(false);
  const key = agents.join(',');
  const words = useMemo<Words>(() => ({
    files: (n) => live.current.t(n === 1 ? 'tree.files.one' : 'tree.files.other', { n: fmtN(n) }),
    story: () => '',
    root: (key, n) => [live.current.t(MEM_WORD[key] ?? 'mem.goals'), n ? fmtN(n) : ''],
  }), []);

  useEffect(() => {
    const motion = typeof matchMedia === 'undefined' || !matchMedia('(prefers-reduced-motion: reduce)').matches;
    const L = () => live.current;
    const first = grown.current ? undefined : L().intro?.();
    const html = (s: string) => markHtml(L().agentMark(s));
    // the agents as the tree draws them; a mark (an image) that loads after the first draw redraws it
    const AG = treeAgents(agents, (s) => L().agentMark(s).src || undefined, () => viewRef.current?.kick(), (s) => L().agentName(s));
    const v = new Canopy({
      root: rootRef.current!, canvas: canvasRef.current!, tip: tipRef.current!, pin: pinRef.current, list: listRef.current,
      kind: 'project', agents: AG, words, motion, openLabel: L().t('tree.open'), markHtml: html, pitch: PITCH, fill: FILL,
      intro: first, reserve: () => L().reserve?.() ?? { left: 0, top: 0 }, dark: () => L().dark,
      topRight: saveImage ? 104 : 66, brand: saveImage,
      onOpenFile: (rel) => L().openFile(rel),
      // a root opens its memory file, as the file's word on the line did
      onOpenRoot: (key) => { const f = L().data.memory.files.find((x) => x.key === key); if (f) L().openFile(f.path); },
      onChoose: (c) => setFolder(!c ? null : c.kind === 'folder' ? c.path : c.path.includes('/') ? c.path.slice(0, c.path.lastIndexOf('/')) : null),
      fileInfo: (path) => {
        const a = L().data.artifacts.find((x) => x.rel === path);
        return a ? { name: a.name, ed: a.agents, rows: [] } : null;
      },
      markTip: (a) => {
        const slug = AG[a]?.slug ?? '';
        const n = L().data.by_agent[slug]?.sessions ?? 0;
        return `<div class="n">${esc(L().agentName(slug))}</div><div class="r"><span>${esc(L().t(n === 1 ? 'tree.sessions.one' : 'tree.sessions.other', { n: fmtN(n) }))}</span></div>`;
      },
      counts: (_lv, f): Counts => {
        const d = L().data;
        if (f) return { conv: AG.map(() => 0), files: f.leaves, learn: null, since: NaN, folder: true };
        // the files agents made (the saved picture's figure, as 产出 N), not the folder's own
        return { conv: AG.map((g) => d.by_agent[g.slug]?.sessions ?? 0), files: L().tree.files.filter((f) => f.ed.some((e) => e > 0)).length, learn: d.learnings, since: L().tree.born, folder: false };
      },
      posterWords: {
        sessions: L().t('sessions.other'), files: L().t('tree.files.word'), learnings: L().t('learnings.other'),
        since: (x) => L().t('since', { date: sinceDay(x, serverNow(L().data), L().locale) }),
      },
    });
    viewRef.current = v;
    v.setData([live.current.tree]);
    v.resize();
    let gone = false;
    void (document.fonts?.ready ?? Promise.resolve()).then(() => {
      if (gone) return;
      // Used up once a picture really drew (a mount the dev StrictMode discards does not count).
      if (first && !grown.current) L().onGrown?.();
      grown.current = true;
      v.draw();
      canvasRef.current?.classList.remove('fade');
    });
    return () => { gone = true; v.dispose(); viewRef.current = null; };
  }, [key, words]);   // eslint-disable-line react-hooks/exhaustive-deps

  // New data: the same tree, with what was added.
  useEffect(() => {
    const v = viewRef.current;
    if (v && v.input[0] !== tree) v.setData([tree]);
  }, [tree]);

  // The figures' corner changed: frame the picture again.
  useEffect(() => { viewRef.current?.resize(); }, [layoutKey]);

  // Theme or language changed: redraw (the canvas reads the theme through `dark`).
  useEffect(() => { const v = viewRef.current; if (v) { v.fillCard(); v.renderList(); v.kick(); } }, [dark, t]);

  // Save image: the sheet, its two previews, and the file.
  const [sheet, setSheet] = useState(false);
  const [names, setNames] = useState(true);
  const [previews, setPreviews] = useState<{ wide: string; square: string } | null>(null);
  const sheetRef = useRef<HTMLDivElement>(null);
  const saveRef = useRef<HTMLButtonElement>(null);
  const refresh = (nm = names) => {
    const v = viewRef.current; if (!v) return;
    setPreviews({ wide: v.poster('wide', nm, 0.5).toDataURL('image/png'), square: v.poster('square', nm, 0.5).toDataURL('image/png') });
    v.draw();
  };
  const save = (fmt: 'wide' | 'square') => {
    const v = viewRef.current; if (!v) return;
    const cv = v.poster(fmt, names, 2); v.draw();
    const kind = v.LV.kind === 'folder' ? 'folder' : 'project';
    cv.toBlob((b) => {
      if (!b) return;
      const a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = `orbital-${kind}-${fmt}.png`;
      document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 4000);
    }, 'image/png');
  };
  useEffect(() => {
    if (!sheet) return;
    const away = (e: MouseEvent) => { if (!sheetRef.current?.contains(e.target as Node) && !saveRef.current?.contains(e.target as Node)) setSheet(false); };
    document.addEventListener('click', away);
    return () => document.removeEventListener('click', away);
  }, [sheet]);

  // Esc: the Save sheet first, then a level up (the chosen file, then the folder).
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if (!escapeIsFree(e)) return;
      if (sheet) { setSheet(false); e.preventDefault(); return; }
      if (viewRef.current?.up()) e.preventDefault();
    };
    document.addEventListener('keydown', k);
    return () => document.removeEventListener('keydown', k);
  }, [sheet]);

  const dl = <svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M8 2.5v7.5" /><path d="M4.9 7.1 8 10.2l3.1-3.1" /><path d="M3 12.9h10" /></svg>;
  return (
    <div className="cx-tree cnp" ref={rootRef} data-testid="context-tree">
      <canvas className="cnp-c fade" ref={canvasRef} role="img" aria-label={t('tree.label')} data-testid="context-tree-canvas" />
      <div className="cnp-tip" ref={tipRef} />
      <div className="cnp-pin" ref={pinRef} data-show="false" role="dialog" />
      <div className="cnp-list" ref={listRef} data-show="false" />
      {folder && (
        <button type="button" className="cx-crumb" data-testid="context-tree-up" title={folder} onClick={() => viewRef.current?.up()}>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="m15 18-6-6 6-6" /></svg>
          <span>{folder}</span>
        </button>
      )}
      {saveImage && (
        <>
          <button type="button" className="cnp-save" ref={saveRef} aria-haspopup="dialog" aria-expanded={sheet} aria-label={t('save')} title={t('save')}
            data-testid="tree-save" onClick={() => { const o = !sheet; setSheet(o); if (o) refresh(); }}>
            <svg width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M8 2.5v7.5" /><path d="M4.9 7.1 8 10.2l3.1-3.1" /><path d="M3 12.9h10" /></svg>
          </button>
          <div className="cnp-sheet" ref={sheetRef} role="dialog" aria-label={t('save')} data-open={sheet} data-testid="tree-sheet">
            <div className="cards">
              <button type="button" className="card" aria-label={t('save.wide')} data-testid="save-wide" onClick={() => save('wide')}>
                {previews && <img alt="" src={previews.wide} />}<span className="dl">{dl}</span></button>
              <button type="button" className="card" aria-label={t('save.square')} data-testid="save-square" onClick={() => save('square')}>
                {previews && <img alt="" src={previews.square} />}<span className="dl">{dl}</span></button>
            </div>
            <label className="names"><span>{t('save.names')}</span>
              <input type="checkbox" checked={names} data-testid="save-names" onChange={(e) => { setNames(e.target.checked); refresh(e.target.checked); }} /><i className="switch" /></label>
          </div>
        </>
      )}
    </div>
  );
}
