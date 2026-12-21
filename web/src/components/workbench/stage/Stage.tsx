// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The Workbench's stage (2026-12-17, the approved prototype's r6 layout): a
 * panel on the "Quiet grid" with three labels over three equal thirds —
 * 来源 / 自动分配 / 项目 — the connected sources on the left (automations as
 * one tile), the router at the centre with today's count under it, the
 * projects the arrivals landed in on the right (the mirror of a source tile;
 * past the cap the rest fold into "+N"). Thin threads run from each source
 * through the router to the projects it fed, a little heavier for busier
 * routes; a few points drift along them (none under reduced motion, paused
 * while the tab is hidden).
 *
 * Layout is CSS (stage.css). This component measures the boxes CSS made and
 * draws the threads, the ground and the points over them; it positions
 * nothing. Hover and pin state belong to the page (the list dims with it).
 */

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Clock, Folder, Sparkles } from 'lucide-react';
import { useT } from '../../../i18n/useT';
import SourceMark from '../../sources/SourceMark';
import { NeedMark } from '../../SessionStatusGlyph';
import {
  AUTOMATION_KEY, SOURCE_MORE_KEY, filterKey, itemsFor, routeKey, tileOf,
  type ArrivalItem, type ProjectTile, type StageFilter, type StageModel,
} from './arrivalsModel';
import { THREAD_INSET, leftPath, rightPath, strokeFor, type Pt } from './geometry';
import './stage.css';

export interface GhostSource { type: string; name: string }
export interface GhostProject { id: string; name: string; scratch?: boolean }

export interface StageProps {
  model: StageModel;
  /** Shown with no source tile: the catalog's connectable sources. */
  ghostSources: GhostSource[];
  /** Shown while nothing arrived: some of the user's projects. */
  ghostProjects: GhostProject[];
  projectLabel: (projectId: string) => { name: string; none: boolean };
  /** The filter in force (hover, else the pinned one). */
  active: StageFilter | null;
  pinned: StageFilter | null;
  /** A list row under the pointer: its path lights. */
  rowHover: ArrivalItem | null;
  onHover: (f: StageFilter | null) => void;
  onPin: (f: StageFilter) => void;
  onConnect: (type: string) => void;
  /** A source tile clicked: that source's details. */
  onOpenSource: (sourceId: string) => void;
  /** The folded sources under the column clicked: the sources list. */
  onOpenSourceList: () => void;
  /** The "N new sources" link clicked: the sources list, the new ones first. */
  onOpenNewSources: () => void;
}

interface Drawn {
  w: number;
  h: number;
  c: Pt;
  r: number;
  /** Where threads start (past the source tiles) and end (before the projects). */
  lp: number;
  rp: number;
  base: Array<{ key: string; d: string; sw: number; empty?: boolean }>;
  routes: Array<{ key: string; d: string; sw: number; n: number }>;
  ghost: string[];
}

const box = (el: Element, root: DOMRect) => {
  const a = el.getBoundingClientRect();
  return { l: a.left - root.left, r: a.right - root.left, t: a.top - root.top, b: a.bottom - root.top, cy: a.top - root.top + a.height / 2, cx: a.left - root.left + a.width / 2, w: a.width };
};

const reducedMotion = () => typeof window !== 'undefined' && !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
const isDark = () => document.documentElement.dataset.theme === 'dark';

/** The ground: a dot grid and fine rings centred on the router, quieter
 *  where the words are. */
function paintSky(cv: HTMLCanvasElement, w: number, h: number, c: Pt, quiet: Array<{ l: number; r: number; t: number; b: number }>) {
  const dpr = Math.min(3, window.devicePixelRatio || 1);
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  cv.style.width = `${w}px`; cv.style.height = `${h}px`;
  const g = cv.getContext('2d');
  if (!g) return;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const dark = isDark();
  const ink = dark ? '226,232,244' : '24,28,36';
  const step = 22;
  const ox = c.x % step;
  const oy = c.y % step;
  const R = w * 0.6;
  const near = (x: number, y: number) => quiet.some((q) => x > q.l - 10 && x < q.r + 10 && y > q.t - 8 && y < q.b + 8);
  for (let y = oy; y < h; y += step) {
    for (let x = ox; x < w; x += step) {
      const d = Math.hypot(x - c.x, y - c.y);
      if (d < 40) continue;
      const fall = 1 - Math.min(1, d / R);
      let a = (dark ? 0.15 : 0.17) * (0.22 + 0.78 * fall * fall);
      if (near(x, y)) a *= 0.45;
      g.fillStyle = `rgba(${ink},${a.toFixed(3)})`;
      g.beginPath(); g.arc(x, y, dark ? 0.75 : 0.8, 0, Math.PI * 2); g.fill();
    }
  }
  g.lineWidth = 0.75;
  let rr = 54;
  let i = 0;
  while (rr < w * 0.62) {
    const a = (dark ? 0.085 : 0.075) * (1 - i * 0.11);
    g.strokeStyle = `rgba(${ink},${Math.max(0.02, a).toFixed(3)})`;
    g.setLineDash(i === 1 ? [2, 4] : []);
    g.beginPath(); g.arc(c.x, c.y, rr, 0, Math.PI * 2); g.stroke();
    rr = Math.round(rr * 1.52 + 8); i += 1;
  }
  g.setLineDash([]);
}

function makeSprite(rgb: string, core: number, halo: number, haloA: number) {
  const s = Math.ceil((halo + 1) * 2);
  const dpr = Math.min(3, window.devicePixelRatio || 1);
  const cv = document.createElement('canvas');
  cv.width = cv.height = Math.round(s * dpr);
  const g = cv.getContext('2d');
  if (g) {
    g.scale(dpr, dpr);
    const c = s / 2;
    const hg = g.createRadialGradient(c, c, 0, c, c, halo);
    hg.addColorStop(0, `rgba(${rgb},${haloA})`); hg.addColorStop(1, `rgba(${rgb},0)`);
    g.fillStyle = hg; g.fillRect(0, 0, s, s);
    g.fillStyle = `rgba(${rgb},1)`; g.beginPath(); g.arc(c, c, core, 0, Math.PI * 2); g.fill();
  }
  return { cv, s };
}

function ProjectMark({ text }: { text?: string }) {
  return (
    <span className="src-mk is-neutral">
      {text ?? <Folder size={16} strokeWidth={1.7} aria-hidden="true" />}
    </span>
  );
}

export default function Stage({
  model, ghostSources, ghostProjects, projectLabel, active, pinned, rowHover, onHover, onPin, onConnect,
  onOpenSource, onOpenSourceList, onOpenNewSources,
}: StageProps) {
  const t = useT();
  const stageRef = useRef<HTMLDivElement>(null);
  const skyRef = useRef<HTMLCanvasElement>(null);
  const partRef = useRef<HTMLCanvasElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const [drawn, setDrawn] = useState<Drawn | null>(null);
  const [themeTick, setThemeTick] = useState(0);

  const zero = model.zero;
  const ghost = model.ghost;
  const ghostSrc = zero ? ghostSources : [];
  const ghostPj = ghost ? ghostProjects.slice(0, Math.max(1, Math.min(4, zero ? ghostSrc.length : model.srcRows))) : [];
  // The line under the column: the folded sources, then the new ones.
  const hasFoot = !zero && !!(model.sourceMore || model.newSources);

  // The theme flips the ground's ink: repaint.
  useEffect(() => {
    const mo = new MutationObserver(() => setThemeTick((n) => n + 1));
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => mo.disconnect();
  }, []);

  const measure = useCallback(() => {
    const f = stageRef.current;
    if (!f) return;
    const root = f.getBoundingClientRect();
    const w = f.clientWidth;
    const router = f.querySelector('.st-router');
    const srcCell = f.querySelector('.st-cell.src');
    const pjCell = f.querySelector('.st-cell.pj');
    if (!router || !srcCell || !pjCell) return;
    // The line under the tiles hangs below the stack, out of flow (so the
    // tiles stay centred on the router); every cell keeps room for it at the
    // bottom, its own height plus one tile gap (it may wrap in a narrow column).
    const foot = f.querySelector<HTMLElement>('.st-stack:not(.is-bare) > .st-foot');
    const gap = parseFloat(getComputedStyle(f).getPropertyValue('--tile-gap')) || 0;
    const reserve = foot ? `${Math.ceil(foot.offsetHeight + gap)}px` : '0px';
    if (f.style.getPropertyValue('--st-foot') !== reserve) f.style.setProperty('--st-foot', reserve);
    const h = f.clientHeight;
    const rb = box(router, root);
    const c = { x: rb.cx, y: rb.cy };
    const r = rb.w / 2 + 2;
    const sb = box(srcCell, root);
    const padR = parseFloat(getComputedStyle(srcCell).paddingRight) || 0;
    const Lp = sb.r - padR + THREAD_INSET;
    const pb = box(pjCell, root);
    const Rp = pb.l + (parseFloat(getComputedStyle(pjCell).paddingLeft) || 0) - THREAD_INSET;
    const next: Drawn = { w, h, c, r, lp: Lp, rp: Rp, base: [], routes: [], ghost: [] };
    if (ghost) {
      for (const el of f.querySelectorAll('.st-cell.src .st-tile')) next.ghost.push(leftPath(Lp, box(el, root).cy, c, r - 4));
      for (const el of f.querySelectorAll('.st-cell.pj .st-tile')) {
        const b = box(el, root);
        next.ghost.push(rightPath(b.l - THREAD_INSET, b.cy, c, r - 4));
      }
    } else {
      const srcY = new Map<string, number>();
      for (const el of f.querySelectorAll<HTMLElement>('.st-cell.src .st-tile[data-src]')) {
        const key = el.dataset.src!;
        const y = box(el, root).cy;
        srcY.set(key, y);
        const n = model.sources.find((s) => s.key === key)?.n ?? 0;
        next.base.push({ key: `s:${key}`, d: leftPath(Lp, y, c, r), sw: strokeFor(n), empty: n === 0 });
      }
      const pj = new Map<string, { y: number; x: number }>();
      for (const el of f.querySelectorAll<HTMLElement>('.st-cell.pj .st-tile[data-pk]')) {
        const key = el.dataset.pk!;
        const b = box(el, root);
        pj.set(key, { y: b.cy, x: b.l - THREAD_INSET });
        const n = key === 'more' ? model.more?.n ?? 0 : model.projects.find((p) => p.projectId === key)?.n ?? 0;
        next.base.push({ key: `p:${key}`, d: rightPath(b.l - THREAD_INSET, b.cy, c, r), sw: strokeFor(n) });
      }
      for (const route of model.routes) {
        const tile = tileOf(route.projectId, model);
        const end = tile ? pj.get(tile) : undefined;
        if (!end) continue;
        const y0 = route.srcKey ? srcY.get(route.srcKey) : undefined;
        const d = `${y0 !== undefined ? `${leftPath(Lp, y0, c, r)} ` : ''}${rightPath(end.x, end.y, c, r)}`;
        next.routes.push({ key: route.key, d, sw: Math.round((strokeFor(route.n) + 0.5) * 100) / 100, n: route.n });
      }
    }
    setDrawn(next);
    const sky = skyRef.current;
    if (sky) {
      const quiet = [...f.querySelectorAll('.st-stack, .st-foot, .st-lbl, .st-today')].map((el) => box(el, root));
      paintSky(sky, w, h, c, quiet);
    }
  }, [model, ghost]);

  // Measure after every layout change: the model, the size, the theme.
  useLayoutEffect(() => { measure(); }, [measure, themeTick, ghostSources.length, ghostProjects.length]);
  useEffect(() => {
    const f = stageRef.current;
    if (!f || typeof ResizeObserver === 'undefined') return;
    let w0 = f.clientWidth;
    let h0 = f.clientHeight;
    const foot = f.querySelector<HTMLElement>('.st-foot');
    let fh0 = foot?.offsetHeight ?? 0;
    const ro = new ResizeObserver(() => {
      const fh = foot?.offsetHeight ?? 0;
      if (f.clientWidth !== w0 || f.clientHeight !== h0 || fh !== fh0) {
        w0 = f.clientWidth; h0 = f.clientHeight; fh0 = fh;
        measure();
      }
    });
    ro.observe(f);
    if (foot) ro.observe(foot);
    return () => ro.disconnect();
  }, [measure, hasFoot]);

  // The points drifting along the routes, towards the projects.
  const hotPathsRef = useRef<Set<string>>(new Set());
  const hoverRef = useRef(false);
  useEffect(() => {
    const cv = partRef.current;
    const svg = svgRef.current;
    if (!cv || !svg || !drawn || reducedMotion()) return;
    const dpr = Math.min(3, window.devicePixelRatio || 1);
    cv.width = Math.round(drawn.w * dpr); cv.height = Math.round(drawn.h * dpr);
    cv.style.width = `${drawn.w}px`; cv.style.height = `${drawn.h}px`;
    const g = cv.getContext('2d');
    if (!g) return;
    const dark = isDark();
    const sprite = makeSprite(dark ? '176,202,255' : '47,111,240', dark ? 1.05 : 1.0, dark ? 5 : 3.5, dark ? 0.32 : 0.16);
    const alpha = dark ? 0.9 : 0.6;
    let seed = 7;
    const rnd = () => {
      seed = (seed + 0x6D2B79F5) | 0;
      let x = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x;
      return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
    };
    const points: Array<{ p: SVGPathElement; key: string; L: number; ph: number; v: number }> = [];
    for (const p of svg.querySelectorAll<SVGPathElement>('.st-path')) {
      const L = typeof p.getTotalLength === 'function' ? p.getTotalLength() : 0;
      if (!L) continue;
      const n = 1 + (Number(p.dataset.n) >= 3 ? 1 : 0);
      for (let i = 0; i < n; i += 1) points.push({ p, key: p.dataset.key ?? '', L, ph: (rnd() + i / n) % 1, v: 30 + rnd() * 10 });
    }
    if (!points.length) {
      g.clearRect(0, 0, cv.width, cv.height);
      return;
    }
    let raf = 0;
    const frame = (now: number) => {
      raf = 0;
      if (document.hidden) return;
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, drawn.w, drawn.h);
      const sec = now / 1000;
      for (const q of points) {
        const u = (sec * q.v / q.L + q.ph) % 1;
        let a = Math.pow(Math.sin(Math.PI * u), 0.9) * alpha;
        if (hoverRef.current && !hotPathsRef.current.has(q.key)) a *= 0.15;
        if (a < 0.02) continue;
        const pt = q.p.getPointAtLength(u * q.L);
        g.globalAlpha = a;
        g.drawImage(sprite.cv, pt.x - sprite.s / 2, pt.y - sprite.s / 2, sprite.s, sprite.s);
      }
      g.globalAlpha = 1;
      raf = requestAnimationFrame(frame);
    };
    const onVis = () => {
      if (document.hidden) { cancelAnimationFrame(raf); raf = 0; } else if (!raf) raf = requestAnimationFrame(frame);
    };
    document.addEventListener('visibilitychange', onVis);
    if (!document.hidden) raf = requestAnimationFrame(frame);
    return () => {
      cancelAnimationFrame(raf);
      document.removeEventListener('visibilitychange', onVis);
    };
  }, [drawn, themeTick]);

  // What lights: the hovered row's path and nodes, or every row the filter keeps.
  const hot = useMemo(() => {
    const nodes = new Set<string>();
    const paths = new Set<string>();
    const add = (i: ArrivalItem, withNeed: boolean) => {
      nodes.add('router');
      if (i.srcTile) nodes.add(`src:${i.srcTile}`);
      if (i.folded) nodes.add(`src:${SOURCE_MORE_KEY}`);
      const tile = tileOf(i.row.project_id, model);
      if (tile) nodes.add(`proj:${tile}`);
      if (withNeed && i.dot === 'need' && tile) nodes.add(`need:${tile}`);
      paths.add(routeKey(i));
    };
    if (rowHover) add(rowHover, true);
    else if (active) {
      const keep = itemsFor(active, model);
      for (const i of model.items) if (keep.has(i.key)) add(i, active.kind === 'need');
      if (active.kind === 'src') nodes.add(`src:${active.key}`);
      if (active.kind === 'srcMore') nodes.add(`src:${SOURCE_MORE_KEY}`);
      if (active.kind === 'proj') nodes.add(`proj:${active.projectId}`);
      if (active.kind === 'need') { nodes.add(`need:${active.projectId}`); nodes.add(`proj:${active.projectId}`); }
      if (active.kind === 'more') nodes.add('proj:more');
    }
    return { on: !!(rowHover || active), nodes, paths };
  }, [rowHover, active, model]);
  hotPathsRef.current = hot.paths;
  hoverRef.current = hot.on;

  const pinKey = pinned ? filterKey(pinned) : null;
  const nodeCls = (id: string, pinId?: string) => [
    hot.on && hot.nodes.has(id) ? 'hot' : '',
    hot.on && !hot.nodes.has(id) ? 'dim' : '',
    pinId && pinKey === pinId ? 'pinned' : '',
  ].filter(Boolean).join(' ');

  const bind = (f: StageFilter) => ({
    onMouseEnter: () => onHover(f),
    onMouseLeave: () => onHover(null),
    onClick: (e: React.MouseEvent) => { e.stopPropagation(); onPin(f); },
  });

  function projectTile(p: ProjectTile) {
    const label = projectLabel(p.projectId);
    const f: StageFilter = { kind: 'proj', projectId: p.projectId };
    const nf: StageFilter = { kind: 'need', projectId: p.projectId };
    return (
      <div
        key={p.projectId}
        role="button"
        tabIndex={0}
        className={`st-tile is-pj${label.none ? ' none' : ''} ${nodeCls(`proj:${p.projectId}`, filterKey(f))}`}
        data-pk={p.projectId}
        data-testid={`wb-stage-project-${p.projectId}`}
        title={label.name}
        {...bind(f)}
        onKeyDown={(e) => { if (e.key === 'Enter') onPin(f); }}
      >
        <span className="meta">
          <span className="ct">{p.n}</span>
          {p.need > 0 && (
            <span
              className={`st-q ${nodeCls(`need:${p.projectId}`, filterKey(nf))}`}
              title={t('workbench.stage.needsYou')}
              data-testid={`wb-stage-need-${p.projectId}`}
              onMouseEnter={(e) => { e.stopPropagation(); onHover(nf); }}
              onMouseLeave={(e) => { e.stopPropagation(); onHover(f); }}
              onClick={(e) => { e.stopPropagation(); onPin(nf); }}
            >
              <span className="mk"><NeedMark size={14} /></span>{p.need}
            </span>
          )}
          {p.need === 0 && p.work > 0 && <span className="session-spin" role="img" aria-label={t('sidebar.session.state.running')} />}
        </span>
        <span className="nm">{label.name}</span>
        <ProjectMark />
      </div>
    );
  }

  // The line under the column: not a tile, no thread. The folded sources (a
  // few marks and "+N": hover filters the list to their rows, a click opens
  // the sources list), then the sources waiting to be switched on.
  const more = model.sourceMore;
  const fresh = model.newSources;
  const foot = (
    <div className="st-foot" data-testid="wb-stage-foot">
      {more && (
        <button
          type="button"
          className={`st-foot-more ${nodeCls(`src:${SOURCE_MORE_KEY}`)}`}
          data-testid="wb-stage-sources-more"
          title={more.sources.map((s) => s.name).join(' · ')}
          aria-label={t('workbench.stage.otherSources', { names: more.sources.map((s) => s.name).join(', ') })}
          onMouseEnter={() => onHover({ kind: 'srcMore' })}
          onMouseLeave={() => onHover(null)}
          onClick={(e) => { e.stopPropagation(); onOpenSourceList(); }}
        >
          <span className="mks" aria-hidden="true">
            {more.sources.slice(0, 3).map((s) => <SourceMark key={s.key} type={s.type ?? ''} size="sm" />)}
          </span>
          <span className="n">+{more.sources.length}</span>
        </button>
      )}
      {fresh && (
        <button
          type="button"
          className={`st-foot-new${hot.on ? ' dim' : ''}`}
          data-testid="wb-stage-new-sources"
          title={fresh.sources.map((s) => s.name).join(' · ')}
          onClick={(e) => { e.stopPropagation(); onOpenNewSources(); }}
        >
          <span className="session-unread-dot" aria-hidden="true" />
          {t(fresh.sources.length === 1 ? 'workbench.stage.newSources.one' : 'workbench.stage.newSources.other', { n: fresh.sources.length })}
        </button>
      )}
    </div>
  );

  const automation = (
    <span className="src-mk is-neutral"><Clock size={17} strokeWidth={1.5} aria-hidden="true" /></span>
  );

  return (
    <div
      ref={stageRef}
      className={`wb-stage${hot.on ? ' is-hover' : ''}${ghost ? ' is-ghost' : ''}${zero ? ' is-zero' : ''}`}
      data-testid="wb-stage"
    >
      <canvas className="st-sky" ref={skyRef} aria-hidden="true" />
      <div className="st-glow" style={drawn ? { left: drawn.c.x, top: drawn.c.y } : { left: '50%', top: '50%' }} aria-hidden="true" />
      <svg className="st-svg" ref={svgRef} aria-hidden="true">
        {drawn && (
          <defs>
            {(['wbs-thg', 'wbs-thgh'] as const).map((id) => {
              const Lp = drawn.lp;
              const Rp = drawn.rp;
              const span = Rp - Lp || 1;
              const o1 = ((drawn.c.x - drawn.r - 8 - Lp) / span).toFixed(3);
              const o2 = ((drawn.c.x + drawn.r + 8 - Lp) / span).toFixed(3);
              const a = id === 'wbs-thg' ? '--th-ink' : '--th-hot-ink';
              const b = id === 'wbs-thg' ? '--th-acc' : '--th-hot-acc';
              return (
                <linearGradient key={id} id={id} gradientUnits="userSpaceOnUse" x1={Lp} y1="0" x2={Rp} y2="0">
                  <stop offset="0" style={{ stopColor: `var(${a})` }} />
                  <stop offset={o1} style={{ stopColor: `var(${b})` }} />
                  <stop offset={o2} style={{ stopColor: `var(${b})` }} />
                  <stop offset="1" style={{ stopColor: `var(${a})` }} />
                </linearGradient>
              );
            })}
          </defs>
        )}
        {drawn?.ghost.map((d, i) => <path key={`g${i}`} className="st-ghostline" d={d} />)}
        {drawn?.base.map((b) => (
          <path key={b.key} className={`st-base${b.empty ? ' empty' : ''}`} d={b.d} style={{ strokeWidth: b.sw }} />
        ))}
        {drawn?.routes.map((r) => (
          <path
            key={r.key}
            className={`st-path${hot.paths.has(r.key) ? ' hot' : ''}`}
            data-key={r.key}
            data-n={r.n}
            d={r.d}
            style={{ strokeWidth: r.sw }}
          />
        ))}
      </svg>
      <canvas className="st-part" ref={partRef} aria-hidden="true" />

      <span className="st-lbl" data-for="1">{t('workbench.stage.sources')}</span>
      <span className="st-lbl" data-for="2">{t('workbench.stage.route')}</span>
      <span className="st-lbl" data-for="3">{t('workbench.stage.projects')}</span>

      <div className="st-cell src" data-testid="wb-stage-sources">
        <div className={`st-stack${!zero && model.sources.length === 0 ? ' is-bare' : ''}`}>
          {zero
            ? ghostSrc.map((g) => (
              <button
                key={g.type}
                type="button"
                className="st-tile is-ghost"
                data-ghost={g.type}
                data-testid={`wb-stage-connect-${g.type}`}
                // Its name hides on a narrow stage: the hover label keeps it.
                data-tip={g.name}
                onClick={(e) => { e.stopPropagation(); onConnect(g.type); }}
              >
                <SourceMark type={g.type} />
                <span className="nm">{g.name}</span>
                <span className="meta" />
              </button>
            ))
            : (
              <>
                {model.sources.map((s) => {
                  const f: StageFilter = { kind: 'src', key: s.key };
                  // A source opens its details (and pins its rows); the
                  // automation tile only pins.
                  const open = () => { onPin(f); if (s.kind === 'source') onOpenSource(s.key); };
                  return (
                    <div
                      key={s.key}
                      role="button"
                      tabIndex={0}
                      className={`st-tile ${nodeCls(`src:${s.key}`, filterKey(f))}`}
                      data-src={s.key}
                      data-testid={`wb-stage-source-${s.key}`}
                      title={s.name}
                      {...bind(f)}
                      onClick={(e) => { e.stopPropagation(); open(); }}
                      onKeyDown={(e) => { if (e.key === 'Enter') open(); }}
                    >
                      {s.key === AUTOMATION_KEY ? automation : <SourceMark type={s.type ?? ''} />}
                      <span className="nm">{s.name}</span>
                      <span className="meta">{s.n > 0 ? <span className="ct">{s.n}</span> : null}</span>
                    </div>
                  );
                })}
              </>
            )}
          {hasFoot && foot}
        </div>
      </div>

      <div className={`st-cell rt${ghost ? ' st-off' : ''}`}>
        <div className="st-rt">
          <span className={`st-router ${nodeCls('router')}`} data-testid="wb-stage-router">
            <Sparkles size={26} strokeWidth={1.2} aria-hidden="true" />
          </span>
          {!ghost && (
            <div className="st-today" data-testid="wb-stage-today">
              <b>{model.today}</b><span>{t('workbench.stage.today')}</span>
            </div>
          )}
        </div>
      </div>

      <div className={`st-cell pj${ghost ? ' st-off' : ''}`} data-testid="wb-stage-projects">
        <div className="st-stack">
          {ghost
            ? ghostPj.map((p) => (
              <span key={p.id} className={`st-tile is-pj is-ghost${p.scratch ? ' none' : ''}`} title={p.name}>
                <span className="meta" />
                <span className="nm">{p.name}</span>
                <ProjectMark />
              </span>
            ))
            : (
              <>
                {model.projects.map(projectTile)}
                {model.more && (
                  <div
                    role="button"
                    tabIndex={0}
                    className={`st-tile is-pj more ${nodeCls('proj:more', 'more')}`}
                    data-pk="more"
                    data-testid="wb-stage-more"
                    title={model.more.projects.map((p) => projectLabel(p.projectId).name).join(' · ')}
                    {...bind({ kind: 'more' })}
                    onKeyDown={(e) => { if (e.key === 'Enter') onPin({ kind: 'more' }); }}
                  >
                    <span className="meta"><span className="ct">{model.more.n}</span></span>
                    <span className="nm">{t('workbench.stage.otherProjects')}</span>
                    <ProjectMark text={`+${model.more.projects.length}`} />
                  </div>
                )}
              </>
            )}
        </div>
      </div>
    </div>
  );
}
