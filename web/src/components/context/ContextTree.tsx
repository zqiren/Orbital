// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The project's tree on its context page: Canopy's drawing of the folders as
 * the agents wrote in them (ported from the Orbit plugin's ProjectPicture /
 * FrontTree, web/src/dashboard/pictures; same owner, GPL-3.0-or-later). Each
 * agent's mark sits around the picture, its thin curves into the files it
 * wrote. A folder clicked opens it; a file clicked shows a small card whose
 * Open shows the file in the right panel. Only files agents really wrote are
 * drawn (the page's artifacts inside the folder). The plugin's Save image and
 * Orbit view are not ported.
 */

import { useEffect, useMemo, useRef } from 'react';
import { useLocale } from '../../i18n/LocaleContext';
import { useT } from '../../i18n/useT';
import { getAgentIcon } from '../../utils/agentIcons';
import { agentName } from './agents';
import { treeAgents } from './canopy/agents';
import type { Words } from './canopy/render';
import { Canopy } from './canopy/view';
import { fmtN, type ProjectContext, treeInput } from './contextModel';

const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]!));

function markHtml(slug: string): string {
  const icon = getAgentIcon(slug);
  const tile = slug === 'orbital' ? '' : ' cx-tile';
  return icon.src
    ? `<span class="cx-mark${tile}"><img alt="" src="${esc(icon.src)}"></span>`
    : `<span class="cx-mark" style="background:${esc(icon.color)};color:#fff">${esc(icon.monogram.slice(0, 1))}</span>`;
}

function themeKey(): string {
  return typeof document === 'undefined' ? '' : document.documentElement.dataset.theme ?? '';
}

export default function ContextTree({ ctx, agents, onOpenFile }: {
  ctx: ProjectContext;
  /** The agents drawn, in slot order. */
  agents: string[];
  onOpenFile: (rel: string) => void;
}) {
  const t = useT();
  const { locale } = useLocale();
  const rootRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const tipRef = useRef<HTMLDivElement>(null);
  const pinRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const viewRef = useRef<Canopy | null>(null);
  const tree = useMemo(() => treeInput(ctx, agents), [ctx, agents]);
  const live = useRef({ ctx, t, onOpenFile, tree });
  live.current = { ctx, t, onOpenFile, tree };
  const key = agents.join(',');
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const AG = useMemo(() => treeAgents(agents, (s) => getAgentIcon(s).src || undefined, () => viewRef.current?.kick()), [key]);
  const words = useMemo<Words>(() => ({
    files: (n) => live.current.t(n === 1 ? 'context.tree.files.one' : 'context.tree.files.other', { n: fmtN(n) }),
    story: () => '',
  }), []);

  useEffect(() => {
    const motion = typeof matchMedia === 'undefined' || !matchMedia('(prefers-reduced-motion: reduce)').matches;
    const L = () => live.current;
    const v = new Canopy({
      root: rootRef.current!, canvas: canvasRef.current!, tip: tipRef.current!, pin: pinRef.current, list: listRef.current,
      kind: 'project', agents: AG, words, motion, openLabel: L().t('context.tree.open'), markHtml,
      onOpenFile: (rel) => L().onOpenFile(rel),
      fileInfo: (path) => {
        const a = L().ctx.artifacts.find((x) => x.rel === path);
        return a ? { name: a.name, ed: a.agents, rows: [] } : null;
      },
      markTip: (a) => {
        const slug = AG[a]?.slug ?? '';
        const n = L().ctx.by_agent[slug]?.sessions ?? 0;
        return `<div class="n">${esc(agentName(slug))}</div><div class="r"><span>${esc(L().t(n === 1 ? 'context.tree.sessions.one' : 'context.tree.sessions.other', { n: fmtN(n) }))}</span></div>`;
      },
    });
    viewRef.current = v;
    v.setData([live.current.tree]);
    v.resize();
    let gone = false;
    void (document.fonts?.ready ?? Promise.resolve()).then(() => {
      if (gone) return;
      v.draw();
      canvasRef.current?.classList.remove('fade');
    });
    return () => { gone = true; v.dispose(); viewRef.current = null; };
  }, [AG, words]);

  // New data: the same tree, with what was added.
  useEffect(() => {
    const v = viewRef.current;
    if (v && v.input[0] !== tree) v.setData([tree]);
  }, [tree]);

  // Theme or language changed: redraw (the canvas reads the theme itself).
  useEffect(() => {
    const kick = () => viewRef.current?.kick();
    const mo = new MutationObserver(kick);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => mo.disconnect();
  }, []);
  useEffect(() => { viewRef.current?.kick(); }, [locale]);

  return (
    <div className="cx-tree cnp" ref={rootRef} data-testid="context-tree" data-theme-key={themeKey()}>
      <canvas className="cnp-c fade" ref={canvasRef} role="img" aria-label={t('context.tree.label')} data-testid="context-tree-canvas" />
      <div className="cnp-tip" ref={tipRef} />
      <div className="cnp-pin" ref={pinRef} data-show="false" role="dialog" />
      <div className="cnp-list" ref={listRef} data-show="false" />
    </div>
  );
}
