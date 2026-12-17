// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The Workbench (2026-12-17) — what arrived without the user: a task from a
 * task source, an automation run, a send left on 自动. Starting a session
 * moved to the New session page (NewSessionPage); this page has no composer,
 * no session column, no summary line, no headers and no explanation text.
 *
 * One content column, top to bottom (stage.css `.wb6`): the title 工作台; the
 * stage (Stage: sources → the router → projects, desktop only); a toolbar row
 * with 添加来源 / Add source, which opens the existing Task sources panel in
 * the docked pane (a sheet on a phone) — the same place the old 任务来源
 * button opened; and the arrivals, newest first, one row each. Hovering a
 * row lights its path; hovering a tile, or its "?", dims the list to its
 * rows; a click pins that filter, a second click or a click elsewhere lets
 * it go. A row opens its session in its project.
 *
 * Data (useWorkbenchArrivals → `GET /workbench/arrivals`): only what the
 * daemon records. 自动 sends whose ✦ was cleared before 2026-12-17 left no
 * trace and are not listed; everything from then on is.
 */

import { useCallback, useEffect, useMemo, useState } from 'react';
import type { Dispatch, SetStateAction } from 'react';
import { CircleAlert, Plus, Sparkles } from 'lucide-react';
import type { Project } from '../types';
import type { Route } from '../route';
import { useT } from '../i18n/useT';
import { useLocale } from '../i18n/LocaleContext';
import { useCheckedMarks, useUnreadFlags } from '../hooks/useSeenReplies';
import { useWorkbenchArrivals } from '../hooks/useWorkbenchArrivals';
import { projectDisplayName } from '../utils/projectDisplayName';
import { formatRelativeTime } from '../utils/relativeTime';
import { classifySessionName } from '../lib/sessionLabel';
import SourcesPanel, { type SourcesFocus } from './sources/SourcesPanel';
import SourceMark from './sources/SourceMark';
import { loadCatalog, useSources } from './sources/sourcesStore';
import { connectGroups } from './sources/formModel';
import { sourceName, typeName } from './sources/sourcesText';
import { NeedMark } from './SessionStatusGlyph';
import AgentGlyph from './welcome/AgentGlyph';
import Stage, { type GhostProject, type GhostSource } from './workbench/stage/Stage';
import {
  buildStage, filterKey, itemsFor, type ArrivalItem, type StageFilter,
} from './workbench/stage/arrivalsModel';
import './workbench/workbench.css';
import './workbench/stage/stage.css';

/** How many connectable sources the empty stage offers as ghosts, and which
 *  first (the approved prototype's: an account, the calendar, a website
 *  check); the rest of the catalog fills in, in its own order. */
const GHOST_SOURCES = 4;
const GHOST_FIRST = ['github', 'calendar', 'website'];

export interface WorkbenchPageProps {
  setRoute: Dispatch<SetStateAction<Route>>;
  projects: Project[];
  phone?: boolean;
}

function RowMark({ dot, t }: { dot: ArrivalItem['dot']; t: ReturnType<typeof useT> }) {
  if (dot === 'run') return <span className="session-spin" role="img" aria-label={t('sidebar.session.state.running')} />;
  if (dot === 'need') return <span className="mk-need" role="img" aria-label={t('sidebar.session.state.need')}><NeedMark size={13} /></span>;
  if (dot === 'fail') return <span className="mk-fail" role="img" aria-label={t('sidebar.session.state.error')}><CircleAlert size={13} strokeWidth={2.1} /></span>;
  if (dot === 'new') return <span className="session-unread-dot" role="img" aria-label={t('sidebar.session.state.unread')} style={{ width: 8, height: 8 }} />;
  return null;
}

export default function WorkbenchPage({ setRoute, projects, phone = false }: WorkbenchPageProps) {
  const t = useT();
  const { locale } = useLocale();
  const arrivals = useWorkbenchArrivals();
  const sources = useSources();
  const marks = useCheckedMarks();
  const flags = useUnreadFlags();
  const [sourcesOpen, setSourcesOpen] = useState<SourcesFocus | null | false>(false);
  const [hover, setHover] = useState<StageFilter | null>(null);
  const [pinned, setPinned] = useState<StageFilter | null>(null);
  const [rowHover, setRowHover] = useState<ArrivalItem | null>(null);

  useEffect(() => { void loadCatalog(); }, []);

  const model = useMemo(() => buildStage({
    rows: arrivals.rows,
    sources: sources.list.map((s) => ({ id: s.id, type: s.type, name: sourceName(t, s), on: s.on, is_new: s.is_new })),
    projects,
    automationName: t('workbench.stage.automation'),
    marks,
    flags,
  }), [arrivals.rows, sources.list, projects, t, marks, flags]);

  const projectLabel = useCallback((pid: string) => {
    const p = projects.find((x) => x.project_id === pid);
    if (!p || p.is_scratch) return { name: t('newSession.noProject'), none: true };
    return { name: projectDisplayName(p, t), none: false };
  }, [projects, t]);

  const ghostSources: GhostSource[] = useMemo(() => {
    const g = connectGroups(sources.catalog, locale);
    const all = [...g.account, ...g.check, ...g.bot];
    const rank = (type: string) => { const i = GHOST_FIRST.indexOf(type); return i < 0 ? GHOST_FIRST.length : i; };
    return all.map((ty, i) => ({ ty, i })).sort((a, b) => rank(a.ty.type) - rank(b.ty.type) || a.i - b.i)
      .map(({ ty }) => ty).slice(0, GHOST_SOURCES)
      .map((ty) => ({ type: ty.type, name: typeName(t, ty.type) }));
  }, [sources.catalog, locale, t]);
  const ghostProjects: GhostProject[] = useMemo(() => {
    const own = projects.filter((p) => !p.is_scratch && !p.workbench_exclude_global)
      .map((p) => ({ id: p.project_id, name: projectDisplayName(p, t) }));
    return own.length ? own : [{ id: 'none', name: t('newSession.noProject'), scratch: true }];
  }, [projects, t]);

  // A click anywhere else lets a pinned filter go.
  useEffect(() => {
    if (!pinned) return;
    const onDown = (e: PointerEvent) => {
      const el = e.target as Element | null;
      if (el && typeof el.closest === 'function' && el.closest('.st-tile, .st-q')) return;
      setPinned(null);
    };
    document.addEventListener('pointerdown', onDown);
    return () => document.removeEventListener('pointerdown', onDown);
  }, [pinned]);

  const togglePin = useCallback((f: StageFilter) => {
    setPinned((cur) => (cur && filterKey(cur) === filterKey(f) ? null : f));
  }, []);

  const active = hover ?? pinned;
  const kept = useMemo(() => (active ? itemsFor(active, model) : null), [active, model]);

  const openSources = (focus: SourcesFocus | null) => setSourcesOpen(focus);

  function rowSourceMark(i: ArrivalItem) {
    const r = i.row;
    if (r.kind === 'source' && r.source?.type) return <SourceMark type={r.source.type} size="md" title={r.source.name} />;
    if (r.kind === 'automation') {
      return <AgentGlyph slug={r.agent ?? 'orbital'} size={22} title={t('workbench.stage.automation')} />;
    }
    return (
      <span className="src-mk is-md is-neutral" title={t('workbench.composer.auto')}>
        <Sparkles size={13} strokeWidth={1.9} aria-hidden="true" />
      </span>
    );
  }

  function rowTitle(i: ArrivalItem): string {
    const name = i.row.trigger_type ? classifySessionName(i.row.name).displayName ?? i.row.name : i.row.name;
    return name || t('workbench.card.untitled');
  }

  return (
    <div className={`wb-page relative flex-1 min-h-0 flex ${phone ? 'wb-phone' : 'sheet'}`} data-testid="workbench-page">
      <div className="flex-1 min-w-0 min-h-0 overflow-y-auto" data-testid="workbench-scroller">
        <div className="wb6" data-testid="workbench-column">
          <h1 className="wb6-title" data-testid="workbench-title">{t('workbench.title')}</h1>
          {!phone && (
            <Stage
              model={model}
              ghostSources={ghostSources}
              ghostProjects={ghostProjects}
              projectLabel={projectLabel}
              active={active}
              pinned={pinned}
              rowHover={rowHover}
              onHover={setHover}
              onPin={togglePin}
              onConnect={(type) => openSources({ connectType: type, nonce: Date.now() })}
              onOpenSource={(id) => openSources({ sourceId: id, arrivalId: null, nonce: Date.now() })}
              onOpenSourceList={() => { setPinned(null); openSources({ list: true, nonce: Date.now() }); }}
              onOpenNewSources={() => { setPinned(null); openSources({ list: true, nonce: Date.now() }); }}
            />
          )}
          <div className="wb6-bar">
            <button
              type="button"
              className="wb6-add new-session-raised"
              aria-expanded={sourcesOpen !== false}
              data-testid="workbench-add-source"
              onClick={() => (sourcesOpen !== false ? setSourcesOpen(false) : openSources(null))}
            >
              <span className="pl"><Plus size={13} strokeWidth={2} aria-hidden="true" /></span>
              <span>{t('workbench.addSource')}</span>
            </button>
          </div>
          {model.items.length > 0 && (
            <ul className={`wb6-list${kept ? ' is-filter' : ''}`} data-testid="workbench-arrivals">
              {model.items.map((i) => {
                const label = projectLabel(i.row.project_id);
                const title = rowTitle(i);
                return (
                  <li key={i.key} className={kept?.has(i.key) ? 'hit' : undefined}>
                    <button
                      type="button"
                      className="wb6-row"
                      data-testid={`workbench-arrival-${i.row.session_id}`}
                      data-kind={i.row.kind}
                      onMouseEnter={() => setRowHover(i)}
                      onMouseLeave={() => setRowHover(null)}
                      onClick={() => setRoute({ name: 'project', projectId: i.row.project_id, sessionId: i.row.session_id })}
                    >
                      <span className="wb6-mk"><RowMark dot={i.dot} t={t} /></span>
                      <span className="wb6-src">{rowSourceMark(i)}</span>
                      <span className={`wb6-title-cell${i.dot === 'new' || i.dot === 'need' ? ' strong' : ''}`} title={title}>{title}</span>
                      <span className={`wb6-proj${label.none ? ' none' : ''}`} title={label.name}>{label.name}</span>
                      <span className="wb6-time">{formatRelativeTime(i.row.arrived_at, t)}</span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </div>
      {sourcesOpen !== false && (
        <>
          {phone && <div className="wb-scrim" onClick={() => setSourcesOpen(false)} aria-hidden="true" />}
          <aside className={phone ? 'wb-sheet' : 'wb-pane'} data-testid="wb-sources-pane" data-variant={phone ? 'sheet' : 'dock'} aria-label={t('sources.title')}>
            {phone && <div className="wb-grab" aria-hidden="true" />}
            <SourcesPanel
              phone={phone}
              projects={projects.filter((p) => !p.workbench_exclude_global)}
              focus={sourcesOpen}
              onClose={() => setSourcesOpen(false)}
              onOpenSession={(projectId, sessionId) => setRoute({ name: 'project', projectId, sessionId })}
            />
          </aside>
        </>
      )}
    </div>
  );
}
