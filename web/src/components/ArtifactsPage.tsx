// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 225 phase 3 — the Artifacts page: the documents agents wrote for a
 * person to read (pages, documents, images; never code), across projects,
 * newest first (`GET /api/v2/artifacts`, built from the file history).
 *
 * Look (prototype 1217-todo-artifacts r4, `?page=artifacts`): the search
 * field and the project chip at the Workbench's first-block offset; then one
 * block per session — a light label (logo, name, project, age; it opens the
 * session) over one row of thumbnail cards, the last slot a "+N" tile that
 * expands the row in place. Sessions with one document share a grid, each
 * card under its own small label. Search is only search (file, session and
 * project names, on the daemon, so it covers everything); the project filter
 * is its own chip.
 *
 * A card opens the reader over the whole page (ArtifactReader); the page
 * stays mounted under it, so Back or Esc returns to the same scroll and the
 * same expanded rows.
 *
 * Every prop is optional: the shell may mount it bare. Without `setRoute` a
 * session opens through the app's open-project event (the one the session
 * column's move uses); without `projects` the page lists them itself.
 */

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { CSSProperties, Dispatch, SetStateAction } from 'react';
import { Check, ChevronDown, ChevronRight, ChevronUp, Folder, Search, X } from 'lucide-react';
import type { AgentRunStatus, Project } from '../types';
import type { Route } from '../route';
import { api } from '../config';
import { useT } from '../i18n/useT';
import { formatRelativeTime } from '../utils/relativeTime';
import { projectDisplayName } from '../utils/projectDisplayName';
import { useInstalledAgents } from '../hooks/useAgentAvailability';
import AgentGlyph from './welcome/AgentGlyph';
import Thumb, { TypeIcon } from './artifacts/Thumb';
import ArtifactReader from './artifacts/ArtifactReader';
import {
  buildBlocks, colsFor, fetchArtifacts, sessionKey, SESSION_PAGE,
  type ArtifactItem, type ArtifactSession, type ArtifactsAnswer,
} from './artifacts/artifactsModel';
import { openSessionVia, usePhone } from './artifacts/artifactsNav';
import './workbench/workbench.css';
import './artifacts/artifacts.css';

export interface ArtifactsPageProps {
  setRoute?: Dispatch<SetStateAction<Route>>;
  projects?: Project[];
  agents?: Array<{ slug: string; name: string }>;
  phone?: boolean;
  sessionStatuses?: Record<string, Record<string, AgentRunStatus>>;
  sessionTicks?: Record<string, Record<string, number>>;
}

interface Expanded {
  items: ArtifactItem[];
  cursor: string | null;
  loading: boolean;
}

interface ReaderTarget {
  session: ArtifactSession;
  path: string;
}

export default function ArtifactsPage({
  setRoute, projects: givenProjects, agents: givenAgents, phone: givenPhone, sessionStatuses, sessionTicks,
}: ArtifactsPageProps = {}) {
  const t = useT();
  const phone = usePhone(givenPhone);
  const installed = useInstalledAgents();
  const agents = givenAgents ?? installed ?? [];

  const [fetchedProjects, setFetchedProjects] = useState<Project[] | null>(null);
  useEffect(() => {
    if (givenProjects) return;
    let live = true;
    api<Project[]>('/api/v2/projects').then((p) => { if (live) setFetchedProjects(p); }, () => {});
    return () => { live = false; };
  }, [givenProjects]);
  const projects = useMemo(() => givenProjects ?? fetchedProjects ?? [], [givenProjects, fetchedProjects]);

  const [q, setQ] = useState('');
  const [query, setQuery] = useState('');
  useEffect(() => {
    const id = setTimeout(() => setQuery(q), 180);
    return () => clearTimeout(id);
  }, [q]);
  const [projectFilter, setProjectFilter] = useState<string | null>(null);
  const [popOpen, setPopOpen] = useState(false);

  const [sessions, setSessions] = useState<ArtifactSession[]>([]);
  const [cursor, setCursor] = useState<string | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [expanded, setExpanded] = useState<Record<string, Expanded>>({});
  const [reader, setReader] = useState<ReaderTarget | null>(null);
  const reqRef = useRef(0);

  // First page (and again on a new search or filter).
  useEffect(() => {
    const req = ++reqRef.current;
    let live = true;
    fetchArtifacts({ q: query, projectId: projectFilter }).then((res: ArtifactsAnswer) => {
      if (!live || req !== reqRef.current) return;
      setSessions(res.sessions);
      setCursor(res.next_cursor);
      setExpanded({});
      setLoaded(true);
    }, () => { if (live) setLoaded(true); });
    return () => { live = false; };
  }, [query, projectFilter]);

  const loadMore = useCallback(() => {
    if (!cursor || loadingMore) return;
    const req = reqRef.current;
    setLoadingMore(true);
    fetchArtifacts({ q: query, projectId: projectFilter, cursor }).then((res) => {
      if (req !== reqRef.current) return;
      setSessions((prev) => {
        const seen = new Set(prev.map(sessionKey));
        return [...prev, ...res.sessions.filter((s) => !seen.has(sessionKey(s)))];
      });
      setCursor(res.next_cursor);
    }, () => {}).finally(() => setLoadingMore(false));
  }, [cursor, loadingMore, query, projectFilter]);

  // Infinite scroll.
  const sentinel = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = sentinel.current;
    if (!el || !cursor || typeof IntersectionObserver === 'undefined') return;
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) loadMore(); }, { rootMargin: '600px' });
    io.observe(el);
    return () => io.disconnect();
  }, [cursor, loadMore]);

  // Columns that fit the column's width.
  const colRef = useRef<HTMLDivElement>(null);
  const [cols, setCols] = useState(5);
  useLayoutEffect(() => {
    const el = colRef.current;
    if (!el) return;
    const fit = () => setCols(colsFor(el.clientWidth));
    fit();
    if (typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(fit);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // "+N": the session's next pages, 60 at a time.
  const expandPage = useCallback((s: ArtifactSession, from: string | null) => {
    const key = sessionKey(s);
    setExpanded((prev) => ({ ...prev, [key]: { items: prev[key]?.items ?? s.items, cursor: from, loading: true } }));
    fetchArtifacts({ session: key, cursor: from, limit: SESSION_PAGE }).then((res) => {
      const got = res.sessions[0]?.items ?? [];
      setExpanded((prev) => {
        if (!prev[key]) return prev;
        const base = from ? prev[key].items : [];
        const seen = new Set(base.map((i) => i.path));
        return { ...prev, [key]: { items: [...base, ...got.filter((i) => !seen.has(i.path))], cursor: res.next_cursor, loading: false } };
      });
    }, () => setExpanded((prev) => (prev[key] ? { ...prev, [key]: { ...prev[key], loading: false } } : prev)));
  }, []);
  const collapse = useCallback((s: ArtifactSession) => {
    setExpanded((prev) => {
      const next = { ...prev };
      delete next[sessionKey(s)];
      return next;
    });
  }, []);

  const blocks = useMemo(() => buildBlocks(
    sessions, cols,
    Object.fromEntries(Object.entries(expanded).map(([k, v]) => [k, v.items])),
  ), [sessions, cols, expanded]);

  const projectName = useCallback((pid: string, fallback: string) => {
    const p = projects.find((x) => x.project_id === pid);
    return p ? projectDisplayName(p, t) : fallback;
  }, [projects, t]);

  const openSession = useCallback((s: ArtifactSession) => {
    if (s.listed) openSessionVia(setRoute, s.project_id, s.session_id);
  }, [setRoute]);

  // The project chip's menu closes on an outside click or Esc.
  const filterRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!popOpen) return;
    const onDown = (e: MouseEvent) => {
      if (filterRef.current && !e.composedPath().includes(filterRef.current)) setPopOpen(false);
    };
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setPopOpen(false); };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => { document.removeEventListener('mousedown', onDown); document.removeEventListener('keydown', onKey); };
  }, [popOpen]);

  const filterName = projectFilter ? projectName(projectFilter, projectFilter) : null;
  const sortedProjects = useMemo(
    () => [...projects].sort((a, b) => Number(!!b.is_scratch) - Number(!!a.is_scratch)),
    [projects],
  );

  const card = (s: ArtifactSession, it: ArtifactItem) => (
    // A div, not a button: a Markdown thumbnail renders the chat's own
    // controls (a code block's copy button) and buttons cannot nest.
    <div
      key={it.path}
      role="button"
      tabIndex={0}
      className="af-card"
      data-testid="art-card"
      data-path={it.path}
      title={it.attrib === 'inferred' ? `${it.name}\n${t('artifacts.inferred')}` : it.name}
      onClick={() => setReader({ session: s, path: it.path })}
      onKeyDown={(e) => {
        if (e.target !== e.currentTarget) return;
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); setReader({ session: s, path: it.path }); }
      }}
    >
      <span className="af-thumb"><Thumb projectId={s.project_id} item={it} /></span>
      <span className="af-cbody">
        <span className="af-cname">
          <span className="af-type"><TypeIcon kind={it.kind} /></span>
          <span className="nm">{it.name}</span>
        </span>
      </span>
    </div>
  );

  const label = (s: ArtifactSession) => {
    const age = formatRelativeTime(s.at, t);
    const pj = s.scratch ? null : projectName(s.project_id, s.project_name);
    const inner = (
      <>
        {s.listed && <AgentGlyph slug={s.agent ?? 'orbital'} size={16} />}
        {s.listed && <span className="nm">{s.name || t('sessionHeading.new')}</span>}
        <span className="sm">
          {pj && <span className="pj">{pj}</span>}
          {pj && <span className="dot" aria-hidden="true">·</span>}
          <span className="ag">{age}</span>
        </span>
        {s.listed && <span className="go" aria-hidden="true"><ChevronRight size={14} strokeWidth={2} /></span>}
      </>
    );
    return s.listed ? (
      <button type="button" className="af-slabel" data-testid="sess-label" onClick={() => openSession(s)}>{inner}</button>
    ) : (
      <div className="af-slabel is-static" data-testid="sess-label">{inner}</div>
    );
  };

  const cellLabel = (s: ArtifactSession) => {
    const pj = s.scratch ? null : projectName(s.project_id, s.project_name);
    const title = [s.name || null, pj].filter(Boolean).join(' · ');
    const text = s.listed
      ? (s.name || t('sessionHeading.new'))
      : [pj, formatRelativeTime(s.at, t)].filter(Boolean).join(' · ');
    const inner = (
      <>
        {s.listed && <AgentGlyph slug={s.agent ?? 'orbital'} size={16} />}
        <span className="nm">{text}</span>
      </>
    );
    return s.listed ? (
      <button type="button" className="af-slabel is-cell" data-testid="sess-label" title={title} onClick={() => openSession(s)}>{inner}</button>
    ) : (
      <div className="af-slabel is-cell is-static" data-testid="sess-label" title={title}>{inner}</div>
    );
  };

  const noResults = loaded && sessions.length === 0 && (query.trim() !== '' || projectFilter !== null);
  const gridStyle = { '--cols': cols } as CSSProperties;

  return (
    <div className={`wb-page af-page relative flex-1 min-h-0 flex ${phone ? 'wb-phone' : 'sheet'}`} data-testid="artifacts-page">
      <div
        className="af-scroller flex-1 min-w-0 min-h-0 overflow-y-auto"
        data-testid="art-scroller"
        inert={reader ? true : undefined}
      >
        <div className="af-col" ref={colRef}>
          <div className="af-top">
            <label className="af-search" data-testid="art-search">
              <span className="sic" aria-hidden="true"><Search size={15} strokeWidth={2} /></span>
              <input
                value={q}
                onChange={(e) => setQ(e.target.value)}
                placeholder={t('artifacts.search')}
                aria-label={t('artifacts.search')}
                autoComplete="off"
                spellCheck={false}
                data-testid="art-q"
              />
            </label>
            <div ref={filterRef} className={`af-filter${projectFilter ? ' is-set' : ''}`} data-testid="art-filter">
              <button
                type="button"
                className={`af-chip${projectFilter ? ' is-set' : ''}`}
                aria-expanded={popOpen}
                onClick={() => setPopOpen((o) => !o)}
                data-testid="art-filter-chip"
              >
                <Folder size={13} strokeWidth={2} aria-hidden="true" />
                <span className="nm" title={filterName ?? undefined}>{filterName ?? t('artifacts.allProjects')}</span>
                {!projectFilter && <span className="cv" aria-hidden="true"><ChevronDown size={12} strokeWidth={2} /></span>}
              </button>
              {projectFilter && (
                <button
                  type="button"
                  className="af-clr"
                  aria-label={t('artifacts.clearFilter')}
                  title={t('artifacts.clearFilter')}
                  onClick={() => { setProjectFilter(null); setPopOpen(false); }}
                  data-testid="art-filter-clear"
                >
                  <X size={12} strokeWidth={2.2} aria-hidden="true" />
                </button>
              )}
              {popOpen && (
                <div className="af-pop" role="menu" data-testid="art-filter-pop">
                  <button type="button" role="menuitemradio" aria-checked={projectFilter === null} className="af-opt"
                    onClick={() => { setProjectFilter(null); setPopOpen(false); }}>
                    <span className="gl" aria-hidden="true"><Folder size={15} strokeWidth={1.8} /></span>
                    <span className="n1">{t('artifacts.allProjects')}</span>
                    <span className="ck" aria-hidden="true">{projectFilter === null && <Check size={14} strokeWidth={2.2} />}</span>
                  </button>
                  <div className="af-sep" />
                  {sortedProjects.map((p) => (
                    <button key={p.project_id} type="button" role="menuitemradio" aria-checked={projectFilter === p.project_id}
                      className="af-opt" onClick={() => { setProjectFilter(p.project_id); setPopOpen(false); }}>
                      <span className="gl" aria-hidden="true"><Folder size={15} strokeWidth={1.8} /></span>
                      <span className="n1">{projectDisplayName(p, t)}</span>
                      <span className="ck" aria-hidden="true">{projectFilter === p.project_id && <Check size={14} strokeWidth={2.2} />}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>

          <div className="af-results" data-testid="art-results">
            {noResults && <div className="af-none">{t('artifacts.noMatch')}</div>}
            {blocks.map((b) => {
              if (b.type === 'singles') {
                return (
                  <div key={`singles:${sessionKey(b.sessions[0])}`} className="af-block af-singles">
                    <div className="af-grid" style={gridStyle}>
                      {b.sessions.map((s) => (
                        <div key={sessionKey(s)} className="af-cell">
                          {cellLabel(s)}
                          {card(s, s.items[0])}
                        </div>
                      ))}
                    </div>
                  </div>
                );
              }
              const s = b.session;
              const key = sessionKey(s);
              const ex = expanded[key];
              return (
                <section key={key} className="af-block af-sec" data-testid="art-section" data-session={key}>
                  {label(s)}
                  <div className="af-grid" style={gridStyle}>
                    {b.shown.map((it) => card(s, it))}
                    {b.more && (
                      <div
                        role="button"
                        tabIndex={0}
                        className="af-card af-more"
                        data-testid="more-tile"
                        aria-label={t('artifacts.moreAria', { n: b.more.count })}
                        onClick={() => expandPage(s, null)}
                        onKeyDown={(e) => {
                          if (e.target === e.currentTarget && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); expandPage(s, null); }
                        }}
                      >
                        <span className="af-thumb">
                          <span className="mosaic">
                            {b.more.peek.map((it) => (
                              <span key={it.path} className="mz"><Thumb projectId={s.project_id} item={it} /></span>
                            ))}
                          </span>
                          <span className="cnt">{t('artifacts.more', { n: b.more.count })}</span>
                        </span>
                        <span className="af-cbody">
                          <span className="af-cname">
                            <span className="nm">{t(s.total === 1 ? 'artifacts.files.one' : 'artifacts.files.other', { n: s.total })}</span>
                          </span>
                        </span>
                      </div>
                    )}
                    {b.less && (
                      <button type="button" className="af-card af-less" data-testid="less-tile" onClick={() => collapse(s)}>
                        <span className="af-thumb"><ChevronUp size={18} strokeWidth={2} aria-hidden="true" /></span>
                        <span className="af-cbody"><span className="af-cname"><span className="nm">{t('artifacts.showLess')}</span></span></span>
                      </button>
                    )}
                  </div>
                  {ex && ex.cursor && !ex.loading && (
                    <ExpandMore onReach={() => expandPage(s, ex.cursor)} />
                  )}
                </section>
              );
            })}
            <div ref={sentinel} className="af-sentinel" aria-hidden="true" />
          </div>
        </div>
      </div>
      {reader && (
        <ArtifactReader
          key={sessionKey(reader.session)}
          session={reader.session}
          startPath={reader.path}
          backLabel={t('artifacts.back')}
          projects={projects}
          agents={agents}
          phone={phone}
          sessionStatuses={sessionStatuses}
          sessionTicks={sessionTicks}
          onBack={() => setReader(null)}
          onOpenSession={(pid, sid) => openSessionVia(setRoute, pid, sid)}
        />
      )}
    </div>
  );
}

/** The end of an expanded row: the next 60 when it comes into view. */
function ExpandMore({ onReach }: { onReach: () => void }) {
  const ref = useRef<HTMLDivElement>(null);
  const reach = useRef(onReach);
  useEffect(() => { reach.current = onReach; }, [onReach]);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof IntersectionObserver === 'undefined') return;
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) reach.current(); }, { rootMargin: '400px' });
    io.observe(el);
    return () => io.disconnect();
  }, []);
  return <div ref={ref} className="af-sentinel" aria-hidden="true" />;
}
