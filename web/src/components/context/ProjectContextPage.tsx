// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The project context page (2026-11-29): what a project holds, shown when the
 * project is opened. Ported from the Orbit plugin's project page
 * (web/src/dashboard/project/ProjectPage.tsx, MemoryRows.tsx, Lists.tsx; same
 * owner, GPL-3.0-or-later): the name and folder; the figures (the tokens its
 * sessions recorded, sessions per agent, learnings, what a new session loads
 * of its memory) beside the tree of what the agents wrote; the four memory
 * files as rows; then 产出 / 会话 / 文件. The plugin's Start buttons and its
 * Record switch are not here: the composer under this page starts a session.
 *
 * Every number is the server's recorded figure or absent (contextModel).
 * Rendered by ChatView in place of the empty chat, directly above its
 * composer. 2026-11-29 (owner review): the page fits one screen; the top is
 * compact (name and path, one band of figures with the tree beside them, the
 * memory rows) and only the tab list scrolls, inside the remaining height,
 * fading at the edge it hides rows behind. Nothing sits between the list and
 * the composer. A row opens its file at full size over the main area
 * (ChatTab's ContextFileView), the page kept as it was under it.
 */

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type RefObject } from 'react';
import { File, FileText, List } from 'lucide-react';
import { api } from '../../config';
import { useT } from '../../i18n/useT';
import { useLocale } from '../../i18n/LocaleContext';
import type { StringKey } from '../../i18n/strings';
import { formatRelativeTime } from '../../utils/relativeTime';
import { AgentLogo, YouGlyph } from '../history/AgentLogo';
import FileExplorer from '../FileExplorer';
import ContextTree from './ContextTree';
import {
  edgeFade, fmtN, fmtTok, isBlank, memorySize, sessionAgents, shortDay, sortedArtifacts, sortedSessions,
  type ContextSession, type MemoryKey, type ProjectContext,
} from './contextModel';
import { inSlotOrder } from './agents';
import './context.css';

const MEM_NAME: Record<MemoryKey, StringKey> = {
  goals: 'context.mem.goals',
  state: 'context.mem.state',
  decisions: 'context.mem.decisions',
  lessons: 'context.mem.lessons',
};

const CAUSE_KEY: Record<string, StringKey> = {
  usage_limit: 'leftOff.cause.usageLimit',
  model_unavailable: 'leftOff.cause.modelUnavailable',
  network_auth: 'leftOff.cause.networkAuth',
  interrupted: 'leftOff.cause.interrupted',
  no_reply: 'leftOff.cause.noReply',
};

type Tab = 'artifacts' | 'sessions' | 'files';
const PAGE = 200;

// One fetch per project, shared by every mount of the page.
const cache = new Map<string, ProjectContext>();
const listeners = new Set<() => void>();

export function useProjectContext(projectId: string, refreshKey: number): ProjectContext | null {
  const [, bump] = useState(0);
  useEffect(() => {
    const l = () => bump((n) => n + 1);
    listeners.add(l);
    return () => { listeners.delete(l); };
  }, []);
  useEffect(() => {
    let live = true;
    api<ProjectContext>(`/api/v2/projects/${encodeURIComponent(projectId)}/context`)
      .then((d) => {
        if (!live || !d || !Array.isArray(d.sessions)) return;
        cache.set(projectId, d);
        listeners.forEach((l) => l());
      })
      .catch(() => {});
    return () => { live = false; };
  }, [projectId, refreshKey]);
  return cache.get(projectId) ?? null;
}

export interface ProjectContextPageProps {
  projectId: string;
  projectName: string;
  workspace: string;
  refreshKey: number;
  onOpenFile: (rel: string) => void;
  onOpenSession: (sessionId: string) => void;
}

export default function ProjectContextPage({ projectId, projectName, workspace, refreshKey, onOpenFile, onOpenSession }: ProjectContextPageProps) {
  const t = useT();
  const ctx = useProjectContext(projectId, refreshKey);
  // The server names the folder home-relative (~/…) when it is under the
  // user's home (context_page/page.py short_path); the full path is the tip.
  const path = ctx?.project.path ?? workspace;
  return (
    <div className="cx" data-testid="project-context">
      <header className="cx-head">
        <h1 className="cx-name" title={projectName} data-testid="context-name">{projectName}</h1>
        <div className="cx-path" title={workspace} data-testid="context-path">{path}</div>
      </header>
      {ctx && <Body ctx={ctx} projectId={projectId} onOpenFile={onOpenFile} onOpenSession={onOpenSession} t={t} />}
    </div>
  );
}

/** Marks which edges of the scrolling list(s) under `ref` hide rows
 *  (`data-fade`, see context.css): the tab list itself, and the file tree's
 *  own scroller in the 文件 tab. */
function useEdgeFade(ref: RefObject<HTMLElement | null>, key: string) {
  useLayoutEffect(() => {
    const root = ref.current;
    if (!root) return;
    const mark = (el: HTMLElement) => {
      const v = edgeFade(el.scrollTop, el.clientHeight, el.scrollHeight);
      if (v) el.dataset.fade = v;
      else delete el.dataset.fade;
    };
    const all = () => {
      mark(root);
      root.querySelectorAll<HTMLElement>('.overflow-y-auto').forEach(mark);
    };
    all();
    const onScroll = (e: Event) => { if (e.target instanceof HTMLElement) mark(e.target); };
    root.addEventListener('scroll', onScroll, true);
    const ro = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(all);
    ro?.observe(root);
    const mo = new MutationObserver(all);
    mo.observe(root, { childList: true, subtree: true });
    return () => {
      root.removeEventListener('scroll', onScroll, true);
      ro?.disconnect();
      mo.disconnect();
    };
  }, [ref, key]);
}

function Body({ ctx, projectId, onOpenFile, onOpenSession, t }: {
  ctx: ProjectContext; projectId: string; onOpenFile: (rel: string) => void;
  onOpenSession: (sid: string) => void; t: ReturnType<typeof useT>;
}) {
  const { locale } = useLocale();
  const now = Date.parse(ctx.now) || Date.now();
  const agents = useMemo(() => sessionAgents(ctx), [ctx]);
  // The tree draws every agent that wrote a file here, or worked here.
  const treeAgentsList = useMemo(() => inSlotOrder([
    ...agents, ...ctx.artifacts.flatMap((a) => Object.keys(a.agents)),
  ]), [agents, ctx.artifacts]);
  const [tab, setTab] = useState<Tab>('artifacts');
  const [shown, setShown] = useState(PAGE);
  const switchTab = useCallback((k: Tab) => { setTab(k); setShown(PAGE); }, []);
  const arts = useMemo(() => sortedArtifacts(ctx.artifacts), [ctx.artifacts]);
  const sessions = useMemo(() => sortedSessions(ctx.sessions), [ctx.sessions]);
  const hasTree = ctx.artifacts.length > 0;
  // A brand-new project: the page's shape (memory rows, empty tabs), no
  // figures — nothing was recorded yet.
  const blank = isBlank(ctx);
  const listRef = useRef<HTMLElement>(null);
  useEdgeFade(listRef, `${tab}:${shown}`);

  return (
    <>
      {!blank && (
      <section className={`cx-band${hasTree ? '' : ' cx-band-solo'}`} data-testid="context-band">
        <div className="cx-figs">
          {ctx.tokens !== null && (
            <div className="cx-total" data-testid="context-tokens">
              <b title={fmtN(ctx.tokens)}>{fmtTok(ctx.tokens)}</b>
              <span>{t('context.tokens')}</span>
            </div>
          )}
          <div className="cx-trio" data-testid="context-counts">
            {agents.map((a) => {
              const n = ctx.by_agent[a]?.sessions ?? 0;
              return (
                <div key={a} data-testid="context-sessions-of" data-agent={a}>
                  <b>{fmtN(n)}</b>
                  <span><AgentLogo slug={a} />{t(n === 1 ? 'context.sessions.one' : 'context.sessions.other')}</span>
                </div>
              );
            })}
            <div data-testid="context-learnings">
              <b>{fmtN(ctx.learnings)}</b>
              <span>{t(ctx.learnings === 1 ? 'context.learnings.one' : 'context.learnings.other')}</span>
            </div>
            {ctx.memory.loads > 0 && (
              <div data-testid="context-loads" title={t('context.loads.tip')}>
                <b>≈ {fmtN(ctx.memory.loads)}</b>
                <span>{t('context.loads')}</span>
              </div>
            )}
          </div>
        </div>
        {hasTree && (
          <div className="cx-stage">
            <ContextTree ctx={ctx} agents={treeAgentsList} onOpenFile={onOpenFile} />
          </div>
        )}
      </section>
      )}

      <div className="cx-mrows" data-testid="context-memory">
        {ctx.memory.files.map((f) => {
          const size = memorySize(f);
          const day = f.last ? shortDay(f.last, now, locale) : '';
          return (
            <button
              key={f.key}
              type="button"
              className="cx-row cx-mrow"
              data-testid="context-memory-row"
              data-k={f.key}
              data-over={f.over_soft ? 'true' : undefined}
              onClick={() => onOpenFile(f.path)}
            >
              <FileText size={15} strokeWidth={1.6} className="cx-ic" aria-hidden="true" />
              <span className="cx-t">{t(MEM_NAME[f.key])}</span>
              <span className="cx-by">
                {inSlotOrder(f.writers).map((a) => <AgentLogo key={a} slug={a} />)}
                {f.you && <YouGlyph />}
              </span>
              <span className="cx-nf" title={f.count ? t(f.count === 1 ? 'context.mem.entries.one' : 'context.mem.entries.other', { n: fmtN(f.count) }) : undefined}>
                {f.count ? <><List size={13} strokeWidth={1.9} aria-hidden="true" />{fmtN(f.count)}</> : ''}
              </span>
              <span className="cx-when">{day}</span>
              <span className="cx-tk" title={f.budget ? t('context.mem.budget', { n: fmtN(f.budget.soft) }) : undefined}>{size || '—'}</span>
            </button>
          );
        })}
      </div>

      <div className="cx-tabs" role="tablist" aria-label={t('context.tabs')}>
        {([['artifacts', 'context.tab.artifacts', ctx.artifacts.length], ['sessions', 'context.tab.sessions', ctx.sessions.length], ['files', 'context.tab.files', null]] as const).map(([k, label, n]) => (
          <button key={k} type="button" role="tab" aria-selected={tab === k} data-tab={k} data-testid={`context-tab-${k}`} onClick={() => switchTab(k)}>
            {t(label)}{n !== null && <span className="cx-n">{fmtN(n)}</span>}
          </button>
        ))}
      </div>

      <section ref={listRef} className="cx-mid" data-testid="context-tab" data-tab={tab}>
        {tab === 'artifacts' && (
          arts.length === 0 ? <div className="cx-empty">{t('context.noArtifacts')}</div> : (
            <div data-testid="context-artifacts">
              {arts.slice(0, shown).map((a) => (
                <button key={a.rel} type="button" className="cx-row cx-arow" data-testid="context-artifact-row" data-gone={a.exists ? undefined : 'true'}
                  title={a.rel} onClick={() => onOpenFile(a.rel)} disabled={!a.exists}>
                  <File size={15} strokeWidth={1.6} className="cx-ic" aria-hidden="true" />
                  <span className="cx-t"><span className="cx-t1">{a.name}</span>{a.dir && <code>{a.dir}/</code>}</span>
                  <span className="cx-by cx-counts">
                    {inSlotOrder(Object.keys(a.agents)).map((g) => (
                      <span key={g}><AgentLogo slug={g} />{fmtN(a.agents[g])}</span>
                    ))}
                  </span>
                  <span className="cx-when">{formatRelativeTime(a.at, t)}</span>
                </button>
              ))}
              <More shown={shown} total={arts.length} onMore={() => setShown(arts.length)} t={t} />
            </div>
          )
        )}
        {tab === 'sessions' && (
          sessions.length === 0 ? <div className="cx-empty">{t('context.noSessions')}</div> : (
            <div data-testid="context-sessions">
              {sessions.slice(0, shown).map((s) => (
                <button key={s.id} type="button" className="cx-row cx-srow" data-testid="context-session-row" data-sid={s.id} onClick={() => onOpenSession(s.id)}>
                  <AgentLogo slug={s.agent} />
                  <span className="cx-t">{s.title || '—'}</span>
                  <span className="cx-tk" title={s.tokens !== null ? t('context.tokensN', { n: fmtN(s.tokens) }) : undefined}>
                    {s.tokens !== null ? fmtTok(s.tokens) : ''}
                  </span>
                  <span className="cx-when">
                    {s.unfinished && <i className="cx-open" data-testid="context-unfinished" title={causeText(s, t)} />}
                    {formatRelativeTime(s.at, t)}
                  </span>
                </button>
              ))}
              <More shown={shown} total={sessions.length} onMore={() => setShown(sessions.length)} t={t} />
            </div>
          )
        )}
        {tab === 'files' && (
          <div className="cx-files" data-testid="context-files">
            <FileExplorer projectId={projectId} onOpenFile={onOpenFile} />
          </div>
        )}
      </section>
    </>
  );
}

function More({ shown, total, onMore, t }: { shown: number; total: number; onMore: () => void; t: ReturnType<typeof useT> }) {
  if (shown >= total) return null;
  return <button type="button" className="cx-more" onClick={onMore}>{t('context.showAll', { n: fmtN(total) })}</button>;
}

function causeText(s: ContextSession, t: ReturnType<typeof useT>): string {
  const key = s.cause ? CAUSE_KEY[s.cause] : undefined;
  return key ? t(key) : t('leftOff.unfinished');
}
