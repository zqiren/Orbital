// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * One quiet line for a conversation search: Orbital's `list_sessions` /
 * `read_session`, called by whichever agent holds the chat. The generic tool
 * row said `mcp__orbital__list_sessions · Used tool`; this one says what
 * happened in the app's words.
 *
 *   list   ⌕ Searched conversations  gift wrapping  [logos] 3 found   (opens to the matches)
 *   read   ▭ Read  [logo] Title  Project                   (the title opens it)
 *
 * The search covers every project, so a match names its project. One of this
 * chat's project resolves against that project's own session list
 * (SessionLookupContext); one of another project opens there
 * (AllProjectsContext). What cannot be resolved is left out: no result → the
 * line alone, no known title → "Read a conversation".
 */

import { createContext, useContext, useMemo, useState } from 'react';
import { ChevronDown, ChevronRight, Loader2, MessageSquare, Search } from './icons';
import { useT } from '../i18n/useT';
import { useLocale } from '../i18n/LocaleContext';
import type { SessionListEntry } from '../types';
import type { DisplayItem } from '../utils/chatTransform';
import { NO_PROJECT, parseSessionRead, parseSessionSearch, type FoundSession } from '../utils/sessionTools';
import { projectDisplayName } from '../utils/projectDisplayName';
import { MAIN_AGENT_HANDLE } from '../utils/agentIcons';
import { classifySessionName } from '../lib/sessionLabel';
import AgentGlyph from './welcome/AgentGlyph';
import { AllProjectsContext } from './allProjectsContext';

type ToolRow = Extract<DisplayItem, { type: 'tool_call_row' }>;

export interface SessionLookup {
  /** The chat's own project. */
  projectId?: string;
  sessions: readonly SessionListEntry[];
  /** Open a conversation of this project; absent = titles are plain text. */
  open?: (sessionId: string) => void;
}

export const SessionLookupContext = createContext<SessionLookup>({ sessions: [] });

function agentOf(s: SessionListEntry | undefined): string | null {
  return s ? s.imported?.agent || s.pinned_target || MAIN_AGENT_HANDLE : null;
}

function titleOf(name: string | null | undefined): string {
  return name ? classifySessionName(name).displayName ?? '' : '';
}

/** "Dec 19"; with the year when it is not this one. */
function dateText(iso: string | null, locale: string): string {
  const d = iso ? new Date(iso) : null;
  if (!d || Number.isNaN(d.getTime())) return '';
  return d.toLocaleDateString(locale === 'zh' ? 'zh-CN' : 'en-US', {
    month: 'short', day: 'numeric',
    ...(d.getFullYear() === new Date().getFullYear() ? {} : { year: 'numeric' }),
  });
}

const LINE = 'flex min-h-6 w-full min-w-0 items-center gap-2 text-left text-caption text-secondary';
const LINK = 'cursor-pointer hover:text-primary focus-visible:outline-none focus-visible:text-primary';

/** An agent's logo in the lines' 13px mark column, centred on it, so every
 *  text after a mark starts at the same place. */
function MarkGlyph({ slug }: { slug: string | null }) {
  return (
    <span className="flex w-[13px] shrink-0 justify-center" aria-hidden="true">
      {slug && <AgentGlyph slug={slug} size={16} />}
    </span>
  );
}

export default function SessionToolLine({ row, live }: {
  row: ToolRow;
  /** The turn is still going: a call with no result yet is running. */
  live: boolean;
}) {
  const t = useT();
  const { locale } = useLocale();
  const { projectId, sessions, open } = useContext(SessionLookupContext);
  const { projects, openSession } = useContext(AllProjectsContext);
  const [expanded, setExpanded] = useState(false);
  const call = row.session_tool;
  const running = live && row.result_status === 'pending';
  const kind = call?.kind;
  const result = running ? null : row.result_content;
  const found = useMemo(() => (kind === 'list' ? parseSessionSearch(result) : null), [kind, result]);
  const read = useMemo(() => (kind === 'read' ? parseSessionRead(result) : null), [kind, result]);
  if (!call) return null;

  /** One conversation as the line draws it: whose, where, and the way in. */
  const resolve = (s: FoundSession) => {
    const own = !s.project_id || s.project_id === projectId;
    const entry = own ? sessions.find((x) => x.session_id === s.session_id) : undefined;
    const project = projects.find((p) => p.project_id === s.project_id);
    const go = own
      ? entry && open && (() => open(s.session_id))
      : project && openSession && (() => openSession(project.project_id, s.session_id));
    return {
      key: `${s.project_id ?? ''}/${s.session_id}`,
      // The result says whose it was; older results do not.
      agent: s.agent ?? agentOf(entry),
      title: titleOf(entry?.name || s.name),
      project: project ? projectDisplayName(project, t)
        : s.project === NO_PROJECT ? t('project.scratchName') : s.project ?? '',
      date: dateText(s.last_activity_at, locale),
      go,
    };
  };
  const Mark = call.kind === 'read' ? MessageSquare : Search;
  const lead = running
    ? <Loader2 size={13} aria-hidden="true" className="shrink-0 animate-spin" />
    : <Mark size={13} aria-hidden="true" className="shrink-0 text-muted" />;

  if (call.kind === 'read') {
    // Before the result is in, only this project's own list can name it.
    const own = !read && call.uuid && (!call.project_id || call.project_id === projectId)
      ? sessions.find((s) => s.session_uuid === call.uuid || s.session_id === call.uuid)
      : undefined;
    const known = read ?? (own && { session_id: own.session_id, name: own.name ?? '', last_activity_at: null });
    const it = known ? resolve(known) : null;
    if (!it || !it.title) {
      return (
        <div data-testid="session-tool-read" data-running={running || undefined} className={LINE}>
          {lead}
          <span className="min-w-0 truncate">{t(running ? 'chat.sessionTool.readingOne' : 'chat.sessionTool.readOne')}</span>
        </div>
      );
    }
    return (
      <div data-testid="session-tool-read" data-running={running || undefined} className={LINE}>
        {lead}
        <span className="shrink-0">{t(running ? 'chat.sessionTool.reading' : 'chat.sessionTool.read')}</span>
        <button
          type="button"
          data-testid="session-tool-open"
          disabled={!it.go}
          title={it.title}
          onClick={it.go || undefined}
          className={`flex min-w-0 items-center gap-1.5 text-left text-primary ${it.go ? `${LINK} hover:underline underline-offset-2` : 'cursor-default'}`}
        >
          {it.agent && <AgentGlyph slug={it.agent} size={16} />}
          <span className="min-w-0 truncate">{it.title}</span>
        </button>
        {it.project && (
          <span data-testid="session-tool-project" title={it.project} className="min-w-0 max-w-[30%] shrink-0 truncate">{it.project}</span>
        )}
      </div>
    );
  }

  const rows = (found?.sessions ?? []).map(resolve);
  // Whose conversations came back, each agent once, in the matches' order.
  const agents = [...new Set(rows.map((r) => r.agent).filter((a): a is string => !!a))];
  const expandable = !!found && found.sessions.length > 0;
  const Chevron = expanded ? ChevronDown : ChevronRight;
  const line = (
    <>
      {lead}
      <span className="shrink-0">{t(running ? 'chat.sessionTool.searching' : 'chat.sessionTool.searched')}</span>
      {call.term && (
        <span data-testid="session-tool-term" title={call.term} className="min-w-0 truncate text-primary">{call.term}</span>
      )}
      {agents.length > 0 && (
        <span data-testid="session-tool-agents" className="flex shrink-0 items-center gap-1">
          {agents.map((a) => <AgentGlyph key={a} slug={a} size={16} />)}
        </span>
      )}
      {found && (
        <span data-testid="session-tool-count" className="shrink-0 whitespace-nowrap tabular-nums">
          {t(found.total === 1 ? 'chat.sessionTool.found.one' : 'chat.sessionTool.found.other', { n: found.total })}
        </span>
      )}
      {expandable && <Chevron size={12} aria-hidden="true" className="shrink-0 text-muted" />}
    </>
  );
  return (
    <div data-testid="session-tool-list" data-running={running || undefined}>
      {expandable ? (
        <button type="button" aria-expanded={expanded} onClick={() => setExpanded(!expanded)} className={`${LINE} ${LINK}`}>
          {line}
        </button>
      ) : <div className={LINE}>{line}</div>}
      {expandable && expanded && (
        <ul data-testid="session-tool-matches" className="m-0 grid list-none grid-cols-[13px_fit-content(60%)_fit-content(30%)_auto] justify-start gap-x-2 p-0">
          {rows.map((r) => {
            const title = r.title || t('workbench.card.untitled');
            return (
              <li key={r.key} className="col-span-full grid grid-cols-subgrid">
                <button
                  type="button"
                  disabled={!r.go}
                  onClick={r.go || undefined}
                  title={title}
                  className={`col-span-full -mx-1.5 grid min-h-6 grid-cols-subgrid items-center rounded-md px-1.5 text-left text-caption text-primary max-md:min-h-11 ${
                    r.go ? 'cursor-pointer hover:bg-card-hover/50 focus-visible:outline-none focus-visible:bg-card-hover/50' : 'cursor-default'}`}
                >
                  <MarkGlyph slug={r.agent} />
                  <span className="min-w-0 truncate">{title}</span>
                  <span data-testid="session-tool-project" title={r.project || undefined} className="min-w-0 truncate text-secondary">{r.project}</span>
                  <span className="whitespace-nowrap tabular-nums text-secondary">{r.date}</span>
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
