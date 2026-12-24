// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * One quiet line for a conversation search: Orbital's `list_sessions` /
 * `read_session`, called by whichever agent holds the chat. The generic tool
 * row said `mcp__orbital__list_sessions · Used tool`; this one says what
 * happened in the app's words.
 *
 *   list   ⌕ Searched conversations  "gift wrapping"  3    (opens to the matches)
 *   read   ▭ Read  [logo] Title                            (the title opens it)
 *
 * The matches and the title resolve against the project's own session list
 * (SessionLookupContext). What cannot be resolved is left out: no result →
 * the line alone, no known title → "Read a conversation".
 */

import { createContext, useContext, useState } from 'react';
import { ChevronDown, ChevronRight, Loader2, MessageSquare, Search } from './icons';
import { useT } from '../i18n/useT';
import { useLocale } from '../i18n/LocaleContext';
import type { SessionListEntry } from '../types';
import type { DisplayItem } from '../utils/chatTransform';
import { parseSessionSearch } from '../utils/sessionTools';
import { MAIN_AGENT_HANDLE } from '../utils/agentIcons';
import { classifySessionName } from '../lib/sessionLabel';
import AgentGlyph from './welcome/AgentGlyph';

type ToolRow = Extract<DisplayItem, { type: 'tool_call_row' }>;

export interface SessionLookup {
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

export default function SessionToolLine({ row, live }: {
  row: ToolRow;
  /** The turn is still going: a call with no result yet is running. */
  live: boolean;
}) {
  const t = useT();
  const { locale } = useLocale();
  const { sessions, open } = useContext(SessionLookupContext);
  const [expanded, setExpanded] = useState(false);
  const call = row.session_tool;
  if (!call) return null;
  const running = live && row.result_status === 'pending';
  const Mark = call.kind === 'read' ? MessageSquare : Search;
  const lead = running
    ? <Loader2 size={13} aria-hidden="true" className="shrink-0 animate-spin" />
    : <Mark size={13} aria-hidden="true" className="shrink-0 text-muted" />;

  if (call.kind === 'read') {
    const entry = call.uuid
      ? sessions.find((s) => s.session_uuid === call.uuid || s.session_id === call.uuid)
      : undefined;
    const title = titleOf(entry?.name);
    if (!entry || !title) {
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
          disabled={!open}
          title={title}
          onClick={() => open?.(entry.session_id)}
          className={`flex min-w-0 items-center gap-1.5 text-left text-primary ${open ? `${LINK} hover:underline underline-offset-2` : 'cursor-default'}`}
        >
          <AgentGlyph slug={agentOf(entry) ?? MAIN_AGENT_HANDLE} size={16} />
          <span className="min-w-0 truncate">{title}</span>
        </button>
      </div>
    );
  }

  const found = running ? null : parseSessionSearch(row.result_content);
  const rows = (found?.sessions ?? []).map((s) => {
    const entry = sessions.find((x) => x.session_id === s.session_id);
    return { id: s.session_id, known: !!entry, agent: agentOf(entry),
      title: titleOf(entry?.name || s.name) || t('workbench.card.untitled'), date: dateText(s.last_activity_at, locale) };
  });
  const expandable = rows.length > 0;
  const Chevron = expanded ? ChevronDown : ChevronRight;
  const line = (
    <>
      {lead}
      <span className="shrink-0">{t(running ? 'chat.sessionTool.searching' : 'chat.sessionTool.searched')}</span>
      {call.term && (
        <span data-testid="session-tool-term" title={call.term} className="min-w-0 truncate text-primary">{call.term}</span>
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
        <ul data-testid="session-tool-matches" className="m-0 mb-1 flex list-none flex-col p-0">
          {rows.map((r) => {
            const go = open && r.known ? () => open(r.id) : undefined;
            return (
              <li key={r.id}>
                <button
                  type="button"
                  disabled={!go}
                  onClick={go}
                  title={r.title}
                  className={`grid min-h-8 w-full grid-cols-[16px_minmax(0,1fr)_auto] items-center gap-2.5 rounded-md px-1.5 -mx-1.5 box-content text-left text-body text-primary max-md:min-h-11 ${
                    go ? 'cursor-pointer hover:bg-card-hover/50 focus-visible:outline-none focus-visible:bg-card-hover/50' : 'cursor-default'}`}
                >
                  {r.agent ? <AgentGlyph slug={r.agent} size={16} /> : <span aria-hidden="true" />}
                  <span className="min-w-0 truncate">{r.title}</span>
                  <span className="whitespace-nowrap text-caption tabular-nums text-secondary">{r.date}</span>
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
