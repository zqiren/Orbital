// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * ⌘K / Ctrl+K, or the sidebar's search icon: a search box for projects and
 * sessions (2026-12-19; sessions since 2026-12-24, when the session column's
 * own search went with the column).
 *
 * A small box over the app, centred across the window, its field fixed in
 * place so the list grows downwards while typing. Empty, it lists every
 * project in the project list's order; typing keeps the projects whose name
 * or folder name contains the text, then every session of any project whose
 * title does, newest first (an automation's runs are one row, its newest
 * match). Typing "No project" itself lists every session with no project:
 * they have no row in the sidebar (2026-12-24). ↑/↓ move, Enter opens, Esc, a click outside or ⌘K again closes it
 * and gives focus back. Nothing matching lists nothing.
 *
 * The session lists are read when the box opens, a few projects at a time,
 * and shown as they arrive; what this visit already loaded is there at once.
 * A project row shows its folder path only when another project has the same
 * name. The key does nothing on a touch-only device (no keyboard).
 * Portalled to <body>: inside an overflow box WKWebView clips a fixed layer.
 */
import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { createPortal } from 'react-dom';
import { MessageSquare, Search } from './icons';
import type { AgentRunStatus, Project, SessionListEntry } from '../types';
import { useT } from '../i18n/useT';
import type { StringKey } from '../i18n/strings';
import { projectDisplayName } from '../utils/projectDisplayName';
import { getProjectDotColor } from '../utils/projectStatus';
import { matchRange, searchSessions, sessionSearchTitle } from '../utils/sessionGroups';
import { formatRelativeTime } from '../utils/relativeTime';
import { cachedSessions, fetchSessions } from '../hooks/useSessions';
import { sessionRowState } from './sessionStatus';
import { useAppShortcut } from '../hooks/usePanelShortcuts';
import ProjectMark, { projectMarkState, type ProjectMarkState } from './ProjectMark';

export interface SearchItem {
  kind: 'project' | 'session';
  /** The project's or the session's id. */
  id: string;
  /** A session's project. */
  projectId?: string;
  session?: SessionListEntry;
  label: string;
  /** Matched besides the label (a project's folder name). */
  alias: string;
  /** Shown muted after the label (a shared name's folder path, a session's
   *  project). */
  detail?: string;
}

function folderName(path: string): string {
  const parts = path.split(/[\\/]+/).filter(Boolean);
  return parts[parts.length - 1] ?? '';
}

/** The project list's rows, in its order (Quick Tasks is not one). */
export function projectSearchItems(projects: Project[], t: (k: StringKey) => string): SearchItem[] {
  const regular = projects.filter((p) => !p.is_scratch);
  const count = new Map<string, number>();
  const labels = regular.map((p) => projectDisplayName(p, t));
  for (const l of labels) {
    const k = l.trim().toLocaleLowerCase();
    count.set(k, (count.get(k) ?? 0) + 1);
  }
  return regular.map((p, i) => ({
    kind: 'project',
    id: p.project_id,
    label: labels[i],
    alias: folderName(p.workspace ?? ''),
    detail: (count.get(labels[i].trim().toLocaleLowerCase()) ?? 0) > 1 ? p.workspace : undefined,
  }));
}

/** Case-insensitive substring of the label or the alias; order kept. */
export function filterSearchItems(items: SearchItem[], query: string): SearchItem[] {
  const q = query.trim().toLocaleLowerCase();
  if (!q) return items;
  return items.filter(
    (it) => it.label.toLocaleLowerCase().includes(q) || it.alias.toLocaleLowerCase().includes(q),
  );
}

/** Most session rows drawn: past it a longer query is the way on. */
const MAX_SESSION_HITS = 100;
/** Session lists read at once while the box is open. */
const LIST_CONCURRENCY = 4;

/** Every session of any project whose title contains `query`, newest first;
 *  every session with no project when `query` is that label. */
export function sessionSearchItems(
  projects: readonly Project[],
  lists: ReadonlyMap<string, readonly SessionListEntry[]>,
  query: string,
  t: (k: StringKey) => string,
): SearchItem[] {
  if (!query.trim()) return [];
  const noProject = t('newSession.noProject');
  const all = query.trim().toLocaleLowerCase() === noProject.toLocaleLowerCase();
  const at = (s: SessionListEntry) => Date.parse(s.last_activity_at ?? '') || 0;
  const hitsOf = (p: Project) => {
    const list = lists.get(p.project_id) ?? [];
    return all && p.is_scratch ? list.filter((s) => s.origin !== 'memory') : searchSessions(list, query);
  };
  return projects.flatMap((p) => hitsOf(p).map((session): SearchItem => ({
    kind: 'session',
    id: session.session_id,
    projectId: p.project_id,
    session,
    label: sessionSearchTitle(session) || t('workbench.card.untitled'),
    alias: '',
    detail: p.is_scratch ? noProject : projectDisplayName(p, t),
  }))).sort((a, b) => at(b.session!) - at(a.session!)).slice(0, MAX_SESSION_HITS);
}

/** Every project's session list, filled in as the answers arrive. */
function useAllSessionLists(projects: readonly Project[]): ReadonlyMap<string, readonly SessionListEntry[]> {
  const [lists, setLists] = useState<ReadonlyMap<string, readonly SessionListEntry[]>>(() => {
    const out = new Map<string, readonly SessionListEntry[]>();
    for (const p of projects) {
      const cached = cachedSessions(p.project_id);
      if (cached) out.set(p.project_id, cached);
    }
    return out;
  });
  const [ids] = useState(() => projects.map((p) => p.project_id));
  useEffect(() => {
    let live = true;
    const queue = [...ids];
    const next = async (): Promise<void> => {
      const id = queue.shift();
      if (id === undefined || !live) return;
      try {
        const rows = await fetchSessions(id);
        if (live) setLists((prev) => new Map(prev).set(id, rows));
      } catch {
        // this project's sessions stay as loaded before, if at all
      }
      return next();
    };
    for (let i = 0; i < LIST_CONCURRENCY; i++) void next();
    return () => { live = false; };
  }, [ids]);
  return lists;
}

function touchOnly(): boolean {
  try {
    return typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      && window.matchMedia('(hover: none) and (pointer: coarse)').matches;
  } catch {
    return false;
  }
}

interface ProjectSearchProps {
  projects: Project[];
  agentStatuses: Record<string, AgentRunStatus>;
  pendingApprovals: Record<string, number>;
  subAgentsRunning?: Record<string, boolean>;
  /** Opens a project exactly as its row in the project list does. */
  onOpenProject: (id: string) => void;
  onOpenSession: (projectId: string, sessionId: string) => void;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export default function ProjectSearch(props: ProjectSearchProps) {
  const { open, onOpenChange } = props;
  const [touch] = useState(touchOnly);
  useAppShortcut('search', touch ? undefined : () => onOpenChange(!open));
  if (!open) return null;
  return <SearchBox {...props} onClose={() => onOpenChange(false)} />;
}

function Label({ text, query }: { text: string; query: string }) {
  const r = query ? matchRange(text, query) : null;
  if (!r) return <>{text}</>;
  return (
    <>
      {text.slice(0, r.start)}
      <mark>{text.slice(r.start, r.end)}</mark>
      {text.slice(r.end)}
    </>
  );
}

const optionId = (it: SearchItem) =>
  (it.kind === 'project' ? `project-search-${it.id}` : `project-search-${it.projectId}-${it.id}`);

const SearchRow = memo(function SearchRow({ item, index, on, state, query, onHover, onPick }: {
  item: SearchItem;
  index: number;
  on: boolean;
  /** A project's mark; a session draws its own. */
  state?: ProjectMarkState;
  query: string;
  onHover: (i: number) => void;
  onPick: (it: SearchItem) => void;
}) {
  const t = useT();
  const { session } = item;
  return (
    <div
      id={optionId(item)}
      role="option"
      aria-selected={on}
      data-index={index}
      data-testid={`${item.kind}-search-row-${item.id}`}
      onMouseMove={() => { if (!on) onHover(index); }}
      onMouseDown={(e) => e.preventDefault()}
      onClick={() => onPick(item)}
      className={`flex h-8 cursor-default items-center gap-2.5 rounded-[var(--r-small)] px-2.5 text-body text-primary [content-visibility:auto] [contain-intrinsic-size:auto_32px] ${
        on ? 'bg-card-hover' : ''
      } [&_mark]:bg-transparent [&_mark]:font-medium [&_mark]:text-primary`}
    >
      {session ? (
        <span className="flex w-3.5 shrink-0 items-center justify-center text-muted">
          {sessionRowState(session, false).kind === 'working'
            ? <span className="session-spin" aria-hidden="true" />
            : <MessageSquare size={13} aria-hidden="true" />}
        </span>
      ) : (
        <ProjectMark projectId={item.id} state={state ?? 'idle'} />
      )}
      {/* A shared name leaves room for its path, which tells them apart. */}
      <span className={`min-w-0 truncate ${session ? 'flex-1' : item.detail ? 'max-w-[55%] shrink-0' : 'shrink'}`}>
        <Label text={item.label} query={query} />
      </span>
      {session && (
        <>
          <span data-testid="session-search-project" className="max-w-[35%] shrink-0 truncate text-caption text-muted">{item.detail}</span>
          <span className="w-14 shrink-0 text-right text-micro tabular-nums text-muted">
            {formatRelativeTime(session.last_activity_at, t)}
          </span>
        </>
      )}
      {!session && item.detail && (
        <span
          dir="rtl"
          data-testid="project-search-path"
          className="min-w-0 flex-1 truncate text-left text-caption text-muted"
        >
          <bdi dir="ltr">{item.detail}</bdi>
        </span>
      )}
    </div>
  );
});

function SearchBox({
  projects,
  agentStatuses,
  pendingApprovals,
  subAgentsRunning = {},
  onOpenProject,
  onOpenSession,
  onClose,
}: ProjectSearchProps & { onClose: () => void }) {
  const t = useT();
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const composing = useRef(false);
  const [text, setText] = useState('');
  const [query, setQuery] = useState('');
  const [active, setActive] = useState(0);

  const items = useMemo(() => projectSearchItems(projects, t), [projects, t]);
  const lists = useAllSessionLists(projects);
  const hits = useMemo(
    () => [...filterSearchItems(items, query), ...sessionSearchItems(projects, lists, query, t)],
    [items, query, projects, lists, t],
  );
  const current = Math.min(active, Math.max(0, hits.length - 1));

  // Focus the field; give focus back to where it was on close.
  useLayoutEffect(() => {
    const prev = document.activeElement as HTMLElement | null;
    inputRef.current?.focus({ preventScroll: true });
    return () => {
      if (prev && prev !== document.body && prev.isConnected) prev.focus({ preventScroll: true });
    };
  }, []);

  useEffect(() => {
    const row = listRef.current?.querySelector<HTMLElement>(`[data-index="${current}"]`);
    row?.scrollIntoView?.({ block: 'nearest' });
  }, [current]);

  function updateQuery(v: string) {
    setQuery(v);
    setActive(0);
  }

  function openItem(it: SearchItem | undefined) {
    if (!it) return;
    onClose();
    if (it.kind === 'session') onOpenSession(it.projectId!, it.id);
    else onOpenProject(it.id);
  }
  // Rows are memoized (300 projects re-render on every keystroke otherwise):
  // their click handler is stable and reads the latest `openItem`.
  const openRef = useRef(openItem);
  openRef.current = openItem;
  const pick = useCallback((it: SearchItem) => openRef.current(it), []);
  const trimmed = query.trim();

  function onKeyDown(e: KeyboardEvent<HTMLInputElement>) {
    if (composing.current || e.nativeEvent.isComposing || e.keyCode === 229) return;
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      if (hits.length === 0) return;
      const step = e.key === 'ArrowDown' ? 1 : -1;
      setActive(Math.min(hits.length - 1, Math.max(0, current + step)));
    } else if (e.key === 'Enter') {
      e.preventDefault();
      openItem(hits[current]);
    } else if (e.key === 'Escape') {
      // Esc is the box's alone: nothing under it un-maximizes or goes back.
      e.preventDefault();
      e.stopPropagation();
      onClose();
    } else if (e.key === 'Tab') {
      e.preventDefault();
    }
  }

  const label = t('projectSearch.placeholder');
  const listId = 'project-search-list';
  return createPortal(
    <div
      data-testid="project-search"
      className="fixed inset-0 z-[140] flex justify-center bg-black/10 dark:bg-black/30"
      onPointerDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={label}
        data-testid="project-search-box"
        className="surface-float-pop mt-[max(56px,14vh)] flex h-fit max-h-[calc(100dvh-max(56px,14vh)-24px)] w-[min(520px,calc(100vw-48px))] flex-col overflow-hidden animate-[session-pop_120ms_ease-out] motion-reduce:animate-none"
      >
        <label className="flex h-12 shrink-0 items-center gap-2.5 px-4">
          <Search size={16} aria-hidden="true" className="shrink-0 text-muted" />
          <input
            ref={inputRef}
            type="text"
            role="combobox"
            aria-expanded={hits.length > 0}
            aria-controls={listId}
            aria-activedescendant={hits[current] ? optionId(hits[current]) : undefined}
            aria-autocomplete="list"
            aria-label={label}
            placeholder={label}
            value={text}
            spellCheck={false}
            autoComplete="off"
            data-testid="project-search-input"
            onChange={(e) => {
              setText(e.target.value);
              if (!composing.current && !(e.nativeEvent as InputEvent).isComposing) updateQuery(e.target.value);
            }}
            onCompositionStart={() => { composing.current = true; }}
            onCompositionEnd={(e) => {
              composing.current = false;
              updateQuery(e.currentTarget.value);
            }}
            onKeyDown={onKeyDown}
            className="min-w-0 flex-1 border-0 bg-transparent p-0 text-title font-normal text-primary outline-none placeholder:text-muted"
          />
        </label>
        {hits.length > 0 && (
          <div
            ref={listRef}
            id={listId}
            role="listbox"
            aria-label={label}
            data-testid="project-search-list"
            className="min-h-0 max-h-[360px] overflow-y-auto px-1.5 pb-1.5"
          >
            {hits.map((it, i) => (
              <SearchRow
                key={`${it.kind}:${it.projectId ?? ''}:${it.id}`}
                item={it}
                index={i}
                on={i === current}
                state={it.kind === 'project'
                  ? projectMarkState(getProjectDotColor(it.id, agentStatuses, pendingApprovals, subAgentsRunning)) : undefined}
                query={trimmed}
                onHover={setActive}
                onPick={pick}
              />
            ))}
          </div>
        )}
      </div>
    </div>,
    document.body,
  );
}
