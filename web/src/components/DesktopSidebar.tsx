// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * DesktopSidebar — the one left column (2026-12-24). It is the same column on
 * every route: Workbench, To-do, Artifacts and People, then the projects, each
 * opening in place to its conversations. It replaces the project list that
 * folded to a 20px strip and the session column that took its place, so a
 * conversation in any project is one click from anywhere.
 *
 * A project row: the name goes to the project's page and folds or unfolds the
 * row; the folder only folds and unfolds, moving the user nowhere (on hover it
 * turns into the chevron); "+" opens the page to start a conversation, and an
 * open project always shows it; "…" and a right-click offer
 * Automations and Settings (on hover, as is a folded project's +); dragging
 * reorders. Sessions
 * with no project are not listed here: they are on the New session page and
 * in the search. Which conversations show, the highlight and the name's
 * weight: utils/sidebarRows. What the device remembers: utils/sidebarState.
 *
 * Nothing folds the column by itself. ⌘B / Ctrl+B does (SidebarRail).
 *
 * The phone keeps its own list (Sidebar).
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ChevronDown, ChevronRight, Clock, Files, FolderInput, FolderOpen, FolderPlus, LayoutGrid, ListFilter,
  ListTodo, Loader2, MoreHorizontal, Plus, Search, Settings, Smartphone, Users, type LucideIcon,
} from './icons';
import type { AgentRunStatus, Project, SessionListEntry } from '../types';
import type { Route } from '../route';
import { useT } from '../i18n/useT';
import { projectDisplayName } from '../utils/projectDisplayName';
import { getProjectDotColor } from '../utils/projectStatus';
import type { SessionFilter } from '../utils/sessionGroups';
import { projectNameWeight, sidebarCurrent } from '../utils/sidebarRows';
import {
  readActiveOnly, readKind, readOpenProjects, writeActiveOnly, writeKind, writeOpenProjects,
} from '../utils/sidebarState';
import ProjectMark, { projectMarkState } from './ProjectMark';
import { ComposeIcon } from './newsession/ComposeIcon';
import { newSessionShortcutLabel } from '../hooks/useHomeShortcut';
import { appShortcutAria } from '../hooks/usePanelShortcuts';
import ProjectReorder, { SortableProjectRow } from './sidebar/ProjectReorder';
import ProjectConversations from './sidebar/ProjectConversations';
import SideMenu, { type SideMenuItem } from './sidebar/SideMenu';
import { DesktopFootLine, SidebarNotices, type SidebarConnection } from './sidebar/SidebarParts';
import { useUpdatePillShown } from './UpdatePill';
import { AgentUpdateCount } from './AgentUpdateCard';
import type { AgentUpdates } from '../hooks/useAgentUpdates';
import './newsession/newsession.css';
import './sidebar/sidebar.css';

export interface DesktopSidebarProps {
  projects: Project[];
  agentStatuses: Record<string, AgentRunStatus>;
  statusSummaries: Record<string, string>;
  pendingApprovals: Record<string, number>;
  subAgentsRunning: Record<string, boolean>;
  /** Per project: conversations with a reply the user has not checked. */
  unreadCounts: Record<string, number>;
  route: Route;
  connectionState: SidebarConnection;
  agentUpdates: AgentUpdates;
  /** Something that arrived by itself waits on the user (Workbench's dot). */
  waiting: boolean;
  todoCount: number;
  /** A session needs the user (To-do's dot). */
  todoNeedsYou: boolean;
  /** Someone asks to connect (People's dot). */
  peopleAsking: boolean;
  importing: boolean;
  importFailed: boolean;
  /** Only this many of them failed; absent = the whole import. */
  importLeft?: number;
  importBlocked?: string[];
  onRetryImport: () => void;
  onDismissImportFailure: () => void;
  onSearch: () => void;
  onNewSession: () => void;
  onWorkbench: () => void;
  onTodo: () => void;
  onArtifacts: () => void;
  onPeople: () => void;
  onSettings: () => void;
  onNewProject: () => void;
  /** Absent while an import is out. */
  onImportProjects?: () => void;
  onReorderProjects: (orderedIds: string[]) => Promise<unknown>;
  onOpenProject: (projectId: string) => void;
  /** The project's page with its composer focused. */
  onNewInProject: (projectId: string) => void;
  onOpenAutomations: (projectId: string) => void;
  onOpenProjectSettings: (projectId: string) => void;
  onOpenSession: (projectId: string, sessionId: string) => void;
  onSessionDeleted: (projectId: string, sessionId: string, remaining: SessionListEntry[]) => void;
  onSessionMoved: (projectId: string, sessionId: string, toProjectId: string) => void;
}

type Menu =
  | { kind: 'add' | 'filter'; anchor: HTMLElement }
  | { kind: 'project'; projectId: string; anchor: HTMLElement | { x: number; y: number } };

function NavRow({ icon: Icon, label, current, dot, count, countLabel, onClick, testId }: {
  icon: LucideIcon;
  label: string;
  current: boolean;
  dot?: boolean;
  count?: number;
  countLabel?: string;
  onClick: () => void;
  testId: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      data-testid={testId}
      aria-current={current ? 'page' : undefined}
      className={`side-row side-nav${current ? ' is-sel' : ''}`}
    >
      <span className="side-ic">
        <Icon size={14} aria-hidden="true" />
        {dot && <span data-testid={`${testId}-dot`} aria-hidden="true" className="side-dot" />}
      </span>
      <span className="min-w-0 flex-1 truncate">{label}</span>
      {!!count && (
        <span
          data-testid={`${testId}-count`}
          aria-label={countLabel}
          className="mr-1 shrink-0 rounded-full bg-chrome-badge px-1.5 py-[3px] text-micro font-medium leading-none tabular-nums text-secondary"
        >
          {count}
        </span>
      )}
    </button>
  );
}

const KINDS: { id: SessionFilter; labelKey: 'sessionSidebar.filter.all' | 'sessionSidebar.filter.chats' | 'sessionSidebar.automations' }[] = [
  { id: 'all', labelKey: 'sessionSidebar.filter.all' },
  { id: 'chats', labelKey: 'sessionSidebar.filter.chats' },
  { id: 'automations', labelKey: 'sessionSidebar.automations' },
];

export default function DesktopSidebar(props: DesktopSidebarProps) {
  const {
    projects, agentStatuses, statusSummaries, pendingApprovals, subAgentsRunning, unreadCounts, route,
  } = props;
  const t = useT();
  const regular = useMemo(() => projects.filter((p) => !p.is_scratch), [projects]);
  const regularIds = useMemo(() => regular.map((p) => p.project_id), [regular]);

  // Which projects are open. Until something is opened or folded here, the
  // first project is.
  const [chosen, setChosen] = useState<readonly string[] | null>(readOpenProjects);
  const open = useMemo(() => new Set(chosen ?? regularIds.slice(0, 1)), [chosen, regularIds]);
  const setOpen = useCallback((projectId: string, on: boolean) => {
    if (open.has(projectId) === on) return;
    const next = on ? [...open, projectId] : [...open].filter((id) => id !== projectId);
    setChosen(next);
    writeOpenProjects(next);
  }, [open]);

  // Arriving at a project's page or at a conversation opens its project,
  // wherever the click was. Folding it afterwards holds until the next move.
  const here = route.name === 'project' && route.page === undefined
    && regularIds.includes(route.projectId)
    ? { projectId: route.projectId, key: `${route.projectId}\u0000${route.sessionId ?? ''}` } : null;
  const arrivedRef = useRef<string | null>(null);
  useEffect(() => {
    if (!here) {
      if (route.name !== 'project') arrivedRef.current = null;
      return;
    }
    if (arrivedRef.current === here.key) return;
    arrivedRef.current = here.key;
    setOpen(here.projectId, true);
  }, [here?.key, route.name, setOpen]); // eslint-disable-line react-hooks/exhaustive-deps

  // The name: to the page, with its conversations showing. On that page
  // already, it folds or unfolds them. The second half of a double-click that
  // moved the user is dropped: it would fold what the first half opened.
  const movedByClickRef = useRef<string | null>(null);
  function clickName(projectId: string, clicks: number) {
    if (clicks > 1 && movedByClickRef.current === projectId) return;
    if (here?.key === `${projectId}\u0000`) {
      movedByClickRef.current = null;
      setOpen(projectId, !open.has(projectId));
      return;
    }
    movedByClickRef.current = projectId;
    setOpen(projectId, true);
    props.onOpenProject(projectId);
  }

  const current = sidebarCurrent(route, (id) => open.has(id));

  const [activeOnly, setActiveOnly] = useState(readActiveOnly);
  const [kind, setKind] = useState<SessionFilter>(readKind);
  const [menu, setMenu] = useState<Menu | null>(null);
  // Whether the projects are scrolled under the fixed rows: draws the line there.
  const [scrolled, setScrolled] = useState(false);
  const closeMenu = useCallback(() => setMenu(null), []);
  // A closed agent update card leaves its run in the footer line.
  const updateRun = props.agentUpdates.hidden
    && (props.agentUpdates.view === 'updating' || props.agentUpdates.view === 'waiting');
  const updatePillShown = useUpdatePillShown();

  // One selection on the screen: ticking in another project starts over.
  const [selectingIn, setSelectingIn] = useState<string | null>(null);
  const [foot, setFoot] = useState<HTMLDivElement | null>(null);

  function renderProject(project: Project) {
    const id = project.project_id;
    const isOpen = open.has(id);
    const name = projectDisplayName(project, t);
    const selected = current?.kind === 'project' && current.projectId === id;
    const status = projectMarkState(getProjectDotColor(id, agentStatuses, pendingApprovals, subAgentsRunning));
    // Open, its conversations carry their own marks. Folded, the corner says
    // the most urgent thing inside.
    const mark = status === 'idle' && (unreadCounts[id] ?? 0) > 0 ? 'unread' : status;
    const menuHere = menu?.kind === 'project' && menu.projectId === id;
    const row = (
      <div
        data-testid={`sidebar-project-${id}`}
        data-tour={selected ? 'project-header' : undefined}
        className={`side-row side-project${selected ? ' is-sel' : ''}${menuHere ? ' has-menu' : ''}`}
        onContextMenu={(e) => {
          e.preventDefault();
          setMenu({ kind: 'project', projectId: id, anchor: { x: e.clientX, y: e.clientY } });
        }}
      >
        <button
          type="button"
          data-testid={`sidebar-fold-${id}`}
          aria-expanded={isOpen}
          aria-label={t(isOpen ? 'sidebar.fold' : 'sidebar.unfold', { name })}
          data-tip={t(isOpen ? 'sidebar.fold.tip' : 'sidebar.unfold.tip')}
          onClick={() => setOpen(id, !isOpen)}
          className="side-ic side-fold"
        >
          <span className="side-ic-rest">
            {isOpen
              ? <FolderOpen size={14} className="text-muted" aria-hidden="true" />
              : <ProjectMark projectId={id} state={mark} />}
          </span>
          <span className="side-ic-hover">
            {isOpen ? <ChevronDown size={14} aria-hidden="true" /> : <ChevronRight size={14} aria-hidden="true" />}
          </span>
        </button>
        <button
          type="button"
          data-testid={`sidebar-project-name-${id}`}
          aria-current={selected ? 'page' : undefined}
          title={[name, statusSummaries[id]].filter(Boolean).join('\n')}
          aria-expanded={isOpen}
          onClick={(e) => clickName(id, e.detail)}
          className="side-name"
          style={{ fontWeight: projectNameWeight(name) }}
        >
          <span className="block truncate">{name}</span>
        </button>
        <button
          type="button"
          data-testid={`sidebar-project-more-${id}`}
          aria-label={`${name} · ${t('sessionItem.more')}`}
          aria-haspopup="menu"
          aria-expanded={menuHere}
          data-tip={menuHere ? undefined : t('sessionItem.more')}
          onClick={(e) => {
            const anchor = e.currentTarget;
            setMenu(menuHere ? null : { kind: 'project', projectId: id, anchor });
          }}
          className="side-more"
        >
          <MoreHorizontal size={14} aria-hidden="true" />
        </button>
        {/* Last, so it stays put when "…" shows beside it. */}
        <button
          type="button"
          data-testid={`sidebar-project-new-${id}`}
          aria-label={`${name} · ${t('sessionSidebar.newSessionRow')}`}
          data-tip={t('sessionSidebar.newSessionRow')}
          onClick={() => {
            setOpen(id, true);
            props.onNewInProject(id);
          }}
          className={`side-more${isOpen ? ' is-kept' : ''}`}
        >
          <Plus size={14} aria-hidden="true" />
        </button>
      </div>
    );
    const conversations = isOpen && (
      <ProjectConversations
        projectId={id}
        projects={projects}
        openId={route.name === 'project' && route.projectId === id ? route.sessionId ?? null : null}
        current={current?.kind === 'conversation' && current.projectId === id}
        activeOnly={activeOnly}
        kind={kind}
        onOpen={props.onOpenSession}
        onDeleted={props.onSessionDeleted}
        onMoved={props.onSessionMoved}
        onNew={props.onNewInProject}
        selectionHere={selectingIn === id}
        onSelectionStart={setSelectingIn}
        foot={foot}
      />
    );
    return { row, conversations, isOpen };
  }

  const menuItems: SideMenuItem[] = !menu ? []
    : menu.kind === 'project' ? [
      { id: 'automations', label: t('sessionSidebar.automations'), icon: Clock, onPick: () => props.onOpenAutomations(menu.projectId) },
      { id: 'settings', label: t('sidebar.settings'), icon: Settings, onPick: () => props.onOpenProjectSettings(menu.projectId) },
    ] : menu.kind === 'add' ? [
      { id: 'new', label: t('createProject.title'), icon: FolderPlus, onPick: props.onNewProject },
      ...(props.onImportProjects
        ? [{ id: 'import', label: t('importProjects.menuItem'), icon: FolderInput, onPick: props.onImportProjects }] : []),
    ] : KINDS.map(({ id, labelKey }) => ({
      id, label: t(labelKey), checked: kind === id, onPick: () => { setKind(id); writeKind(id); },
    }));

  const kindLabel = kind === 'all' ? null : t(KINDS.find((k) => k.id === kind)!.labelKey);
  const filterLabel = [t('sidebar.filterActive'), kindLabel].filter(Boolean).join(' · ');

  return (
    <aside data-testid="app-sidebar" className="side-col pt-chrome">
      <div className="side-brand">
        <img src="/icon-192.png" alt="" aria-hidden="true" className="h-5 w-5 shrink-0" />
        <span className="flex-1 text-title font-semibold text-primary">{t('sidebar.wordmark')}</span>
        <button
          type="button"
          data-testid="sidebar-search"
          aria-label={t('projectSearch.placeholder')}
          data-tip={t('projectSearch.placeholder')}
          data-tip-keys="mod+k"
          aria-keyshortcuts={appShortcutAria('search')}
          onClick={props.onSearch}
          className="thin-ic side-ib"
        >
          <Search size={16} aria-hidden="true" />
        </button>
        <button
          type="button"
          data-testid="sidebar-new-session"
          aria-label={t('newSession.title')}
          data-tip={t('newSession.title')}
          aria-current={route.name === 'list' ? 'page' : undefined}
          aria-keyshortcuts={newSessionShortcutLabel() === '⌘N' ? 'Meta+N' : 'Control+N'}
          onClick={props.onNewSession}
          className={`thin-ic side-ib${route.name === 'list' ? ' is-on' : ''}`}
        >
          <ComposeIcon size={17} />
        </button>
      </div>

      <nav className="side-body">
        {/* Workbench, To-do, Artifacts, People and the Projects row stay put; the projects scroll under them. */}
        <div className={`side-pinned${scrolled ? ' is-scrolled' : ''}`} data-testid="sidebar-pinned">
          <NavRow
            icon={LayoutGrid} label={t('workbench.title')} testId="sidebar-workbench"
            current={route.name === 'workbench'} dot={props.waiting && route.name !== 'workbench'}
            onClick={props.onWorkbench}
          />
          <NavRow
            icon={ListTodo} label={t('todo.title')} testId="sidebar-todo"
            current={route.name === 'todo'} dot={props.todoNeedsYou} count={props.todoCount}
            countLabel={props.todoCount === 1 ? t('todo.count.aria.one') : t('todo.count.aria.other', { n: props.todoCount })}
            onClick={props.onTodo}
          />
          <NavRow
            icon={Files} label={t('artifacts.title')} testId="sidebar-artifacts"
            current={route.name === 'artifacts'} onClick={props.onArtifacts}
          />
          <NavRow
            icon={Users} label={t('people.title')} testId="sidebar-people"
            current={route.name === 'people'} dot={props.peopleAsking} onClick={props.onPeople}
          />

          <div className="side-label">
            <span className="type-label flex-1 text-secondary">{t('sidebar.projects')}</span>
            {props.importing && (
              <Loader2
                size={12}
                role="status"
                aria-label={t('sidebar.import.running')}
                data-testid="sidebar-import-spinner"
                className="mr-1.5 h-3 w-3 animate-spin text-secondary motion-reduce:animate-none"
              />
            )}
            {/* On: running and unread only. A right-click holds the kind the
                session column's filter had (all, chats, automations). */}
            <button
              type="button"
              data-testid="sidebar-filter"
              aria-pressed={activeOnly}
              aria-label={filterLabel}
              data-tip={menu?.kind === 'filter' ? undefined : filterLabel}
              onClick={() => { setActiveOnly(!activeOnly); writeActiveOnly(!activeOnly); }}
              onContextMenu={(e) => {
                e.preventDefault();
                setMenu({ kind: 'filter', anchor: e.currentTarget });
              }}
              className={`thin-ic side-ib is-small${activeOnly || kind !== 'all' ? ' is-filtering' : ''}`}
            >
              <ListFilter size={14} aria-hidden="true" />
            </button>
            <button
              type="button"
              data-testid="sidebar-add"
              aria-label={t('createProject.title')}
              data-tip={menu?.kind === 'add' ? undefined : t('createProject.title')}
              aria-haspopup="menu"
              aria-expanded={menu?.kind === 'add'}
              onClick={(e) => {
                const anchor = e.currentTarget;
                setMenu(menu?.kind === 'add' ? null : { kind: 'add', anchor });
              }}
              className={`thin-ic side-ib is-small${menu?.kind === 'add' ? ' is-on' : ''}`}
            >
              <Plus size={14} aria-hidden="true" />
            </button>
          </div>
        </div>

        <div
          className="side-scroll"
          data-testid="sidebar-scroll"
          onScroll={(e) => setScrolled(e.currentTarget.scrollTop > 0)}
        >
          <SidebarNotices
            projects={projects}
            importFailed={props.importFailed}
            importLeft={props.importLeft}
            importBlocked={props.importBlocked}
            onRetryImport={props.onRetryImport}
            onDismissImportFailure={props.onDismissImportFailure}
          />

          <ProjectReorder ids={regularIds} onReorder={props.onReorderProjects}>
            {regular.map((project) => {
              const { row, conversations, isOpen } = renderProject(project);
              return (
                <div key={project.project_id} className={isOpen ? 'side-open' : undefined}>
                  <SortableProjectRow id={project.project_id} after={conversations}>
                    {row}
                  </SortableProjectRow>
                </div>
              );
            })}
          </ProjectReorder>
        </div>
        {/* The selection bar and its notices, over the list's foot. */}
        <div ref={setFoot} className="side-foot-slot session-select-scope" />
      </nav>

      <div className="side-foot">
        <div className="side-foot-settings">
          <NavRow
            icon={Settings} label={t('sidebar.settings')} testId="sidebar-settings"
            current={route.name === 'settings'} onClick={props.onSettings}
          />
          {/* To Settings, at Phone Pairing, and it counts as pressing Connect
              a phone there (App listens for the event). */}
          <button
            type="button"
            data-testid="sidebar-phone"
            aria-label={t('settingsRail.phone')}
            data-tip={t('settingsRail.phone')}
            data-tip-side="top"
            onClick={() => window.dispatchEvent(
              new CustomEvent('open-global-settings', { detail: { section: 'phone-pairing', connectPhone: true } }))}
            className="thin-ic side-ib is-small"
          >
            <Smartphone size={14} aria-hidden="true" />
          </button>
        </div>
        <DesktopFootLine
          connectionState={props.connectionState}
          mark={updateRun && props.agentUpdates.view === 'updating' ? <i className="session-spin" /> : undefined}
          trailing={updateRun
            ? <AgentUpdateCount updates={props.agentUpdates} tip={props.connectionState !== 'connected' || updatePillShown} />
            : undefined}
        />
      </div>

      {menu && (
        <SideMenu
          key={menu.kind === 'project' ? menu.projectId : menu.kind}
          anchor={menu.anchor}
          label={menu.kind === 'project' ? t('sessionItem.more')
            : menu.kind === 'add' ? t('createProject.title') : t('sessionSidebar.filter.label')}
          items={menuItems}
          onClose={closeMenu}
          testId={`sidebar-${menu.kind}-menu`}
        />
      )}
    </aside>
  );
}

/** The column folded with ⌘B: a 20px rail that opens it again. */
export function SidebarRail({ onExpand }: { onExpand: () => void }) {
  const t = useT();
  return (
    <aside data-testid="sidebar-rail" className="relative w-5 shrink-0 pt-chrome">
      <button
        type="button"
        aria-label={t('sidebar.show')}
        data-tip={t('sidebar.show')}
        data-tip-keys="mod+b"
        data-tip-side="right"
        aria-expanded={false}
        aria-keyshortcuts={appShortcutAria('projects')}
        onClick={onExpand}
        className="group absolute inset-0 focus:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-accent"
      >
        <span className="absolute left-0 top-1/2 flex h-7 w-5 -translate-y-1/2 items-center justify-center rounded-md text-secondary transition-colors group-hover:bg-chrome-hover group-hover:text-primary">
          <ChevronRight size={16} aria-hidden="true" />
        </span>
      </button>
    </aside>
  );
}
