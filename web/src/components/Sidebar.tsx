// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Sidebar — the phone's project list (one full screen). The desktop has its
 * own column since 2026-12-24 (DesktopSidebar), where projects open in
 * place; the phone keeps this list as it was.
 */

import { useEffect, useRef, useState } from 'react';
import { ChevronUp, Files, FolderInput, LayoutGrid, ListTodo, Loader2, Users } from './icons';
import type { Project, AgentRunStatus } from '../types';
import type { Route } from '../route';
import { useT } from '../i18n/useT';
import { projectDisplayName } from '../utils/projectDisplayName';
import { getProjectDotColor } from '../utils/projectStatus';
import ProjectMark, { projectMarkState } from './ProjectMark';
import { ComposeIcon } from './newsession/ComposeIcon';
import { newSessionShortcutLabel } from '../hooks/useHomeShortcut';
import ProjectReorder, { SortableProjectRow } from './sidebar/ProjectReorder';
import { ConnectionLine, SidebarNotices, type SidebarConnection } from './sidebar/SidebarParts';
import './newsession/newsession.css';

interface SidebarProps {
  projects: Project[];
  agentStatuses: Record<string, AgentRunStatus>;
  statusSummaries: Record<string, string>;
  pendingApprovals: Record<string, number>;
  /** run-status `sub_agents_running` per project (spec 095). */
  subAgentsRunning?: Record<string, boolean>;
  route: Route;
  connectionState: SidebarConnection;
  onSelectProject: (id: string) => void;
  /** The 工作台 row under 工作区: the Workbench (what arrived by itself).
   *  Absent = no row (the phone, 2026-12-18: arrivals show as sessions in
   *  the phone's list, and the phone opens on the New session page). */
  onSelectHome?: () => void;
  /** Spec 225: the 待办 row (the To-do page). Absent = no row. */
  onSelectTodo?: () => void;
  /** Spec 225: how many to-dos the To-do page lists (the row's count). */
  todoCount?: number;
  /** Spec 225: the 产物 row (the Artifacts page). Absent = no row. */
  onSelectArtifacts?: () => void;
  /** Spec 226: the 联系人 row (the People page). Absent = no row. */
  onSelectPeople?: () => void;
  /** Someone asks to connect: the 联系人 glyph's blue dot. */
  peopleAsking?: boolean;
  /** 2026-12-17: the compose icon on the wordmark row — the New session
   *  page. Absent = no icon. */
  onNewSession?: () => void;
  /** Something that arrived waits on the user: the 工作台 glyph's blue dot. */
  waiting?: boolean;
  /** Per project: sessions with a reply the user has not checked. */
  unreadCounts?: Record<string, number>;
  onNewProject: () => void;
  /** "Import projects from your agents" (spec 138); absent = no entry. */
  onImportProjects?: () => void;
  /** The first-run import is running in the background: a quiet spinner
   *  beside the 项目 count. */
  importing?: boolean;
  /** It answered with an error: a dismissible notice with Try again. */
  importFailed?: boolean;
  /** Only this many of them failed; absent = the whole import. */
  importLeft?: number;
  importBlocked?: string[];
  onRetryImport?: () => void;
  onDismissImportFailure?: () => void;
  onSettings: () => void;
  /** Persist a new manual order for the regular-projects block (spec 056).
   *  Receives the COMPLETE ordered id list. The caller applies it
   *  optimistically and reverts if the write fails. */
  onReorderProjects: (orderedIds: string[]) => Promise<unknown>;
}

function truncate(str: string, max: number): string {
  if (str.length <= max) return str;
  return str.slice(0, max) + '…';
}

export default function Sidebar({
  projects,
  agentStatuses,
  statusSummaries,
  pendingApprovals,
  subAgentsRunning = {},
  route,
  connectionState,
  onSelectProject,
  onSelectHome,
  onSelectTodo,
  todoCount = 0,
  onSelectArtifacts,
  onSelectPeople,
  peopleAsking = false,
  onNewSession,
  waiting: anythingWaiting = false,
  unreadCounts = {},
  onNewProject,
  onImportProjects,
  importing = false,
  importFailed = false,
  importLeft,
  importBlocked,
  onRetryImport,
  onDismissImportFailure,
  onSettings,
  onReorderProjects,
}: SidebarProps) {
  const t = useT();
  const selectedProjectId = route.name === 'project' ? route.projectId : null;

  // The New Project split button's menu: closes on Escape and on a press
  // anywhere outside it. composedPath(), not contains(): the item that was
  // pressed may unmount before the listener runs.
  const [importMenuOpen, setImportMenuOpen] = useState(false);
  const newProjectMenuRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!importMenuOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setImportMenuOpen(false);
    };
    const onPointer = (e: Event) => {
      const wrap = newProjectMenuRef.current;
      if (wrap && !e.composedPath().includes(wrap)) setImportMenuOpen(false);
    };
    window.addEventListener('keydown', onKey);
    document.addEventListener('pointerdown', onPointer);
    return () => {
      window.removeEventListener('keydown', onKey);
      document.removeEventListener('pointerdown', onPointer);
    };
  }, [importMenuOpen]);

  // Quick Tasks (is_scratch) is pinned to the top of the Projects list; the
  // rest follow below a hairline so it is never duplicated. It sat in the
  // Workspace zone before, alongside Calendar and Workbench, which framed it
  // as a global surface rather than the project you can start working in
  // without setting anything up.
  const scratchProjects = projects.filter((p) => p.is_scratch);
  // 工作台 is current on the Workbench page only (2026-12-17). On the New
  // session page the compose icon reads as current instead, and inside a
  // session with no project nothing in the list is.
  const homeCurrent = route.name === 'workbench';
  const todoCurrent = route.name === 'todo';
  const artifactsCurrent = route.name === 'artifacts';
  const peopleCurrent = route.name === 'people';
  const newSessionCurrent = route.name === 'list';
  const regularProjects = projects.filter((p) => !p.is_scratch);
  const regularIds = regularProjects.map((p) => p.project_id);

  // Shared project-row renderer — identical folder mark / summary / active-state
  // behavior for the pinned Quick Tasks row and every project below it. Being
  // pinned changes where the row sits, never how it looks or behaves.
  function renderProjectRow(project: Project) {
    const isActive = project.project_id === selectedProjectId;
    const markState = projectMarkState(
      getProjectDotColor(project.project_id, agentStatuses, pendingApprovals, subAgentsRunning));
    const summary = statusSummaries[project.project_id];
    const unread = unreadCounts[project.project_id] ?? 0;
    const unreadLabel = t(unread === 1 ? 'sidebar.project.unread.one' : 'sidebar.project.unread.other', { n: unread });
    return (
      <button
        key={project.project_id}
        data-tour={project.is_scratch ? 'quick-tasks-row' : undefined}
        onClick={() => onSelectProject(project.project_id)}
        className={`flex-1 min-w-0 text-left px-3 py-2 rounded-sm flex items-center gap-2.5 transition-all duration-150 max-md:min-h-[44px] ${
          isActive ? 'bg-nav-selected' : 'hover:bg-chrome-chip/60'
        }`}
      >
        {/* The folder rides in a 14px box — the width of the 工作台 row's
            icon in the zone above — so every label in this column starts on
            one vertical line. Its status badge sits on the box's top-right
            corner (ProjectMark). */}
        <ProjectMark projectId={project.project_id} state={markState} />
        <div className="min-w-0 flex-1">
          <span className={`text-caption text-primary block truncate${isActive ? ' font-medium' : ''}`}>
            {truncate(projectDisplayName(project, t), 20)}
          </span>
          {summary && (
            <span className="text-micro text-secondary block truncate">
              {summary}
            </span>
          )}
        </div>
        {/* How many of this project's sessions hold an unchecked reply
            (2026-11-05; spec 151's count of 等你 cards before that). The
            folder's badge on the left keeps its meaning (running/approval/
            error), so a project can be green and 3 at once. */}
        {unread > 0 && (
          <span
            data-testid={`project-unread-count-${project.project_id}`}
            title={unreadLabel}
            aria-label={unreadLabel}
            className="ml-auto shrink-0 text-micro tabular-nums font-medium leading-none px-1.5 py-0.5 rounded-full text-secondary bg-chrome-badge"
          >
            {unread > 99 ? '99+' : unread}
          </span>
        )}
      </button>
    );
  }

  // pt-chrome: clears the macOS traffic lights, which float over this
  // column's top-left corner when the desktop shell runs frameless (and, off
  // macOS, keeps the first row level with the sheet beside it). Design pass
  // D: the list is part of the window's chrome, so it paints no fill and no
  // edge line of its own.
  return (
    <aside className="w-[260px] md:pl-3 md:pr-1 shrink-0 flex flex-col h-full max-md:w-full pt-chrome">
      {/* Wordmark. */}
      <div className="mx-2 mt-2 mb-1 px-2 pt-2 pb-2 flex items-center gap-2 max-md:min-h-[44px]">
        {/* Served straight from web/public (vite copies it to the dist root, so
            it resolves in the desktop bundle too) — no new asset, no import.
            Decorative: the text beside it already names the app, so alt=""
            keeps screen readers from announcing "Orbital" twice. */}
        <img
          src="/icon-192.png"
          alt=""
          aria-hidden="true"
          className="w-5 h-5 shrink-0"
        />
        {/* text-title, not the rows' size: at the rows' size the wordmark
            read as one more list item. Same step as the project title across
            the divider. */}
        <span className="text-title font-semibold text-primary">
          {t('sidebar.wordmark')}
        </span>
        {/* 2026-12-17: the compose icon (the New session page): muted ink at
            rest, a soft fill on hover, darker ink while that page is open. */}
        {onNewSession && (
          <span className="ml-auto -mr-1 flex shrink-0 items-center gap-0.5">
            <button
              type="button"
              data-testid="sidebar-new-session"
              aria-label={t('newSession.title')}
              data-tip={t('newSession.title')}
              aria-current={newSessionCurrent ? 'page' : undefined}
              aria-keyshortcuts={newSessionShortcutLabel() === '⌘N' ? 'Meta+N' : 'Control+N'}
              onClick={onNewSession}
              className={`thin-ic inline-flex h-7 w-7 items-center justify-center rounded-[7px] focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50 max-md:min-h-[44px] max-md:min-w-[44px]${newSessionCurrent ? ' is-on' : ''}`}
            >
              <ComposeIcon size={17} />
            </button>
          </span>
        )}
      </div>

      {/* The global "Blocked" row used to sit here. It was removed because it
          read as a status readout rather than a control: it was rendered
          without an onClick, so it was not clickable, and at zero it greyed
          itself out — users took it for a state they were supposed to act on
          and had nowhere to go. Its pending-approval signal is not lost: a
          project awaiting approval already shows a badge on its folder in the
          list below (see getProjectDotColor). BlockedBadge itself is kept for the
          dedicated 'blocked' route it was always headed for. */}
      {/* Workspace zone, above Projects. */}
      <div className="flex items-center px-4 pt-2 pb-1">
        <span className="type-label text-secondary">
          {t('workspace.zone.label')}
        </span>
      </div>
      <div className="px-2 pb-1 space-y-0.5">
        {onSelectHome && (
          <button
            type="button"
            onClick={onSelectHome}
            data-testid="sidebar-workbench"
            aria-current={homeCurrent ? 'page' : undefined}
            className={`w-full text-left px-3 py-2 rounded-sm flex items-center gap-2.5 transition-all duration-150 max-md:min-h-[44px] ${
              homeCurrent ? 'bg-nav-selected' : 'hover:bg-chrome-chip/60'
            }`}
          >
            <span className="relative flex w-3.5 shrink-0 items-center justify-center text-secondary">
              <LayoutGrid size={14} aria-hidden="true" />
              {anythingWaiting && route.name !== 'workbench' && (
                <span
                  data-testid="sidebar-workbench-dot"
                  aria-hidden="true"
                  className="absolute -right-[3px] -top-[3px] h-1.5 w-1.5 rounded-full bg-accent shadow-[0_0_0_1.5px_var(--color-nav)]"
                />
              )}
            </span>
            <span className={`text-caption text-primary block truncate${homeCurrent ? ' font-medium' : ''}`}>
              {t('workbench.title')}
            </span>
          </button>
        )}
        {/* Spec 225: 待办 and 产物, the same row as 工作台. */}
        {onSelectTodo && (
          <button
            type="button"
            onClick={onSelectTodo}
            data-testid="sidebar-todo"
            aria-current={todoCurrent ? 'page' : undefined}
            className={`w-full text-left px-3 py-2 rounded-sm flex items-center gap-2.5 transition-all duration-150 max-md:min-h-[44px] ${
              todoCurrent ? 'bg-nav-selected' : 'hover:bg-chrome-chip/60'
            }`}
          >
            <span className="relative flex w-3.5 shrink-0 items-center justify-center text-secondary">
              <ListTodo size={14} aria-hidden="true" />
            </span>
            <span className={`min-w-0 flex-1 text-caption text-primary block truncate${todoCurrent ? ' font-medium' : ''}`}>
              {t('todo.title')}
            </span>
            {todoCount > 0 && (
              <span
                data-testid="sidebar-todo-count"
                aria-label={todoCount === 1 ? t('todo.count.aria.one') : t('todo.count.aria.other', { n: todoCount })}
                className="ml-auto shrink-0 rounded-full bg-chrome-badge px-1.5 py-[3px] text-micro font-medium leading-none tabular-nums text-secondary"
              >
                {todoCount}
              </span>
            )}
          </button>
        )}
        {onSelectArtifacts && (
          <button
            type="button"
            onClick={onSelectArtifacts}
            data-testid="sidebar-artifacts"
            aria-current={artifactsCurrent ? 'page' : undefined}
            className={`w-full text-left px-3 py-2 rounded-sm flex items-center gap-2.5 transition-all duration-150 max-md:min-h-[44px] ${
              artifactsCurrent ? 'bg-nav-selected' : 'hover:bg-chrome-chip/60'
            }`}
          >
            <span className="relative flex w-3.5 shrink-0 items-center justify-center text-secondary">
              <Files size={14} aria-hidden="true" />
            </span>
            <span className={`text-caption text-primary block truncate${artifactsCurrent ? ' font-medium' : ''}`}>
              {t('artifacts.title')}
            </span>
          </button>
        )}
        {onSelectPeople && (
          <button
            type="button"
            onClick={onSelectPeople}
            data-testid="sidebar-people"
            aria-current={peopleCurrent ? 'page' : undefined}
            className={`w-full text-left px-3 py-2 rounded-sm flex items-center gap-2.5 transition-all duration-150 max-md:min-h-[44px] ${
              peopleCurrent ? 'bg-nav-selected' : 'hover:bg-chrome-chip/60'
            }`}
          >
            <span className="relative flex w-3.5 shrink-0 items-center justify-center text-secondary">
              <Users size={14} aria-hidden="true" />
              {peopleAsking && (
                <span
                  data-testid="sidebar-people-dot"
                  aria-hidden="true"
                  className="absolute -right-[3px] -top-[3px] h-1.5 w-1.5 rounded-full bg-accent shadow-[0_0_0_1.5px_var(--color-nav)]"
                />
              )}
            </span>
            <span className={`text-caption text-primary block truncate${peopleCurrent ? ' font-medium' : ''}`}>
              {t('people.title')}
            </span>
          </button>
        )}
      </div>

      {/* Projects section header */}
      <div className="flex items-center justify-between px-4 pt-2 pb-1">
        <span className="type-label text-secondary">
          {t('sidebar.projects')}
        </span>
        <span className="inline-flex items-center gap-1.5 text-micro tabular-nums text-secondary">
          {importing && (
            <Loader2 size={12}
              role="status"
              aria-label={t('sidebar.import.running')}
              data-testid="sidebar-import-spinner"
              className="h-3 w-3 animate-spin motion-reduce:animate-none"
            />
          )}
          {regularProjects.length}
        </span>
      </div>

      <SidebarNotices
        projects={projects}
        importFailed={importFailed}
        importLeft={importLeft}
        importBlocked={importBlocked}
        onRetryImport={onRetryImport}
        onDismissImportFailure={onDismissImportFailure}
      />

      {/* Project list — Quick Tasks pinned above the rest.
          Deliberately the same row as any other project (same folder, same name
          treatment): position above a hairline is what marks it pinned, the
          way pinned items read everywhere else. Giving it its own icon made it
          look like a different kind of thing rather than the project you start
          in. The rule is suppressed when there are no regular projects, so a
          fresh install doesn't get a divider with nothing under it. */}
      <nav className="flex-1 overflow-y-auto px-2">
        {scratchProjects.length > 0 && (
          <div
            data-testid="pinned-projects"
            className={
              regularProjects.length > 0
                ? 'pb-1 mb-1 border-b border-chrome-line'
                : undefined
            }
          >
            {scratchProjects.map((project) => (
              // Not draggable — scratch-first is an invariant of the list, not
              // a position the user owns. No gutter to reserve any more: the
              // drag hint on the rows below overlays their padding rather than
              // occupying a column, so this row lines up with them for free.
              <div key={project.project_id}>
                <div className="flex items-center">
                  {renderProjectRow(project)}
                </div>

              </div>
            ))}
          </div>
        )}
        <ProjectReorder ids={regularIds} onReorder={onReorderProjects}>
          {regularProjects.map((project) => (
            <SortableProjectRow
              key={project.project_id}
              id={project.project_id}
              handleLabel={t('sidebar.reorder.handleAria', { name: project.name })}
            >
              {renderProjectRow(project)}
            </SortableProjectRow>
          ))}
        </ProjectReorder>
      </nav>

      {/* Bottom section */}
      <div className="px-3 pb-3 pt-2 border-t border-chrome-line space-y-2">
        {/* New Project is one click; importing from other agents sits behind
            the ⌃ half of the split button (batch 1026: the plain text link
            under it read as clutter). The menu opens above the button. */}
        <div ref={newProjectMenuRef} className="relative">
          {onImportProjects && importMenuOpen && (
            <div
              role="menu"
              aria-label={t('sidebar.newProjectMore')}
              data-testid="new-project-menu"
              className="absolute inset-x-0 bottom-full z-20 mb-1.5 surface-float-pop p-1.5"
            >
              <button
                type="button"
                role="menuitem"
                data-testid="sidebar-import-projects"
                onClick={() => {
                  setImportMenuOpen(false);
                  onImportProjects();
                }}
                className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-body text-primary transition-colors duration-150 hover:bg-surface max-md:min-h-[44px]"
              >
                <FolderInput size={16} className="h-4 w-4 shrink-0 text-secondary" aria-hidden="true" />
                <span className="flex min-w-0 flex-col">
                  <span>{t('importProjects.menuItem')}</span>
                  <span className="text-micro text-secondary">{t('importProjects.menuHint')}</span>
                </span>
              </button>
            </div>
          )}
          <div className="flex w-full overflow-hidden rounded-lg border border-border/60 bg-card/55 shadow-[0_1px_2px_rgb(0_0_0/0.05)] transition-shadow duration-100 ease-out hover:shadow-[0_2px_5px_rgb(0_0_0/0.07)] motion-reduce:transition-none">
            <button
              type="button"
              onClick={onNewProject}
              className="min-w-0 flex-1 px-3 py-2 text-body font-medium text-primary transition-colors duration-100 ease-out hover:bg-card/80 max-md:min-h-[44px]"
            >
              {t('app.newProject')}
            </button>
            {onImportProjects && (
              <>
                <span className="w-px bg-border/60" aria-hidden="true" />
                <button
                  type="button"
                  aria-label={t('sidebar.newProjectMore')}
                  data-tip={importMenuOpen ? undefined : t('sidebar.newProjectMore')}
                  aria-haspopup="menu"
                  aria-expanded={importMenuOpen}
                  data-testid="new-project-more"
                  onClick={() => setImportMenuOpen((open) => !open)}
                  className={`flex w-10 shrink-0 items-center justify-center text-secondary transition-colors duration-100 ease-out hover:bg-card/80 hover:text-primary max-md:min-h-[44px] ${
                    importMenuOpen ? 'bg-card/80 text-primary' : ''
                  }`}
                >
                  <ChevronUp size={14} className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </>
            )}
          </div>
        </div>

        <button
          onClick={onSettings}
          aria-current={route.name === 'settings' ? 'page' : undefined}
          className={`w-full text-caption px-3 py-1.5 text-left rounded-lg transition-all duration-150 max-md:min-h-[44px] ${
            route.name === 'settings'
              ? 'bg-nav-selected text-selected-text font-medium'
              : 'text-secondary hover:text-primary'
          }`}
        >
          {t('sidebar.settings')}
        </button>

        <ConnectionLine connectionState={connectionState} />
      </div>
    </aside>
  );
}
