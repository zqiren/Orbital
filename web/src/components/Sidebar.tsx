// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import type { ReactNode } from 'react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { ChevronUp, CircleAlert, Files, FolderInput, GripVertical, LayoutGrid, ListTodo, Loader2, Users, X } from './icons';
import {
  DndContext,
  MouseSensor,
  TouchSensor,
  closestCenter,
  useSensor,
  useSensors,
  type Announcements,
  type DragEndEvent,
} from '@dnd-kit/core';
import {
  SortableContext,
  arrayMove,
  useSortable,
  verticalListSortingStrategy,
} from '@dnd-kit/sortable';
import type { Project, AgentRunStatus } from '../types';
import type { Route } from '../route';
import { useT } from '../i18n/useT';
import { useUpdatePillShown } from './UpdatePill';
import { projectDisplayName } from '../utils/projectDisplayName';
import { getProjectDotColor } from '../utils/projectStatus';
import ProjectMark, { projectMarkState } from './ProjectMark';
import { getStatusDisplay } from './sessionStatus';
import { NeedMark } from './SessionStatusGlyph';
import type { SessionTree, TreeSession } from './sidebarSessionTree';
import { ComposeIcon, ThinChevron } from './newsession/ComposeIcon';
import { newSessionShortcutLabel } from '../hooks/useHomeShortcut';
import { appShortcutAria } from '../hooks/usePanelShortcuts';
import './newsession/newsession.css';

type ConnectionState = 'connected' | 'reconnecting' | 'disconnected' | 'daemon_offline';

interface SidebarProps {
  projects: Project[];
  agentStatuses: Record<string, AgentRunStatus>;
  statusSummaries: Record<string, string>;
  pendingApprovals: Record<string, number>;
  /** run-status `sub_agents_running` per project (spec 095). */
  subAgentsRunning?: Record<string, boolean>;
  route: Route;
  connectionState: ConnectionState;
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
  /** Spec 151 folded into 154: each project's number of 等你 cards. */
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
  onRetryImport?: () => void;
  onDismissImportFailure?: () => void;
  onSettings: () => void;
  /** Persist a new manual order for the regular-projects block (spec 056).
   *  Receives the COMPLETE ordered id list. The caller applies it
   *  optimistically and reverts if the write fails. */
  onReorderProjects: (orderedIds: string[]) => Promise<unknown>;
  /** 248px at x=12 with no left inset instead of 260 with a 12px one:
   *  rendered beside the 20px EdgeStrip rail on a project route, so rail +
   *  list is the same 260 every other route gives the full Sidebar, `<main>`
   *  never moves, and the list's content sits at the same x in both (spec
   *  078 pin amendment). */
  narrow?: boolean;
  /** Docked beside the edge strip (a project route, desktop): the list can
   *  collapse back into the strip, and the wordmark row carries the chevron
   *  that does it (2026-11-18). Absent everywhere collapsing does nothing
   *  (Workbench, Settings, the phone), so no chevron is drawn there. */
  onCollapse?: () => void;
  /** Desktop (2026-11-29): the hidden scratch project (Quick Tasks) is not a
   *  row; its sessions show under 工作台, which then also reads as current
   *  while one of them is open. The phone keeps its pinned row. */
  hideScratch?: boolean;
  /** 2026-12-10: up to five live sessions across projects, each one line
   *  under its own project (sidebarSessionTree). Absent = no rows (the
   *  phone), and the dots and pills read exactly as before. */
  sessionTree?: SessionTree;
  /** A session row was clicked: open it in its project. */
  onOpenSession?: (session: TreeSession) => void;
}

/** One draggable project row. The whole row is the drag target. */
function SortableProjectRow({
  id,
  handleLabel,
  children,
  after,
}: {
  id: string;
  handleLabel: string;
  children: ReactNode;
  /** The project's session rows: they move with it, but are not part of the
   *  drag target (a press on one opens the session). */
  after?: ReactNode;
}) {
  // `attributes` is deliberately NOT spread. It carries tabIndex=0,
  // role="button" and an aria-describedby pointing at dnd-kit's keyboard
  // instructions — all of which describe a keyboard lift/drop mode this app
  // does not have (spec 056 §6 decision 5 dropped the KeyboardSensor on
  // purpose). Advertising it would put a dead control in the tab order and
  // read the wrong instructions to a screen reader. Only the pointer
  // listeners are wired.
  //
  // The listeners sit on the project row itself (the activator). Its session
  // rows (`after`, 2026-12-10) ride in the sortable node below it, so a drag
  // carries them, but a press on one is just a click.
  const { listeners, setNodeRef, setActivatorNodeRef, transform, transition, isDragging } = useSortable({ id });
  return (
    <div
      ref={setNodeRef}
      style={{
        // x is zeroed rather than pulled in via @dnd-kit/modifiers'
        // restrictToVerticalAxis — same result for a one-column list, no
        // extra dependency.
        transform: transform ? `translate3d(0, ${Math.round(transform.y)}px, 0)` : undefined,
        transition,
      }}
      className={isDragging ? 'relative z-10 opacity-60' : undefined}
    >
      <div
        ref={setActivatorNodeRef}
        {...listeners}
        style={{
          // NOT `none`, which is what the old 20px handle could afford because it
          // was a sliver nobody scrolls over. The drag target is now the whole
          // row, and `none` there would stop the mobile project list from
          // scrolling under a normal swipe. `manipulation` is the pairing for a
          // delay-based TouchSensor: the 250ms long-press is what decides
          // between scroll and drag, and dnd-kit blocks touchmove itself once it
          // has decided.
          touchAction: 'manipulation',
        }}
        className="group relative flex items-center"
      >
        {/* A hint, not a target. The row is what listens, so this glyph needs no
            listeners of its own — a press on it bubbles like a press anywhere
            else on the row. That is what lets it stop reserving layout: it is
            absolutely positioned inside the row button's own left padding
            instead of pushing every project name 20px right of the Calendar and
            Workbench labels above it. */}
        <span
          data-testid={`project-drag-handle-${id}`}
          title={handleLabel}
          aria-hidden="true"
          className="absolute inset-y-0 left-0 flex w-3 items-center justify-center text-muted opacity-0 transition-opacity duration-150 cursor-grab active:cursor-grabbing group-hover:opacity-100 motion-reduce:transition-none max-md:opacity-100"
        >
          <GripVertical size={12} />
        </span>
        {children}
      </div>
      {after}
    </div>
  );
}

/** A session row's mark, in the 12px slot under the project name's start:
 *  the session column's own marks at the tree's size (spec 222's one colour
 *  rule): the green spinner while it runs, accent "?" waiting on you, the
 *  blue unread dot, amber "!" failed. */
function TreeGlyph({ session }: { session: TreeSession }) {
  if (session.kind === 'need' && session.failed) {
    return <CircleAlert data-testid="sidebar-session-failed" size={11} className="text-warning-text" aria-hidden="true" />;
  }
  if (session.kind === 'need' || session.status === 'pending_approval') {
    return <span data-testid="sidebar-session-need" className="flex text-accent"><NeedMark size={11} /></span>;
  }
  if (session.kind === 'unread') {
    return <span data-testid="sidebar-session-unread-dot" className="session-unread-dot" style={{ width: 8, height: 8 }} />;
  }
  if (session.status === 'error') {
    return <CircleAlert data-testid="sidebar-session-failed" size={11} className="text-warning-text" aria-hidden="true" />;
  }
  if (session.status && !getStatusDisplay(session.status).resting) {
    return <span data-testid="sidebar-session-working" className="session-spin" style={{ width: 9, height: 9 }} />;
  }
  return null;
}

/** Spec 117 D10: per-device dismissal of the upgrade notice, like the tour
 *  state. Every access is guarded — storage can be absent or throw (private
 *  window, cleared site data), and the notice must still render correctly. */
const SAFE_MODE_NOTICE_KEY = 'orbital.safeModeNotice.dismissed';

function readNoticeDismissed(): boolean {
  try {
    return localStorage.getItem(SAFE_MODE_NOTICE_KEY) === '1';
  } catch {
    return false;
  }
}

function writeNoticeDismissed(): void {
  try {
    localStorage.setItem(SAFE_MODE_NOTICE_KEY, '1');
  } catch {
    // Best effort: the notice is gone for this render either way.
  }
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
  onRetryImport,
  onDismissImportFailure,
  onSettings,
  onReorderProjects,
  narrow = false,
  onCollapse,
  hideScratch = false,
  sessionTree,
  onOpenSession,
}: SidebarProps) {
  const t = useT();
  const updatePillShown = useUpdatePillShown();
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

  // Spec 117 D10: the sandbox is off for NEW projects; projects that predate
  // the build keep it on. The notice exists for the people with such a
  // project and nobody else — a fresh install never has one (`safe_mode` is
  // checked for an explicit true: a pre-117 daemon sends no field, and the
  // feature it describes does not exist there). Quick Tasks is excluded: it
  // is created by the daemon, not the user, so its flag says nothing about
  // whether the user has projects that were sandboxed before.
  const [noticeDismissed, setNoticeDismissed] = useState(readNoticeDismissed);
  const showSafeModeNotice =
    !noticeDismissed && projects.some((p) => !p.is_scratch && p.safe_mode === true);
  function dismissSafeModeNotice() {
    writeNoticeDismissed();
    setNoticeDismissed(true);
  }

  // Quick Tasks (is_scratch) is pinned to the top of the Projects list; the
  // rest follow below a hairline so it is never duplicated. It sat in the
  // Workspace zone before, alongside Calendar and Workbench, which framed it
  // as a global surface rather than the project you can start working in
  // without setting anything up.
  const scratchProjects = hideScratch ? [] : projects.filter((p) => p.is_scratch);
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

  // Two sensors, no KeyboardSensor (spec 056 §6 decision 5).
  //   Mouse: a 5px distance threshold, so a plain click on a project never
  //          becomes a drag.
  //   Touch: a 250ms long-press with an 8px slop, so the full-screen mobile
  //          project list still scrolls under a normal swipe.
  // MouseSensor rather than PointerSensor: PointerSensor also claims touch
  // input, which would beat TouchSensor to the gesture and take the
  // long-press delay with it.
  const sensors = useSensors(
    useSensor(MouseSensor, { activationConstraint: { distance: 5 } }),
    useSensor(TouchSensor, { activationConstraint: { delay: 250, tolerance: 8 } }),
  );

  // Silence dnd-kit's built-in live-region announcements. They exist to narrate
  // the keyboard lift/move/drop cycle; with no KeyboardSensor there is no such
  // cycle, and a screen reader has no way to reach this interaction anyway
  // (accepted in §6 decision 5). Announcing a drag nobody can perform is noise.
  const accessibility = useMemo(
    () => ({
      announcements: {
        onDragStart: () => undefined,
        onDragOver: () => undefined,
        onDragEnd: () => undefined,
        onDragCancel: () => undefined,
      } satisfies Announcements,
      screenReaderInstructions: { draggable: '' },
    }),
    [],
  );

  function handleDragEnd(event: DragEndEvent) {
    const { active, over } = event;
    if (!over || active.id === over.id) return;
    const from = regularIds.indexOf(String(active.id));
    const to = regularIds.indexOf(String(over.id));
    if (from < 0 || to < 0) return;
    Promise.resolve(onReorderProjects(arrayMove(regularIds, from, to))).catch((e) => {
      // The caller restores the pre-drag order, so the snap-back is the
      // user-visible feedback. Caught here only so a failed write is never an
      // unhandled rejection.
      console.error('Failed to reorder projects', e);
    });
  }

  // Shared project-row renderer — identical folder mark / summary / active-state
  // behavior for the pinned Quick Tasks row and every project below it. Being
  // pinned changes where the row sits, never how it looks or behaves.
  function renderProjectRow(project: Project) {
    const isActive = project.project_id === selectedProjectId;
    // With the session tree, the badge and the pill say only what the rows
    // under the project do not (sidebarSessionTree).
    const markState = projectMarkState(sessionTree?.carried.has(project.project_id)
      ? 'bg-idle'
      : getProjectDotColor(project.project_id, agentStatuses, pendingApprovals, subAgentsRunning));
    const summary = statusSummaries[project.project_id];
    const unread = sessionTree
      ? sessionTree.pill[project.project_id] ?? 0
      : unreadCounts[project.project_id] ?? 0;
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

  // The project's session rows (2026-12-10): one line each, indented so the
  // glyph starts where the project name starts and the title 20px further
  // right; a guide rail (index.css .sidebar-tree) runs from under the
  // project's folder to the last row. Tucked 1px under the project, with the
  // list's normal gap after the group.
  function renderSessionGroup(project: Project) {
    const kids = sessionTree?.byProject[project.project_id];
    if (!kids || kids.length === 0) return null;
    const projectName = projectDisplayName(project, t);
    return (
      <div
        className="sidebar-tree relative -mt-px mb-1.5 flex flex-col"
        data-testid={`project-sessions-${project.project_id}`}
      >
        {kids.map((s) => {
          const title = s.title || t('workbench.card.untitled');
          // Every listed row has a state: a running row always carries a
          // live status (sidebarSessionTree draws held / pending as running).
          const state =
            s.failed ? t('sidebar.session.state.error')
              : s.kind === 'need' || s.status === 'pending_approval' ? t('sidebar.session.state.need')
              : s.kind === 'unread' ? t('sidebar.session.state.unread')
                : s.status === 'error' ? t('sidebar.session.state.error')
                  : t('sidebar.session.state.running');
          return (
            <button
              key={s.key}
              type="button"
              data-testid={`sidebar-session-${s.sessionId}`}
              data-kind={s.kind}
              aria-label={t('sidebar.session.aria', { title, project: projectName, state })}
              onClick={() => onOpenSession?.(s)}
              className="ml-6 flex w-[calc(100%-24px)] items-center gap-2 rounded-sm px-3 py-0.5 text-left text-micro text-secondary transition-colors duration-150 hover:bg-chrome-chip/60 hover:text-primary focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
            >
              <span
                aria-hidden="true"
                className="flex h-4 w-3 shrink-0 items-center justify-center text-center"
                style={{ fontSize: '11px', lineHeight: 1 }}
              >
                <TreeGlyph session={s} />
              </span>
              <span className="min-w-0 flex-1 truncate">{title}</span>
            </button>
          );
        })}
      </div>
    );
  }

  // pt-chrome: clears the macOS traffic lights, which float over this
  // column's top-left corner when the desktop shell runs frameless (and, off
  // macOS, keeps the first row level with the sheet beside it). Design pass
  // D: the list is part of the window's chrome, so it paints no fill and no
  // edge line of its own.
  //
  // Width and insets are one decision (spec 078 pin amendment). The column
  // is always 260 on desktop. Its content is inset 12px on the left (so the
  // wordmark lands at x=28 and every row at x=20, clear of the rail) and 4px
  // on the right — less than the left because the left gap holds the rail's
  // chevron and reads as filled, so an equal right gap looked empty (user,
  // 2026-09-04). Beside the 20px EdgeStrip rail this is 248 wide at x=12
  // with no left padding of its own — the rail covers the missing 12;
  // everywhere else it is 260 wide with the 12px on its left. Either way the
  // content sits at the same x, so the rail appearing (entering a project)
  // or going (leaving one) never shifts it — only the chevron comes and
  // goes. Mobile has no rail and no insets (max-md:w-full).
  return (
    <aside className={`${narrow ? 'w-[248px] pr-1' : 'w-[260px] md:pl-3 md:pr-1'} shrink-0 flex flex-col h-full max-md:w-full pt-chrome`}>
      {/* Wordmark — plain again (2026-11-04): the way home is the 工作台 row
          under 工作区 below, which the edge strip's glyph lines up with. */}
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
        {/* 2026-12-17: the compose icon (the New session page) and the
            column's collapse chevron, one thin-line pair at the right of the
            column's top row: muted ink at rest, a soft fill on hover, darker
            ink while the New session page is open. In the header, never in a
            project row (rows are drag targets). Each shows a hover label
            with its key (2026-12-19, reverses the no-tip call). */}
        {(onNewSession || onCollapse) && (
          <span className="ml-auto -mr-1 flex shrink-0 items-center gap-0.5">
            {onNewSession && (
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
            )}
            {onCollapse && (
              <button
                type="button"
                data-testid="sidebar-collapse"
                aria-label={t('sidebar.collapse')}
                data-tip={t('sidebar.collapse')}
                data-tip-keys="mod+b"
                aria-expanded={true}
                aria-keyshortcuts={appShortcutAria('projects')}
                onClick={onCollapse}
                className="thin-ic inline-flex h-7 w-7 items-center justify-center rounded-[7px] focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50 max-md:min-h-[44px]"
              >
                <ThinChevron dir="left" size={16} />
              </button>
            )}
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
      {/* Workspace zone, above Projects: the 工作台 row (the Workbench, home).
          Its icon is the edge strip's Workbench glyph, at the same height as
          the glyph on the collapsed strip (EdgeStrip), so collapsing or
          expanding the list leaves the icon where it was. */}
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
        {/* Spec 225: 待办 and 产物, the same row as 工作台; the strip's
            glyphs sit level with each (EdgeStrip). */}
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

      {importFailed && (
        <div
          role="alert"
          data-testid="sidebar-import-failed"
          className="mx-2 mb-1.5 flex items-center gap-2 surface-float-static px-2.5 py-2"
        >
          <p className="min-w-0 flex-1 truncate text-micro text-secondary">
            {t('sidebar.import.failed')}
          </p>
          {onRetryImport && (
            <button
              type="button"
              onClick={onRetryImport}
              data-testid="sidebar-import-retry"
              className="shrink-0 text-micro font-medium text-accent hover:underline max-md:min-h-[44px]"
            >
              {t('importProjects.retry')}
            </button>
          )}
          {onDismissImportFailure && (
            <button
              type="button"
              onClick={onDismissImportFailure}
              aria-label={t('sidebar.import.dismiss')}
              data-tip={t('sidebar.import.dismiss')}
              data-testid="sidebar-import-dismiss"
              className="shrink-0 -mr-0.5 p-0.5 text-secondary hover:text-primary transition-colors duration-150 max-md:min-h-[44px] max-md:min-w-[44px] max-md:flex max-md:items-center max-md:justify-center"
            >
              <X size={12} aria-hidden="true" />
            </button>
          )}
        </div>
      )}

      {showSafeModeNotice && (
        <div
          role="status"
          data-testid="safe-mode-notice"
          className="mx-2 mb-1.5 flex items-start gap-2 surface-float-static px-2.5 py-2"
        >
          <p className="min-w-0 flex-1 text-micro text-secondary">
            {t('safeMode.notice.body')}
          </p>
          <button
            type="button"
            onClick={dismissSafeModeNotice}
            aria-label={t('safeMode.notice.dismiss')}
            data-tip={t('safeMode.notice.dismiss')}
            className="shrink-0 -mr-0.5 -mt-0.5 p-0.5 text-secondary hover:text-primary transition-colors duration-150 max-md:min-h-[44px] max-md:min-w-[44px] max-md:flex max-md:items-center max-md:justify-center"
          >
            <X size={12} aria-hidden="true" />
          </button>
        </div>
      )}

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
                {renderSessionGroup(project)}
              </div>
            ))}
          </div>
        )}
        <DndContext
          sensors={sensors}
          collisionDetection={closestCenter}
          accessibility={accessibility}
          onDragEnd={handleDragEnd}
        >
          <SortableContext items={regularIds} strategy={verticalListSortingStrategy}>
            {regularProjects.map((project) => (
              <SortableProjectRow
                key={project.project_id}
                id={project.project_id}
                handleLabel={t('sidebar.reorder.handleAria', { name: project.name })}
                after={renderSessionGroup(project)}
              >
                {renderProjectRow(project)}
              </SortableProjectRow>
            ))}
          </SortableContext>
        </DndContext>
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

        {/* Connection indicator. The update pill (UpdatePill.tsx) is fixed
            over this corner and takes this line's place while it shows:
            the line goes invisible but keeps its box, so the footer height
            never moves when the pill appears, changes width, or is
            dismissed. The pill yields to a line that isn't "connected". */}
        <div
          data-testid="sidebar-connection"
          className={`flex items-center gap-1.5 px-3 py-1 max-md:py-2 shrink-0${
            connectionState === 'disconnected' || connectionState === 'daemon_offline' ? ' bg-error/5 rounded-lg' : ''
          }${updatePillShown ? ' invisible' : ''}`}
        >
          <span
            className={`w-1.5 h-1.5 rounded-full shrink-0 ${
              connectionState === 'connected'
                ? 'bg-success'
                : connectionState === 'reconnecting'
                  ? 'bg-warning animate-pulse'
                  : connectionState === 'daemon_offline'
                    ? 'bg-warning'
                    : 'bg-error'
            }`}
          />
          <span className={`text-micro ${
            connectionState === 'disconnected' || connectionState === 'daemon_offline' ? 'text-error' : 'text-secondary'
          }`}>
            {connectionState === 'connected'
              ? t('sidebar.conn.connected')
              : connectionState === 'reconnecting'
                ? t('sidebar.conn.reconnecting')
                : connectionState === 'daemon_offline'
                  ? t('sidebar.conn.daemonOffline')
                  : t('sidebar.conn.disconnected')}
          </span>
        </div>
      </div>
    </aside>
  );
}
