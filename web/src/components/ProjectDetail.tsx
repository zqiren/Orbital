// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useCallback, useEffect, useRef, useState } from 'react';
import type { Dispatch, ReactNode, SetStateAction } from 'react';
import { ChevronDown, ChevronLeft, PanelRight, Plus } from 'lucide-react';
import type { AgentRunStatus, FileContent, Project, Trigger } from '../types';
import type { ProjectPage, ProjectRoute, Route } from '../route';
import { pageTrail, routeUp } from '../route';
import TasksStatusLine, { type TasksPane } from './TasksStatusLine';
import SettingsIcon from './SettingsIcon';
import PageToolbar from './PageToolbar';
import PageHeading from './PageHeading';
import { PROJECT_PAGES } from './projectPages';
import { withViewTransition } from '../utils/viewTransition';
import BudgetCorner from './BudgetCorner';
import FilePreviewDrawer from './FilePreviewDrawer';
import { OpenPathContext, PathProjectContext } from './filePreviewContext';
import { useQueue } from '../hooks/useQueue';
import { useFiles } from '../hooks/useFiles';
import {
  restoreMaximized,
  usePanelDockable,
  usePanelMobile,
  usePanelState,
} from '../hooks/usePanelState';
import { useSessionNav } from '../hooks/useSessionNav';
import { SessionRail, SessionSidebar } from './SessionSidebar';
import { readSessionColumnCollapsed, writeSessionColumnCollapsed } from '../utils/sessionColumn';
import type { SessionListEntry } from '../types';
import { shownFilesSession } from '../hooks/filesSession';
import { fetchPathWithFallback, isOutsidePath, type OpenPathOutcome } from '../utils/openPathWithFallback';
import { getOutsideFileContent, revealOutsidePath } from '../hooks/useFiles';
import { canRevealInFileManager } from '../utils/clientPlatform';
import { pathCheckKey, pathCheckStore } from '../utils/pathCheckStore';
import { useT } from '../i18n/useT';
import { projectDisplayName } from '../utils/projectDisplayName';
import { useScrollHairline } from '../hooks/useScrollHairline';
import { FOCUS_COMPOSER_EVENT } from '../utils/focusComposer';
import { shouldGoBackOnEscape } from '../utils/escapeBack';
import { HomeColumnHeader } from './HomeSessionColumn';
import SessionColumnEdge, { SessionColumnHandle } from './SessionColumnEdge';
import { appShortcutAria, useAppShortcut } from '../hooks/usePanelShortcuts';
import PhoneSessionSheet from './PhoneSessionSheet';

interface ProjectDetailProps {
  project: Project;
  agentStatus: AgentRunStatus;
  /**
   * run-status's `sub_agents_running` for this project (spec 095/102): a
   * worker has an open turn in some session while the manager rests. Only
   * the header badge reads it — `agentStatus` itself keeps manager semantics
   * for everything else. Default false (older callers).
   */
  subAgentsRunning?: boolean;
  statusSummary?: string;
  route: Extract<Route, { name: 'project' }>;
  setRoute: Dispatch<SetStateAction<Route>>;
  triggers?: Trigger[];
  /**
   * Still accepted (App owns a trigger hook for the strip) but no longer used
   * here: management moved into the Automations pane, which drives its own
   * hook. Kept so App's existing props stay valid.
   */
  onTriggerToggle?: (triggerId: string, enabled: boolean) => void;
  onTriggerDelete?: (triggerId: string) => void;
  /**
   * The global/default LLM model (from app settings). No longer read: it fed
   * the phone header's credential chip, which never showed on a phone and
   * left with batch 1214. Kept so App's existing props stay valid.
   */
  globalDefaultModel?: string;
  /**
   * Spec 079 — installed sub-agents, forwarded to the Automations pane so an
   * automation can name the worker that runs it. Pass-through only; App owns
   * the single /agents/available fetch (hoisted there so a tab switch never
   * re-hits the daemon's cache).
   */
  agentsAvailable?: Array<{ slug: string; name: string }>;
  /** The chat home's body (ChatTab). Rendered only when no page is open. */
  children?: ReactNode;
  /**
   * Spec 137 — what App supplies for each page's body: the queue for Tasks,
   * the settings form, the pricing table. The page registry decides what to
   * do with it (`PROJECT_PAGES[page].render`).
   */
  pageContent?: Partial<Record<ProjectPage, ReactNode>>;
  /** Spec 180: every project, sidebar order — where a session can be moved. */
  projects?: Project[];
  /**
   * Phone only (batch 1214): the project row's Orbital mark — home, the
   * Workbench. App stops drawing its own phone header over a project, so
   * this row is the only one. Absent: no mark.
   */
  onHome?: () => void;
  /**
   * Phone only (batch 1214): the Back chevron at the very left of the
   * project row, to the phone's project list. Absent: no Back.
   */
  onProjects?: () => void;
}

// Workbench and Calendar are GLOBAL workspace surfaces — they aggregate
// across projects and deliberately have no per-project page (user decision,
// 2026-07-24). Spec 137 retired the Chat / Tasks / Files tab bar: chat is the
// home, Tasks and Settings are pages, Files is the workspace panel maximized.
//
// The folder shell (spec 137 items 8–13). On desktop and narrow windows the
// project IS the left column — name (gear on its right), the state row, ONE
// status line, the sessions — and the right area is whatever was opened from
// it: the chat (messages + composer, the panel beside it) or a page. The
// column never grows past those four things, carries no border, and stays on
// screen for every page, so it is the navigation: pages have no Back, the
// status line / gear show as chosen while their page is open, and the
// session you came from keeps a faint mark. A phone has no room for a
// column: there the chat keeps a compact header + status line and pages are
// full-screen with Back, a `Project / Page` crumb and the header-folding
// View Transition (the 1027-C build, unchanged).

export default function ProjectDetail({
  project,
  // agentStatus / subAgentsRunning fed the header badge, which item 157
  // removed; globalDefaultModel fed the phone header's credential chip, which
  // never showed on a phone (max-md:hidden) and left with batch 1214. The
  // props stay so callers need not change.
  statusSummary,
  route,
  setRoute,
  triggers = [],
  agentsAvailable = [],
  children,
  pageContent = {},
  projects,
  onHome,
  onProjects,
}: ProjectDetailProps) {
  const t = useT();

  const page = route.page;
  const pageDef = page ? PROJECT_PAGES[page] : undefined;
  // A page's heading (or its phone toolbar) shows a hairline only while the
  // page is scrolled under it (design pass D).
  const hairline = useScrollHairline(page);

  // The status line's queue half (spec 137 gap 4): without it a project with
  // queued work and no automations has no way to reach its queue.
  const { snapshot } = useQueue(project.project_id);
  const runningCount = snapshot?.items.filter((item) => item.state === 'running').length ?? 0;
  const queuedCount = snapshot?.items.filter((item) => item.state === 'queued').length ?? 0;

  // File preview drawer (spec 002). The open/close state lives on the route
  // (`previewPath`); the fetched content + lazy 404 probe live here. Opening is
  // PROBE-FIRST: fetch the content, then open the drawer only once it's in hand
  // (404/error just toasts, never opening) — so the panel never flashes blank
  // and a missing file never opens-then-closes.
  const { getFileContent, resolvePath, saveFileContent } = useFiles();
  const [previewContent, setPreviewContent] = useState<FileContent | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewToast, setPreviewToast] = useState<string | null>(null);
  // Latest requested path — guards against a slow fetch for an earlier click
  // resolving after a newer one (replace-on-click).
  const latestPreviewReqRef = useRef<string | null>(null);
  const previewPath = route.previewPath ?? null;

  // Spec 078 §5.1/§9.10 — on the chat home, above the push threshold, the
  // docked workspace panel in ChatTab shows the preview instead. Suppressing
  // the overlay here is what keeps a chat path click from opening BOTH. The
  // probe-first fetch above still runs: it is what resolves an abbreviated
  // path to a real one (and toasts a miss) before the panel is told about it.
  // Pages (Tasks, Settings), mobile, and narrow windows keep the overlay.
  const dockable = usePanelDockable();
  const chatPanelOwnsPreview = dockable && page === undefined;

  // Spec 137 — the workspace panel's shared state (ChatTab renders it). Below
  // the dock threshold the column (the header, on a phone) carries the button
  // that opens the panel as an overlay / bottom sheet.
  const panel = usePanelState(project.project_id, route.sessionId);
  const phone = usePanelMobile();
  const sessionNav = useSessionNav(project.project_id, setRoute);

  // The phone's session sheet (batch 1214), opened from the project name.
  // Keyed by project: it never stays open across a project switch.
  const [sheetFor, setSheetFor] = useState<string | null>(null);
  const sheetOpen = phone && page === undefined && sheetFor === project.project_id;
  const closeSheet = useCallback(() => setSheetFor(null), [setSheetFor]);

  // 2026-11-18: the column folds to a 20px rail (SessionRail), like the
  // project list into its edge strip. Remembered per device for every
  // project. The phone has no column, so it never reads this.
  // 2026-11-30: a session with no project always arrives with the column
  // open (it is how the user moves between quick tasks; the Workbench page
  // keeps its own column folded). A fold there holds while the user stays in
  // project-less chats and never reads or writes the projects' memory.
  const [projectFolded, setProjectFolded] = useState(readSessionColumnCollapsed);
  const [scratchFolded, setScratchFolded] = useState(false);
  const [inScratch, setInScratch] = useState(!!project.is_scratch);
  if (inScratch !== !!project.is_scratch) {
    setInScratch(!!project.is_scratch);
    setScratchFolded(false);
  }
  const columnCollapsed = project.is_scratch ? scratchFolded : projectFolded;
  function setCollapsed(next: boolean) {
    if (project.is_scratch) {
      setScratchFolded(next);
      return;
    }
    setProjectFolded(next);
    writeSessionColumnCollapsed(next);
  }
  // 2026-12-19: ⌘⇧B / Ctrl+Shift+B folds and unfolds the column, as its chevrons do.
  useAppShortcut('sessions', phone ? undefined : () => setCollapsed(!columnCollapsed));

  const handleOpenPath = useCallback(
    async (path: string) => {
      latestPreviewReqRef.current = path;
      setPreviewLoading(true);
      // Probe-first: fetch BEFORE opening so the drawer never slides in blank.
      // On replace-on-click the already-open drawer keeps showing the prior
      // content until the new content is ready — no flash there either.
      // Agents abbreviate paths in chat ('drafts/x.md', bare 'DECISIONS.md'),
      // so a miss falls back to the resolve endpoint and transparently opens
      // a unique suffix match.
      // Session worktree: a worktree session's links open its worktree's files.
      const filesSession = shownFilesSession(project.project_id);
      // 2026-12-16: an absolute path is one the daemon answered `outside`
      // for: read-only, read for the chat session on screen that named it.
      const chatSession = route.sessionId;
      let outcome: OpenPathOutcome;
      if (isOutsidePath(path)) {
        const content = chatSession ? await getOutsideFileContent(project.project_id, chatSession, path) : null;
        outcome = content ? { status: 'ok', content, path } : { status: 'not_found' };
      } else {
        outcome = await fetchPathWithFallback(
          (p) => getFileContent(project.project_id, p, undefined, filesSession),
          (p) => resolvePath(project.project_id, p, filesSession),
          path,
        );
      }
      // Drop the result if a newer open superseded this one.
      if (latestPreviewReqRef.current !== path) return;
      setPreviewLoading(false);
      if (outcome.status !== 'ok') {
        setPreviewToast(
          outcome.status === 'ambiguous'
            ? t('chat.path.ambiguous', { name: path })
            : t('chat.path.notFound'),
        );
        // Spec 213: the link's check is out of date (the file went away, or
        // another file of that name appeared): check it again.
        pathCheckStore.drop(pathCheckKey(project.project_id, filesSession, path, chatSession));
        return;
      }
      const data = outcome.content;
      setPreviewContent(data);
      // Two-frame open (WKWebView "blink" fix). Render the content into the
      // drawer's OFF-SCREEN compositing layer first, then trigger the slide-in
      // one paint later — so WebKit can't composite the layer's stale/empty
      // backing store for the first animation frame (the blink you see in
      // pywebview but not Chromium). The double rAF guarantees a paint landed
      // between "content in" and "start sliding".
      requestAnimationFrame(() =>
        requestAnimationFrame(() => {
          if (latestPreviewReqRef.current !== path) return;
          // Route to the RESOLVED path (not the clicked one) so save/deep-link
          // hit the real file when the fallback rewrote an abbreviated path.
          setRoute((prev) =>
            prev.name === 'project' ? { ...prev, previewPath: outcome.path } : prev,
          );
        }),
      );
    },
    [getFileContent, resolvePath, project.project_id, route.sessionId, setRoute, t],
  );

  const handleClosePreview = useCallback(() => {
    latestPreviewReqRef.current = null;
    setRoute((prev) =>
      prev.name === 'project' ? { ...prev, previewPath: undefined } : prev,
    );
  }, [setRoute]);

  // Auto-dismiss the "file not found" toast.
  useEffect(() => {
    if (!previewToast) return;
    const id = setTimeout(() => setPreviewToast(null), 4000);
    return () => clearTimeout(id);
  }, [previewToast]);

  // Every page change goes through here: the one-shot preview path never
  // survives navigation (it is a chat overlay, not a persistent panel). The
  // View Transition swaps the right area beside the column (and, on a phone,
  // folds the header into the toolbar and back).
  function navigate(next: ProjectRoute) {
    withViewTransition(() => setRoute({ ...next, previewPath: undefined, contextFile: undefined }));
  }

  // Opening anything from the column needs the right area, so a maximized
  // panel returns to its docked width first (spec 137 item 12).
  function openFromColumn(next: ProjectRoute) {
    restoreMaximized(project.project_id);
    navigate(next);
  }

  // A second click on the gear goes back where Settings was opened from
  // (the context page, or the chat): the route kept the session (2026-11-29).
  function handleSettingsClick() {
    if (page === 'settings' || page === 'pricing') {
      navigate({ ...route, page: undefined });
      return;
    }
    openFromColumn({ ...route, page: 'settings' });
  }

  // Esc on Settings goes back too, unless something else wants it.
  useEffect(() => {
    if (phone || (page !== 'settings' && page !== 'pricing')) return;
    const onKey = (e: KeyboardEvent) => {
      if (!shouldGoBackOnEscape(e)) return;
      setRoute((prev) => (prev.name === 'project' ? { ...prev, page: undefined, previewPath: undefined } : prev));
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [phone, page, setRoute]);

  // Budget corner → open settings scrolled to the Budget section.
  function handleOpenBudgetSettings() {
    openFromColumn({ ...route, page: 'settings', settingsAnchor: 'budget' });
  }

  // Status line → the Tasks page, on the pane that has something to show.
  function handleOpenTasks(pane: TasksPane) {
    openFromColumn({ ...route, page: 'tasks', queuePane: pane });
  }

  // A session row: that session in the chat. From a page this is the way
  // back (there is no Back on desktop), so it swaps the right area like any
  // other move between chat and a page.
  function handleSelectSession(sessionId: string) {
    restoreMaximized(project.project_id);
    if (page) withViewTransition(() => sessionNav.selectSession(sessionId));
    else sessionNav.selectSession(sessionId);
  }

  // The project context page (2026-11-29) is where a desktop project starts
  // a new session: its composer mints the session on the first send. The
  // phone keeps minting one here, as before, and so does Quick Tasks (it has
  // no context page; #208 gave its column the New session row back).
  const landingHome = !phone && !project.is_scratch;
  const onLanding = landingHome && route.sessionId === undefined && page === undefined;

  function handleOpenLanding() {
    restoreMaximized(project.project_id);
    navigate({ ...route, page: undefined, sessionId: undefined });
  }

  function handleNewSession() {
    restoreMaximized(project.project_id);
    // 2026-12-17: on desktop a session with no project starts on the New
    // session page (its chip empty = no project); nothing is minted here.
    if (!phone && project.is_scratch) {
      setRoute({ name: 'list' });
      return;
    }
    if (landingHome) {
      if (!onLanding || route.contextFile) navigate({ ...route, page: undefined, sessionId: undefined });
      requestAnimationFrame(() => window.dispatchEvent(new Event(FOCUS_COMPOSER_EVENT)));
      return;
    }
    void sessionNav.newSession();
  }

  function handleSessionDeleted(deletedId: string, remaining: SessionListEntry[]) {
    // 2026-12-17: deleting the open session with no project lands on the New
    // session page (the app's start), not on another quick task.
    sessionNav.sessionDeleted(deletedId, remaining, route.sessionId);
    if (!phone && project.is_scratch && deletedId === route.sessionId) setRoute({ name: 'list' });
  }

  // Automations "try this in chat" and "New automation" (spec 137 decision
  // 2): back to chat with `/automate` picked. Rides the existing one-shot
  // composer prefill (route.draft, the Workbench doorway) — filled, never sent.
  function handleTryInChat(text: string) {
    navigate({ ...route, page: undefined, draft: text, draftSkill: 'automate' });
  }

  function handleNewAutomation() {
    handleTryInChat(t('automations.example.schedule'));
  }

  // Back (phone only): up one level (a page's parent, else the chat home),
  // carrying the page's own landing patch (Pricing → Settings lands on Budget).
  function handleBack() {
    if (!page) return;
    navigate({ ...routeUp(route), ...(PROJECT_PAGES[page].backPatch ?? {}) });
  }

  const trail = pageTrail(page);
  const projectName = projectDisplayName(project, t);
  // The pages above this one, as crumb links (`Settings` above `Pricing`).
  const crumbs = trail.slice(0, -1).map((p) => ({
    label: t(PROJECT_PAGES[p].titleKey),
    onClick: () => navigate({ ...route, page: p }),
  }));

  // ── Pieces the column (desktop, narrow) and the phone header share ───────

  // Budget corner (P3-G): converted window spend / warn / exhausted pill.
  // Reads the same GET /cost as the settings meter; event-driven (no
  // polling). Click → Budget settings.
  const budgetPaused = snapshot?.pause_reason === 'budget';
  const budget = (plain: boolean) => (
    <BudgetCorner
      project={project}
      pauseReason={snapshot?.pause_reason}
      onOpenBudgetSettings={handleOpenBudgetSettings}
      plain={plain}
    />
  );

  // Spec 137 gap 3: below the dock threshold there is no panel handle, so the
  // panel gets a button — an overlay on a narrow desktop window, the bottom
  // sheet on a phone.
  const panelButton = !dockable && (
    <button
      type="button"
      onClick={panel.openOverlay}
      aria-label={t('projectDetail.openPanel')}
      aria-keyshortcuts={appShortcutAria('panel')}
      data-tip={t('projectDetail.openPanel')}
      data-testid="panel-open-button"
      data-tour="panel-button"
      className="inline-flex shrink-0 items-center justify-center w-7 h-7 rounded-md text-secondary hover:text-primary hover:bg-card-hover transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50 max-md:w-10 max-md:h-10"
    >
      <PanelRight size={16} aria-hidden="true" />
    </button>
  );

  const statusSummaryLine = statusSummary ? (
    <p className="text-caption text-secondary truncate">{statusSummary}</p>
  ) : null;

  // The page (or the chat) itself. `relative` so the file-preview drawer
  // (absolute) overlays only this area. It clips without being scrollable
  // (`project-body-clip`): every closed sheet (preview, panel, undo) waits
  // just below it, and a scrolled overflow-hidden box lifted one into view. The OpenPathContext hands the
  // drawer-open handler down to the chat's MarkdownContent and to the
  // drawer's own preview (spec 153 note links).
  const body = (
    <div
      {...(pageDef ? hairline.scrollProps : {})}
      className={`flex-1 project-body-clip min-h-0 relative ${phone ? 'vt-project-body' : ''}`}
    >
      <OpenPathContext.Provider value={handleOpenPath}>
      <PathProjectContext.Provider value={project.project_id}>
        {pageDef
          ? pageDef.render({
              project,
              route,
              setRoute,
              content: pageContent[pageDef.key],
              agentsAvailable,
              onTryInChat: handleTryInChat,
              onNewAutomation: handleNewAutomation,
            })
          : children}
        {/* Inside the provider: a relative link in a previewed markdown file
            (an imported INDEX's notes) opens through the same handler. */}
        <FilePreviewDrawer
          open={previewPath !== null && !chatPanelOwnsPreview}
          // Content-driven (NOT previewPath): the drawer renders its content
          // while still off-screen so the slide-in reveals an already-painted
          // layer. Also keeps content during the close slide-out (no empty
          // "select a file" flash on close either).
          selectedPath={previewContent?.path ?? null}
          fileContent={previewContent}
          loading={previewLoading}
          onClose={handleClosePreview}
          // A file outside the project (2026-12-16) is read-only: no save, no
          // history; Reveal where reveal works.
          onSave={previewContent?.outside ? undefined : (path, content) => saveFileContent(
            project.project_id, path, content, shownFilesSession(project.project_id))}
          historyProjectId={previewContent?.outside ? undefined : project.project_id}
          onReveal={previewContent?.outside && route.sessionId && canRevealInFileManager()
            ? (path) => void revealOutsidePath(project.project_id, route.sessionId!, path)
            : undefined}
        />
      </PathProjectContext.Provider>
      </OpenPathContext.Provider>
      {previewToast && (
        <div className="absolute bottom-4 left-1/2 -translate-x-1/2 z-50 px-4 py-2 rounded-lg bg-primary text-background text-body shadow-lg max-w-[90%] text-center pointer-events-none">
          {previewToast}
        </div>
      )}
    </div>
  );

  // ── Phone: no column (the 1027-C layout; one header row since batch 1214) ─
  if (phone) {
    return (
      <div className="flex flex-col flex-1 min-h-0 bg-card">
        {pageDef ? (
          // A page: the header folds into the toolbar (both carry
          // `vt-project-header`, so the View Transition morphs one into the
          // other — see index.css). The crumb walks the registry's parent chain.
          <PageToolbar
            parent={projectName}
            onParent={() => navigate({ ...route, page: undefined })}
            crumbs={crumbs}
            title={t(pageDef.titleKey)}
            onBack={handleBack}
            backTestId={pageDef.backTestId}
            titleTestId={pageDef.titleTestId}
            scrolled={hairline.scrolled}
          />
        ) : (
          // Everything above the conversation, as one unit (see above). One
          // row (batch 1214): Back (the project list), the Orbital mark
          // (home), the project name that opens this project's sessions,
          // then +, the panel and the gear.
          // The hairline under it is the one the Tasks band's top border drew
          // (2026-12-14): the chat scrolls under the header, and without it
          // the two run together.
          <div className="vt-project-header shrink-0 bg-card border-b border-border">
            <div
              data-testid="phone-project-header"
              className={`flex items-center gap-1 pr-2 pt-3 pb-1.5 ${onProjects ? 'pl-0.5' : 'pl-1.5'}`}
            >
              {onProjects && (
                // Narrow (32px) but a full 44px tall touch target; the mark
                // sits right against it.
                <button
                  type="button"
                  onClick={onProjects}
                  aria-label={t('sidebar.projects')}
                  title={t('sidebar.projects')}
                  data-testid="phone-back-projects"
                  className="-mr-2 inline-flex h-11 w-8 shrink-0 items-center justify-center rounded-md text-secondary hover:text-primary hover:bg-card-hover transition-colors"
                >
                  <ChevronLeft size={20} strokeWidth={1.9} aria-hidden="true" />
                </button>
              )}
              {onHome && (
                <button
                  type="button"
                  onClick={onHome}
                  aria-label={t('workbench.title')}
                  title={t('workbench.title')}
                  data-testid="mobile-home"
                  className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-lg"
                >
                  <img src="/icon-192.png" alt="" aria-hidden="true" className="h-6 w-6 rounded-md" />
                </button>
              )}
              <h1 className="flex flex-1 min-w-0">
                {/* data-tour on the name button, not the flex-1 heading: a
                    half-screen-wide box around a short name points at nothing.
                    Item 157: no state badge, no spend pill here. */}
                <button
                  type="button"
                  data-tour="project-header"
                  data-testid="phone-session-switcher"
                  aria-haspopup="dialog"
                  aria-expanded={sheetOpen}
                  aria-label={`${projectName} · ${t('sessionSidebar.header')}`}
                  onClick={() => setSheetFor(project.project_id)}
                  className={`flex min-w-0 max-w-full items-center gap-1 min-h-[44px] rounded-lg text-left ${onHome ? 'px-1' : 'px-2.5'}`}
                >
                  <span className="vt-project-title truncate min-w-0 text-title font-semibold text-primary">
                    {projectName}
                  </span>
                  <ChevronDown size={16} strokeWidth={2} aria-hidden="true" className="shrink-0 text-secondary" />
                </button>
              </h1>
              {/* Exactly three on the right: New session (the phone has no
                  session column; item 157), the panel, the gear. */}
              <div className="flex items-center shrink-0">
                <button
                  type="button"
                  onClick={handleNewSession}
                  aria-label={t('sessionSidebar.newSessionRow')}
                  title={t('sessionSidebar.newSessionRow')}
                  data-testid="phone-new-session"
                  className="inline-flex shrink-0 items-center justify-center w-10 h-10 rounded-md text-secondary hover:text-primary hover:bg-card-hover transition-colors"
                >
                  <Plus size={17} strokeWidth={1.9} aria-hidden="true" />
                </button>
                {panelButton}
                <span data-tour="project-settings" className="inline-flex">
                  <SettingsIcon size="phone" onClick={handleSettingsClick} />
                </span>
              </div>
            </div>
            {/* A budget that paused the queue stops work, so it shows here
                rather than hiding in Settings; the status summary beside it. */}
            {(budgetPaused || statusSummaryLine) && (
              <div className="flex items-center gap-2 min-w-0 px-4 pb-2">
                {budgetPaused && budget(false)}
                {statusSummaryLine && <div className="min-w-0 flex-1">{statusSummaryLine}</div>}
              </div>
            )}
            {/* No Tasks line on the phone (2026-12-14): queue and automations
                are not a first concept here, so the row (and the status
                summary) meets the chat directly. The one way into Tasks is
                the first row of the session sheet; Quick Tasks has no Tasks
                (its desktop column has no line either), so no row there. */}
            {sheetOpen && (
              <PhoneSessionSheet
                projectId={project.project_id}
                selectedSessionId={route.sessionId}
                onSelect={(sessionId) => {
                  closeSheet();
                  handleSelectSession(sessionId);
                }}
                onClose={closeSheet}
                top={
                  project.is_scratch ? undefined : (
                    <TasksStatusLine
                      variant="sheet"
                      running={runningCount}
                      queued={queuedCount}
                      triggers={triggers}
                      onOpen={(pane) => {
                        closeSheet();
                        handleOpenTasks(pane);
                      }}
                    />
                  )
                }
              />
            )}
          </div>
        )}
        {body}
      </div>
    );
  }

  // ── Desktop and narrow: the project column + the right area ──────────────
  const settingsOpen = trail[0] === 'settings';
  return (
    // Design pass D: the column and the rail sit on the window's chrome and
    // paint nothing of their own; the right area is the sheet.
    <div className="flex flex-1 min-w-0 min-h-0" data-testid="project-shell">
      {columnCollapsed ? (
        // The folded column: same tint and edge as the open one, 20px wide.
        // `project-rail`, not `project-column`: the mac titlebar band's tint
        // follows the column's width (index.css).
        <aside
          data-testid="session-rail"
          aria-label={projectName}
          className="project-rail relative z-[1] w-5 shrink-0 min-h-0 pt-chrome"
        >
          <SessionColumnEdge />
          {/* 2026-11-30: the rail carries only its expand chevron; the gear,
              New session, 概览 and the panel button are on the open column. */}
          <SessionRail
            projectId={project.project_id}
            selectedSessionId={route.sessionId}
            onExpand={() => setCollapsed(false)}
          />
        </aside>
      ) : (
        <aside
          data-testid="project-column"
          aria-label={projectName}
          // 260 beside a docked panel, 220 on a narrow window (the column the
          // session list had, now holding the whole project).
          style={{ width: dockable ? 260 : 220 }}
          className="project-column relative z-[1] group/column flex flex-col shrink-0 min-h-0 pt-chrome"
        >
          {/* The hairline against the project list (2026-11-30). */}
          <SessionColumnEdge />
          {project.is_scratch ? (
            // 2026-11-29: a session with no project — the column is 工作台's,
            // with no project name, gear or automations line.
            <HomeColumnHeader onHome={() => setRoute({ name: 'list' })} />
          ) : (
          <>
          <div className="flex flex-col gap-1.5 px-4 pt-[18px] pb-1.5 shrink-0">
            <div className="flex items-center gap-2 min-w-0">
              {/* No state dot by the name: inside the project the agents' own
                  rows show what is running. The dot stays in the project list,
                  where it tells the active project apart. */}
              {/* The tour's "your project" stop spotlights the name itself (not
                  the whole row: the gear is a stop of its own). */}
              {/* The name opens the project's context page (2026-11-29). The
                  selection there is the 概览 row's, so the name stays a
                  plain heading at rest. */}
              <h1 data-tour="project-header" className="min-w-0 flex">
                <button
                  type="button"
                  data-testid="project-column-name"
                  onClick={handleOpenLanding}
                  title={projectName}
                  className="min-w-0 truncate -mx-1.5 px-1.5 py-0.5 rounded-[var(--r-small)] text-left text-title font-semibold text-primary transition-colors hover:bg-chrome-hover"
                >
                  {projectName}
                </button>
              </h1>
              <div className="ml-auto flex items-center gap-0.5 shrink-0">
                {panelButton}
                <span data-tour="project-settings" className="inline-flex">
                  <SettingsIcon size="column" selected={settingsOpen} onClick={handleSettingsClick} />
                </span>
              </div>
            </div>
            {/* Item 157: the "model · spend" line is gone — spend lives in
                project settings (Budget), the model in the composer's pin menu.
                Only a budget that paused the queue still shows here: that one
                stops work, so it must not hide in Settings. */}
            {budgetPaused && (
              <div className="flex items-center min-w-0 text-micro whitespace-nowrap" data-testid="project-spend">
                {budget(true)}
              </div>
            )}
            {statusSummaryLine}
          </div>
          {/* The status line — the only way into Tasks (spec 137). Always
              rendered: a teaching line when nothing is scheduled or queued. */}
          <TasksStatusLine
            running={runningCount}
            queued={queuedCount}
            triggers={triggers}
            onOpen={handleOpenTasks}
            selected={page === 'tasks'}
            teach={project.manager_ready !== false}
          />
          </>
          )}
          <SessionSidebar
            projectId={project.project_id}
            selectedSessionId={route.sessionId}
            pageOpen={page !== undefined}
            onSessionSelect={handleSelectSession}
            onNewSession={handleNewSession}
            onSessionDeleted={handleSessionDeleted}
            projects={projects}
            onSessionMoved={sessionNav.sessionMoved}
            overview={landingHome ? { active: onLanding, onOpen: handleOpenLanding } : undefined}
          />
          {/* The collapse handle: a direct child of the column, not of the
              scrolling list, so it is never clipped and never scrolls. */}
          <SessionColumnHandle label={t('sessionSidebar.collapse')} onCollapse={() => setCollapsed(true)} />
        </aside>
      )}
      {/* The right area: the chat, or the page opened from the column. One
          `vt-project-body`, so a move between them swaps it as a whole while
          the column stays put. */}
      {/* Design pass D: the right area is the sheet. The view transition
          name sits on a wrapper INSIDE it, so on a page switch the content
          swaps while the sheet itself (its corners, ring and shadow) stays
          put; index.css rounds the transition group's clip to match. */}
      <div
        className="sheet flex flex-col flex-1 min-w-0 min-h-0 bg-card"
        data-testid="project-main"
      >
        <div className="vt-project-body flex flex-col flex-1 min-w-0 min-h-0">
          {/* A page starts with its own heading (no bar): the column is the
              navigation, so there is nothing to put beside the title. */}
          {pageDef && (
            <PageHeading
              parents={crumbs}
              title={t(pageDef.titleKey)}
              titleTestId={pageDef.titleTestId}
              scrolled={hairline.scrolled}
            />
          )}
          {body}
        </div>
      </div>
    </div>
  );
}
