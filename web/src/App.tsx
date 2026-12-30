// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { usePlatform } from './hooks/usePlatform';
import { useProjects } from './hooks/useProjects';
import { useTriggers } from './hooks/useTriggers';
import {
  applyQuotaUpdate,
  fetchAgentAvailability,
  noteAccountsUpdated,
  settleInstalledAgents,
  useInstalledAgents,
  projectAgents,
} from './hooks/useAgentAvailability';
import { useWebSocket, type ConnectionState } from './hooks/useWebSocket';
import { listenForPathCheckInvalidation } from './utils/pathCheckStore';
import { bumpPricingVersion } from './budget/pricingVersion';
import UpdatePill from './components/UpdatePill';
import AgentUpdateCard from './components/AgentUpdateCard';
import { useAgentUpdates } from './hooks/useAgentUpdates';
import type {
  AgentRunStatus,
  ApprovalRequestEvent,
  ApprovalResolvedEvent,
  AgentStatusEvent,
  StatusSummaryEvent,
  ProjectCreateRequest,
  SessionListEntry,
  WebSocketEvent,
  SetupGateSettings,
} from './types';
import { routeKey, type Route } from './route';
import SetupGate from './components/SetupGate';
import WelcomePage from './components/welcome/WelcomePage';
import Sidebar from './components/Sidebar';
import DesktopSidebar, { SidebarRail } from './components/DesktopSidebar';
import ProjectSearch from './components/ProjectSearch';
import CreateProject from './components/CreateProject';
import ImportProjectsDialog from './components/ImportProjectsDialog';
import { markFreshSession } from './utils/freshSession';
import { isFirstRun, needsSetupWizard, wizardLandingProjectId } from './utils/firstRun';
import {
  OPEN_PROJECT_EVENT, firstRoute, launchProjectMissing, projectIdOfEvent, takeLaunchProject,
} from './utils/launchProject';
import FirstJourneyTour from './tour/FirstJourneyTour';
import ProjectDetail from './components/ProjectDetail';
import AppPhoneHeader from './components/AppPhoneHeader';
import { appPhoneHeaderShown } from './utils/appPhoneHeader';
import QueueTab from './components/QueueTab';
import SettingsModalPage from './components/SettingsModalPage';
import PricingEditorPage from './components/PricingEditorPage';
import ChatTab from './components/ChatTab';
import ErrorBoundary from './components/ErrorBoundary';
import GlobalSettings, { requestedPhoneConnect, requestedSettingsSection } from './components/GlobalSettings';
import NewSessionPage from './components/NewSessionPage';
import WorkbenchPage from './components/WorkbenchPage';
import TodoPage from './components/TodoPage';
import ArtifactsPage from './components/ArtifactsPage';
import PeoplePage from './people/PeoplePage';
import { usePeople, usePeopleSync } from './people/store';
import { clearRoutedMark, refreshFeed, useWorkbenchFeed, useWorkbenchFeedSync } from './hooks/useWorkbenchFeed';
import {
  dismissBackgroundImport, importIndicator, retryBackgroundImport, useBackgroundImport,
} from './utils/backgroundImport';
import { useSourcesSync } from './components/sources/sourcesStore';
import { useCheckedMarks, useUnreadFlags } from './hooks/useSeenReplies';
import { useHomeShortcut, useNewSessionShortcut } from './hooks/useHomeShortcut';
import { useAppShortcut } from './hooks/usePanelShortcuts';
import { restoreMaximized } from './hooks/usePanelState';
import { persistActiveSession } from './hooks/useSession';
import { fetchSessions } from './hooks/useSessions';
import { checkFirstSend } from './hooks/useFirstSend';
import { readSidebarFolded, writeSidebarFolded } from './utils/sidebarState';
import { FOCUS_COMPOSER_EVENT } from './utils/focusComposer';
import { useAgentRecheckOnFocus } from './hooks/useAgentRecheckOnFocus';
import { useProjectListSync } from './hooks/useProjectListSync';
import { noteAgentStatus } from './hooks/useFileHistory';
import { buildFeedGroups, unreadCounts } from './components/workbench/feedModel';
import { todoNavSummary } from './components/todo/todoModel';
import { useT } from './i18n/useT';
import { api, isRemotePhone } from './config';
import PhoneOffer from './components/PhoneOffer';
import ComputerAway from './components/ComputerAway';
import { pageNotifications } from './lib/systemNotify';
import { AllProjectsContext, type AllProjects } from './components/allProjectsContext';
import { readNotificationTarget, withoutNotificationTarget } from './phone/phonePush';
import {
  SUB_AGENTS_RUNNING_EVENTS,
  aggregateProjectStatus,
  approvalsWithFeedWaits,
  createSubAgentsRunningSync,
  sessionStatusOf,
  type SessionStatusMap,
} from './utils/projectStatus';

function mapConnectionState(
  state: ConnectionState,
): 'connected' | 'reconnecting' | 'disconnected' | 'daemon_offline' {
  if (state !== 'connected') {
    return state === 'connecting' ? 'reconnecting' : 'disconnected';
  }
  return 'connected';
}

/** How often the project list is refetched while the first-run import runs. */
const IMPORT_POLL_MS = 2500;

/** The install command's folder (`?project=<id>` from the desktop shell),
 *  read once per page load: the first route (utils/launchProject). */
const LAUNCH_PROJECT_ID = takeLaunchProject(window.location, window.history);

export default function App() {
  const t = useT();
  const platform = usePlatform();
  const {
    projects,
    listProjects,
    createProject,
    refreshProject,
    updateProject,
    reorderProjects,
    deleteProject,
  } = useProjects();
  const ws = useWebSocket();

  const [setupComplete, setSetupComplete] = useState<boolean | null>(null);
  const [needsWizard, setNeedsWizard] = useState<boolean | null>(null);
  // A notification tap opens `/?project=<id>[&session=<id>]` (spec 211): land
  // there, then take the target out of the address. Otherwise the project
  // the app was launched on (one-line install), or the list.
  const [route, setRoute] = useState<Route>(() => {
    const target = readNotificationTarget(window.location.search);
    if (!target) return firstRoute(LAUNCH_PROJECT_ID);
    try {
      window.history.replaceState(window.history.state, '', withoutNotificationTarget(window.location.href));
    } catch {
      // the route still opens
    }
    return { name: 'project', projectId: target.projectId, sessionId: target.sessionId };
  });
  // One-shot deep link into Global Settings (the `open-global-settings`
  // event's detail.section). Kept beside the route rather than in it: only
  // the window event carries one, and the settings route stays a bare name.
  const [globalSettingsSection, setGlobalSettingsSection] = useState<string | undefined>(undefined);
  // Counts the events, so one that names the section already asked for (the
  // sidebar's phone button, pressed again after scrolling away) scrolls again.
  const [globalSettingsScrollRequest, setGlobalSettingsScrollRequest] = useState(0);
  // Counts the events that also ask to connect a phone (the sidebar's phone
  // button). Back to 0 on leaving Settings, so a later visit by any other
  // way finds no request waiting.
  const [phoneConnectRequest, setPhoneConnectRequest] = useState(0);
  useEffect(() => {
    if (route.name !== 'settings') setPhoneConnectRequest(0);
  }, [route.name]);
  // The desktop sidebar (2026-12-24) is on every route and never folds by
  // itself. ⌘B / Ctrl+B folds it to a 20px rail and back, per device; the
  // attribute tells a maximized document where the sidebar ends (index.css).
  const [sidebarFolded, setSidebarFolded] = useState(readSidebarFolded);
  function toggleSidebar() {
    setSidebarFolded(!sidebarFolded);
    writeSidebarFolded(!sidebarFolded);
  }
  useLayoutEffect(() => {
    document.documentElement.dataset.sidebar = sidebarFolded ? 'folded' : 'open';
  }, [sidebarFolded]);
  const [searchOpen, setSearchOpen] = useState(false);

  // Spec 155: sessions of a project run in parallel. `sessionStatuses` holds
  // each session's own status (every agent.status carries its session_id);
  // `lastStatuses` is the newest status per project (also the REST
  // hydration's aggregate). The project-level `agentStatuses` the dot, the
  // strip and the triggers read is derived from both (aggregateProjectStatus);
  // ChatView and the Workbench pane read the viewed session's own entry.
  const [lastStatuses, setLastStatuses] = useState<Record<string, AgentRunStatus>>({});
  const [sessionStatuses, setSessionStatuses] = useState<SessionStatusMap>({});
  const agentStatuses = useMemo(() => {
    const out: Record<string, AgentRunStatus> = {};
    for (const pid of new Set([...Object.keys(lastStatuses), ...Object.keys(sessionStatuses)])) {
      out[pid] = aggregateProjectStatus(lastStatuses[pid], sessionStatuses[pid]);
    }
    return out;
  }, [lastStatuses, sessionStatuses]);
  const [statusTicks, setStatusTicks] = useState<Record<string, number>>({});
  const [sessionTicks, setSessionTicks] = useState<Record<string, Record<string, number>>>({});
  const [statusSummaries, setStatusSummaries] = useState<Record<string, string>>({});
  const [pendingApprovals, setPendingApprovals] = useState<Record<string, number>>({});
  // Spec 095: a worker has an open turn in the project (run-status
  // `sub_agents_running`). A pinned dispatch runs no management turn, so
  // `agentStatuses` stays idle for the whole run; the project dot reads this.
  const [subAgentsRunning, setSubAgentsRunning] = useState<Record<string, boolean>>({});
  const [subAgentsSync] = useState(() =>
    createSubAgentsRunningSync(
      (projectId) =>
        api<{ sub_agents_running?: boolean }>(
          `/api/v2/agents/${encodeURIComponent(projectId)}/run-status`,
        ).then((result) => result.sub_agents_running),
      (projectId, running) =>
        setSubAgentsRunning((prev) =>
          (prev[projectId] ?? false) === running ? prev : { ...prev, [projectId]: running },
        ),
    ),
  );
  // Project-level agent availability. Lifted out of ChatView so a Files->Chat
  // tab switch doesn't block on the daemon's /agents/available cache miss
  // (cold call can take up to 8s). null = not yet loaded.
  const agentsAvailable = useInstalledAgents();
  // Global/default LLM model (from app settings) — header fallback when a
  // project has no per-project model pinned. Fetched once on mount.
  const [defaultModel, setDefaultModel] = useState<string>('');
  useEffect(() => {
    api<{ llm?: { model?: string } }>('/api/v2/settings')
      .then((d) => setDefaultModel(d?.llm?.model || ''))
      .catch(() => {});
  }, []);

  // Sandbox-repair affordance: the wizard's old sandbox step carried the only
  // Retry Setup button; with that step removed (spec 011 §0.7) the warning
  // banner hosts it instead. triggerSetup re-fetches status on success, which
  // hides the banner when setup completes.
  const [sandboxRetrying, setSandboxRetrying] = useState(false);
  // Derive selected project ID from route for convenience
  const selectedProjectId = route.name === 'project' ? route.projectId : null;

  // ── First-journey tour ────────────────────────────────────────────────
  // Batch 1123: the tour never opens by itself. It shows only when asked for
  // from Settings → About ("Take the tour"); a device's old `pending` mark in
  // localStorage is no longer read.
  const [tourReplay, setTourReplay] = useState(false);
  const closeTour = useCallback(() => setTourReplay(false), []);

  const { triggers, fetchTriggers, toggleTrigger, deleteTrigger } = useTriggers(selectedProjectId ?? '');

  // Fetch triggers when selected project changes or agent goes idle
  const selectedStatus = selectedProjectId ? agentStatuses[selectedProjectId] : undefined;
  useEffect(() => {
    if (selectedProjectId) {
      fetchTriggers();
    }
  }, [selectedProjectId, fetchTriggers]);
  useEffect(() => {
    if (selectedProjectId && selectedStatus === 'idle') {
      fetchTriggers();
    }
  }, [selectedProjectId, selectedStatus, fetchTriggers]);

  // Fetch agent availability ONCE at app mount. Pre-filtered to the shape the
  // composer pin mark consumes: installed
  // sub-agents, no 'built-in'. The list is project-independent (the endpoint
  // takes no project and probes installed CLI binaries on disk — slow), so
  // fetching per project select and clearing meanwhile made the pin control
  // unmount and pop in late on every session open. Stale-while-revalidate:
  // the list is never cleared once loaded.
  // A sweep or an install that changed an agent says so over the WS, so the pin
  // menu picks it up without a reload. Otherwise it stays stale for the whole
  // page lifetime.
  const [agentsGeneration, setAgentsGeneration] = useState(0);
  useEffect(() => {
    const bump = () => setAgentsGeneration((g) => g + 1);
    ws.on('sub_agent_install_done', bump);
    ws.on('sub_agents.updated', bump);
    return () => {
      ws.off('sub_agent_install_done', bump);
      ws.off('sub_agents.updated', bump);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  // Spec 099: the same fetch fills the availability store (readiness +
  // subscription quota) the pin menu reads; `agent.quota_updated` keeps the
  // quota live between fetches.
  useEffect(() => {
    const onQuota = (e: WebSocketEvent) => {
      // Spec 212: `account` absent = home (the normal login).
      if (e.type === 'agent.quota_updated') applyQuotaUpdate(e.agent, e.snapshot, e.account);
    };
    // Spec 212: an account added, signed in again, removed or made default.
    const onAccounts = (e: WebSocketEvent) => {
      if (e.type === 'agent.accounts_updated') noteAccountsUpdated();
    };
    ws.on('agent.quota_updated', onQuota);
    ws.on('agent.accounts_updated', onAccounts);
    return () => {
      ws.off('agent.quota_updated', onQuota);
      ws.off('agent.accounts_updated', onAccounts);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  // Spec 213: a chat path checked as "not a file" is asked again once a
  // turn ends or a file may have changed in its project.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => listenForPathCheckInvalidation(ws.on, ws.off), []);
  useEffect(() => {
    // First load failed → settle on empty (the @-dropdown shows no matches).
    fetchAgentAvailability().catch(settleInstalledAgents);
  }, [agentsGeneration]);

  // Mobile panel swap navigation. Spec 154 §5.10: the phone opens on the
  // content pane (the Workbench) unless this is the first run, which keeps
  // the project list (decided once, when the first project list loads).
  const [isMobile, setIsMobile] = useState(false);
  const [mobileView, setMobileView] = useState<'sidebar' | 'content'>('content');
  const mobileViewDecidedRef = useRef(false);
  useEffect(() => {
    if (mobileViewDecidedRef.current || projects.length === 0) return;
    mobileViewDecidedRef.current = true;
    if (isFirstRun(projects)) setMobileView('sidebar');
  }, [projects]);

  useEffect(() => {
    const mq = window.matchMedia('(max-width: 767px)');
    setIsMobile(mq.matches);
    const handler = (e: MediaQueryListEvent) => setIsMobile(e.matches);
    mq.addEventListener('change', handler);
    return () => mq.removeEventListener('change', handler);
  }, []);

  // Check platform status on mount
  // Remote (phone) clients skip platform setup — it's a desktop-only concern
  useEffect(() => {
    if (isRemotePhone || (window.location.hostname !== 'localhost' && window.location.hostname !== '127.0.0.1')) {
      setSetupComplete(true);
      setNeedsWizard(false);
      // Fetch projects with retry — daemon tunnel may not be ready on page load
      let retryTimer: ReturnType<typeof setTimeout>;
      let retryCount = 0;
      const maxRetries = 3;
      const fetchWithRetry = async () => {
        const result = await listProjects();
        if (result.length === 0 && retryCount < maxRetries) {
          retryCount++;
          retryTimer = setTimeout(fetchWithRetry, retryCount * 2000);
        }
      };
      fetchWithRetry();
      return () => clearTimeout(retryTimer);
    }
    let cancelled = false;
    async function check() {
      const status = await platform.getStatus();
      if (cancelled) return;
      if (status) {
        setSetupComplete(true);
        listProjects();
      } else {
        setSetupComplete(false);
      }
      // First-run wizard: no key AND the key step was never skipped
      // (keyless onboarding). An unreachable daemon still shows it.
      const settingsData = await api<SetupGateSettings>('/api/v2/settings').catch(() => null);
      if (!cancelled) setNeedsWizard(needsSetupWizard(settingsData));
    }
    check();
    return () => { cancelled = true; };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Subscribe to all project IDs when projects change
  useEffect(() => {
    if (!setupComplete || projects.length === 0) return;
    ws.subscribe(projects.map((p) => p.project_id));
  }, [projects, setupComplete]); // eslint-disable-line react-hooks/exhaustive-deps

  // Hydrate agent statuses via REST when projects load or WS reconnects.
  // WS events are the primary source, but can be missed on initial load or
  // after a relay reconnect. This ensures we never show stale 'idle' status.
  useEffect(() => {
    if (!setupComplete || projects.length === 0) return;
    if (ws.connectionState !== 'connected') return;
    let cancelled = false;
    for (const p of projects) {
      const settleWorkers = subAgentsSync.track(p.project_id);
      api<{
        project_id: string;
        status: AgentRunStatus;
        session_statuses?: Record<string, AgentRunStatus>;
        sub_agents_running?: boolean;
      }>(
        `/api/v2/agents/${encodeURIComponent(p.project_id)}/run-status`,
      )
        .then((result) => {
          if (cancelled) return;
          setLastStatuses((prev) => {
            if (prev[result.project_id] === result.status) return prev;
            return { ...prev, [result.project_id]: result.status };
          });
          // Every live session with its status; a session not listed is at
          // rest, so the map is replaced, not merged (spec 155).
          if (result.session_statuses) {
            const live = result.session_statuses;
            setSessionStatuses((prev) => ({ ...prev, [result.project_id]: { ...live } }));
          }
          settleWorkers(result.sub_agents_running);
        })
        .catch(() => {});
    }
    return () => { cancelled = true; };
  }, [setupComplete, projects, ws.connectionState, subAgentsSync]);

  // Spec 095: refetch the worker flag whenever it may have changed. Only the
  // flag is taken from these refetches — a response that lands after a newer
  // agent.status event would otherwise roll the manager status back.
  useEffect(() => {
    const onWorkerEvent = (event: WebSocketEvent) => {
      const projectId = (event as { project_id?: string }).project_id;
      if (projectId) subAgentsSync.refresh(projectId);
    };
    for (const type of SUB_AGENTS_RUNNING_EVENTS) ws.on(type, onWorkerEvent);
    return () => {
      for (const type of SUB_AGENTS_RUNNING_EVENTS) ws.off(type, onWorkerEvent);
    };
  }, [ws, subAgentsSync]);

  // Spec 154 §5.2: one App-level feed behind the Workbench, the strip
  // glyph's dot and the project-list counts (one predicate, one feed).
  useWorkbenchFeedSync(setupComplete === true);
  // Task sources: the 任务来源 count and the panel, live (sources.* events).
  useSourcesSync(setupComplete === true);
  // Spec 226: people and their requests, live (people.changed).
  usePeopleSync(setupComplete === true);
  const people = usePeople();
  const feed = useWorkbenchFeed();
  const checkedMarks = useCheckedMarks();
  const unreadFlags = useUnreadFlags();
  const feedGroups = useMemo(
    () => buildFeedGroups(feed, checkedMarks, Date.now(), unreadFlags),
    [feed, checkedMarks, unreadFlags],
  );
  const projectUnreadCounts = useMemo(() => unreadCounts(feedGroups), [feedGroups]);
  // Spec 222: the project dot also counts the waits the feed rows carry (a
  // worker's permission or question opened before this page loaded).
  const dotApprovals = useMemo(
    () => approvalsWithFeedWaits(pendingApprovals, feed.rows),
    [pendingApprovals, feed.rows],
  );
  // 2026-12-17: the 工作台 glyph's dot is for what arrived by itself (a task
  // source's task, an automation run, a 自动 send still marked ✦) and waits on
  // the user; the user's own sessions have their place on the New session page.
  const anythingWaiting = feedGroups.waiting.some((i) => {
    const r = i.row;
    return !!r && (!!r.source || !!r.trigger_type || !!r.routed_by);
  });

  // Spec 225: the 待办 row's count (every to-do the page lists) and the To-do
  // glyph's dot (a session needs the user; recorded to-dos alone never light it).
  const todoSummary = useMemo(() => todoNavSummary(feed, people.requests), [feed, people.requests]);
  const todoCount = todoSummary.count;
  const todoNeedsYou = todoSummary.needsYou && route.name !== 'todo';

  // 1202: back at the window after being away, ask the daemon to look at the
  // agents again (a sign-in changed in a terminal); rate-limited there.
  useAgentRecheckOnFocus();

  // Spec 154 §5.9: ⌘0 / Ctrl+0 goes to the Workbench from anywhere (not
  // while focus is in the live browser view, which forwards keys to the
  // agent's page). 2026-12-17: ⌘N / Ctrl+N is the compose icon.
  useHomeShortcut(() => {
    setRoute({ name: 'workbench' });
    setMobileView('content');
  });
  useNewSessionShortcut(() => handleNewSession());
  // Kept here, not in the sidebar: a folded sidebar must not forget the run.
  const agentUpdates = useAgentUpdates(!isMobile);
  const [updateCorner, setUpdateCorner] = useState<HTMLElement | null>(null);
  // ⌘B / Ctrl+B folds the sidebar; ⌘⇧B, which folded the session column that
  // is now part of it, does the same.
  useAppShortcut('projects', isMobile ? undefined : toggleSidebar);
  useAppShortcut('sessions', isMobile ? undefined : toggleSidebar);

  // 2026-12-17: the compose icon / ⌘N opens the New session page, its chip on
  // the project being looked at (none from anywhere else). Pressed again on
  // that page it keeps the draft and focuses the box (`focusNonce`).
  const [focusNonce, setFocusNonce] = useState(0);

  // Spec 146: asks changed in a project. The sidebar badge, an open Workbench
  // and the composer's tray all listen for this window event already.
  useEffect(() => {
    const onChanged = () => window.dispatchEvent(new Event('orbital:workbench-changed'));
    ws.on('workbench.changed', onChanged);
    return () => ws.off('workbench.changed', onChanged);
  }, [ws]);

  // WebSocket event handlers
  const handleAgentStatus = useCallback((event: WebSocketEvent) => {
    const e = event as AgentStatusEvent;
    noteAgentStatus(e.project_id, e.status);
    setLastStatuses((prev) => ({ ...prev, [e.project_id]: e.status }));
    setStatusTicks((prev) => ({ ...prev, [e.project_id]: (prev[e.project_id] ?? 0) + 1 }));
    const sid = e.session_id;
    if (sid) {
      setSessionStatuses((prev) => ({
        ...prev,
        [e.project_id]: { ...(prev[e.project_id] ?? {}), [sid]: e.status },
      }));
      setSessionTicks((prev) => {
        const ticks = prev[e.project_id] ?? {};
        return { ...prev, [e.project_id]: { ...ticks, [sid]: (ticks[sid] ?? 0) + 1 } };
      });
    }
  }, []);

  const handleStatusSummary = useCallback((event: WebSocketEvent) => {
    const e = event as StatusSummaryEvent;
    setStatusSummaries((prev) => ({ ...prev, [e.project_id]: e.summary }));
  }, []);

  const handleApprovalRequest = useCallback(
    (event: WebSocketEvent) => {
      const e = event as ApprovalRequestEvent;
      setPendingApprovals((prev) => ({
        ...prev,
        [e.project_id]: (prev[e.project_id] ?? 0) + 1,
      }));
      // Browser notification when tab not focused
      if (!document.hasFocus()) {
        const project = projects.find((p) => p.project_id === e.project_id);
        const name = project?.name ?? t('app.notify.fallbackName');
        const notifications = pageNotifications();
        if (notifications?.permission === 'granted') {
          new notifications(t('app.notify.approval', { name }));
        } else if (notifications && notifications.permission !== 'denied') {
          notifications.requestPermission();
        }
      }
    },
    [projects, t],
  );

  // For a chat that names a conversation of another project (its search line).
  const openSessionRef = useRef(handleOpenSession);
  useLayoutEffect(() => { openSessionRef.current = handleOpenSession; });
  const allProjects = useMemo<AllProjects>(() => ({
    projects,
    openSession: (projectId, sessionId) => openSessionRef.current(projectId, sessionId),
  }), [projects]);

  const handleApprovalResolved = useCallback((event: WebSocketEvent) => {
    const e = event as ApprovalResolvedEvent;
    setPendingApprovals((prev) => {
      const count = (prev[e.project_id] ?? 1) - 1;
      const next = { ...prev };
      if (count <= 0) {
        delete next[e.project_id];
      } else {
        next[e.project_id] = count;
      }
      return next;
    });
  }, []);

  // The event stream came back after a drop (a phone whose computer was
  // away, a restarted daemon): the project list may have moved meanwhile.
  // 'connecting' counts as not connected too: a first handshake that hangs is
  // tried again without the state ever reading 'disconnected'.
  const wasDisconnectedRef = useRef(false);
  useEffect(() => {
    if (ws.connectionState !== 'connected') {
      wasDisconnectedRef.current = true;
    } else if (wasDisconnectedRef.current) {
      wasDisconnectedRef.current = false;
      void listProjects();
    }
  }, [ws.connectionState, listProjects]);
  // ...and when another window or the phone changes it while connected.
  useProjectListSync(listProjects);

  // First run or not (the starters): asked of every project's session list
  // until the user is known to have sent a message, then never again.
  const connected = ws.connectionState === 'connected';
  const projectIdsKey = projects.map((p) => p.project_id).join('\n');
  useEffect(() => {
    if (connected && projectIdsKey) void checkFirstSend(projectIdsKey.split('\n'), fetchSessions);
  }, [connected, projectIdsKey]);

  // Register/unregister WS listeners
  useEffect(() => {
    ws.on('agent.status', handleAgentStatus);
    ws.on('agent.status_summary', handleStatusSummary);
    ws.on('approval.request', handleApprovalRequest);
    ws.on('approval.resolved', handleApprovalResolved);
    return () => {
      ws.off('agent.status', handleAgentStatus);
      ws.off('agent.status_summary', handleStatusSummary);
      ws.off('approval.request', handleApprovalRequest);
      ws.off('approval.resolved', handleApprovalResolved);
    };
  }, [ws, handleAgentStatus, handleStatusSummary, handleApprovalRequest, handleApprovalResolved]);

  // Fix 2B: Listen for status poll overrides from ChatView
  useEffect(() => {
    function onStatusOverride(e: Event) {
      const { project_id, session_id, status } = (e as CustomEvent).detail;
      if (session_id) {
        // ChatView's REST read of the VIEWED session (spec 155).
        setSessionStatuses((prev) => ({
          ...prev,
          [project_id]: { ...(prev[project_id] ?? {}), [session_id]: status },
        }));
        return;
      }
      setLastStatuses((prev) => ({ ...prev, [project_id]: status }));
    }
    window.addEventListener('agent-status-override', onStatusOverride);
    return () => window.removeEventListener('agent-status-override', onStatusOverride);
  }, []);

  // Credential-error surfacing: AgentErrorNotice's "Open Settings" action
  // (deep in ChatView) opens Global Settings — where the API key lives —
  // via the same window-event pattern as agent-status-override, avoiding a
  // callback threaded through ProjectDetail/ChatTab.
  //
  // `detail.section` (optional) names a `data-settings-section` block to
  // scroll to — the composer pin's "API key required" row sends 'llm'.
  // `detail.connectPhone` (the sidebar's phone button) also counts as
  // pressing Connect a phone in Phone Pairing.
  useEffect(() => {
    function onOpenGlobalSettings(e: Event) {
      setGlobalSettingsSection(requestedSettingsSection(e));
      setGlobalSettingsScrollRequest((n) => n + 1);
      if (requestedPhoneConnect(e)) setPhoneConnectRequest((n) => n + 1);
      setRoute({ name: 'settings' });
      setMobileView('content');
    }
    window.addEventListener('open-global-settings', onOpenGlobalSettings);
    return () => window.removeEventListener('open-global-settings', onOpenGlobalSettings);
  }, []);

  // The install command run while Orbital is open: the desktop shell names
  // the project the daemon just opened (utils/launchProject). The daemon has
  // also marked the first run done, so an open Welcome page gives way.
  useEffect(() => {
    async function onOpenProject(e: Event) {
      const projectId = projectIdOfEvent(e);
      if (!projectId) return;
      const loaded = await listProjects();
      if (!loaded.some((p) => p.project_id === projectId)) return;
      setNeedsWizard(false);
      // 2026-12-17: a project made from sessions opens on one of them.
      const sid = (e as CustomEvent<{ sessionId?: unknown } | null>).detail?.sessionId;
      setRoute({ name: 'project', projectId, sessionId: typeof sid === 'string' && sid ? sid : undefined });
      setMobileView('content');
    }
    window.addEventListener(OPEN_PROJECT_EVENT, onOpenProject);
    return () => window.removeEventListener(OPEN_PROJECT_EVENT, onOpenProject);
  }, [listProjects]);

  // A launch that named a project the list does not hold (deleted since):
  // home, not an empty page.
  const launchCheckedRef = useRef(false);
  useEffect(() => {
    if (launchCheckedRef.current || projects.length === 0) return;
    launchCheckedRef.current = true;
    if (launchProjectMissing(LAUNCH_PROJECT_ID, projects)) {
      setRoute((r) => (r.name === 'project' && r.projectId === LAUNCH_PROJECT_ID ? { name: 'list' } : r));
    }
  }, [projects]);

  // Leaving Global Settings re-reads the project rows: a key saved there flips
  // `manager_ready` (the composer's "API key required" pill) and can change
  // each project's `effective_pinned_target`, and nothing else would refetch
  // them until the next reconnect.
  const prevRouteForProjectsRef = useRef<Route['name']>(route.name);
  useEffect(() => {
    const prev = prevRouteForProjectsRef.current;
    prevRouteForProjectsRef.current = route.name;
    if (prev === 'settings' && route.name !== 'settings') void listProjects();
  }, [route.name, listProjects]);

  // The Welcome page's import runs in the background (utils/backgroundImport).
  // While it is out, poll the project list so rows appear as the daemon
  // creates them (there is no project-created event); on each answer refetch
  // the projects and the feed (最近), once.
  const bgImport = useBackgroundImport();
  const importShown = importIndicator(bgImport);
  useEffect(() => {
    if (!importShown.spinner) return;
    const id = window.setInterval(() => { void listProjects(); }, IMPORT_POLL_MS);
    return () => window.clearInterval(id);
  }, [importShown.spinner, listProjects]);
  useEffect(() => {
    if (bgImport.finished === 0) return;
    void listProjects();
    void refreshFeed();
  }, [bgImport.finished, listProjects]);

  // Listen for service worker navigation messages
  useEffect(() => {
    if (!('serviceWorker' in navigator)) return;

    function handleMessage(event: MessageEvent) {
      if (event.data?.type === 'navigate' && event.data.projectId) {
        setRoute({
          name: 'project',
          projectId: event.data.projectId,
          sessionId: typeof event.data.sessionId === 'string' ? event.data.sessionId : undefined,
        });
        setMobileView('content');
      }
    }

    navigator.serviceWorker.addEventListener('message', handleMessage);
    return () => navigator.serviceWorker.removeEventListener('message', handleMessage);
  }, []);

  // Handlers
  async function handleSetupComplete() {
    setSetupComplete(true);
    listProjects();
    await platform.getStatus();
  }

  // A conversation in the sidebar or the search: that session in the chat,
  // whichever project it is in. A maximized document gives way, and opening
  // one Orbital routed clears its ✦ (as the Workbench's cards do).
  function handleOpenSession(projectId: string, sessionId: string) {
    restoreMaximized(projectId);
    if (feed.rows.some((r) => r.project_id === projectId && r.session_id === sessionId && r.routed_by)) {
      clearRoutedMark(projectId, sessionId);
    }
    persistActiveSession(projectId, sessionId);
    setRoute({ name: 'project', projectId, sessionId });
    setMobileView('content');
  }

  // Deleting the open session moves to the project's most recent remaining
  // one.
  function handleSessionDeleted(projectId: string, sessionId: string, remaining: SessionListEntry[]) {
    if (route.name !== 'project' || route.projectId !== projectId || route.sessionId !== sessionId) return;
    const nextId = remaining[0]?.session_id;
    persistActiveSession(projectId, nextId ?? null);
    setRoute({ name: 'project', projectId, sessionId: nextId });
  }

  // The open session moved to another project: the view follows it.
  function handleSessionMoved(projectId: string, sessionId: string, toProjectId: string) {
    setRoute((r) => (r.name === 'project' && r.projectId === projectId && r.sessionId === sessionId
      ? { name: 'project', projectId: toProjectId, sessionId } : r));
  }

  // A project's page, from its name or + in the sidebar. Its Automations and
  // Settings keep the session the user came from, for the way back.
  function handleOpenProjectPage(projectId: string) {
    restoreMaximized(projectId);
    setRoute({ name: 'project', projectId, sessionId: undefined });
  }
  function handleOpenProjectSub(projectId: string, page: 'tasks' | 'settings') {
    restoreMaximized(projectId);
    setRoute((r) => ({
      name: 'project',
      projectId,
      sessionId: r.name === 'project' && r.projectId === projectId ? r.sessionId : undefined,
      page,
      ...(page === 'tasks' ? { queuePane: 'automations' as const } : {}),
    }));
  }
  function handleNewInProject(projectId: string) {
    handleOpenProjectPage(projectId);
    requestAnimationFrame(() => window.dispatchEvent(new Event(FOCUS_COMPOSER_EVENT)));
  }

  function handleSelectProject(id: string) {
    setRoute({ name: 'project', projectId: id, sessionId: undefined });
    setMobileView('content');
  }

  // 2026-12-17: home is the New session page (the phone header's mark, a
  // project's Back on the phone). The 工作台 row, the strip glyph and ⌘0 open
  // the Workbench.
  function handleGoHome() {
    setRoute({ name: 'list' });
    setMobileView('content');
  }

  function handleOpenWorkbench() {
    setRoute({ name: 'workbench' });
    setMobileView('content');
  }

  // Spec 225: the To-do and Artifacts pages, beside the Workbench.
  function handleOpenTodo() {
    setRoute({ name: 'todo' });
    setMobileView('content');
  }

  function handleOpenArtifacts() {
    setRoute({ name: 'artifacts' });
    setMobileView('content');
  }

  // Spec 226: the People page, beside them.
  function handleOpenPeople() {
    setRoute({ name: 'people' });
    setMobileView('content');
  }

  function handleNewSession() {
    setMobileView('content');
    setFocusNonce((n) => n + 1);
    setRoute((r) => {
      if (r.name === 'list') return r;
      const p = r.name === 'project' ? projects.find((x) => x.project_id === r.projectId) : undefined;
      return p && !p.is_scratch ? { name: 'list', newIn: p.project_id } : { name: 'list' };
    });
  }

  function handleNewProject() {
    setRoute({ name: 'create' });
    setMobileView('content');
  }

  async function handleCreateProject(data: ProjectCreateRequest) {
    const created = await createProject(data);
    // Spec 167: a new project opens on its empty chat; the user speaks first
    // and the goals come from that first run.
    setRoute({ name: 'project', projectId: created.project_id, sessionId: undefined });
  }

  async function handleDeleteProject() {
    if (!selectedProjectId) return;
    await deleteProject(selectedProjectId);
    setRoute({ name: 'list' });
    setMobileView('sidebar');
  }

  // Spec 138: open an imported project on a NEW session, so its empty chat
  // shows the left-off cards. The minted id is marked fresh before the route
  // flips (spec 107: no history fetch for a session that cannot exist yet).
  async function openProjectOnNewSession(projectId: string) {
    // 2026-11-29: on desktop an imported project opens on its context page,
    // whose composer starts the session (nothing is minted here).
    if (!isMobile) {
      setRoute({ name: 'project', projectId, sessionId: undefined });
      return;
    }
    let sessionId: string | undefined;
    try {
      const minted = await api<{ session_id?: string }>(
        `/api/v2/agents/${encodeURIComponent(projectId)}/new-session`,
        { method: 'POST', body: JSON.stringify({}) },
      );
      sessionId = minted?.session_id || undefined;
      if (sessionId) markFreshSession(projectId, sessionId);
    } catch {
      // Still open the project; ChatTab picks its most recent session.
    }
    setRoute({ name: 'project', projectId, sessionId });
    setMobileView('content');
  }

  // "Import projects from your agents" (spec 138) — the dialog for users past
  // the wizard. Opens the most recently active imported project.
  const [importOpen, setImportOpen] = useState(false);
  async function handleImported(landingProjectId: string | null) {
    setImportOpen(false);
    const loaded = await listProjects();
    if (landingProjectId && loaded.some((p) => p.project_id === landingProjectId)) {
      await openProjectOnNewSession(landingProjectId);
    }
  }

  // First run: the Welcome page (before the setup gate). Start always lands
  // on the Workbench (batch 1123): no Create Project dialog, no landing
  // project. With no project of their own the composer sends to Quick Tasks.
  if (needsWizard === true) {
    return (
      <WelcomePage
        onComplete={async () => {
          setNeedsWizard(false);
          setSetupComplete(true);
          setRoute({ name: 'list' });
          setMobileView('content');
          // The import (if any) is still running in the background; App
          // refetches the projects and the feed (最近) when it answers.
          await listProjects();
          void refreshFeed();
          await platform.getStatus();
        }}
      />
    );
  }

  // Loading state
  if (setupComplete === null || needsWizard === null) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <span className="text-body text-secondary">{t('app.loading')}</span>
      </div>
    );
  }

  // Setup gate
  if (!setupComplete) {
    return (
      <SetupGate
        setupIssues={platform.status?.setup_issues ?? []}
        onComplete={handleSetupComplete}
      />
    );
  }

  const selectedProject = route.name === 'project'
    ? projects.find((p) => p.project_id === route.projectId)
    : undefined;

  // The tour shows while a replay is asked for and the user is on the chat
  // tab of a project; finishing or skipping turns the replay off.
  const onProjectChat = route.name === 'project' && route.page === undefined;
  // Held until the installed-agents probe has answered (`null` = still
  // loading; it shells out to find CLI binaries, so it is slow). The tour
  // freezes its list of stops when it starts, and the pin mark — the agents
  // stop's anchor — only renders once that list is in: starting early silently
  // dropped the stop.
  const tourShowing =
    onProjectChat && !!selectedProject && agentsAvailable !== null &&
    tourReplay;

  function handleTakeTour() {
    // The tour walks through a project, so open the user's most recent one.
    const projectId = wizardLandingProjectId(projects);
    if (!projectId) return;
    setRoute({ name: 'project', projectId, sessionId: undefined });
    setMobileView('content');
    setTourReplay(true);
  }

  function handleMobileProjects() {
    setMobileView('sidebar');
  }

  const onHome = route.name === 'list' || route.name === 'create';
  const sidebarHidden = isMobile && mobileView !== 'sidebar';
  const contentHidden = isMobile && mobileView !== 'content';

  const connectionState = mapConnectionState(ws.connectionState);
  // What the desktop sidebar and the phone's project list both take.
  const sidebarProps = {
    projects,
    agentStatuses,
    statusSummaries,
    pendingApprovals: dotApprovals,
    subAgentsRunning,
    route,
    connectionState,
    todoCount,
    peopleAsking: people.contacts.some((c) => c.state === 'incoming') && route.name !== 'people',
    onNewSession: handleNewSession,
    waiting: anythingWaiting,
    unreadCounts: projectUnreadCounts,
    onNewProject: handleNewProject,
    // No second import while the first-run one is out: two requests in
    // flight could both create the same folder.
    onImportProjects: importShown.spinner ? undefined : () => setImportOpen(true),
    importing: importShown.spinner,
    importFailed: importShown.failed,
    importLeft: importShown.left,
    importBlocked: importShown.blocked,
    onRetryImport: () => { void retryBackgroundImport(); },
    onDismissImportFailure: dismissBackgroundImport,
    onReorderProjects: reorderProjects,
    onSettings: () => {
      setGlobalSettingsSection(undefined);
      setRoute({ name: 'settings' });
      setMobileView('content');
    },
  };

  return (
    <AllProjectsContext.Provider value={allProjects}>
    <div className="flex h-dvh overflow-hidden">
      <UpdatePill connectionState={connectionState} />
      {/* ⌘K / Ctrl+K or the sidebar's search icon: projects and sessions. */}
      <ProjectSearch
        projects={projects}
        agentStatuses={agentStatuses}
        pendingApprovals={dotApprovals}
        subAgentsRunning={subAgentsRunning}
        onOpenProject={handleSelectProject}
        onOpenSession={handleOpenSession}
        open={searchOpen}
        onOpenChange={setSearchOpen}
      />
      {/* Spec 211, on a phone: one-time offers, and the screen for a
          computer that cannot be reached. */}
      <PhoneOffer />
      <ComputerAway connectionState={ws.connectionState} />
      {/* Desktop: one column, the same on every route (2026-12-24). The phone
          swaps its project list with the content, one full screen each. */}
      {isMobile ? (
        <div className={sidebarHidden ? 'hidden' : 'contents'}>
          {/* 2026-12-18: no 工作台 row on the phone; what arrived shows as
              sessions in its New session page's list. */}
          <Sidebar
            {...sidebarProps}
            onSelectProject={handleSelectProject}
            onSelectTodo={handleOpenTodo}
            onSelectArtifacts={handleOpenArtifacts}
            onSelectPeople={handleOpenPeople}
          />
        </div>
      ) : sidebarFolded ? (
        <SidebarRail onExpand={toggleSidebar} />
      ) : (
        <DesktopSidebar
          {...sidebarProps}
          agentUpdates={agentUpdates}
          todoNeedsYou={todoNeedsYou}
          onSearch={() => setSearchOpen(true)}
          onWorkbench={handleOpenWorkbench}
          onTodo={handleOpenTodo}
          onArtifacts={handleOpenArtifacts}
          onPeople={handleOpenPeople}
          onOpenProject={handleOpenProjectPage}
          onNewInProject={handleNewInProject}
          onOpenAutomations={(id) => handleOpenProjectSub(id, 'tasks')}
          onOpenProjectSettings={(id) => handleOpenProjectSub(id, 'settings')}
          onOpenSession={handleOpenSession}
          onSessionDeleted={handleSessionDeleted}
          onSessionMoved={handleSessionMoved}
        />
      )}

      {/* NOTE: keep a space before `${` — Tailwind's scanner will not extract a
          class that runs straight into a template-literal interpolation, so
          a class glued to `${...}` silently emits no CSS. */}
      {/* Design pass D: <main> paints nothing; the window is the chrome and
          each route's page is a rounded `.sheet` inset into it (index.css).
          The sheet pads its own content past the macOS band, so <main> clears
          the band only on a phone, where there is no sheet. */}
      <main className={`relative flex-1 min-w-0 overflow-hidden flex flex-col max-md:pt-titlebar max-md:bg-card ${contentHidden ? 'hidden' : ''}`}>
        {/* Phone header (spec 154 §5.9): the Orbital mark goes home, the
            right button opens the project list. An open project draws its
            own single row instead (batch 1214). */}
        {appPhoneHeaderShown(isMobile, mobileView, route, !!selectedProject) && (
          <AppPhoneHeader wash={onHome || route.name === 'workbench' || route.name === 'todo' || route.name === 'artifacts' || route.name === 'people'} onHome={handleGoHome} onProjects={handleMobileProjects} />
        )}

        {platform.status && platform.status.platform !== 'null' && !platform.status.setup_complete && (
          <div className="bg-warning/10 border border-warning/20 rounded-lg px-4 py-3 mx-4 mt-4 text-body">
            <span className="text-warning font-medium">{t('app.sandboxWarning.title')}</span>{' '}
            <span className="text-secondary">
              {t('app.sandboxWarning.body')}
            </span>{' '}
            <button
              type="button"
              disabled={sandboxRetrying}
              onClick={() => {
                setSandboxRetrying(true);
                platform.triggerSetup()
                  .catch(() => {})
                  .finally(() => setSandboxRetrying(false));
              }}
              className="underline text-warning hover:opacity-80 disabled:opacity-50"
            >
              {sandboxRetrying ? t('app.sandboxWarning.retrying') : t('app.sandboxWarning.retry')}
            </button>
          </div>
        )}

        {route.name === 'settings' && (
          <GlobalSettings
            scrollToSection={globalSettingsSection}
            scrollRequest={globalSettingsScrollRequest}
            phoneConnectRequest={phoneConnectRequest}
            onBack={() => { setRoute({ name: 'list' }); setMobileView('sidebar'); }}
            onTakeTour={handleTakeTour}
            canTakeTour={wizardLandingProjectId(projects) !== null}
          />
        )}

        {route.name === 'project' && selectedProject && (
          // Scoped to the project view: a render crash here shows a recoverable
          // fallback instead of unmounting the whole app (the app shell/sidebar
          // stays alive). resetKey clears a prior crash when the user navigates.
          <ErrorBoundary resetKey={routeKey(route)}>
            {/* Spec 137: one ProjectDetail for every page. Chat (no page) is
                the home and its body is the children; Tasks, Settings and
                Pricing are pages whose bodies are handed over in
                `pageContent` — ProjectDetail draws the shared toolbar and the
                page registry decides the rest. Only the open page's element
                is ever mounted. */}
            <ProjectDetail
              project={selectedProject}
              agentStatus={agentStatuses[selectedProject.project_id] ?? 'idle'}
              subAgentsRunning={subAgentsRunning[selectedProject.project_id] ?? false}
              statusSummary={statusSummaries[selectedProject.project_id]}
              route={route}
              setRoute={setRoute}
              triggers={triggers}
              onTriggerToggle={toggleTrigger}
              onTriggerDelete={deleteTrigger}
              globalDefaultModel={defaultModel}
              agentsAvailable={agentsAvailable ?? []}
              // The phone's single project row: Back goes to the project
              // list, the mark goes home (batch 1214).
              onHome={handleGoHome}
              onProjects={handleMobileProjects}
              pageContent={{
                tasks: (
                  <QueueTab
                    key={`queue-${selectedProject.project_id}`}
                    projectId={selectedProject.project_id}
                    project={selectedProject}
                    agents={projectAgents(agentsAvailable ?? [], selectedProject)}
                  />
                ),
                settings: (
                  <SettingsModalPage
                    project={selectedProject}
                    // Bound to THIS project, not "whatever is selected when the
                    // request fires": settings autosave, and a pause-then-save can
                    // outlive a switch to another project.
                    onSave={(data) => updateProject(selectedProject.project_id, data)}
                    onDelete={handleDeleteProject}
                    onEditPricing={() => setRoute({ ...route, page: 'pricing' })}
                    scrollToSection={route.settingsAnchor}
                  />
                ),
                // Pricing-table editor (P3-I), a page under Settings. onSaved
                // bumps the module-level pricing version so EVERY mounted
                // useCost (settings meter, header budget corner, queue banner)
                // recomputes against the new rates.
                pricing: <PricingEditorPage onSaved={bumpPricingVersion} />,
              }}
            >
              {route.page === undefined && (
                <ChatTab
                  key={selectedProject.project_id}
                  project={selectedProject}
                  projects={projects}
                  agentStatus={sessionStatusOf(
                    selectedProject.project_id, route.sessionId, sessionStatuses, agentStatuses,
                  )}
                  statusTick={
                    route.sessionId !== undefined
                      ? sessionTicks[selectedProject.project_id]?.[route.sessionId] ?? 0
                      : statusTicks[selectedProject.project_id] ?? 0
                  }
                  agents={agentsAvailable ?? []}
                  route={route}
                  setRoute={setRoute}
                  onRefreshProject={refreshProject}
                  updateCorner={setUpdateCorner}
                />
              )}
            </ProjectDetail>
          </ErrorBoundary>
        )}

        {/* 2026-12-17: home is the New session page — on the first run too.
            'create' keeps it mounted behind the Create Project dialog's
            backdrop. */}
        {onHome && (
          <NewSessionPage
            setRoute={setRoute}
            projects={projects}
            newIn={route.name === 'list' ? route.newIn : undefined}
            focusNonce={isMobile ? 0 : focusNonce}
            agents={agentsAvailable ?? []}
            phone={isMobile}
            managerModel={defaultModel}
            agentStatuses={agentStatuses}
            statusTicks={statusTicks}
            sessionStatuses={sessionStatuses}
            sessionTicks={sessionTicks}
          />
        )}

        {/* 2026-12-17: the Workbench — what arrived without the user. */}
        {route.name === 'workbench' && (
          <WorkbenchPage setRoute={setRoute} projects={projects} phone={isMobile} />
        )}

        {/* Spec 225: the To-do page and the Artifacts page. */}
        {route.name === 'todo' && (
          <TodoPage setRoute={setRoute} projects={projects} phone={isMobile} />
        )}
        {route.name === 'artifacts' && (
          <ArtifactsPage
            setRoute={setRoute}
            projects={projects}
            agents={agentsAvailable ?? []}
            phone={isMobile}
            sessionStatuses={sessionStatuses}
            sessionTicks={sessionTicks}
          />
        )}

        {/* Spec 226: the People page. */}
        {route.name === 'people' && (
          <PeoplePage setRoute={setRoute} projects={projects} contactId={route.contactId} phone={isMobile} />
        )}

        {/* 'blocked' route UI (BlockedBadge view) is a later task — minimal stub for now. */}
        {route.name === 'blocked' && (
          <div data-testid="blocked-route-stub" />
        )}

        {!isMobile && <AgentUpdateCard updates={agentUpdates} corner={updateCorner} />}
      </main>

      {/* New Project is a modal overlay (backlog #25), not page content —
          kept as a sibling of <main> rather than one of its route branches.
          Inside <main> above, 'create' matches only the first-run home; for
          everyone else it leaves <main> empty, so the modal's backdrop sits
          over an empty pane rather than the previous route's content. Cancel
          routes back to 'list'. */}
      {tourShowing && selectedProject && (
        <FirstJourneyTour
          folderName={
            (selectedProject.workspace || '').replace(/[\\/]+$/, '').split(/[\\/]/).filter(Boolean).pop()
            || selectedProject.name
          }
          agentNames={(agentsAvailable ?? []).map((a) => a.name)}
          onClose={closeTour}
        />
      )}

      {importOpen && (
        <ImportProjectsDialog
          onClose={() => setImportOpen(false)}
          onImported={(_result, landing) => { void handleImported(landing); }}
        />
      )}

      {route.name === 'create' && (
        <CreateProject
          onSubmit={handleCreateProject}
          onCancel={() => {
            setRoute({ name: 'list' });
            setMobileView('sidebar');
          }}
        />
      )}
    </div>
    </AllProjectsContext.Provider>
  );
}
