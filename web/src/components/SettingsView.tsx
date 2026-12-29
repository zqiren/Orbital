// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useState, useRef, useEffect, useCallback } from 'react';
import AutonomyScopeHint from './AutonomyScopeHint';
import type {
  Autonomy,
  FallbackModelEntry,
  NotificationPrefs,
  Project,
  ProjectUpdateRequest,
} from '../types';
import { api, BASE_URL, isRemotePhone, ApiError } from '../config';
import { useWebSocket } from '../hooks/useWebSocket';
import CardList from './CardList';
import MigrationNoteBanner from './MigrationNoteBanner';
import FallbackModelsEditor from './FallbackModelsEditor';
import { useCredentialCards } from '../hooks/useCredentialCards';
import { useAutosave } from '../hooks/useAutosave';
import AutosaveStatusPill from './AutosaveStatusPill';
import { type SubAgentMemoryEntry } from './SubAgentMemoryCard';
import { type InstalledSubAgent } from './SubAgentToggleList';
import SubAgentCard from './SubAgentCard';
import BudgetSection from './BudgetSection';
import ProjectConnectorToggles from './ProjectConnectorToggles';
import BetaBadge from './BetaBadge';
import { NetworkAccessSection } from './NetworkAccessSection';
import { UnsandboxedRunsSection, allowlistExecutable } from './UnsandboxedRunsSection';
import { FolderAccessSection } from './FolderAccessSection';
import SafeModeSwitch from './SafeModeSwitch';
import type {
  GlobalSkillsResponse,
  GrantedFolder,
  PendingDomainRequest,
  PendingUnsandboxedRun,
  UnsandboxedRunDecision,
} from '../types';
import SettingsRail, {
  scrollToSettingsSection,
  type SettingsRailSection,
} from './SettingsRail';
import SettingsSection, { SettingsGroup, LabelWithHint } from './SettingsSection';
import { SkillRow, SkillUpload } from './SkillList';
import MakeGlobalSkillButton from './MakeGlobalSkillButton';
import { useT } from '../i18n/useT';
import type { StringKey } from '../i18n/strings';

interface SkillMeta {
  name: string;
  description: string;
  path: string;
  dir_name: string;
}

interface SettingsViewProps {
  project: Project;
  /** Persist a partial update of THIS project. Called for every edit —
   *  the page has no Save button — so it must be bound to `project`. */
  onSave: (data: ProjectUpdateRequest) => Promise<unknown> | void;
  onDelete: () => void;
  /** Navigate to the pricing-table editor. */
  onEditPricing?: () => void;
  /**
   * Optional section to scroll into view on mount — any `data-settings-section`
   * id (P3-G: the header budget corner deep-links here with 'budget').
   * Consumed once via the shared section-scroll mechanism.
   */
  scrollToSection?: string;
}

/**
 * Index-rail entries for the project settings document (spec 011 §0.8).
 * Conditional groups (scratch/relay-gated) and the reserved 'connectors' id
 * (section lands in a later wave) only get a rail entry once a matching
 * data-settings-section element actually exists in the DOM.
 *
 * `groupKey` mirrors the `SettingsGroup` chapters in the document below, so
 * the rail reads as the same five chapters rather than fourteen flat peers.
 * The array order must stay in step with DOM order — the rail renders in DOM
 * order, and a group whose entries were interleaved would print twice.
 */
export const PROJECT_SETTINGS_SECTIONS: SettingsRailSection[] = [
  { id: 'agent-name', labelKey: 'createProject.agentName.label', groupKey: 'settings.group.project' },
  { id: 'project-goals', labelKey: 'settings.projectGoals.label', groupKey: 'settings.group.project' },
  { id: 'project-instructions', labelKey: 'settings.projectInstructions.label', groupKey: 'settings.group.project' },
  { id: 'sub-agents', labelKey: 'settings.subAgents.label', groupKey: 'settings.group.capabilities' },
  { id: 'skills', labelKey: 'settings.skills.label', groupKey: 'settings.group.capabilities' },
  { id: 'connectors', labelKey: 'settingsRail.connectors', groupKey: 'settings.group.capabilities' },
  { id: 'llm', labelKey: 'cards.project.heading', groupKey: 'settings.group.model' },
  { id: 'fallback-models', labelKey: 'fallback.heading', groupKey: 'settings.group.model' },
  { id: 'autonomy', labelKey: 'autonomy.level.label', groupKey: 'settings.group.limits' },
  { id: 'safe-mode', labelKey: 'safeMode.label', groupKey: 'settings.group.limits' },
  { id: 'budget', labelKey: 'settings.budget.label', groupKey: 'settings.group.limits' },
  // Spec 117: the three sandbox surfaces. Folder access and Network access
  // only mount in safe mode, and the rail drops entries with no element.
  { id: 'folders', labelKey: 'settings.folders.label', groupKey: 'settings.group.limits' },
  { id: 'network', labelKey: 'settings.network.label', groupKey: 'settings.group.limits' },
  { id: 'unsandboxed', labelKey: 'settings.unsandboxed.label', groupKey: 'settings.group.limits' },
  { id: 'notifications', labelKey: 'settings.notifications.label', groupKey: 'settings.group.preferences' },
  { id: 'workbench', labelKey: 'settings.workbench.label', groupKey: 'settings.group.preferences' },
  // No groupKey: a one-entry chapter whose heading repeats the entry is noise.
  { id: 'danger', labelKey: 'settings.danger.title' },
];

const AUTONOMY_OPTIONS: {
  value: Autonomy;
  titleKey: StringKey;
  descriptionKey: StringKey;
}[] = [
  {
    value: 'hands_off',
    titleKey: 'autonomy.handsOff.title',
    descriptionKey: 'autonomy.handsOff.desc',
  },
  {
    value: 'check_in',
    titleKey: 'autonomy.checkIn.title',
    descriptionKey: 'autonomy.checkIn.desc',
  },
  {
    value: 'supervised',
    titleKey: 'autonomy.supervised.title',
    descriptionKey: 'autonomy.supervised.desc',
  },
];

export default function SettingsView({
  project,
  onSave,
  onDelete,
  onEditPricing = () => {},
  scrollToSection,
}: SettingsViewProps) {
  const t = useT();
  // Scroll container ref — SettingsRail scopes section discovery, scrollspy,
  // and jump-scrolls to this element; the anchor deep-link shares it.
  const scrollContainerRef = useRef<HTMLDivElement>(null);

  // Deep-link: when opened with a section anchor (e.g. 'budget' from the
  // header corner click), scroll it into view once via the shared section
  // scroll mechanism. Best-effort — no-op in jsdom or for unknown ids.
  useEffect(() => {
    if (scrollToSection && scrollContainerRef.current) {
      scrollToSettingsSection(scrollContainerRef.current, scrollToSection);
    }
  }, [scrollToSection]);
  const [agentName, setAgentName] = useState(project.agent_name || project.name);
  const [projectGoals, setProjectGoals] = useState(project.project_goals_content || '');
  const [standingRules, setStandingRules] = useState(project.user_directives_content || '');
  const [autonomy, setAutonomy] = useState<Autonomy>(project.autonomy);
  // Every edit saves itself: clicks at once, typing after a pause or when the
  // field loses focus. There is no Save button — it made the card picker (and
  // everything else here) look applied when it was not (2026-09-19).
  const autosave = useAutosave<ProjectUpdateRequest>(onSave);
  const { saveNow: sendNow, saveSoon: sendSoon } = autosave;
  // What the user changed on this page. The project detail can arrive after an
  // edit; it must not put the old value back in a box whose edit is still to be
  // saved or retried.
  const edits = useRef<ProjectUpdateRequest>({});
  const saveNow = useCallback((patch: ProjectUpdateRequest) => {
    Object.assign(edits.current, patch);
    sendNow(patch);
  }, [sendNow]);
  const saveSoon = useCallback((patch: ProjectUpdateRequest) => {
    Object.assign(edits.current, patch);
    sendSoon(patch);
  }, [sendSoon]);
  const [confirmingDelete, setConfirmingDelete] = useState(false);
  // Goals and rules come only with the project detail, and a save replaces the
  // file, so their boxes stay disabled unless it has actually loaded.
  const [detailState, setDetailState] = useState<'loading' | 'loaded' | 'failed'>('loading');
  const [notifPrefs, setNotifPrefs] = useState<NotificationPrefs>(
    project.notification_prefs || {},
  );

  // Workbench privacy toggle (spec §6 "Aggregation & privacy") — excludes this
  // project's flagged entries from the GLOBAL Workbench view. The
  // per-project lens is unaffected.
  const [workbenchExcludeGlobal, setWorkbenchExcludeGlobal] = useState(
    project.workbench_exclude_global ?? false,
  );

  // Skills state
  const [skills, setSkills] = useState<SkillMeta[]>([]);
  // Lowercased names + folder names of Orbital's global skills, so a project
  // skill already shared with all projects shows as such after a reload.
  const [globalSkillNames, setGlobalSkillNames] = useState<Set<string>>(() => new Set());
  const [skillError, setSkillError] = useState('');
  const [skillSuccess, setSkillSuccess] = useState('');
  const [uploading, setUploading] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Sub-agent MEMORY.md state
  const [memoryEntries, setMemoryEntries] = useState<SubAgentMemoryEntry[]>([]);
  const [memoryError, setMemoryError] = useState('');

  // Sub-agent enable/disable state. The installed list comes from the
  // memory listing (one entry per installed agent, with `ready` — spec 136
  // C.3); the denylist is per-project.
  // Until that first reply the section's empty state must not double as its
  // loading state and tell the user they have no sub-agents (bug #36).
  const [loadingSubAgents, setLoadingSubAgents] = useState(!project.is_scratch);
  const [disabledSubAgents, setDisabledSubAgents] = useState<string[]>(
    project.disabled_sub_agents ?? [],
  );
  const [subAgentDeploymentInstructions, setSubAgentDeploymentInstructions] = useState(
    project.sub_agent_deployment_instructions ?? '',
  );

  // Per-project connector enablement (spec 011 §0.2 — authenticate globally,
  // enable per project). Saved on each flip, like every other project field;
  // the toggles component only reads/writes this state.
  const [enabledConnectors, setEnabledConnectors] = useState<string[]>(
    project.enabled_connectors ?? [],
  );

  // TOFU network grants (Plan 2). Like enabled_connectors, saved on change —
  // Task 2's PUT route applies the resulting grants to a running agent's proxy
  // immediately. pendingDomainRequests is display + approve/dismiss state;
  // approving moves an entry into approvedDomains and drops it from
  // pendingDomainRequests, and both are saved together.
  const [approvedDomains, setApprovedDomains] = useState<string[]>(
    project.approved_domains ?? [],
  );
  const [pendingDomainRequests, setPendingDomainRequests] = useState<PendingDomainRequest[]>(
    project.pending_domain_requests ?? [],
  );

  // Spec 117. A missing `safe_mode` is TODAY's model (sandbox on): projects
  // from before the field, and rows from a daemon that predates it, both
  // read as on. The remembered executables are a replace-list saved through
  // the project PUT like approved_domains; parked runs and granted folders
  // are answered through their own routes and then dropped locally.
  const [safeMode, setSafeMode] = useState<boolean>(project.safe_mode ?? true);
  const [unsandboxedExecutables, setUnsandboxedExecutables] = useState<string[]>(
    project.unsandboxed_executables ?? [],
  );
  const [pendingUnsandboxedRuns, setPendingUnsandboxedRuns] = useState<PendingUnsandboxedRun[]>(
    project.pending_unsandboxed_runs ?? [],
  );
  const [grantedFolders, setGrantedFolders] = useState<GrantedFolder[]>(
    project.granted_folders ?? [],
  );

  // Budget state. Spend is NOT tracked here anymore — the Budget section reads
  // it exclusively from GET /cost via useCost (P3-F coupled removal of the
  // legacy budget_spent_usd accumulator).
  const [budgetLimit, setBudgetLimit] = useState<string>(
    project.budget_limit_usd != null ? String(project.budget_limit_usd) : '',
  );
  const [budgetCurrency, setBudgetCurrency] = useState<string>(
    project.budget_currency || 'USD',
  );
  const [budgetPeriod, setBudgetPeriod] = useState<
    'daily' | 'weekly' | 'monthly' | 'total'
  >(project.budget_period || 'daily');
  const [budgetAction, setBudgetAction] = useState<'pause' | 'stop'>(
    project.budget_action === 'stop' ? 'stop' : 'pause',
  );

  // Fallback models state
  const [fallbackModels, setFallbackModels] = useState<FallbackModelEntry[]>(
    project.llm_fallback_models || [],
  );
  const fallbackModelsRef = useRef<FallbackModelEntry[]>(fallbackModels);
  // The credential card this project runs on (spec 082). `null` follows the
  // global default and is a value in its own right, not "unset". The provider
  // REGISTRY is no longer fetched here: a card already resolves provider,
  // endpoint and sdk, so this screen has no provider list to render.
  const [cardId, setCardId] = useState<string | null>(project.card_id ?? null);
  // The project surface now renders the same CardList as Global Settings,
  // so it needs the same two mutation hooks (a delete or a test here
  // updates the one shared list).
  const { cards, defaultCardId, loading: cardsLoading, refresh: refreshCards,
          applyCard } = useCredentialCards();

  const pid = project.project_id;

  // Fetch project detail (with disk content) on mount / project change
  useEffect(() => {
    let cancelled = false;
    api<Project>(`/api/v2/projects/${encodeURIComponent(pid)}`)
      .then((detail) => {
        if (cancelled) return;
        Object.assign(detail, edits.current);
        setProjectGoals(detail.project_goals_content || '');
        setStandingRules(detail.user_directives_content || '');
        setBudgetLimit(detail.budget_limit_usd != null ? String(detail.budget_limit_usd) : '');
        if (detail.budget_currency) setBudgetCurrency(detail.budget_currency);
        if (detail.budget_period) setBudgetPeriod(detail.budget_period);
        setBudgetAction(detail.budget_action === 'stop' ? 'stop' : 'pause');
        if (Array.isArray(detail.enabled_connectors)) {
          setEnabledConnectors(detail.enabled_connectors);
        }
        if (Array.isArray(detail.approved_domains)) {
          setApprovedDomains(detail.approved_domains);
        }
        if (Array.isArray(detail.pending_domain_requests)) {
          setPendingDomainRequests(detail.pending_domain_requests);
        }
        if (typeof detail.safe_mode === 'boolean') setSafeMode(detail.safe_mode);
        if (Array.isArray(detail.unsandboxed_executables)) {
          setUnsandboxedExecutables(detail.unsandboxed_executables);
        }
        if (Array.isArray(detail.pending_unsandboxed_runs)) {
          setPendingUnsandboxedRuns(detail.pending_unsandboxed_runs);
        }
        if (Array.isArray(detail.granted_folders)) {
          setGrantedFolders(detail.granted_folders);
        }
        setSubAgentDeploymentInstructions(detail.sub_agent_deployment_instructions ?? '');
        setDetailState('loaded');
      })
      .catch(() => {
        if (!cancelled) setDetailState('failed');
      });
    return () => { cancelled = true; };
  }, [pid]);

  const fetchSkills = useCallback(async () => {
    if (project.is_scratch) return;
    try {
      const data = await api<SkillMeta[]>(
        `/api/v2/projects/${encodeURIComponent(pid)}/skills`,
      );
      setSkills(data);
    } catch {
      // silently ignore — skills section just shows empty
    }
    try {
      const all = await api<GlobalSkillsResponse>('/api/v2/skills');
      const names = new Set<string>();
      for (const g of all?.groups ?? []) {
        if (g.source !== 'global') continue;
        for (const s of g.skills) {
          names.add(s.name.toLowerCase());
          names.add(s.dir_name.toLowerCase());
        }
      }
      setGlobalSkillNames(names);
    } catch {
      // No list = every row offers the share action; a copy then answers 409.
    }
  }, [pid, project.is_scratch]);

  useEffect(() => {
    fetchSkills();
  }, [fetchSkills]);

  // Load sub-agent MEMORY.md list. Re-runs whenever the project changes
  // (which includes when disabled_sub_agents has been edited and saved
  // via the parent — the parent re-fetches and passes a fresh project).
  // Scratch projects don't delegate to sub-agents, so skip.
  const fetchMemories = useCallback(async () => {
    if (project.is_scratch) {
      setLoadingSubAgents(false);
      return;
    }
    setMemoryError('');
    try {
      const data = await api<SubAgentMemoryEntry[]>(
        `/api/v2/projects/${encodeURIComponent(pid)}/sub-agent-memory`,
      );
      setMemoryEntries(data);
    } catch (e) {
      setMemoryError(e instanceof ApiError ? e.detail : t('settings.subAgentMemories.loadError'));
    } finally {
      // Both outcomes, or a failed read wedges the section in "checking…".
      setLoadingSubAgents(false);
    }
  }, [pid, project.is_scratch]);

  useEffect(() => {
    fetchMemories();
  }, [fetchMemories]);

  // Spec 136 A.2: the daemon serves its last sweep at once and announces a
  // background sweep that changed something; catch up without the spinner.
  const ws = useWebSocket();
  useEffect(() => {
    const onUpdated = () => { void fetchMemories(); };
    ws.on('sub_agents.updated', onUpdated);
    return () => { ws.off('sub_agents.updated', onUpdated); };
  }, [ws, fetchMemories]);

  // One card per installed sub-agent, so the user can enable/disable each
  // for THIS project. An older daemon sends no `ready`: treat as ready.
  const installedSubAgents: InstalledSubAgent[] = memoryEntries.map((e) => ({
    slug: e.agent_slug, name: e.agent_name, ready: e.ready ?? true,
  }));

  const handleToggleSubAgent = useCallback((slug: string, enabled: boolean) => {
    const next = enabled
      ? disabledSubAgents.filter((s) => s !== slug)
      : disabledSubAgents.includes(slug) ? disabledSubAgents : [...disabledSubAgents, slug];
    setDisabledSubAgents(next);
    saveNow({ disabled_sub_agents: next });
  }, [disabledSubAgents, saveNow]);

  async function handleDeleteSkill(dirName: string) {
    setSkillError('');
    try {
      await api(`/api/v2/projects/${encodeURIComponent(pid)}/skills/${encodeURIComponent(dirName)}`, {
        method: 'DELETE',
      });
      await fetchSkills();
    } catch (e) {
      setSkillError(e instanceof ApiError ? e.detail : t('settings.skills.deleteError'));
    }
  }

  async function handleSkillUpload(file: File) {
    setSkillError('');
    setSkillSuccess('');
    setUploading(true);
    try {
      const form = new FormData();
      form.append('file', file);
      const url = `${BASE_URL}/api/v2/projects/${encodeURIComponent(pid)}/skills`;
      const resp = await fetch(url, { method: 'POST', body: form });
      if (!resp.ok) {
        const body = await resp.json().catch(() => ({ detail: t('settings.skills.uploadError') }));
        throw new Error(body.detail || `HTTP ${resp.status}`);
      }
      setSkillSuccess(t('settings.skills.added'));
      setTimeout(() => setSkillSuccess(''), 2000);
      await fetchSkills();
    } catch (e) {
      setSkillError(e instanceof Error ? e.message : t('settings.skills.uploadError'));
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  }

  function handleFallbackChange(models: FallbackModelEntry[]) {
    setFallbackModels(models);
    fallbackModelsRef.current = models;
    saveNow({ llm_fallback_models: models });
  }

  function handleCardChange(next: string | null) {
    setCardId(next);
    // Always PRESENT, null included: null is the explicit "follow the global
    // default card", and the daemon applies the field whenever it is in the
    // body. An `|| undefined` here would make "back to default" unsavable —
    // the wart spec 072 left behind on the old key field.
    saveNow({ card_id: next });
  }

  function handleBudgetLimitChange(next: string) {
    setBudgetLimit(next);
    // The currency rides along, as it did with the old Save: without it the
    // daemon picks the provider's currency while this form shows another.
    saveSoon({
      budget_limit_usd: next ? parseFloat(next) : null,
      budget_currency: budgetCurrency,
    });
  }

  function handleDelete() {
    onDelete();
  }

  function handleSafeModeChange(next: boolean) {
    setSafeMode(next);
    saveNow({ safe_mode: next });
  }

  function handleRemoveExecutable(exe: string) {
    const next = unsandboxedExecutables.filter((e) => e !== exe);
    setUnsandboxedExecutables(next);
    saveNow({ unsandboxed_executables: next });
  }

  // Spec 117 D5/D6: a parked run is answered through its own route — the
  // daemon runs the command (once/always/disable) or drops it (deny) and
  // records the consequence itself, so nothing here goes through the PUT.
  // The visible consequence is applied locally once the daemon accepted it.
  async function handleResolveRun(
    run: PendingUnsandboxedRun,
    decision: UnsandboxedRunDecision | 'deny',
  ) {
    await api(
      `/api/v2/projects/${encodeURIComponent(pid)}/unsandboxed-runs/${encodeURIComponent(run.id)}/resolve`,
      { method: 'POST', body: JSON.stringify({ decision }) },
    );
    setPendingUnsandboxedRuns((prev) => prev.filter((r) => r.id !== run.id));
    if (decision === 'always') {
      const exe = allowlistExecutable(run.command, run.executable);
      if (exe) {
        setUnsandboxedExecutables((prev) => (prev.includes(exe) ? prev : [...prev, exe]));
      }
    } else if (decision === 'disable_safe_mode') {
      setSafeMode(false);
    }
  }

  // Spec 117 D8: the existing platform revoke, scoped to THIS project's
  // portal set by project_id (omitted, it would target Quick Tasks).
  async function handleRevokeFolder(folder: GrantedFolder) {
    await api('/api/v2/platform/folders/revoke', {
      method: 'POST',
      body: JSON.stringify({ path: folder.path, project_id: pid }),
    });
    setGrantedFolders((prev) => prev.filter((f) => f.path !== folder.path));
  }

  // Index the per-project memory entries by slug so the merged sub-agent
  // cards can look up each agent's MEMORY.md state in O(1).
  const memoryBySlug = new Map(
    memoryEntries.map((e) => [e.agent_slug, e]),
  );

  return (
    <div ref={scrollContainerRef} className="h-full overflow-y-auto">
    {/* Index rail beside the single scrolling document (desktop) / jump menu
        above it (mobile). One document, one Save — no pagination.

        Anchored LEFT, not centred. The rail + 720px column is a fixed 896px
        unit; centring it put half the slack on each side, so at a 1733px
        window (1473px pane) there were 288px of dead space to the LEFT of the
        rail — a navigation column floating in the middle of nowhere, detached
        from the nav column it conceptually continues. Anchoring turns that
        slack into one right-hand page margin, which is what a margin is.
        `pl-6` + the rail's own `pl-6` puts the first rail label 48px off the
        pane edge. At the 1200x800 default window (`desktop/main.py:1002`) the
        pane is 940px and this is visually identical to the old centring —
        which is why a flat max-w bump was the wrong fix: it would have
        regressed the default size to fix the maximised one.

        `max-md:pl-0` because below md this container is `block`, where the
        padding would stack on the content's own `max-md:px-4` and make the
        mobile page asymmetric (40px left, 16px right). */}
    <div className="flex justify-start pl-6 max-md:pl-0 max-md:block">
    <SettingsRail
      sections={PROJECT_SETTINGS_SECTIONS}
      containerRef={scrollContainerRef}
    />
    <div className="max-w-[720px] w-full min-w-0 py-8 px-6 max-md:px-4">
      {/* A div, not a <form>: nothing here submits, and a form around the
          card dialog is what made adding a card reload the app. Leaving any
          field sends what was typed in it. */}
      <div onBlur={() => void autosave.flush()}>
        <SettingsGroup title={t('settings.group.project')}>
        {/* Agent Name */}
        <SettingsSection id="agent-name" title={t('createProject.agentName.label')}>
          <input
            type="text"
            value={agentName}
            onChange={(e) => {
              setAgentName(e.target.value);
              saveSoon({ agent_name: e.target.value });
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter') void autosave.flush();
            }}
            placeholder={t('settings.agentName.placeholder')}
            className="w-full text-body bg-sidebar border border-border rounded-lg px-3 py-2 text-primary placeholder:text-muted focus:outline-none focus:border-accent transition-all duration-150"
          />
        </SettingsSection>

        {/* Project Goals */}
        {!project.is_scratch && (
          <SettingsSection id="project-goals" title={t('settings.projectGoals.label')}>
            <textarea
              rows={6}
              value={projectGoals}
              onChange={(e) => {
                setProjectGoals(e.target.value);
                saveSoon({ project_goals_content: e.target.value });
              }}
              disabled={detailState !== 'loaded'}
              placeholder={detailState === 'loading' ? t('settings.loading') : t('settings.projectGoals.placeholder')}
              className="w-full text-body bg-sidebar border border-border rounded-lg px-3 py-2 text-primary placeholder:text-muted focus:outline-none focus:border-accent transition-all duration-150 resize-y disabled:opacity-50"
            />
          </SettingsSection>
        )}

        {/* Project Instructions */}
        <SettingsSection
          id="project-instructions"
          title={t('settings.projectInstructions.label')}
          description={t('settings.projectInstructions.hint')}
        >
          <textarea
            rows={4}
            value={standingRules}
            onChange={(e) => {
              setStandingRules(e.target.value);
              saveSoon({ user_directives_content: e.target.value });
            }}
            disabled={detailState !== 'loaded'}
            placeholder={detailState === 'loading' ? t('settings.loading') : t('settings.projectInstructions.placeholder')}
            className="w-full text-body bg-sidebar border border-border rounded-lg px-3 py-2 text-primary placeholder:text-muted focus:outline-none focus:border-accent transition-all duration-150 resize-y disabled:opacity-50"
          />
        </SettingsSection>
        </SettingsGroup>

        <SettingsGroup title={t('settings.group.capabilities')}>
        {/* Sub-Agents — merged per-agent card: enable toggle + auth badge +
            memory summary in the header, MEMORY.md editor as the expandable
            body. One card per installed sub-agent (a disabled one is dimmed
            but still expandable). */}
        {!project.is_scratch && (
          <SettingsSection
            id="sub-agents"
            title={t('settings.subAgents.label')}
            description={t(memoryEntries.some((e) => e.shared) ? 'settings.subAgents.hint.shared' : 'settings.subAgents.hint')}
          >
            <div className="mt-4">
              <LabelWithHint
                htmlFor="sub-agent-deployment-instructions"
                hint={t('settings.subAgents.deploymentInstructions.hint')}
              >
                {t('settings.subAgents.deploymentInstructions.label')}
              </LabelWithHint>
            </div>
            <textarea
              id="sub-agent-deployment-instructions"
              rows={4}
              maxLength={4000}
              value={subAgentDeploymentInstructions}
              onChange={(e) => {
                setSubAgentDeploymentInstructions(e.target.value);
                saveSoon({ sub_agent_deployment_instructions: e.target.value });
              }}
              disabled={detailState !== 'loaded'}
              placeholder={detailState === 'loading'
                ? t('settings.loading')
                : t('settings.subAgents.deploymentInstructions.placeholder')}
              className="w-full text-body bg-sidebar border border-border rounded-lg px-3 py-2 mb-3 text-primary placeholder:text-muted focus:outline-none focus:border-accent transition-all duration-150 resize-y disabled:opacity-50"
            />

            {memoryError && (
              <p className="text-caption text-error mb-2">{memoryError}</p>
            )}

            {loadingSubAgents ? (
              <p className="text-caption text-secondary italic">
                {t('settings.subAgents.loading')}
              </p>
            ) : installedSubAgents.length === 0 ? (
              <p className="text-caption text-secondary italic">
                {t('settings.subAgents.installHint')}
              </p>
            ) : (
              <>
                <div className="flex flex-col gap-2">
                  {installedSubAgents.map((agent) => (
                    <SubAgentCard
                      key={agent.slug}
                      projectId={pid}
                      agentName={agent.name}
                      slug={agent.slug}
                      enabled={!disabledSubAgents.includes(agent.slug)}
                      ready={agent.ready ?? true}
                      memory={memoryBySlug.get(agent.slug)}
                      onToggle={handleToggleSubAgent}
                      onMemorySaved={fetchMemories}
                    />
                  ))}
                </div>
                <p className="text-micro text-secondary mt-1.5 italic">
                  {t('settings.subAgents.installHint')}
                </p>
              </>
            )}
          </SettingsSection>
        )}

        {/* Skills */}
        {!project.is_scratch && (
          <SettingsSection
            id="skills"
            title={t('settings.skills.label')}
            description={t('settings.skills.hint')}
          >
            {skillError && (
              <p className="text-caption text-error mb-2">{skillError}</p>
            )}
            {skillSuccess && (
              <p className="text-caption text-success mb-2">{skillSuccess}</p>
            )}

            {skills.length > 0 ? (
              <div className="space-y-2 mb-3">
                {skills.map((s) => (
                  <SkillRow
                    key={s.name}
                    name={s.name}
                    description={s.description}
                    onDelete={() => handleDeleteSkill(s.dir_name || s.name)}
                    actions={
                      <MakeGlobalSkillButton
                        projectId={pid}
                        dirName={s.dir_name || s.name}
                        name={s.name}
                        onMessage={setSkillError}
                        alreadyGlobal={
                          globalSkillNames.has(s.name.toLowerCase()) ||
                          globalSkillNames.has((s.dir_name || s.name).toLowerCase())
                        }
                        testId={`make-global-${s.dir_name || s.name}`}
                      />
                    }
                  />
                ))}
              </div>
            ) : (
              <p className="text-caption text-secondary italic mb-3">
                {t('settings.skills.empty')}
              </p>
            )}

            <SkillUpload ref={fileInputRef} uploading={uploading} onFile={handleSkillUpload} />
          </SettingsSection>
        )}

        {/* Connectors — per-project enablement (spec 011 §0.2/§0.6, Task E1).
            One switch per globally-connected connector; a flip saves
            enabled_connectors at once. Mounting this fills
            the reserved 'connectors' rail entry. */}
        <SettingsSection
          id="connectors"
          title={t('connectors.heading')}
          suffix={<BetaBadge />}
          description={t('connectors.project.hint')}
        >
          <ProjectConnectorToggles
            enabledConnectors={enabledConnectors}
            onChange={(ids) => {
              setEnabledConnectors(ids);
              saveNow({ enabled_connectors: ids });
            }}
          />
        </SettingsSection>
        </SettingsGroup>

        <SettingsGroup title={t('settings.group.model')}>
        {/* Spec 082: one card picker replaces the provider/model/endpoint/key
            override. A project stores a card id and nothing else, so there is
            no longer a subset of fields for the daemon to pair wrongly. */}
        <SettingsSection
          id="llm"
          title={t('cards.project.heading')}
          description={t('cards.project.hint')}
        >
          <MigrationNoteBanner note={project.migration_note} cards={cards} />
          {/* The same list Global Settings shows: same rows, same highlight,
              same three actions. Here the highlight means "this project runs
              on it"; there it means "this is the default". */}
          <CardList
            mode="project"
            cards={cards}
            defaultCardId={defaultCardId}
            value={cardId}
            onChange={handleCardChange}
            loading={cardsLoading}
            onRefresh={refreshCards}
            onCardUpdated={applyCard}
            showAdd
            data-testid="project-card-picker"
          />
        </SettingsSection>

        {/* Fallback Models (collapsible — heading lives in the component) */}
        <SettingsSection id="fallback-models">
          <FallbackModelsEditor
            models={fallbackModels}
            onChange={handleFallbackChange}
            cards={cards}
            defaultCardId={defaultCardId}
          />
        </SettingsSection>
        </SettingsGroup>

        <SettingsGroup title={t('settings.group.limits')}>
        {/* Autonomy Level */}
        <SettingsSection id="autonomy" title={t('autonomy.level.label')} suffix={<AutonomyScopeHint />}>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            {AUTONOMY_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                onClick={() => {
                  setAutonomy(opt.value);
                  saveNow({ autonomy: opt.value });
                }}
                className={`text-left surface-float-static p-3 transition-all duration-150 max-md:min-h-[44px] ${
                  autonomy === opt.value
                    ? 'bg-accent/5 ring-1 ring-accent/30'
                    : ''
                }`}
              >
                <span className="text-body font-medium text-primary block">
                  {t(opt.titleKey)}
                </span>
                <span className="text-caption text-secondary mt-1 block">
                  {t(opt.descriptionKey)}
                </span>
              </button>
            ))}
          </div>
        </SettingsSection>

        {/* Safe mode (spec 117 D2) — the same row as the create dialog, next
            to autonomy. Flipping it takes effect at the next shell command. */}
        <SettingsSection id="safe-mode">
          <SafeModeSwitch checked={safeMode} onChange={handleSafeModeChange} />
        </SettingsSection>

        {/* Budget — limit-as-sentence, behavior cards, spend meter, breakdown.
            Spend is read EXCLUSIVELY from GET /cost (useCost), refreshed on the
            budget.spend_updated WS event. The data-settings-section tag anchors
            the header corner's deep-link (scrollToSection === 'budget') and
            the index rail. */}
        <SettingsSection id="budget" title={t('settings.budget.label')}>
          <BudgetSection
            project={project}
            limit={budgetLimit}
            onLimitChange={handleBudgetLimitChange}
            currency={budgetCurrency}
            onCurrencyChange={(next) => {
              setBudgetCurrency(next);
              saveNow({ budget_currency: next });
            }}
            period={budgetPeriod}
            onPeriodChange={(next) => {
              setBudgetPeriod(next);
              saveNow({ budget_period: next });
            }}
            action={budgetAction}
            onActionChange={(next) => {
              setBudgetAction(next);
              saveNow({ budget_action: next });
            }}
            onEditPricing={onEditPricing}
          />
        </SettingsSection>

        {/* Folder access (spec 117 D8) — the folders granted to this project's
            sandbox, with remove. Safe-mode only: an open project needs no
            grants (its existing ones are kept and come back with safe mode). */}
        {safeMode && (
          <SettingsSection
            id="folders"
            title={t('settings.folders.label')}
            description={t('settings.folders.hint')}
          >
            <FolderAccessSection folders={grantedFolders} onRevoke={handleRevokeFolder} />
          </SettingsSection>
        )}

        {/* Network access — TOFU allowlist (Plan 2 Task 7). Approved domains +
            pending requests; approve/dismiss saves approved_domains /
            pending_domain_requests at once (Task 2's PUT route live-rebuilds
            the proxy rules server-side). Safe-mode only (spec 117 D3): an
            open project has no proxy; its approved domains stay on disk. */}
        {safeMode && (
          <SettingsSection
            id="network"
            title={t('settings.network.label')}
            description={t('settings.network.hint')}
          >
            <NetworkAccessSection
              approvedDomains={approvedDomains}
              pendingRequests={pendingDomainRequests}
              onChange={({ approvedDomains: next, pendingRequests }) => {
                setApprovedDomains(next);
                setPendingDomainRequests(pendingRequests);
                saveNow({ approved_domains: next, pending_domain_requests: pendingRequests });
              }}
            />
          </SettingsSection>
        )}

        {/* Runs outside the sandbox (spec 117 D5/D6) — the executables the
            user said "always allow" for, and the parked requests a hands-off
            run auto-denied, with the four answers. */}
        <SettingsSection
          id="unsandboxed"
          title={t('settings.unsandboxed.label')}
          description={t('settings.unsandboxed.hint')}
        >
          <UnsandboxedRunsSection
            executables={unsandboxedExecutables}
            pendingRuns={pendingUnsandboxedRuns}
            onRemoveExecutable={handleRemoveExecutable}
            onResolve={handleResolveRun}
          />
        </SettingsSection>
        </SettingsGroup>

        <SettingsGroup title={t('settings.group.preferences')}>
        {/* Notification Preferences (on a phone, which is what they buzz). */}
        {!project.is_scratch && isRemotePhone && (
          <SettingsSection
            id="notifications"
            title={t('settings.notifications.label')}
            description={t('settings.notifications.hint')}
          >
            <div className="space-y-2">
              {([
                { key: 'task_completed', labelKey: 'settings.notifications.taskCompleted' },
                { key: 'errors', labelKey: 'settings.notifications.errors' },
                { key: 'agent_messages', labelKey: 'settings.notifications.agentMessages' },
                { key: 'trigger_started', labelKey: 'settings.notifications.triggerStarted' },
              ] as const).map(({ key, labelKey }) => (
                <label key={key} className="flex items-center gap-2 cursor-pointer max-md:min-h-[44px]">
                  <input
                    type="checkbox"
                    checked={notifPrefs[key] ?? (key !== 'trigger_started')}
                    onChange={(e) => {
                      const updated = { ...notifPrefs, [key]: e.target.checked };
                      setNotifPrefs(updated);
                      saveNow({ notification_prefs: updated });
                    }}
                    className="rounded border-border accent-accent"
                  />
                  <span className="text-body text-primary">{t(labelKey)}</span>
                </label>
              ))}
            </div>
            <p className="text-caption text-secondary mt-2 italic">
              {t('settings.notifications.approvalNote')}
            </p>
          </SettingsSection>
        )}

        {/* Workbench privacy toggle (spec 2026-07-23 §6). Per-project — the
            per-project Workbench lens is unaffected; this only controls
            whether the project's flagged entries are aggregated into the
            GLOBAL Workbench view. */}
        <SettingsSection
          id="workbench"
          title={t('settings.workbench.label')}
          description={t('settings.workbench.excludeGlobal.hint')}
        >
          <label className="flex items-center gap-2 cursor-pointer max-md:min-h-[44px]">
            <input
              type="checkbox"
              checked={workbenchExcludeGlobal}
              onChange={(e) => {
                setWorkbenchExcludeGlobal(e.target.checked);
                saveNow({ workbench_exclude_global: e.target.checked });
              }}
              className="rounded border-border accent-accent"
            />
            <span className="text-body text-primary">
              {t('settings.workbench.excludeGlobal.label')}
            </span>
          </label>
        </SettingsSection>
        </SettingsGroup>

        <p className="text-caption text-secondary mt-12" data-testid="settings-autosave-hint">
          {t('settings.autosave.hint')}
        </p>
      </div>

      {/* Danger zone */}
      {!project.is_scratch && (
        <div data-settings-section="danger" className="mt-12 border border-error/30 rounded-lg p-6 scroll-mt-4">
          <h3 className="text-title font-semibold text-error mb-2">{t('settings.danger.title')}</h3>
          <p className="text-body text-secondary mb-4">
            {t('settings.danger.body')}
          </p>
          {!confirmingDelete ? (
            <button
              onClick={() => setConfirmingDelete(true)}
              className="text-body font-medium text-error border border-error/40 rounded-lg px-4 py-2 hover:bg-error/5 transition-all duration-150 max-md:w-full max-md:min-h-[44px]"
            >
              {t('settings.danger.delete')}
            </button>
          ) : (
            <div className="flex gap-2">
              <button
                onClick={handleDelete}
                className="text-body font-medium text-white bg-error rounded-lg px-4 py-2 hover:bg-error/90 transition-all duration-150 max-md:min-h-[44px]"
              >
                {t('settings.danger.confirmDelete')}
              </button>
              <button
                onClick={() => setConfirmingDelete(false)}
                className="text-body font-medium text-secondary border border-border rounded-lg px-4 py-2 hover:bg-sidebar transition-all duration-150 max-md:min-h-[44px]"
              >
                {t('settings.danger.cancel')}
              </button>
            </div>
          )}
        </div>
      )}
    </div>
    </div>
    <AutosaveStatusPill
      status={autosave.status}
      error={autosave.error}
      onRetry={() => void autosave.retry()}
    />
    </div>
  );
}
