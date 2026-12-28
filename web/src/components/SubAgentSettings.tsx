// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { ChevronRight } from './icons';
import { api } from '../config';
import { refreshAgentAvailability } from '../hooks/useAgentAvailability';
import { useWebSocket } from '../hooks/useWebSocket';
import BetaBadge from './BetaBadge';
import MessageAvatar from './MessageAvatar';
import ConnectPanel from './ConnectPanel';
import { installCommandOf } from './NotDetectedRow';
import type { StringKey } from '../i18n/strings';
import { useT } from '../i18n/useT';
import type { SettingsAccount, WebSocketEvent } from '../types';
import {
  AccountList,
  AddingLine,
  isAccountLoginEvent,
  useAccountJobs,
} from './SubAgentAccounts';
import Select from './Select';
import { pickLoginUrl } from '../utils/loginUrl';
import LoginLink from './LoginLink';
import LoginCodeField from './LoginCodeField';
import { SendDiagnosticsLink } from './SendFeedback';
import HintSign from './HintSign';
import { notReadyOf, type NotReady } from '../utils/agentIssue';
import {
  API_KEY_LOGIN_SLUGS,
  addActionOf,
  modelTextOf,
  rowStateOf,
  sortInstalled,
  type RowAction,
} from '../utils/subAgentRow';

// ---------------------------------------------------------------------------
// Types — wire shape of /api/v2/settings/sub-agents
// ---------------------------------------------------------------------------

interface ParamSchemaEntry {
  /** Allowed values, or null for free-text. */
  allowed: string[] | null;
  /** Effective runtime value when no override has been persisted. */
  default?: string | null;
  /** Display names for ``allowed`` values, when the agent publishes them
   *  (claude-code: the CLI's own model list, e.g. opus → "Opus 5.5").
   *  Absent on older daemons; unlabeled values render as-is. */
  labels?: Record<string, string> | null;
}

/** Orbital-managed install state for one agent. `supported` is false both for
 *  agents Orbital can't install at all and for a platform the install isn't
 *  wired up on yet. Optional for backward-compat with older daemons. */
interface InstallInfo {
  supported: boolean;
  state: 'installed' | 'installing' | 'failed' | 'not_installed';
  job_id?: string | null;
  /** Platforms the manifest declares an Orbital install for. Present only on
   *  daemons that echo it; it is what lets an unsupported platform explain
   *  itself instead of the agent silently vanishing from the list. */
  platforms?: string[];
}

/** One manifest-declared credential. Emitted per entry by newer daemons; when
 *  absent we fall back to `missing_credentials` (required-and-missing keys
 *  only), which is enough to offer the field that unblocks the agent. */
interface CredentialSpec {
  key: string;
  label?: string | null;
  type?: string | null;
  required?: boolean;
  configured?: boolean;
  /** True when the agent's own CLI ingests this credential (`codex login`),
   *  which is a different mechanism from a key Orbital holds. */
  has_setup_command?: boolean;
  /** The agent's own app holds this key (DSH Desktop) and uses it over
   *  anything Orbital injects: the card names the owner instead of offering
   *  a field whose value would be ignored. */
  stored_by?: string | null;
}

/** Which copy of the agent Orbital drives. `desktop_app`: the CLI inside a
 *  vendor app (DeepSeek Harness, ChatGPT); `override`: the user's pick. */
interface SourceInfo {
  kind: 'desktop_app' | 'override' | 'path' | 'auto_detect' | 'check_command';
  label?: string | null;
  app_path?: string | null;
  app_version?: string | null;
}

/** ACP agents: did the binary answer `initialize`? Only `failed` blocks. */
interface HandshakeInfo {
  state: 'ok' | 'failed' | 'unknown';
  detail?: string | null;
}

/** The vendor app that ships this agent, and where to download it. */
interface DesktopAppInfo {
  label: string;
  download_url?: string | null;
}

/** The vendor's desktop app, installed, with no CLI inside that Orbital can
 *  drive (Kimi Code, MiniMax Code). Only while the agent's CLI is missing. */
interface CompanionAppInfo {
  label: string;
  app_path?: string | null;
  app_version?: string | null;
}

interface SubAgentEntry {
  slug: string;
  name: string;
  /** The manifest's `beta`: a partly verified integration; the card tags
   *  the name "Beta". Absent on an older daemon. */
  beta?: boolean;
  installed: boolean;
  binary_path: string | null;
  version: string | null;
  ready: boolean;
  dependencies_met: boolean;
  missing_dependencies: string[];
  credentials_configured: boolean;
  missing_credentials: string[];
  /** True when the agent exposes an interactive login (OAuth) flow. When
   *  false, the agent only accepts an API key — hide the Login button so it
   *  can't 400. Optional for backward-compat with older daemon payloads. */
  supports_login?: boolean;
  /** False when the agent has no logout command (Antigravity): the card then
   *  offers no Logout, which would 400. Absent (older daemon) = offered. */
  supports_logout?: boolean;
  /** Spec 116 D4: the installed CLI is older than `min_version`, the oldest
   *  version Orbital can drive. The card then shows the Update button
   *  (`supports_update`: the manifest declares an updater) instead of Login. */
  update_needed?: boolean;
  min_version?: string | null;
  supports_update?: boolean;
  /** The locate card: the launcher the user pasted (null when detection
   *  found the agent on its own), and whether that file has since gone. */
  override_path?: string | null;
  override_missing?: boolean;
  /** A dispatch failed with an authentication error while the CLI's status
   *  probe still says signed in (it reads the local token file and cannot see
   *  expiry). The card says "Sign-in expired" and offers Login. */
  auth_expired?: boolean;
  setup_actions: Array<{ action: string; label: string; command: string | null; blocking: boolean }>;
  config: Record<string, string>;
  param_schema: Record<string, ParamSchemaEntry>;
  /** Orbital-managed install; absent on daemons without the install route. */
  install?: InstallInfo;
  /** False for agents whose transport reports no tool rows at all — the card
   *  says so instead of letting the silence read as a hang. */
  emits_tool_activity?: boolean;
  /** Manifest-declared credentials, when the daemon reports them. */
  credentials?: CredentialSpec[];
  /** For an agent whose credential follows its configured model's provider
   *  (Pi): a credential-card key or the CLI's own login. `unknown` is still
   *  dispatchable, but only the CLI can confirm it. Absent for agents whose
   *  credential is a login or a key Orbital holds. */
  credential_state?: CredentialState | null;
  source?: SourceInfo | null;
  handshake?: HandshakeInfo | null;
  desktop_app?: DesktopAppInfo | null;
  /** Why it is not ready, when not (utils/agentIssue). Absent on an older
   *  daemon. */
  not_ready?: NotReady | null;
  companion_app?: CompanionAppInfo | null;
  /** Spec 212 (Claude Code, Codex): `home` (the normal login) first; one
   *  element on an install that never added one. Absent elsewhere. */
  accounts?: SettingsAccount[];
  /** False while the normal login is signed out (add it there first). */
  can_add_account?: boolean;
}

type CredentialState = 'configured' | 'missing' | 'unknown';

const CREDENTIAL_STATE_KEY: Record<CredentialState, StringKey> = {
  configured: 'subAgentCard.credState.configured',
  missing: 'subAgentCard.credState.missing',
  unknown: 'subAgentCard.credState.unknown',
};

/** Per-agent note for agents whose runtime differs from the sandboxed
 *  default in a way the user has to know about. A long sentence, so it sits
 *  behind the ⓘ on the opened row's first note line. */
const HOST_NOTE_KEY: Record<string, StringKey> = {
  dsh: 'subAgentCard.dsh.providersNote',
  pi: 'subAgentCard.pi.hostNote',
  'minimax-code': 'subAgentCard.minimaxCode.signInNote',
};

/** What to run by hand when the in-app updater leaves the CLI below the
 *  floor (spec 116 D3: a pre-2.1.288 npm updater can "succeed" with only the
 *  placeholder stub installed). Dynamic command text, never translated. */
const MANUAL_UPDATE_COMMAND: Record<string, string> = {
  'claude-code': 'npm install -g @anthropic-ai/claude-code@latest',
};

/** An Update terminal whose re-probe found no runnable CLI (1018 bench item
 *  5). `reason` / `manual_command` are additive on `login.failed`; older
 *  daemons send neither, so this is false for them. */
function isCliMissingEvent(event: WebSocketEvent): event is WebSocketEvent & {
  slug: string; reason: string; manual_command?: string;
} {
  if (event.type !== 'login.failed' || event.kind !== 'update') return false;
  return (event as { reason?: string }).reason === 'cli_missing_after_update';
}

/** What a missing-CLI notice is waiting for: the recovery command, and
 *  whether a refetch has shown the agent gone yet (only a gone → back
 *  transition clears it, so the stale row on screen when the event lands
 *  cannot). */
interface CliMissing {
  command: string | null;
  seenGone: boolean;
}

/** The dotted number out of a `--version` line ("2.1.100 (Claude Code)" →
 *  "2.1.100") for the floor notice; the raw line stays on the version pill. */
export function shortVersion(raw: string | null | undefined): string {
  const m = raw?.match(/\d+\.\d+\.\d+/);
  return m ? m[0] : (raw ?? '?');
}

/** Per-agent hint under the free-text model field, for CLIs whose model ids
 *  are not guessable from the vendor's model names. */
const MODEL_HINT_KEY: Record<string, StringKey> = {
  pi: 'subAgentCard.pi.modelHint',
  'copilot-cli': 'subAgentCard.copilot.modelHint',
  'kimi-code': 'subAgentCard.kimiCode.modelHint',
  'minimax-code': 'subAgentCard.minimaxCode.modelHint',
  opencode: 'subAgentCard.opencode.modelHint',
};

// Map daemon param names (kebab-case) to camelCase request body fields.
const PARAM_REQUEST_KEY: Record<string, string> = {
  'model': 'model',
  'effort': 'effort',
  'permission-mode': 'permission_mode',
  'approval-mode': 'approval_mode',
};

// Friendly labels for known params (catalog keys, resolved via t() at render).
const PARAM_LABEL_KEY: Record<string, StringKey> = {
  'model': 'subAgentCard.param.model',
  'effort': 'subAgentCard.param.effort',
  'permission-mode': 'subAgentCard.param.permissionMode',
  'approval-mode': 'subAgentCard.param.approvalMode',
};


// The credential key that can be copied from the global LLM provider settings
// server-side. Keyed on the credential, not on a slug: any agent declaring it
// gets the checkbox, and the daemon 409s if the provider isn't DeepSeek.
const PROVIDER_KEY_CREDENTIAL = 'DEEPSEEK_API_KEY';

// Extra guidance for specific credential keys (not slugs — a key means the
// same thing wherever it is declared).
const CREDENTIAL_HINT_KEY: Record<string, StringKey> = {
  'DEEPSEEK_BASE_URL': 'subAgentCard.cred.baseUrlHint',
};

/** The credentials this card can take a value for: manifest-declared secrets
 *  the agent's own CLI does not ingest. Falls back to the required-and-missing
 *  keys on daemons that don't declare credentials — enough to offer the field
 *  that unblocks the agent, though optional ones stay invisible there. */
function credentialFieldsFor(entry: SubAgentEntry): CredentialSpec[] {
  if (entry.credentials && entry.credentials.length > 0) {
    return entry.credentials.filter(
      c => (c.type ?? 'secret') === 'secret' && c.has_setup_command !== true,
    );
  }
  return (entry.missing_credentials ?? []).map(key => ({
    key,
    required: true,
    configured: false,
  }));
}

/** Agents whose host note hangs on a "Runs outside Orbital's sandbox" line. */
const SANDBOX_NOTE_SLUGS = new Set<string>(['pi']);

interface Props {
  /** When true, render as a standalone full-height page with header/back button.
   *  When false (default), render as an embeddable section without page chrome. */
  standalone?: boolean;
  onBack?: () => void;
}

export default function SubAgentSettings({ standalone = false, onBack }: Props) {
  const t = useT();
  const [entries, setEntries] = useState<SubAgentEntry[] | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const ws = useWebSocket();
  const [cliMissing, setCliMissing] = useState<Record<string, CliMissing>>({});
  // One row open at a time, on either list. Keyed by slug, so a row that
  // moves (sign-in done, install done) stays open where it lands.
  const [openSlug, setOpenSlug] = useState<string | null>(null);
  const [addOpen, setAddOpen] = useState(false);
  const [addSettled, setAddSettled] = useState(false);

  // `check` only from the mount (spec 200): opening this page is the event
  // that asks the daemon to look at the agents again. The cached list still
  // comes back at once; what the background check changes arrives as
  // `sub_agents.updated`. Every other load, and that refetch, asks nothing.
  const load = useCallback(async (opts?: { check?: boolean }) => {
    setLoading(true);
    setError(null);
    try {
      const data = await api<SubAgentEntry[]>(
        opts?.check === true ? '/api/v2/settings/sub-agents?check=1' : '/api/v2/settings/sub-agents');
      setEntries(data);
      // Every card action ends here: the pin menu follows a login or a locate.
      refreshAgentAvailability();
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      setError(msg);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { void load({ check: true }); }, [load]);

  // Spec 136 A.2: the list is served from the daemon's last sweep, however
  // old; a background sweep (or a late model list) that changes it says so
  // over the WS. Refetch quietly — the rows stay up, no spinner.
  useEffect(() => {
    const onUpdated = () => {
      api<SubAgentEntry[]>('/api/v2/settings/sub-agents')
        .then(setEntries)
        .catch(() => { /* the next update or Refresh tries again */ });
    };
    ws.on('sub_agents.updated', onUpdated);
    // Spec 212: an account added, signed in again, removed or made default.
    ws.on('agent.accounts_updated', onUpdated);
    return () => {
      ws.off('sub_agents.updated', onUpdated);
      ws.off('agent.accounts_updated', onUpdated);
    };
  }, [ws]);

  // 1018 bench item 5: an update that took the CLI with it. Held here, not in
  // the row, because the refetched "not installed" entry moves the agent from
  // the installed list to "Add more". The daemon already dropped its cached
  // detection, so refetch at once rather than waiting for Refresh.
  useEffect(() => {
    const onFailed = (event: WebSocketEvent) => {
      if (!isCliMissingEvent(event)) return;
      setCliMissing(m => ({
        ...m,
        [event.slug]: { command: event.manual_command ?? null, seenGone: false },
      }));
      void load();
    };
    ws.on('login.failed', onFailed);
    return () => { ws.off('login.failed', onFailed); };
  }, [ws, load]);

  useEffect(() => {
    if (entries === null) return;
    setCliMissing(m => {
      let changed = false;
      const next: Record<string, CliMissing> = { ...m };
      for (const [slug, state] of Object.entries(m)) {
        const entry = entries.find(e => e.slug === slug);
        if (!entry) continue;
        if (!entry.installed && !state.seenGone) {
          next[slug] = { ...state, seenGone: true };
          changed = true;
        } else if (entry.installed && state.seenGone) {
          delete next[slug];
          changed = true;
        }
      }
      return changed ? next : m;
    });
  }, [entries]);

  const handleRefresh = useCallback(async () => {
    setRefreshing(true);
    setError(null);
    try {
      const data = await api<SubAgentEntry[]>(
        '/api/v2/settings/sub-agents/refresh',
        { method: 'POST' },
      );
      setEntries(data);
      refreshAgentAvailability();
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      setError(msg);
    } finally {
      setRefreshing(false);
    }
  }, []);

  const toggleRow = useCallback((slug: string) => {
    setOpenSlug(s => (s === slug ? null : slug));
  }, []);
  const openRow = useCallback((slug: string) => setOpenSlug(slug), []);

  // Zone 1: what is on this machine, working ones first. Zone 2 ("Add
  // more"): what can be installed or connected. Project settings and the pin
  // switcher keep their own lists; this page alone shows zone 2.
  const installed = useMemo(
    () => (entries === null ? [] : sortInstalled(entries.filter(e => e.installed === true))),
    [entries],
  );
  const addable = useMemo(
    () => (entries === null ? [] : entries.filter(e => e.installed !== true)),
    [entries],
  );
  const addOpenEffective = addOpen
    || installed.length === 0
    || (openSlug !== null && addable.some(e => e.slug === openSlug));
  useEffect(() => { if (!addOpenEffective) setAddSettled(false); }, [addOpenEffective]);

  const cliMissingNotice = (entry: SubAgentEntry): ReactNode => (
    cliMissing[entry.slug] ? (
      <p
        data-testid={`sub-agent-update-missing-${entry.slug}`}
        className="m-0 px-3 pb-3 text-caption text-error-text max-md:px-2.5 md:pl-[46px]"
      >
        {t('subAgentCard.updateCliMissing', {
          name: entry.name,
          command: cliMissing[entry.slug].command
            ?? MANUAL_UPDATE_COMMAND[entry.slug]
            ?? entry.setup_actions.find(a => a.action === 'install_agent')?.command
            ?? '',
        })}
        {' '}
        <SendDiagnosticsLink context={{ kind: 'dispatch_failed', agent: entry.slug, detail: 'update_failed' }} />
      </p>
    ) : null
  );

  const inner = (
    <>
      {/* Embedded in GlobalSettings, the heading AND the intro line are the
          enclosing SettingsSection's `title` / `description`. With nothing in
          the left slot the row is `justify-end`, so Refresh sits quietly at
          the top right. The standalone page still owns its own h1. */}
      <div className={`flex items-center mb-3 ${standalone ? 'justify-between' : 'justify-end'}`}>
        {standalone && (
          <h1 className="text-heading font-semibold text-primary">{t('subAgentSettings.title')}</h1>
        )}
        <div className="flex items-center gap-3 ml-3 shrink-0">
          <button
            type="button"
            onClick={handleRefresh}
            disabled={refreshing}
            className="text-caption text-secondary hover:text-primary transition-colors duration-150 disabled:opacity-50"
          >
            {refreshing ? t('subAgentSettings.refreshing') : t('subAgentSettings.refresh')}
          </button>
          {standalone && onBack && (
            <button
              type="button"
              onClick={onBack}
              className="text-body text-secondary hover:text-primary transition-colors duration-150"
            >
              {t('global.back')}
            </button>
          )}
        </div>
      </div>

      {/* Embedded in Global Settings these three notes live behind the
          section's ⓘ, with the rest of its description. The standalone page
          has no section heading to hang them on, so it still prints them. */}
      {standalone && (
        <>
          <p className="text-caption text-secondary mb-1">
            {t('subAgentSettings.installHint')}
          </p>
          <p className="text-caption text-secondary mb-1 italic">
            {t('subAgentSettings.credNote')}
          </p>
          <p className="text-caption text-secondary mb-4 italic">
            {t('subAgentSettings.loginNote')}
          </p>
        </>
      )}

      {error && (
        <div className="dark:bg-warning/10 border border-warning/20 rounded-lg px-4 py-3 mb-4 text-body text-warning-text">
          {error}
        </div>
      )}

      {loading && entries === null && (
        <div className="text-body text-secondary">{t('subAgentSettings.loading')}</div>
      )}

      {entries !== null && entries.length === 0 && (
        <div className="text-body text-secondary">
          {t('subAgentSettings.noInstalled')}
        </div>
      )}

      {installed.length > 0 && (
        <div data-testid="sub-agent-installed-list" className="surface-float-static surface-float-nested p-1">
          {installed.map(entry => (
            <InstalledRow
              key={entry.slug}
              entry={entry}
              open={openSlug === entry.slug}
              onToggle={() => toggleRow(entry.slug)}
              onOpen={() => openRow(entry.slug)}
              onChanged={load}
              extra={cliMissingNotice(entry)}
            />
          ))}
        </div>
      )}

      {addable.length > 0 && (
        <>
          {installed.length > 0 && (
            <button
              type="button"
              data-testid="sub-agent-add-more"
              aria-expanded={addOpenEffective}
              aria-controls="sub-agent-add-list"
              onClick={() => {
                if (addOpenEffective && openSlug !== null && addable.some(e => e.slug === openSlug)) {
                  setOpenSlug(null);
                }
                setAddOpen(!addOpenEffective);
              }}
              className="group mt-2.5 flex h-10 w-full min-w-0 items-center gap-2.5 rounded-lg pl-3 pr-2 text-left text-body text-secondary transition-colors duration-150 hover:bg-card-hover/45 hover:text-primary focus-visible:outline-2 focus-visible:outline-accent/45"
            >
              <span className="shrink-0">{t('subAgentSettings.addMore')}</span>
              <span
                aria-hidden="true"
                className={`flex min-w-0 items-center gap-1 overflow-hidden transition-opacity duration-200 ${addOpenEffective ? 'opacity-0' : ''}`}
              >
                {addable.map(e => (
                  <span key={e.slug} className="sa-logo-sm shrink-0"><MessageAvatar variant="agent" agentHandle={e.slug} /></span>
                ))}
              </span>
              <ChevronRight
                size={14}
                aria-hidden="true"
                className={`ml-auto shrink-0 text-muted transition-transform duration-200 ${addOpenEffective ? 'rotate-90' : ''}`}
              />
            </button>
          )}
          {/* Kept mounted while folded: an install in flight keeps listening
              to its job, and its progress is there when the list reopens. */}
          <div
            id="sub-agent-add-list"
            data-testid="sub-agent-add-list"
            hidden={!addOpenEffective}
            className={addOpenEffective && installed.length > 0 ? 'sa-fold' : undefined}
            onAnimationEnd={() => setAddSettled(true)}
          >
            <div className={addOpenEffective && installed.length > 0 && !addSettled ? 'sa-fold-clip' : undefined}>
              <div className={`surface-float-static surface-float-nested p-1 ${installed.length > 0 ? 'mt-1' : ''}`}>
                {addable.map(entry => (
                  <AddRow
                    key={entry.slug}
                    entry={entry}
                    open={openSlug === entry.slug}
                    onToggle={() => toggleRow(entry.slug)}
                    onOpen={() => openRow(entry.slug)}
                    onChanged={load}
                    extra={cliMissingNotice(entry)}
                  />
                ))}
              </div>
            </div>
          </div>
        </>
      )}
    </>
  );

  if (standalone) {
    return (
      <div className="flex-1 min-h-0 overflow-y-auto">
        <div className="max-w-[720px] mx-auto py-10 px-6 max-md:px-4">
          {inner}
        </div>
      </div>
    );
  }
  return <div>{inner}</div>;
}

// ---------------------------------------------------------------------------
// Row frame — logo, name, one thing on the right, and the fold
// ---------------------------------------------------------------------------

interface RowFrameProps {
  slug: string;
  name: string;
  beta: boolean;
  open: boolean;
  onToggle: () => void;
  /** The model text, the one action button, or the short issue label. */
  right: ReactNode;
  /** The opened content; rendered only while open. */
  children: ReactNode;
  /** Always-mounted pieces under the head (the login code field, a notice
   *  that must be seen with the row folded). */
  after?: ReactNode;
}

function RowFrame({ slug, name, beta, open, onToggle, right, children, after }: RowFrameProps) {
  const bodyId = `sub-agent-row-body-${slug}`;
  // The fold clips while it animates, then lets go so a hint bubble or the
  // focus ring of a field at its edge is not cut off.
  const [settled, setSettled] = useState(false);
  useEffect(() => { if (!open) setSettled(false); }, [open]);
  return (
    <div className="sa-row" data-testid={`sub-agent-row-${slug}`} data-open={open ? 'true' : 'false'}>
      <div
        onClick={onToggle}
        className="flex h-11 min-w-0 cursor-pointer items-center gap-2.5 rounded-md pl-2.5 pr-2 transition-colors duration-150 hover:bg-card-hover/45 max-md:h-12"
      >
        <MessageAvatar variant="agent" agentHandle={slug} />
        <button
          type="button"
          aria-expanded={open}
          aria-controls={bodyId}
          data-testid={`sub-agent-row-toggle-${slug}`}
          onClick={(e) => { e.stopPropagation(); onToggle(); }}
          title={name}
          className="min-w-0 max-w-[62%] shrink-0 truncate rounded text-left text-body font-medium text-primary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent/45"
        >
          {name}
        </button>
        {beta && <BetaBadge />}
        <span className="flex min-w-0 flex-1 items-center justify-end pl-2">{right}</span>
        <ChevronRight
          size={14}
          aria-hidden="true"
          className={`shrink-0 text-muted transition-transform duration-200 ${open ? 'rotate-90' : ''}`}
        />
      </div>
      {open && (
        <div id={bodyId} className="sa-fold" onAnimationEnd={() => setSettled(true)}>
          <div className={settled ? '' : 'sa-fold-clip'}>
            <div className="pb-4 pl-[46px] pr-3 pt-1.5 max-md:px-2.5">
              {children}
            </div>
          </div>
        </div>
      )}
      {after}
    </div>
  );
}

/** The one button a row may carry. Soft accent for an action that resolves
 *  the row; outlined for Connect, which is a choice rather than a repair. */
function RowButton({
  label, onClick, disabled = false, busy = false, ghost = false, testId,
}: {
  label: string; onClick: () => void; disabled?: boolean; busy?: boolean; ghost?: boolean; testId?: string;
}) {
  return (
    <button
      type="button"
      data-testid={testId}
      disabled={disabled}
      onClick={(e) => { e.stopPropagation(); onClick(); }}
      className={`inline-flex h-[26px] shrink-0 items-center gap-1.5 whitespace-nowrap rounded-md px-2.5 text-caption font-medium transition-colors duration-150 disabled:opacity-70 max-md:h-[30px] max-md:px-3 ${
        ghost
          ? 'text-secondary shadow-[inset_0_0_0_1px_var(--color-border)] hover:text-primary hover:bg-card-hover/50'
          : 'bg-accent/10 text-accent-text hover:bg-accent/[.18] dark:bg-accent/[.16]'
      }`}
    >
      {busy && <Spinner />}
      {label}
    </button>
  );
}

function Spinner({ testId }: { testId?: string }) {
  return (
    <span
      data-testid={testId}
      aria-hidden="true"
      className="inline-block h-[11px] w-[11px] shrink-0 rounded-full border-[1.5px] border-current border-t-transparent animate-spin"
    />
  );
}

/** A primary action inside an opened row (Sign in, Update, Install). */
const PRIMARY_BUTTON =
  'inline-flex items-center gap-1.5 rounded-md bg-accent px-3 py-1.5 text-caption font-medium text-white transition-colors duration-150 hover:bg-accent/90 disabled:opacity-50';
/** A quiet text action (Sign out, Change location, Clear). */
const LINK_BUTTON =
  'shrink-0 whitespace-nowrap text-caption text-secondary transition-colors duration-150 hover:text-primary disabled:opacity-50';
/** The label column of the opened row's two-column grid. */
const KV_GRID =
  'grid grid-cols-[128px_minmax(0,1fr)] items-center gap-x-4 gap-y-2.5 max-[520px]:grid-cols-1 max-[520px]:gap-y-1';
const KV_KEY = 'flex min-w-0 items-center gap-1 whitespace-nowrap text-body text-secondary';
const KV_VALUE = 'flex min-h-8 min-w-0 items-center gap-3 max-[520px]:mb-2';

// ---------------------------------------------------------------------------
// Zone 1 — an agent on this machine
// ---------------------------------------------------------------------------

interface RowProps {
  entry: SubAgentEntry;
  open: boolean;
  onToggle: () => void;
  /** Open this row (closing any other) — a row's button opens it too, so its
   *  progress and outcome are on screen. */
  onOpen: () => void;
  onChanged: () => void | Promise<void>;
  extra?: ReactNode;
}

function InstalledRow({ entry, open, onToggle, onOpen, onChanged, extra }: RowProps) {
  const t = useT();
  const ws = useWebSocket();
  // Local copy of the config so the form is editable before save.
  const [draft, setDraft] = useState<Record<string, string>>({ ...entry.config });
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [loginBusy, setLoginBusy] = useState(false);
  const [logoutBusy, setLogoutBusy] = useState(false);
  const [apiKeyDraft, setApiKeyDraft] = useState('');
  const [showApiKeyForm, setShowApiKeyForm] = useState(false);
  // "Change location" opens the Connect panel inside the row.
  const [locating, setLocating] = useState(false);
  // Login: the CLI opens a browser and completes the OAuth handshake on its
  // own (the result travels server-side), so the ONLY thing the user may need
  // is the URL — printed once, in case the browser did not open. `loginNotice`
  // carries the terminal outcome: 'unverified' means the CLI exited 0 but the
  // credential re-check still reported unconfigured, which is NOT a failure (a
  // slow keychain write looks identical), so it reads as "couldn't confirm".
  const [loginUrl, setLoginUrl] = useState<string | null>(null);
  const [loginNotice, setLoginNotice] = useState<'unverified' | 'failed' | null>(null);
  // Update (spec 116 D2/D3): the same job runner as login, told apart by
  // `kind: 'update'` on every event. `updating` spans the job; the notice is
  // 'failed' when the re-probed version is still below the floor (or the
  // updater failed), 'busy' while it waits for the agent to be out of use
  // (spec 232); it then starts by itself.
  const [updateBusy, setUpdateBusy] = useState(false);
  const [updating, setUpdating] = useState(false);
  const [updateNotice, setUpdateNotice] = useState<'failed' | 'busy' | null>(null);

  const paramKeys = Object.keys(entry.param_schema);
  const updateNeeded = entry.update_needed === true;
  const issue = notReadyOf(entry.not_ready);
  const authExpired = entry.auth_expired === true && entry.credentials_configured;
  const supportsUpdate = entry.supports_update !== false;
  const isApiKeyFlow = API_KEY_LOGIN_SLUGS.has(entry.slug);
  // Hide Sign in when the daemon reports the agent has no interactive login
  // flow (API-key-only agents). Undefined = supported (older daemons).
  const supportsLogin = entry.supports_login !== false;
  const supportsLogout = entry.supports_logout !== false;

  const credentialFields = useMemo(() => credentialFieldsFor(entry), [entry]);
  // Orbital holds the key itself for agents with no login flow and no CLI
  // credential store of their own. Driven by the entry's declared credentials,
  // never by a slug list — the codex stdin path is a different mechanism.
  const usesManagedCredentials =
    !supportsLogin && !isApiKeyFlow && credentialFields.length > 0;
  // Set only for agents whose credential follows the configured model's
  // provider; Orbital owns no login for those, so neither Sign in nor out.
  const credentialState = entry.credential_state ?? null;

  const rowState = rowStateOf(entry);
  const action: RowAction | null = rowState.kind === 'action' ? rowState.action : null;
  // Found but it did not answer (or the daemon says so): the Connect panel
  // leads the opened row, and Change location would only repeat it.
  const handshakeFailed = action === 'fix';

  // Login job events. Daemon-global and slug-carrying. The progress lines are
  // already ANSI/OSC-stripped by the daemon, so the first non-loopback URL we
  // see is directly linkable (see pickLoginUrl).
  useEffect(() => {
    const onLoginProgress = (event: WebSocketEvent) => {
      if (event.type !== 'login.progress') return;
      if (event.slug !== entry.slug) return;
      // Spec 212: an added account's sign-in is that row's (SubAgentAccounts).
      if (isAccountLoginEvent(event)) return;
      if (event.kind === 'update') { // updater output carries no sign-in URL
        setUpdating(true); // one that waited has started
        setUpdateNotice(null);
        return;
      }
      const url = pickLoginUrl(event.line);
      if (url) setLoginUrl(prev => prev ?? url);
    };
    const onLoginComplete = (event: WebSocketEvent) => {
      if (event.type !== 'login.complete') return;
      if (event.slug !== entry.slug) return;
      if (isAccountLoginEvent(event)) return;
      if (event.kind === 'update') {
        setUpdating(false);
        // D3: `verified` is the re-probed version reaching the floor. An
        // exit-0 that left the stub behind is a failure here, unlike login.
        setUpdateNotice(event.verified === false ? 'failed' : null);
        void onChanged();
        return;
      }
      setLoginBusy(false);
      setLoginUrl(null);
      // `verified === undefined` means an older daemon that does not re-check;
      // treat only an explicit false as unconfirmed.
      setLoginNotice(event.verified === false ? 'unverified' : null);
      void onChanged();
    };
    const onLoginFailed = (event: WebSocketEvent) => {
      if (event.type !== 'login.failed') return;
      if (event.slug !== entry.slug) return;
      if (isAccountLoginEvent(event)) return;
      if (event.kind === 'update') {
        setUpdating(false);
        // 1018 bench item 5: an update that left no runnable CLI is reported
        // by the list (the refetched entry reads "not installed", which moves
        // the agent to Add more), and it refetches itself.
        if (isCliMissingEvent(event)) {
          setUpdateNotice(null);
          return;
        }
        setUpdateNotice('failed');
        // The daemon re-probed and dropped its cached detection on every
        // update terminal; show what is on disk now, not the pre-update row.
        void onChanged();
        return;
      }
      setLoginBusy(false);
      setLoginUrl(null);
      setLoginNotice('failed');
    };
    ws.on('login.progress', onLoginProgress);
    ws.on('login.complete', onLoginComplete);
    ws.on('login.failed', onLoginFailed);
    return () => {
      ws.off('login.progress', onLoginProgress);
      ws.off('login.complete', onLoginComplete);
      ws.off('login.failed', onLoginFailed);
    };
  }, [ws, entry.slug, onChanged]);

  const handleChange = (paramKey: string, value: string) => {
    setSaved(false);
    setDraft(d => ({ ...d, [paramKey]: value }));
  };

  const handleSave = async () => {
    setSaving(true);
    setActionError(null);
    try {
      // Translate kebab-case keys into the body's snake_case field names.
      const body: Record<string, string> = {};
      for (const [k, v] of Object.entries(draft)) {
        const reqKey = PARAM_REQUEST_KEY[k] ?? k.replace(/-/g, '_');
        body[reqKey] = v;
      }
      await api(`/api/v2/settings/sub-agents/${encodeURIComponent(entry.slug)}/config`, {
        method: 'PUT',
        body: JSON.stringify(body),
      });
      setSaved(true);
      setTimeout(() => setSaved(false), 2000);
      await onChanged();
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  };

  const handleLogin = async () => {
    setLoginBusy(true);
    setActionError(null);
    // Clear the previous attempt's URL/outcome so a retry never shows a stale
    // link or a stale "couldn't confirm" from the run before it.
    setLoginUrl(null);
    setLoginNotice(null);
    try {
      await api(`/api/v2/settings/sub-agents/${encodeURIComponent(entry.slug)}/login`, {
        method: 'POST',
      });
      // Login progress streams via WebSocket; we just kick the job off.
      // Refresh after a short delay to pick up the new auth state.
      setTimeout(() => { void onChanged(); }, 1500);
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoginBusy(false);
    }
  };

  const handleUpdate = async () => {
    setUpdateBusy(true);
    setActionError(null);
    setUpdateNotice(null);
    try {
      const job = await api<{ status?: string }>(`/api/v2/settings/sub-agents/${encodeURIComponent(entry.slug)}/update`, {
        method: 'POST',
      });
      // Progress streams over the WS; the terminal event ends `updating`.
      if (job?.status === 'waiting') setUpdateNotice('busy');
      else if (job?.status === 'failed') setUpdateNotice('failed');
      else setUpdating(true);
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
    } finally {
      setUpdateBusy(false);
    }
  };

  // The normal login's sign-out (today's route). Spec 212: also the `home`
  // row's 退出登录 on a card with several accounts.
  const homeLogout = async (): Promise<{ ok: boolean; error?: string }> => {
    const result = await api<{ return_code: number; stderr?: string }>(
      `/api/v2/settings/sub-agents/${encodeURIComponent(entry.slug)}/logout`,
      { method: 'POST' },
    );
    await onChanged();
    // The route answers 200 with the CLI's exit code, so a refused logout
    // only shows up here.
    return result.return_code !== 0
      ? { ok: false, error: result.stderr?.trim() || t('subAgentCard.logoutFailed') }
      : { ok: true };
  };

  const handleLogout = async () => {
    setLogoutBusy(true);
    setActionError(null);
    try {
      const r = await homeLogout();
      if (!r.ok) setActionError(r.error ?? t('subAgentCard.logoutFailed'));
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
    } finally {
      setLogoutBusy(false);
    }
  };

  // Spec 212: accounts. Several = one row each in place of Sign in/out;
  // one = the account line plus 添加账号 while the normal login is signed in.
  const accountJobs = useAccountJobs(entry.slug, onChanged);
  const accounts = entry.accounts ?? [];
  const severalAccounts = accounts.length >= 2;
  const canAddAccount = entry.can_add_account === true && entry.installed && !updateNeeded;

  // Forget the pasted location; detection runs on its own again (the agent
  // may move to Add more as "not found").
  const [clearBusy, setClearBusy] = useState(false);
  const handleClearLocation = async () => {
    setClearBusy(true);
    setActionError(null);
    try {
      await api(`/api/v2/settings/sub-agents/${encodeURIComponent(entry.slug)}/locate`, {
        method: 'DELETE',
      });
      await onChanged();
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
    } finally {
      setClearBusy(false);
    }
  };

  const handleApiKeySubmit = async () => {
    if (!apiKeyDraft.trim()) return;
    setLoginBusy(true);
    setActionError(null);
    try {
      await api(`/api/v2/settings/sub-agents/${encodeURIComponent(entry.slug)}/api-key`, {
        method: 'POST',
        body: JSON.stringify({ api_key: apiKeyDraft }),
      });
      setApiKeyDraft('');
      setShowApiKeyForm(false);
      await onChanged();
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoginBusy(false);
    }
  };

  // The row's one button. It opens the row too, so the progress, the link
  // and the outcome are on screen; while open it steps aside for the same
  // action inside.
  const onRowAction = () => {
    onOpen();
    if (action === 'update') {
      if (supportsUpdate && !updateBusy && !updating) void handleUpdate();
    } else if (action === 'signin') {
      if (!severalAccounts && !usesManagedCredentials && supportsLogin && !loginBusy && !loginUrl) {
        void handleLogin();
      } else if (!severalAccounts && isApiKeyFlow && !supportsLogin) {
        setShowApiKeyForm(true);
      }
    }
  };

  const modelText = modelTextOf(entry);
  let right: ReactNode = null;
  if (action && !open) {
    const busy = action === 'signin' ? loginBusy || loginUrl !== null : action === 'update' ? updateBusy || updating : false;
    const label = action === 'signin'
      ? (busy ? t('subAgentCard.startingLogin') : t('subAgentCard.login'))
      : action === 'update'
        ? (busy ? t('subAgentCard.updating') : t('subAgentCard.update'))
        : t('subAgentCard.fix');
    right = (
      <RowButton
        label={label}
        busy={busy}
        disabled={busy}
        onClick={onRowAction}
        testId={`sub-agent-row-action-${entry.slug}`}
      />
    );
  } else if (rowState.kind === 'issue') {
    right = (
      <span
        data-testid={`sub-agent-issue-${entry.slug}`}
        data-reason={issue?.reason ?? ''}
        className="min-w-0 truncate text-caption text-warning-text"
      >
        {t(rowState.labelKey)}
      </span>
    );
  } else if (rowState.kind === 'ready' && modelText !== null) {
    const text = modelText || t('subAgentCard.row.default');
    right = (
      <span data-testid={`sub-agent-row-model-${entry.slug}`} title={text} className="min-w-0 truncate text-body text-secondary">
        {text}
      </span>
    );
  }

  // --- the opened content -------------------------------------------------

  const hostNoteKey = HOST_NOTE_KEY[entry.slug];
  const hostNoteSign = hostNoteKey ? (
    <HintSign label={t('agentIssue.detail')} testId={`sub-agent-host-note-${entry.slug}`}>
      {t(hostNoteKey)}
    </HintSign>
  ) : null;

  // 1. The problem, and its one way out.
  let problem: ReactNode = null;
  if (updateNeeded) {
    problem = (
      <div data-testid={`sub-agent-update-${entry.slug}`} className="flex flex-col items-start gap-2">
        <p className="m-0 text-caption text-warning-text">
          {t('subAgentCard.updateNeeded', {
            name: entry.name,
            version: shortVersion(entry.version),
            min: entry.min_version ?? '?',
          })}
        </p>
        {supportsUpdate && (
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleUpdate}
              disabled={updateBusy || updating || !entry.installed}
              className={PRIMARY_BUTTON}
            >
              {updateBusy || updating ? t('subAgentCard.updating') : t('subAgentCard.update')}
            </button>
            {updating && <Spinner testId={`sub-agent-update-spinner-${entry.slug}`} />}
          </div>
        )}
        {updateNotice && (
          <p
            data-testid={`sub-agent-update-notice-${entry.slug}`}
            className={`m-0 text-micro ${updateNotice === 'busy' ? 'text-warning-text' : 'text-error-text'}`}
          >
            {updateNotice === 'busy'
              ? t('subAgentCard.updateBusy', { name: entry.name })
              : t('subAgentCard.updateFailed', {
                  command: MANUAL_UPDATE_COMMAND[entry.slug] ?? entry.setup_actions.find(a => a.action === 'install_agent')?.command ?? '',
                })}
            {updateNotice !== 'busy' && (
              <>
                {' '}
                <SendDiagnosticsLink context={{ kind: 'dispatch_failed', agent: entry.slug, detail: 'update_failed' }} />
              </>
            )}
          </p>
        )}
      </div>
    );
  } else if (handshakeFailed) {
    problem = (
      <div className="flex flex-col gap-2">
        <div data-testid={`sub-agent-handshake-failed-${entry.slug}`} className="flex flex-col gap-2">
          <p className="m-0 text-caption text-warning-text">
            {t('subAgentCard.handshakeFailed', { name: entry.name })}
          </p>
          {entry.handshake?.detail && (
            // The agent's own words — dynamic, never translated.
            <pre className="m-0 whitespace-pre-wrap break-words rounded-md bg-sidebar px-2.5 py-2 font-mono text-micro text-secondary dark:bg-card">
              {entry.handshake.detail}
            </pre>
          )}
        </div>
        <ConnectPanel
          slug={entry.slug}
          name={entry.name}
          mode="fix"
          ask={!entry.desktop_app}
          fallbackHint={t('subAgentCard.locate.changeHint', { name: entry.name })}
          onChanged={onChanged}
        />
      </div>
    );
  } else if (action === 'signin' && !severalAccounts && !usesManagedCredentials) {
    problem = (
      <div className="flex flex-col items-start gap-2">
        {authExpired ? (
          <p data-testid={`sub-agent-auth-expired-${entry.slug}`} className="m-0 text-caption text-warning-text">
            {t('subAgentCard.authExpiredNote', { name: entry.name })}
          </p>
        ) : (
          <p className="m-0 text-caption text-warning-text">{t('subAgentCard.notLoggedIn')}</p>
        )}
        <div className="flex flex-wrap items-center gap-2">
          {supportsLogin && (
            <button
              type="button"
              onClick={handleLogin}
              disabled={loginBusy || !entry.installed}
              className={PRIMARY_BUTTON}
            >
              {loginBusy ? t('subAgentCard.startingLogin') : t('subAgentCard.login')}
            </button>
          )}
          {isApiKeyFlow && !entry.credentials_configured && (
            <button
              type="button"
              onClick={() => setShowApiKeyForm(s => !s)}
              className="rounded-md px-3 py-1.5 text-caption text-secondary shadow-[inset_0_0_0_1px_var(--color-border)] transition-colors duration-150 hover:text-primary"
            >
              {t('subAgentCard.setApiKey')}
            </button>
          )}
        </div>
      </div>
    );
  } else if (rowState.kind === 'issue') {
    problem = (
      <p className="m-0 flex items-center gap-1 text-caption text-warning-text">
        <span>{t(rowState.labelKey)}</span>
        {issue?.detail && (
          <HintSign label={t('agentIssue.detail')} testId={`sub-agent-issue-detail-${entry.slug}`}>
            <span className="block max-w-[260px] whitespace-normal break-words">{issue.detail}</span>
          </HintSign>
        )}
      </p>
    );
  }

  // Sign-in follow-ups: the link if the browser did not open, the outcome,
  // and codex's API-key form. Wherever the sign-in started from.
  const signInExtras = (
    <>
      {/* The CLI opens the browser itself and finishes the handshake without
          any input from us; this link is the fallback for when it cannot. */}
      {loginUrl && !severalAccounts && (
        <p className="m-0 text-micro text-secondary">
          {t('subAgentCard.loginBrowserHint')}{' '}
          <LoginLink
            url={loginUrl}
            data-testid={`sub-agent-login-url-${entry.slug}`}
            className="align-middle"
            linkClassName="text-accent underline break-all"
          />
        </p>
      )}
      {loginNotice && (
        <p
          data-testid={`sub-agent-login-notice-${entry.slug}`}
          className={`m-0 text-micro ${loginNotice === 'unverified' ? 'text-warning-text' : 'text-error-text'}`}
        >
          {loginNotice === 'unverified'
            ? t('subAgentCard.loginUnverified')
            : t('subAgentCard.loginFailed')}
          {' '}
          <SendDiagnosticsLink context={{ kind: 'login_failed', agent: entry.slug, detail: loginNotice }} />
        </p>
      )}
      {showApiKeyForm && isApiKeyFlow && (
        <div className="flex flex-col gap-2 rounded-md bg-sidebar/60 p-3 dark:bg-card">
          <label className="flex items-center gap-1 text-caption text-secondary">
            <span>{t('subAgentCard.setApiKey')}</span>
            <HintSign label={t('agentIssue.detail')}>{t('subAgentCard.apiKeyHint', { slug: entry.slug })}</HintSign>
          </label>
          <input
            type="password"
            value={apiKeyDraft}
            onChange={e => setApiKeyDraft(e.target.value)}
            placeholder={t('llm.apiKey.placeholder')}
            aria-label={t('subAgentCard.setApiKey')}
            className="w-full max-w-[300px] rounded-md border border-border bg-sidebar px-2.5 py-1.5 font-mono text-caption text-primary focus:border-accent focus:outline-none"
          />
          <div className="flex gap-2">
            <button
              type="button"
              onClick={handleApiKeySubmit}
              disabled={loginBusy || !apiKeyDraft.trim()}
              className={PRIMARY_BUTTON}
            >
              {loginBusy ? t('subAgentCard.sending') : t('subAgentCard.submit')}
            </button>
            <button
              type="button"
              onClick={() => { setShowApiKeyForm(false); setApiKeyDraft(''); }}
              className={LINK_BUTTON}
            >
              {t('subAgentCard.cancel')}
            </button>
          </div>
        </div>
      )}
    </>
  );
  const hasSignInExtras = (loginUrl && !severalAccounts) || loginNotice || (showApiKeyForm && isApiKeyFlow);

  // 3. Account. Spec 212's several accounts and Orbital-held keys are their
  // own blocks; everything else is one line in the grid. While the row's
  // problem is the sign-in itself, the line would only repeat it.
  const showAccountLine = !severalAccounts && !usesManagedCredentials
    && !(action === 'signin' && problem !== null)
    && (credentialState !== null || entry.credentials_configured);
  const accountLine = showAccountLine ? (
    <>
      <div className={KV_KEY}>{t('subAgentCard.row.account')}</div>
      <div className={`${KV_VALUE} flex-wrap gap-y-1`}>
        {credentialState ? (
          <span className={`min-w-0 truncate text-body ${credentialState === 'missing' ? 'text-warning-text' : 'text-primary'}`}>
            {t(CREDENTIAL_STATE_KEY[credentialState], { name: entry.name })}
          </span>
        ) : (
          <>
            <span className="text-body text-primary">{t('subAgentCard.loggedIn')}</span>
            {/* Sign out drives the agent's own CLI logout command. */}
            {supportsLogout && (
              <button type="button" onClick={handleLogout} disabled={logoutBusy} className={LINK_BUTTON}>
                {logoutBusy ? t('subAgentCard.loggingOut') : t('subAgentCard.logout')}
              </button>
            )}
            {/* Spec 212: 添加账号 while the normal login is signed in. */}
            {canAddAccount && !authExpired && (
              <button
                type="button"
                onClick={() => void accountJobs.startAdd()}
                disabled={accountJobs.adding !== null}
                className={LINK_BUTTON}
              >
                {t('account.add')}
              </button>
            )}
          </>
        )}
      </div>
    </>
  ) : null;

  // 4. Location.
  const path = entry.override_path ?? entry.binary_path;
  const locationLine = (
    <>
      <div className={KV_KEY}>{t('subAgentCard.row.location')}</div>
      <div className={`${KV_VALUE} flex-wrap gap-y-1`}>
        {path && (
          <span title={path} className="min-w-0 max-w-full truncate font-mono text-micro text-secondary">{path}</span>
        )}
        {entry.override_path ? (
          <>
            <span
              data-testid={`sub-agent-locate-chip-${entry.slug}`}
              className="shrink-0 whitespace-nowrap text-caption text-muted"
            >
              {t('subAgentCard.locate.chip')}
            </span>
            <button
              type="button"
              onClick={handleClearLocation}
              disabled={clearBusy}
              data-testid={`sub-agent-locate-clear-${entry.slug}`}
              className={LINK_BUTTON}
            >
              {t('subAgentCard.locate.clear')}
            </button>
          </>
        ) : !handshakeFailed && !locating && (
          <button
            type="button"
            onClick={() => setLocating(true)}
            data-testid={`sub-agent-locate-change-${entry.slug}`}
            className={LINK_BUTTON}
          >
            {t('subAgentCard.locate.change')}
          </button>
        )}
      </div>
    </>
  );

  // 5. Notes: a short line each; the agent's host note rides the first one
  // behind its ⓘ (or the slug line when there is none).
  const notes: Array<{ key: string; testId?: string; text: string; title?: string }> = [];
  if (entry.source?.kind === 'desktop_app' && entry.source.label) {
    notes.push({
      key: 'source',
      testId: `sub-agent-source-${entry.slug}`,
      text: t('subAgentCard.source.desktop', { app: entry.source.label }),
      title: [entry.source.app_path, entry.source.app_version].filter(Boolean).join(' · '),
    });
  }
  if (SANDBOX_NOTE_SLUGS.has(entry.slug)) {
    notes.push({ key: 'sandbox', text: t('subAgentCard.row.sandbox') });
  }
  if (entry.emits_tool_activity === false) {
    notes.push({ key: 'silent', testId: `sub-agent-silent-note-${entry.slug}`, text: t('subAgentCard.silentUntilDone') });
  }

  const body = (
    <div className="flex min-w-0 flex-col gap-4">
      {problem}
      {hasSignInExtras && <div className="flex flex-col gap-2">{signInExtras}</div>}

      {usesManagedCredentials && action === 'signin' && (
        <ManagedCredentials slug={entry.slug} fields={credentialFields} onChanged={onChanged} />
      )}
      {severalAccounts && action === 'signin' && (
        <AccountList
          slug={entry.slug}
          accounts={accounts}
          canAdd={canAddAccount}
          jobs={accountJobs}
          home={{ start: () => void handleLogin(), busy: loginBusy, url: loginUrl, failed: false, logout: homeLogout }}
          onChanged={onChanged}
        />
      )}

      <div className={KV_GRID}>
        {paramKeys.map(paramKey => {
          const schema = entry.param_schema[paramKey];
          const value = draft[paramKey] ?? schema.default ?? '';
          const id = `sub-agent-param-${entry.slug}-${paramKey}`;
          return (
            <Fragment key={paramKey}>
              <div className={KV_KEY}>
                <label htmlFor={id} className="min-w-0 truncate">
                  {PARAM_LABEL_KEY[paramKey] ? t(PARAM_LABEL_KEY[paramKey]) : paramKey}
                </label>
                {MODEL_HINT_KEY[entry.slug] && paramKey === 'model' && (
                  <HintSign label={t('agentIssue.detail')} testId={`sub-agent-model-hint-${entry.slug}`}>
                    {t(MODEL_HINT_KEY[entry.slug])}
                  </HintSign>
                )}
              </div>
              <div className={KV_VALUE}>
                <span className="block w-full max-w-[300px] min-w-0 max-[520px]:max-w-none">
                  {schema.allowed ? (
                    <Select
                      id={id}
                      value={value}
                      onChange={e => handleChange(paramKey, e.target.value)}
                      className="h-8 w-full truncate rounded-md border border-border bg-sidebar pl-2.5 text-body text-primary focus:border-accent focus:outline-none disabled:opacity-50"
                    >
                      {!schema.default && (
                        <option value="">{t('subAgentCard.param.default')}</option>
                      )}
                      {/* A saved value absent from the (possibly live-populated)
                          list would render the select BLANK — keep it visible so
                          the user can see the stale override they're replacing.
                          Saving it again is rejected server-side. */}
                      {value !== '' && !schema.allowed.includes(value) && (
                        <option value={value}>{value}</option>
                      )}
                      {schema.allowed.map(opt => (
                        <option key={opt} value={opt}>
                          {schema.labels?.[opt] ?? opt}
                        </option>
                      ))}
                    </Select>
                  ) : (
                    <input
                      id={id}
                      type="text"
                      value={value}
                      spellCheck={false}
                      onChange={e => handleChange(paramKey, e.target.value)}
                      placeholder={t('subAgentCard.param.cliDefault')}
                      className="h-8 w-full rounded-md border border-border bg-sidebar px-2.5 font-mono text-caption text-primary placeholder:text-muted focus:border-accent focus:outline-none"
                    />
                  )}
                </span>
              </div>
            </Fragment>
          );
        })}
        {paramKeys.length > 0 && (
          <>
            <div className="max-[520px]:hidden" />
            <div className="flex min-w-0 items-center gap-2 max-[520px]:mb-2">
              <button type="button" onClick={handleSave} disabled={saving} className={PRIMARY_BUTTON}>
                {saving ? t('subAgentCard.saving') : t('subAgentCard.save')}
              </button>
              {saved && <span className="text-caption text-success-text">{t('subAgentCard.saved')}</span>}
            </div>
          </>
        )}
        {accountLine}
        {locationLine}
      </div>

      {(accountJobs.adding || accountJobs.failed.new) && !severalAccounts && (
        <AddingLine slug={entry.slug} jobs={accountJobs} />
      )}

      {usesManagedCredentials && action !== 'signin' && (
        <ManagedCredentials slug={entry.slug} fields={credentialFields} onChanged={onChanged} />
      )}
      {severalAccounts && action !== 'signin' && (
        <div className="flex flex-col">
          <div className="text-body text-secondary">{t('subAgentCard.row.account')}</div>
          <AccountList
            slug={entry.slug}
            accounts={accounts}
            canAdd={canAddAccount}
            jobs={accountJobs}
            home={{ start: () => void handleLogin(), busy: loginBusy, url: loginUrl, failed: false, logout: homeLogout }}
            onChanged={onChanged}
          />
        </div>
      )}

      {locating && (
        <ConnectPanel
          slug={entry.slug}
          name={entry.name}
          mode="change"
          ask={!entry.desktop_app}
          fallbackHint={t('subAgentCard.locate.changeHint', { name: entry.name })}
          onCancel={() => setLocating(false)}
          onChanged={async () => {
            setLocating(false);
            await onChanged();
          }}
        />
      )}

      {/* 5–6. Notes, then the slug and version (shown nowhere else). */}
      <div className="flex flex-col gap-1.5">
          {notes.map((note, i) => (
            <p
              key={note.key}
              data-testid={note.testId}
              title={note.title || undefined}
              className="m-0 flex items-center gap-1 text-caption text-secondary"
            >
              <span>{note.text}</span>
              {i === 0 && hostNoteSign}
            </p>
          ))}
          <p className="m-0 flex flex-wrap items-center gap-2 font-mono text-micro text-secondary">
            <span>{entry.slug}</span>
            {entry.version && (
              <>
                <span className="text-muted">·</span>
                <span title={entry.version}>v{shortVersion(entry.version)}</span>
              </>
            )}
            {notes.length === 0 && hostNoteSign}
          </p>
      </div>

      {actionError && (
        <p className="m-0 text-caption text-warning-text">{actionError}</p>
      )}
    </div>
  );

  return (
    <RowFrame
      slug={entry.slug}
      name={entry.name}
      beta={entry.beta === true}
      open={open}
      onToggle={onToggle}
      right={right}
      after={
        <>
          {/* Always mounted: the code prompt can arrive while the row is
              folded, and must be seen and answered. */}
          <LoginCodeField slug={entry.slug} className="px-3 pb-3 max-md:px-2.5 md:pl-[46px]" />
          {extra}
        </>
      }
    >
      {body}
    </RowFrame>
  );
}

// ---------------------------------------------------------------------------
// Zone 2 — "Add more": an agent Orbital can install, or connect
// ---------------------------------------------------------------------------

/** An Orbital-installed agent whose install is not on offer here (another
 *  platform) or whose last run failed: the panel offers a launcher the user
 *  installed by hand (spec 127 D3). */
function orbitalInstallFallback(entry: SubAgentEntry): boolean {
  if ((entry.install?.platforms?.length ?? 0) === 0) return false;
  return entry.install?.supported === false || entry.install?.state === 'failed';
}

function AddRow({ entry, open, onToggle, onOpen, onChanged, extra }: RowProps) {
  const t = useT();
  const ws = useWebSocket();
  // Install: `installing` starts from the entry so a page refresh mid-install
  // resumes the progress display without waiting for the next WS line.
  const [installing, setInstalling] = useState(entry.install?.state === 'installing');
  // Jobs whose terminal event (done/failed) already arrived. A preflight
  // failure (no Node on PATH) lands over the WS before the POST's 202
  // resolves; without this the handler would re-enter `installing` after the
  // error and the spinner would sit beside "Install failed" forever
  // (spec 127 V4 on Windows, 2026-10-22).
  const settledInstallJobs = useRef<Set<string>>(new Set());
  const [installBusy, setInstallBusy] = useState(false);
  const [installLine, setInstallLine] = useState<string | null>(null);
  const [installError, setInstallError] = useState<string | null>(null);

  const action = addActionOf(entry);
  const canInstall = entry.install?.supported === true;
  const installUnsupported = entry.install !== undefined && (entry.install.platforms?.length ?? 0) > 0 && !canInstall;
  const installFailed = installError !== null || entry.install?.state === 'failed';
  const entryInstallState = entry.install?.state;

  // Keep the local install view in step with a refetched entry (resume after
  // refresh, and the settled state once a job ends).
  useEffect(() => {
    if (entryInstallState === 'installing') setInstalling(true);
    else if (entryInstallState === 'installed' || entryInstallState === 'failed') setInstalling(false);
  }, [entryInstallState]);

  // Install job events are daemon-global and carry the slug, so one handler per
  // row filtering on it is enough — the route 409s a second job for the same
  // slug, so there is never more than one in flight to confuse.
  useEffect(() => {
    const onProgress = (event: WebSocketEvent) => {
      if (event.type !== 'sub_agent_install_progress') return;
      if (event.slug !== entry.slug) return;
      setInstalling(true);
      setInstallError(null);
      setInstallLine(event.line);
    };
    const onDone = (event: WebSocketEvent) => {
      if (event.type !== 'sub_agent_install_done') return;
      if (event.slug !== entry.slug) return;
      if (typeof event.job_id === 'string') settledInstallJobs.current.add(event.job_id);
      setInstalling(false);
      setInstallLine(null);
      setInstallError(null);
      void onChanged();
    };
    const onFailed = (event: WebSocketEvent) => {
      if (event.type !== 'sub_agent_install_failed') return;
      if (event.slug !== entry.slug) return;
      if (typeof event.job_id === 'string') settledInstallJobs.current.add(event.job_id);
      setInstalling(false);
      setInstallError(event.error);
      // Spec 127 D3: the daemon's job registry now says `failed`; refetch
      // so the row can offer the Connect panel. The live error text outranks
      // the entry's generic "failed earlier".
      void onChanged();
    };
    ws.on('sub_agent_install_progress', onProgress);
    ws.on('sub_agent_install_done', onDone);
    ws.on('sub_agent_install_failed', onFailed);
    return () => {
      ws.off('sub_agent_install_progress', onProgress);
      ws.off('sub_agent_install_done', onDone);
      ws.off('sub_agent_install_failed', onFailed);
    };
  }, [ws, entry.slug, onChanged]);

  const handleInstall = async () => {
    setInstallBusy(true);
    setInstallError(null);
    setInstallLine(null);
    try {
      const res = (await api(
        `/api/v2/settings/sub-agents/${encodeURIComponent(entry.slug)}/install`,
        { method: 'POST' },
      )) as { job_id?: string } | undefined;
      // 202 — the job streams over the WS from here. Unless its terminal
      // event already arrived while this request was in flight: then the
      // handlers above have the final word and the spinner must stay off.
      const jobId = res?.job_id;
      if (typeof jobId !== 'string' || !settledInstallJobs.current.has(jobId)) {
        setInstalling(true);
      }
    } catch (e) {
      setInstallError(e instanceof Error ? e.message : String(e));
    } finally {
      setInstallBusy(false);
    }
  };

  const installCommand = installCommandOf(entry.setup_actions);

  let right: ReactNode;
  if (installing) {
    right = (
      <span className="inline-flex items-center gap-1.5 whitespace-nowrap text-caption text-secondary">
        <Spinner testId={`sub-agent-install-spinner-${entry.slug}`} />
        {t('subAgentCard.installing')}
      </span>
    );
  } else if (action === 'install') {
    right = (
      <RowButton
        testId={`sub-agent-install-button-${entry.slug}`}
        label={installBusy
          ? t('subAgentCard.installStarting')
          : installFailed ? t('subAgentCard.installRetry') : t('subAgentCard.install')}
        busy={installBusy}
        disabled={installBusy}
        onClick={() => { onOpen(); void handleInstall(); }}
      />
    );
  } else if (!open) {
    right = (
      <RowButton
        testId={`sub-agent-row-action-${entry.slug}`}
        ghost={action === 'connect'}
        label={action === 'fix' ? t('subAgentCard.fix') : t('subAgentCard.connect')}
        onClick={onOpen}
      />
    );
  } else {
    right = null;
  }

  const desktopHint = entry.desktop_app
    ? t('subAgentCard.desktop.locateHint', { app: entry.desktop_app.label })
    : undefined;

  const body = (
    <div className="flex min-w-0 flex-col gap-2.5">
      {action === 'install' && (
        <div data-testid={`sub-agent-install-${entry.slug}`} className="flex min-w-0 flex-col gap-1.5">
          {installLine ? (
            // Raw installer (npm) output — dynamic, never translated.
            <p
              data-testid={`sub-agent-install-progress-${entry.slug}`}
              className="m-0 truncate font-mono text-micro text-secondary"
            >
              {installLine}
            </p>
          ) : !installing && !installFailed && (
            installCommand ? (
              <code
                title={installCommand}
                className="block min-w-0 truncate rounded-md bg-sidebar px-2 py-[5px] font-mono text-micro text-primary select-all dark:bg-card"
              >
                {installCommand}
              </code>
            ) : (
              <p className="m-0 text-caption text-secondary">{t('subAgentCard.installHint')}</p>
            )
          )}
          {installError ? (
            <p data-testid={`sub-agent-install-error-${entry.slug}`} className="m-0 text-caption text-warning-text">
              {t('subAgentCard.installFailed', { error: installError })}
            </p>
          ) : entryInstallState === 'failed' ? (
            // A job that failed before this page loaded: the entry keeps the
            // outcome but not the message, so say that much rather than
            // offering a bare Retry with no explanation.
            <p data-testid={`sub-agent-install-error-${entry.slug}`} className="m-0 text-caption text-warning-text">
              {t('subAgentCard.installFailedEarlier')}
            </p>
          ) : null}
        </div>
      )}

      {installUnsupported && (
        <p data-testid={`sub-agent-install-unsupported-${entry.slug}`} className="m-0 text-caption text-secondary">
          {t('subAgentCard.installUnsupported')}
        </p>
      )}

      {entry.missing_dependencies.length > 0 && (
        <p className="m-0 text-caption text-secondary">
          {t('subAgentCard.missingDeps', { list: entry.missing_dependencies.join(', ') })}
        </p>
      )}

      {orbitalInstallFallback(entry) && !installing ? (
        <ConnectPanel
          slug={entry.slug}
          name={entry.name}
          mode="fix"
          overridePath={entry.override_path}
          overrideMissing={entry.override_missing}
          fallbackHint={t('subAgentCard.locate.orbitalInstallFallback', { name: entry.name })}
          onChanged={onChanged}
        />
      ) : action !== 'install' && (
        <ConnectPanel
          slug={entry.slug}
          name={entry.name}
          mode={action === 'fix' ? 'fix' : 'add'}
          overridePath={entry.override_path}
          overrideMissing={entry.override_missing}
          onChanged={onChanged}
          installCommand={installCommand}
          desktopApp={entry.desktop_app}
          companionApp={entry.companion_app}
          fallbackHint={desktopHint}
        />
      )}
    </div>
  );

  return (
    <RowFrame
      slug={entry.slug}
      name={entry.name}
      beta={entry.beta === true}
      open={open}
      onToggle={onToggle}
      right={right}
      after={extra}
    >
      {body}
    </RowFrame>
  );
}

// ---------------------------------------------------------------------------
// Managed credentials — write-only key fields for agents Orbital holds the
// credential for (no interactive login, no CLI credential store of their own).
// Values go out over POST /credential and never come back: the card shows
// "stored" and a Remove button, never key text.
// ---------------------------------------------------------------------------

interface ManagedCredentialsProps {
  slug: string;
  fields: CredentialSpec[];
  onChanged: () => void | Promise<void>;
}

function ManagedCredentials({ slug, fields, onChanged }: ManagedCredentialsProps) {
  const t = useT();
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [useProviderKey, setUseProviderKey] = useState(false);
  // The server-side copy path only means anything when the global LLM
  // provider is DeepSeek with a key saved — otherwise the daemon 409s. Hide
  // the checkbox entirely when it can't work; on fetch failure it stays
  // hidden and manual paste remains.
  const [providerKeyAvailable, setProviderKeyAvailable] = useState(false);
  useEffect(() => {
    let cancelled = false;
    // Promise.resolve: harness-proof against api() doubles that return a bare
    // value (single-shot test mocks fall through to undefined) — an unhandled
    // .then here is a teardown-timing flake, not a render failure.
    Promise.resolve(api<{ llm?: { provider?: string; api_key_set?: boolean } }>('/api/v2/settings'))
      .then(d => {
        if (cancelled) return;
        setProviderKeyAvailable(d?.llm?.provider === 'deepseek' && d?.llm?.api_key_set === true);
      })
      .catch(() => {});
    return () => { cancelled = true; };
  }, []);

  const setError = (key: string, message: string) =>
    setErrors(prev => ({ ...prev, [key]: message }));

  const handleSave = async (key: string) => {
    const viaProvider = key === PROVIDER_KEY_CREDENTIAL && useProviderKey;
    const value = (drafts[key] ?? '').trim();
    if (!viaProvider && !value) return;
    setBusyKey(key);
    setError(key, '');
    try {
      await api(`/api/v2/settings/sub-agents/${encodeURIComponent(slug)}/credential`, {
        method: 'POST',
        // The provider-key path copies the global LLM key server-side, so the
        // client never has to hold text it can't read back. The daemon 409s
        // when that provider isn't DeepSeek or has no key.
        body: JSON.stringify(viaProvider ? { key, use_llm_provider_key: true } : { key, value }),
      });
      setDrafts(d => ({ ...d, [key]: '' }));
      setUseProviderKey(false);
      await onChanged();
    } catch (e) {
      setError(key, e instanceof Error ? e.message : String(e));
    } finally {
      setBusyKey(null);
    }
  };

  const handleRemove = async (key: string) => {
    setBusyKey(key);
    setError(key, '');
    try {
      await api(
        `/api/v2/settings/sub-agents/${encodeURIComponent(slug)}/credential/${encodeURIComponent(key)}`,
        { method: 'DELETE' },
      );
      await onChanged();
    } catch (e) {
      setError(key, e instanceof Error ? e.message : String(e));
    } finally {
      setBusyKey(null);
    }
  };

  return (
    <div
      data-testid={`sub-agent-credentials-${slug}`}
      className="flex flex-col gap-3"
    >
      {/* The note sat in full under this heading on EVERY API-key card — the
          same two lines three or four times down the page. Behind the ⓘ it is
          one click away on each, and printed on none. */}
      <div className="flex items-center gap-1 text-body text-secondary">
        <span>{t('subAgentCard.cred.heading')}</span>
        <HintSign label={t('agentIssue.detail')}>{t('subAgentCard.cred.note')}</HintSign>
      </div>

      {fields.map(field => {
        const isProviderKey = field.key === PROVIDER_KEY_CREDENTIAL;
        const viaProvider = isProviderKey && useProviderKey;
        const busy = busyKey === field.key;
        const hintKey = CREDENTIAL_HINT_KEY[field.key];
        const draft = drafts[field.key] ?? '';
        return (
          <div key={field.key} className="flex flex-col gap-1">
            <div className="flex min-w-0 items-center gap-1">
              <label htmlFor={`cred-${slug}-${field.key}`} className="min-w-0 text-caption font-medium text-primary">
                {/* Manifest-supplied label — backend copy, left untranslated. */}
                {field.label || field.key}{' '}
                <span className="font-normal text-secondary">
                  {field.required === false
                    ? t('subAgentCard.cred.optional')
                    : t('subAgentCard.cred.required')}
                </span>
              </label>
              {hintKey && (
                <HintSign label={t('agentIssue.detail')} testId={`sub-agent-cred-hint-${field.key}`}>{t(hintKey)}</HintSign>
              )}
            </div>

            {field.stored_by ? (
              <div data-testid={`sub-agent-cred-stored-by-${field.key}`} className="flex min-w-0 items-center gap-1">
                <span className="min-w-0 truncate text-body text-primary">
                  {t('subAgentCard.cred.storedBy', { owner: field.stored_by })}
                </span>
                <HintSign label={t('agentIssue.detail')}>
                  {t('subAgentCard.cred.storedByNote', { owner: field.stored_by })}
                </HintSign>
              </div>
            ) : (<>
            {field.configured && (
              <div className="flex items-center gap-3">
                <span className="text-body text-primary">{t('subAgentCard.cred.stored')}</span>
                <button
                  data-testid={`sub-agent-cred-remove-${field.key}`}
                  onClick={() => handleRemove(field.key)}
                  disabled={busy}
                  className="text-caption text-secondary hover:text-primary disabled:opacity-50"
                >
                  {t('subAgentCard.cred.remove')}
                </button>
              </div>
            )}

            {isProviderKey && providerKeyAvailable && (
              <label className="flex items-center gap-2 text-caption text-secondary">
                <input
                  type="checkbox"
                  data-testid={`sub-agent-cred-provider-${slug}`}
                  checked={useProviderKey}
                  onChange={e => setUseProviderKey(e.target.checked)}
                />
                {t('subAgentCard.cred.useProviderKey')}
              </label>
            )}

            <input
              id={`cred-${slug}-${field.key}`}
              data-testid={`sub-agent-cred-input-${field.key}`}
              type="password"
              value={draft}
              disabled={viaProvider}
              onChange={e => setDrafts(d => ({ ...d, [field.key]: e.target.value }))}
              placeholder={t('subAgentCard.cred.placeholder')}
              className="h-8 w-full max-w-[300px] rounded-md border border-border bg-sidebar px-2.5 font-mono text-caption text-primary placeholder:text-muted focus:border-accent focus:outline-none disabled:opacity-50 max-[520px]:max-w-none"
            />

            <div className="flex items-center gap-2">
              <button
                data-testid={`sub-agent-cred-save-${field.key}`}
                onClick={() => handleSave(field.key)}
                disabled={busy || (!viaProvider && !draft.trim())}
                className={PRIMARY_BUTTON}
              >
                {busy ? t('subAgentCard.sending') : t('subAgentCard.save')}
              </button>
            </div>

            {errors[field.key] && (
              <p
                data-testid={`sub-agent-cred-error-${field.key}`}
                className="text-caption text-warning-text"
              >
                {errors[field.key]}
              </p>
            )}
            </>)}
          </div>
        );
      })}
    </div>
  );
}
