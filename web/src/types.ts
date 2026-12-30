// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

export type Autonomy = 'hands_off' | 'check_in' | 'supervised';

/** Wire protocol: Chat Completions, the OpenAI Responses API, or Anthropic Messages. */
export type LLMSdk = 'openai' | 'openai-responses' | 'anthropic';

export interface ProviderInfo {
  display_name: string;
  base_url: string | null;
  china_base_url?: string | null;
  /** Console URL where a user can create an API key for this provider (Spec 17). */
  console_url?: string | null;
  /** True for providers with no native mainland-China endpoint (Spec 17). */
  no_china_endpoint?: boolean;
  /** True for China-mainland-only providers (Spec 47) — sorted by UI locale
   * and captioned for non-CN users; a wrong guess only affects sort/caption. */
  china_only?: boolean;
  supports_model_list: boolean;
  /** Model auto-selected after one-click key provisioning (Spec 47) — a
   * provider opt-in; absent means signin leaves the model choice alone. */
  default_model?: string | null;
  sdk: LLMSdk;
  suggested_models: string[];
  /** Per-model catalog metadata; only display_name is consumed by the UI. */
  models?: Record<string, { display_name?: string }>;
  notes: string;
}

export type ProviderRegistry = Record<string, ProviderInfo>;

/** One credential-card health failure (spec 082 §3.1). `code` is a stable
 *  machine code (missing_api_key, invalid_api_key, insufficient_credits,
 *  model_not_found, rate_limited, provider_unreachable, provider_error);
 *  `message` is the provider's (or our) sentence, never translated. */
export interface CredentialCardError {
  status: number | null;
  code: string;
  message: string;
  at: string;
}

/**
 * A saved, verified working LLM setup — provider + endpoint choice + key +
 * model (spec 082 §3.1). The raw key never reaches the browser: the card
 * carries only `key_masked` / `key_set` / `key_source`.
 *
 * `id === 'env'` is the synthetic read-only card the daemon exposes while
 * AGENT_OS_API_KEY is set; it is always listed first and always effective.
 */
export interface CredentialCard {
  id: string;
  name: string;
  /** providers.json key, or 'custom'. */
  provider: string;
  region: 'global' | 'china';
  /** Set for provider === 'custom' (or a preserved migrated endpoint). */
  base_url: string | null;
  sdk: LLMSdk | null;
  /** '' only on a migrated incomplete card ("needs a model"). */
  model: string;
  created_at: string;
  verified_at: string | null;
  last_used_at: string | null;
  last_error: CredentialCardError | null;
  key_set: boolean;
  /** first4 + '...' + last4; '****' for keys ≤ 8 chars; '' when unset. */
  key_masked: string;
  key_source: 'environment' | 'keychain' | 'none';
  /** True for the EFFECTIVE default card (the env card wins while set). */
  is_default: boolean;
  /** True only for the env card — it cannot be edited, re-keyed or deleted. */
  read_only: boolean;
  /** 'signin' for a one-click sign-in card that holds no pasted key (ChatGPT). */
  auth?: 'api_key' | 'signin';
  /** The signed-in account (ChatGPT); null for key cards. */
  account?: { email: string } | null;
  /** The saved sign-in stopped working: the row offers "Sign in again". */
  needs_signin?: boolean;
}

/** One region of a multi-region provider (GET /providers/catalog). */
export interface CatalogRegion {
  id: 'global' | 'china';
  /** English chrome; the UI translates by `id`. */
  label: string;
  console_url: string | null;
}

/** The connect screen's view of one provider (GET /providers/catalog). */
export interface CatalogProvider {
  id: string;
  display_name: string;
  /** 'signin' = sign-in only; 'none' = a keyless local server is allowed. */
  auth: 'api_key' | 'signin' | 'none';
  /** A one-click sign-in exists: POST /providers/{signin}/signin. */
  signin: 'tokendance' | 'chatgpt' | null;
  /** The user may paste a key. */
  key_entry: boolean;
  /** [] for a one-endpoint provider; else both regions. */
  regions: CatalogRegion[];
  default_region: 'global' | 'china';
  console_url: string | null;
  supports_model_list: boolean;
  default_model: string | null;
  china_only: boolean;
  /** Only Custom: the UI asks for a base URL and a protocol. */
  custom_endpoint: boolean;
  /** Wire protocol, when the catalog was derived from the raw registry. */
  sdk?: LLMSdk;
}

/** POST /providers/check: 200 for a pass OR a fail. */
export interface ProviderCheckResult {
  ok: boolean;
  status: number | null;
  code: string | null;
  message: string;
  models: string[];
  model_details?: { id: string; display_name: string | null; context_window: number | null }[];
  default_model: string | null;
  tested_model?: string | null;
  models_source?: 'live' | 'suggested' | null;
}

/** POST /providers/chatgpt/signin. */
export interface ChatgptSigninResponse {
  card: CredentialCard;
  test?: CardTestResult | null;
  default_card_id?: string | null;
  account?: { email: string } | null;
}

/** Result of the connection test a card save / edit / Test runs (spec 082 §3.2). */
export interface CardTestResult {
  ok: boolean;
  status: number | null;
  /** One of the CredentialCardError codes; null when ok. */
  code: string | null;
  message: string;
}

/** POST /settings/cards, PUT /settings/cards/{id}, POST /settings/cards/{id}/test.
 *  `test` is null when an edit changed nothing worth re-testing. */
export interface CardMutationResponse {
  card: CredentialCard;
  test: CardTestResult | null;
}

/** DELETE /settings/cards/{id} — the projects that fell back to the default. */
export interface CardDeleteResponse {
  id: string;
  deleted: boolean;
  reassigned_projects: { project_id: string; name: string }[];
}

/** POST /providers/tokendance/signin (spec 082 §3.6). The two legacy fields
 *  are kept for older SPAs; new code reads `card`. */
export interface TokendanceSigninResponse {
  card?: CredentialCard;
  test?: CardTestResult | null;
  default_card_id?: string | null;
  api_key_set: boolean;
  api_key_masked: string;
}

export interface NotificationPrefs {
  task_completed?: boolean;
  errors?: boolean;
  agent_messages?: boolean;
  trigger_started?: boolean;
}

export interface Project {
  project_id: string;
  name: string;
  workspace: string;
  /**
   * The credential card this project runs on (spec 082 §3.3). `null` — the
   * common case — means "follow the global default card". Absent on rows
   * served by a pre-082 daemon.
   */
  card_id?: string | null;
  /**
   * A one-line migration/repair note the card migration or a card deletion
   * left on this project, rendered as a banner above the card picker:
   * `card_incomplete:<card name>`, `needs_card:<provider>/<model>` or
   * `card_deleted:<card name>`. Cleared by any save that carries `card_id`.
   */
  migration_note?: string | null;
  /**
   * Legacy per-project LLM override (pre-082). The daemon no longer emits
   * these — a card carries provider/model/endpoint/key as one object — but
   * they stay optional here so a newer SPA can read an older daemon's rows.
   */
  model?: string;
  api_key?: string;
  base_url?: string | null;
  autonomy: Autonomy;
  instructions: string;
  provider?: string;
  sdk?: string;
  agent_name?: string;
  is_scratch?: boolean;
  /** Manual sidebar position (spec 056), written by POST /projects/reorder.
   *  Absent means "never dragged" — the list route parks those after every
   *  placed project, in creation order. Never default it to 0 client-side. */
  sort_key?: number;
  /** True when the workspace has no user content (ignoring orbital/ + dotfiles).
   *  Gates the first-session cold-start scan consent card. */
  is_empty_workspace?: boolean;
  project_goals_content?: string;
  user_directives_content?: string;
  notification_prefs?: NotificationPrefs;
  llm_fallback_models?: FallbackModelEntry[];
  budget_limit_usd?: number | null;
  /** Enforcement behavior at the limit. "pause" auto-resumes; "stop" is hard. */
  budget_action?: 'pause' | 'stop';
  /** ISO 4217 currency the limit is denominated in (set-once, user-overridable). */
  budget_currency?: string;
  /** Spend window the limit applies over. */
  budget_period?: 'daily' | 'weekly' | 'monthly' | 'total';
  /** ISO timestamp the "total" window counts from (the reset anchor). */
  budget_anchor_ts?: string | null;
  /** Sub-agent slugs hidden from the management agent for this project. */
  disabled_sub_agents?: string[];
  /** Optional project-specific instructions for how the management agent
   *  should deploy the sub-agents available to this project. */
  sub_agent_deployment_instructions?: string;
  /** Connector ids enabled for this project (Spec 011 §0.2 — authenticate
   *  globally, enable per project). Only enabled connectors' tools are
   *  reflected into this project's registry. */
  enabled_connectors?: string[];
  /** TOFU network grants (Plan 2). Bare registrable domains approved for this
   *  project's sandboxed shell/sub-agents, beyond the built-in defaults. */
  approved_domains?: string[];
  /** TOFU asks awaiting a decision — auto-denied under hands-off autonomy
   *  (Plan 2 Task 5) rather than lost; surfaced in Settings → Network access. */
  pending_domain_requests?: PendingDomainRequest[];
  /** Workbench privacy toggle (spec §6 "Aggregation & privacy"): when true,
   *  this project's flagged entries/computed cards are omitted from the
   *  GLOBAL Workbench view. The per-project lens (?project_id=) still shows
   *  them regardless — this only affects aggregation across projects. */
  workbench_exclude_global?: boolean;
  /** Spec 117: the sandbox is on for this project. Absent on rows from a
   *  pre-117 daemon and on projects created before the build — both mean
   *  TODAY's model, so the UI treats a missing field as `true`. New projects
   *  are created with `false`. */
  safe_mode?: boolean;
  /** Spec 117 D5: executables (first token of a command) the user answered
   *  "always allow" for; those commands run outside the sandbox without
   *  asking. Replace-list semantics on update, like approved_domains. */
  unsandboxed_executables?: string[];
  /** Spec 117 D6: sandbox-blocked commands auto-denied for a hands-off run
   *  and parked for the user to answer in Settings → Runs outside the sandbox. */
  pending_unsandboxed_runs?: PendingUnsandboxedRun[];
  /** Spec 117 D7/D8: folders granted to this project's sandbox (the
   *  provider's portal paths), listed in Settings → Folder access with a
   *  remove. Optional: a daemon that does not report them hides the list. */
  granted_folders?: GrantedFolder[];
  /**
   * Keyless onboarding: the project's resolved credential card (project card
   * → global default → AGENT_OS_API_KEY) carries a key, so Orbital's own
   * management agent can run. Absent on an older daemon — read as `true`.
   */
  manager_ready?: boolean;
  /** The project's sticky composer pin (last choice wins), or null = Orbital.
   *  Absent on an older daemon. */
  default_pinned_target?: string | null;
  /**
   * What a NEW session in this project starts pinned to, computed by the
   * daemon on read: the sticky pin when that agent is available, else (no
   * key) the first available worker, else null. Absent on an older daemon —
   * read as null.
   */
  effective_pinned_target?: string | null;
  /** Spec 153: the project came from the history import (durable; the
   *  deferred-seed field is cleared on first use). Absent on older rows. */
  imported?: boolean;
  /** Spec 153: worker slugs a pinned send could reach right now (the pin
   *  switcher's list). Absent on an older daemon. */
  available_workers?: string[];
  /**
   * Item 158: the pin menu's last model / thinking pick per worker in this
   * project (`{slug: {model?, effort?}}`), used by every session there with
   * no pick of its own. Absent = follow Settings.
   */
  sub_agent_params?: Record<string, { model?: string; effort?: string }>;
}

/** One TOFU network-access ask (Plan 2), as carried by
 *  Project.pending_domain_requests. */
export interface PendingDomainRequest {
  domain: string;
  reason: string;
  requested_at: string;
}

/** One parked `unsandboxed_run` ask (spec 117 D6), as carried by
 *  Project.pending_unsandboxed_runs. Answered through
 *  POST /projects/{id}/unsandboxed-runs/{run id}/resolve. */
export interface PendingUnsandboxedRun {
  id: string;
  command: string;
  /** The program "Always allow" would allowlist; `""` when the command
   *  cannot be allowlisted (chained / piped / interpreter-wrapped). Absent
   *  from older daemons — callers then fall back to the first word. */
  executable?: string;
  reason: string;
  created_at: string;
  session_id: string | null;
}

/** The user's answer to an `unsandboxed_run` ask (spec 117 D5), on the
 *  approval card (`response_payload`) and the parked-request route (`decision`). */
export type UnsandboxedRunDecision = 'once' | 'always' | 'disable_safe_mode';

/** One folder granted to a project's sandbox (spec 117 D8). */
export interface GrantedFolder {
  path: string;
  mode: 'read_only' | 'read_write';
}

export interface ProjectCreateRequest {
  name: string;
  workspace: string;
  /** Credential card to pin (spec 082). Omit or null = follow the global
   *  default card — what the simplified create-project modal always does. */
  card_id?: string | null;
  autonomy?: Autonomy;
  instructions?: string;
  provider?: string;
  sdk?: string;
  agent_name?: string;
  sub_agent_deployment_instructions?: string;
  budget_limit_usd?: number | null;
  /** Spec 117 D1: always sent by the create dialog — `false` unless the
   *  Safe mode switch was turned on. */
  safe_mode?: boolean;
}

export interface ProjectUpdateRequest {
  name?: string;
  /**
   * Credential card to pin (spec 082 §3.8). Sending an explicit `null` means
   * "follow the global default"; the field is applied whenever it is PRESENT,
   * null included, so it must never be dropped by an `|| undefined`. Any save
   * carrying it clears the project's `migration_note`.
   */
  card_id?: string | null;
  autonomy?: Autonomy;
  instructions?: string;
  agent_name?: string;
  project_goals_content?: string;
  user_directives_content?: string;
  notification_prefs?: NotificationPrefs;
  llm_fallback_models?: FallbackModelEntry[];
  budget_limit_usd?: number | null;
  budget_action?: 'pause' | 'stop';
  budget_currency?: string;
  budget_period?: 'daily' | 'weekly' | 'monthly' | 'total';
  budget_anchor_ts?: string | null;
  /** P3-F: total-mode spend-window reset. Replaces the legacy budget_spent_usd
   *  reset sentinel — sets budget_anchor_ts = now (server-side). */
  reset_budget_anchor?: boolean;
  /** Sub-agent slugs hidden from the management agent for this project. */
  disabled_sub_agents?: string[];
  /** Optional project-specific instructions for management-agent delegation. */
  sub_agent_deployment_instructions?: string;
  /** Connector ids enabled for this project (rides the existing
   *  project-update flow — per-project enablement is NOT a connector route). */
  enabled_connectors?: string[];
  /** TOFU network grants (Plan 2) — see Project.approved_domains. */
  approved_domains?: string[];
  /** TOFU pending requests (Plan 2) — see Project.pending_domain_requests.
   *  Dismissals persist through this same PUT. */
  pending_domain_requests?: PendingDomainRequest[];
  /** Workbench privacy toggle — see Project.workbench_exclude_global. */
  workbench_exclude_global?: boolean;
  /** Spec 117 — see Project.safe_mode. Takes effect at the next shell command. */
  safe_mode?: boolean;
  /** Spec 117 — see Project.unsandboxed_executables (replace-list). */
  unsandboxed_executables?: string[];
  /** Keyless onboarding — see Project.default_pinned_target. Omitted =
   *  untouched; null = clear (Orbital). */
  default_pinned_target?: string | null;
}

/** PUT /projects response field carrying the reset outcome (codes only). */
export interface BudgetResetOutcome {
  applied: boolean;
  code: 'not_total_mode' | null;
  budget_anchor_ts: string | null;
}

/** Cross-project read-scope mode for a scratch (Quick Tasks) session. */
export type SessionScopeMode = 'all' | 'selected' | 'off';

/**
 * Per-session cross-project READ scope record (Spec 012), carried by
 * GET/PUT /api/v2/agents/{project_id}/sessions/{session_id}/scope.
 *
 * Reads resolve against the in-scope project workspaces; writes always stay
 * in the scratch (Quick Tasks) workspace. Only the scratch project accepts
 * PUT (409 otherwise); PUT returns the stored record. New scratch sessions
 * default to mode 'all'.
 */
export interface SessionScope {
  mode: SessionScopeMode;
  selected_project_ids: string[];
}

/** Connector catalog status (Spec 011). ``pending_verification`` entries are
 *  visible in the catalog but not connectable (e.g. Gmail while Google's
 *  restricted-scope verification is in flight). */
export type ConnectorStatus = 'available' | 'pending_verification';

/** The locked auth-spec enum (Spec 011 §0.5). The launch catalog only uses
 *  'oauth2'; 'none' covers unauthenticated custom Tier-0 servers. */
export type ConnectorAuthType = 'oauth2' | 'app_password' | 'local_native' | 'none';

/**
 * A connector card from GET /api/v2/connectors: the catalog manifest fields
 * flattened together with live connection status (Task B3 `_serialize`).
 *
 * NOTE: tokens are PROVIDER-scoped — connectors sharing an `auth_provider`
 * (e.g. every Google service) share one account token, so disconnecting any
 * of them disconnects the whole provider.
 */
export interface Connector {
  id: string;
  name: string;
  icon: string;
  auth_provider: string;
  auth_type: ConnectorAuthType;
  server_url: string | null;
  oauth_scopes: string[];
  tool_overrides: Record<string, 'read' | 'write'>;
  /** Drives the onboarding "connect your accounts" card. */
  featured: boolean;
  status: ConnectorStatus;
  connected: boolean;
  /** Account identity the provider token is bound to (null when disconnected). */
  account: string | null;
  /** Non-null when the connector is enabled somewhere but unusable (e.g. its
   *  MCP session failed) — dynamic backend text, rendered untranslated. */
  enabled_error: string | null;
  /** Which agents may use this connector. Always sent by daemons that know
   *  about sharing; absent from older ones, which means "all agents". */
  access?: ConnectorAccess;
}

/**
 * Who may use a connector. `agents` only counts when `mode` is 'selected'
 * ('selected' with no agents = nobody); under 'all' it keeps the last
 * selection so switching back can restore it.
 */
export interface ConnectorAccess {
  mode: 'all' | 'selected';
  agents: string[];
}

/** One row of GET /api/v2/connectors/agents (manager first). */
export interface ConnectorAgent {
  id: string;
  name: string;
  kind: 'manager' | 'worker';
  /** null = no setup check has run yet (not the same as false). */
  installed: boolean | null;
  /** false = the agent's transport can never mount a connector. */
  supported: boolean;
  /** Machine-readable code when unsupported (e.g. 'no_mcp_mount'). */
  reason: string | null;
}

export interface ConnectorAgentsResponse {
  agents: ConnectorAgent[];
}

/** One connector an agent holds itself (its own MCP server), read-only. */
export interface AgentHeldConnector {
  /** Display name (account / plugin prefixes stripped). */
  name: string;
  /** What the agent itself calls it. */
  raw_name: string;
  /** The agent's own word: 'connected' | 'pending' | 'needs-auth' | 'failed' | 'idle' … */
  status: string;
}

/** One row of GET /api/v2/connectors/agent-held. */
export interface AgentHeldConnectors {
  id: string;
  name: string;
  connectors: AgentHeldConnector[];
  last_seen: string | null;
}

export interface AgentHeldConnectorsResponse {
  agents: AgentHeldConnectors[];
}

/** Response shape of GET /api/v2/connectors. */
export interface ConnectorListResponse {
  connectors: Connector[];
}

/** Where a global skill row was found (GET /api/v2/skills). */
export type GlobalSkillSource = 'global' | 'claude' | 'codex' | 'agents';

export interface GlobalSkill {
  name: string;
  description: string;
  source: GlobalSkillSource;
  /** Absolute path of the skill's SKILL.md. */
  path: string;
  dir_name: string;
  /** Only Orbital's own (source 'global') skills can be deleted. */
  editable: boolean;
  /** `<source>:<lowercased name>`; what the on/off switch takes (contract v3). */
  id?: string;
  /** Off = not offered to any agent. Absent from older daemons = on. */
  enabled?: boolean;
  /** Id of an enabled same-name skill that wins over this one, else null. */
  hidden_by?: string | null;  /** Requested from the skills builder (REQUESTS.txt): the home folders
   *  that also link this same folder (e.g. ['claude'] for a ~/.claude entry
   *  that symlinks into ~/.agents). Optional; absent = none known. */
  linked_from?: GlobalSkillSource[];
}

export interface GlobalSkillGroup {
  source: GlobalSkillSource;
  /** The folder this group lists. */
  path: string;
  editable: boolean;
  exists: boolean;
  skills: GlobalSkill[];
}

/** Response shape of GET /api/v2/skills: always four groups, in precedence
 *  order (v3: global, agents, claude, codex). */
export interface GlobalSkillsResponse {
  groups: GlobalSkillGroup[];
}

export interface ToolCallFunction {
  name: string;
  arguments: string;
}

export interface ToolCall {
  id: string;
  type: 'function';
  function: ToolCallFunction;
}

export interface ChatMessage {
  role: 'user' | 'assistant' | 'tool' | 'agent' | 'system';
  content: string | null;
  source: string;
  timestamp: string;
  target?: string;
  tool_calls?: ToolCall[];
  tool_call_id?: string;
  reasoning_content?: string;
  _status?: string;
  _compaction?: boolean;
  _meta?: Record<string, unknown>;
  _activity_descriptions?: Record<string, string>;
  /**
   * Spec 112 A6: "memory_record" on every row the daemon's end-of-run memory
   * record turn produced (the [MEMORY] ask, the model's edits, its closing
   * text; a pinned worker's reminder, dispatch marker, run summary and
   * completion). Never a bubble: chatTransform renders the edits as a
   * collapsed activity capsule and drops the rest.
   * "memory_tidy" (spec 124 §3.7 follow-up) on the one daemon system row a
   * memory tidy pass leaves in the session that triggered it; rendered as a
   * collapsed capsule of the files it changed.
   * "own_agent" (spec 241) on the marker of an agent a worker started itself;
   * a dispatch card like any other.
   */
  _kind?: string;
  /**
   * Format-1 user-facing chat session identity. Stable within a chat thread;
   * rotates when ``/new-session`` is invoked. Treated as an opaque equality
   * key in chatTransform.ts (used only to draw session-boundary separators).
   * See TASK/ACTIVE-session-and-queue-model.md and the F7 audit for the
   * F1/F2 split.
   */
  session_id?: string;
  /**
   * Format-2 JSONL filename stem (debug-only). Optional because old
   * pre-canonical-rename messages do not have it; new messages may include
   * it. The frontend does not key UI off this field — it exists for
   * debugging and forward-compat.
   */
  session_uuid?: string;
  chunk_type?: string;
  /**
   * Set on synthetic rows the /chat endpoint injects after a sub-agent
   * dispatch marker (source === "sub_agent"). Carry the sub-agent's run
   * summary read from its own transcript so the management chat renders a
   * distinct `sub_agent_run` block. See agents_v2._interleave_sub_agent_summaries.
   */
  sub_agent_handle?: string;
  /** Per-tool rows synthesized from the sub-agent transcript, in
   *  chronological order. Transcripts written before spec 100 give name +
   *  duration only; newer ones add the call's id, arguments and result. */
  sub_agent_tool_rows?: SubAgentToolRow[];
  sub_agent_duration?: number;
  /** Spec 100: the turn's non-empty thinking, each block placed after
   *  `after_tool` tool rows. Absent when the turn had none. */
  sub_agent_thinking?: Array<{ content: string; after_tool: number }>;
  /** Spec 100: the dispatch is still running; the rows are the run so far. */
  sub_agent_in_flight?: boolean;
  /**
   * Spec 104: the turn in transcript order — the worker's intermediate
   * messages, its tool rows (the same rows as `sub_agent_tool_rows`) and its
   * thinking, as the live view showed them. When present and non-empty the
   * transform renders it instead of the capsule + final-bubble shape; absent
   * (an older daemon) it falls back to that shape.
   */
  sub_agent_stream?: SubAgentStreamRow[];
}

/** One row of a sub-agent turn's ordered stream (spec 104). */
export type SubAgentStreamRow =
  | ({ kind: 'tool' } & SubAgentToolRow)
  | { kind: 'message'; content: string; timestamp: string }
  | { kind: 'thinking'; content: string; timestamp: string };

/** One tool row of a sub-agent turn (agents_v2._interleave_sub_agent_summaries). */
export interface SubAgentToolRow {
  /** Spec 104: set by daemons that also emit the stream (the row is shared). */
  kind?: 'tool';
  name: string;
  timestamp: string;
  duration_seconds: number;
  tool_call_id?: string;
  arguments?: Record<string, unknown>;
  /** The part of the result the capsule shows (500 chars / 12 lines). */
  result_preview?: string;
  /** Present when result_preview was cut: the full result's size. */
  result_total_chars?: number;
  result_total_lines?: number;
  is_error?: boolean;
}

// `queued` (spec 081) is a session that exists only as a queued first message:
// another session holds the project's single slot, so nothing has been written
// to disk yet. It is distinct from `waiting` (an idle-poll with sub-agents
// still working) — a queued session has never run.
export type AgentRunStatus = 'running' | 'waiting' | 'queued' | 'idle' | 'error' | 'new_session' | 'pending_approval';

// Per-session record of the most recent terminal event. Returned by
// GET /api/v2/projects/{pid}/sessions on each session entry. Lets the UI
// render a persistent indicator (e.g., warning glyph for type='error')
// across WS reconnects and page reloads. Cleared by the backend when the
// session transitions out of the terminal state via a fresh /inject.
// See TASK/TASK-state-model-alignment-fixes.md §2.4.
export interface LastTerminalEvent {
  type: 'error' | 'stopped' | 'new_session';
  timestamp: string;
  details: string | null;
}

/** Spec 228: where the user stopped in a session's unread reply. */
export interface SessionReading {
  /** The newest reply when the user left. */
  reply_at: string;
  /** The reply they stopped in. */
  stop_at: string;
  /** The paragraph of it at the top of their view (a direct child of the
   *  message's markdown element). */
  block: number;
}

export interface SessionListEntry {
  session_id: string;
  status: AgentRunStatus;
  session_uuid: string | null;
  /** Spec 180: Orbital chose the project (Workbench 自动); see WorkbenchFeedRow. */
  routed_by?: 'model' | 'fallback' | null;
  /**
   * Session worktree (2026-12-03): the git worktree this session works in,
   * fixed at its first message. Absent for a session in the project folder.
   * `branch` is null for a detached checkout.
   */
  worktree?: SessionWorktree;
  /** Supervisor mode is on: the session's agent hands the work to workers.
   *  Absent = off. */
  supervisor?: boolean;
  /**
   * The `last_reply_at` the user has checked in this session, from the
   * daemon's checked store (spec 154 §5.1: shared by every device). null =
   * nothing checked; absent on an older daemon (the client then falls back to
   * its own optimistic marks).
   */
  checked_reply_at?: string | null;
  /**
   * #207: the user marked this session unread; it counts as unread until it
   * is checked again (read to its end, answered, or ✓). Absent on an older
   * daemon = not marked.
   */
  marked_unread?: boolean;
  /** Spec 228: set while the user has opened the unread reply and not
   *  reached its end. null = never left halfway; absent on an older daemon. */
  reading?: SessionReading | null;
  /** Spec 228: the first reply after the user's last message (null when the
   *  user spoke last); absent on an older daemon. */
  first_reply_at?: string | null;
  /** Ids of the asks this session opened, oldest first (spec 154 §5.3);
   * absent when it opened none. */
  ask_ids?: string[];
  /**
   * Human-readable display label for the session. Auto-derived from the first
   * user message (truncated, word-boundary-aware) and user-editable via the
   * inline rename. null for legacy/headless sessions with no derivable name —
   * the UI falls back to the session_id. Display-only: never an identifier.
   */
  name?: string | null;
  last_terminal_event: LastTerminalEvent | null;
  /** ISO timestamp of the last activity in this session, or null. Added in Phase 1B. */
  last_activity_at?: string | null;
  /**
   * ISO timestamp (daemon clock) of the user's last message in this session,
   * or null (spec 108). Absent on an older daemon → the row is never unread.
   */
  last_user_at?: string | null;
  /**
   * ISO timestamp (daemon clock) of the last row that answers the user: the
   * agent's final text, a worker's terminal marker or question, a queue
   * signal, or an LLM error (spec 108). null when nothing has answered the
   * user yet (a dispatch ack is not a reply). Absent on an older daemon.
   */
  last_reply_at?: string | null;
  /**
   * Pinned to the top of the session sidebar (spec 067). Persisted on the
   * session_start meta record alongside `name`. Absent on pre-067 logs, which
   * read as false — ordering only, never an identifier.
   */
  pinned?: boolean;
  /**
   * Slug of the sub-agent this chat session is pinned to (spec 074) — the
   * composer's sticky "Talking to" selection — or null/absent when the
   * session talks to the management agent. Same session_start meta record as
   * `pinned`; absent on pre-074 logs, which read as unpinned.
   */
  pinned_target?: string | null;
  /**
   * A worker (sub-agent) has an open turn in this session (spec 102). Set by
   * the sessions route from the live adapter slate, never persisted. `status`
   * keeps its manager-only meaning and stays `idle` for the whole pinned run;
   * this is the additive signal the row glyph lights on. Missing ⇒ false
   * (an older daemon — dev Vite often proxies the packaged backend).
   */
  worker_running?: boolean;
  /**
   * Origin of the session, persisted in the session_start meta and emitted by
   * the list API (agent_manager.list_sessions). 'chat' is the default for
   * manually started sessions; 'queue' marks dispatcher-minted sessions and
   * drives the queue kind-chip in SessionListItem; 'cold_start' marks the
   * onboarding session; 'memory' is the project's Memory session (spec 124
   * §3.7: the tidy pass's own session, one per project, named "Memory").
   * Trigger-fired sessions are NOT distinguished here (they arrive as
   * 'chat') — the UI detects them from the '[Triggered by …' name prefix
   * instead (lib/sessionLabel.ts).
   */
  origin?: 'chat' | 'queue' | 'cold_start' | 'imported' | 'memory';
  /**
   * Session import: a native Claude Code / Codex conversation found for this
   * workspace. `materialized: false` = a virtual entry the daemon converts to
   * an Orbital session on the first GET /chat (or inject) for its id. Absent
   * on ordinary sessions and on an older daemon.
   */
  imported?: SessionImportInfo;
  /**
   * Automation kind (spec 066 4b): 'schedule' / 'file_watch' when a trigger
   * fired this session, else null. Stamped on the session_start meta from the
   * trigger header, so it survives a rename (the name prefix does not). Absent
   * from older backends — the sidebar then falls back to the name prefix.
   */
  trigger_type?: 'schedule' | 'file_watch' | null;
  /**
   * Spec 222 §9a: what this session waits on the user for — a permission or
   * a question form from any agent, or an open ASKS.md ask. null = nothing;
   * absent on an older daemon (the row then reads `status` alone).
   */
  needs_you?: SessionNeedsYou | null;
  /** Spec 222 §9a: the worker's latest to-do list, only while working. */
  plan?: SessionPlan | null;
  /** Spec 222 §9a: when the running turn started (ISO), only while working. */
  turn_started_at?: string | null;
  /** Spec 222 §9a: the last turn failed or hit a usage limit; null otherwise. */
  last_turn?: SessionLastTurn | null;
  /** Spec 226: this session carries a request between me and this person. */
  person_request?: import('./people/types').PersonRequestMark | null;
}

/** Spec 222 §9a: one "needs you" fact per session. `text` is one line. */
export interface SessionNeedsYou {
  kind: 'approval' | 'question' | 'ask';
  text: string;
  /** 'manager' or the agent handle that asks. */
  source: string;
}

export interface SessionPlanEntry {
  content: string;
  status: 'pending' | 'in_progress' | 'completed';
}

/** Spec 222 §9a: a worker's to-do progress (at most 20 entries). */
export interface SessionPlan {
  done: number;
  total: number;
  current: string | null;
  entries: SessionPlanEntry[];
}

/** Spec 222 §9a: how the last turn ended, when it did not end well. */
export interface SessionLastTurn {
  kind: 'failed' | 'limited';
  resets_at: string | null;
}

export interface SessionImportInfo {
  /** Sub-agent slug the conversation came from ('claude-code' | 'codex'). */
  agent: string;
  native_id: string;
  materialized: boolean;
  size_bytes: number;
}

/** The two GET /api/v2/settings fields the first-run gate reads. `setup` is
 *  absent on an older daemon (read as "not skipped"). */
export interface SetupGateSettings {
  llm: { api_key_set: boolean };
  setup?: { api_key_skipped?: boolean };
}

export interface AgentStatusEvent {
  type: 'agent.status';
  project_id: string;
  status: AgentRunStatus;
  source?: string;
  reason?: string;
  /** Stable classifier code for status="error" (missing_api_key,
   * invalid_api_key, model_not_found, provider_unreachable, provider_error)
   * — contract with agent_os/daemon_v2/provider_errors.py. */
  error_code?: string;
  /** Session the event belongs to (stamped by the daemon's _broadcast). */
  session_id?: string;
  trigger_source?: string;
}

export interface StreamDeltaEvent {
  type: 'chat.stream_delta';
  project_id: string;
  session_id?: string;
  text: string;
  /**
   * Model reasoning for this delta. During the model's <think> phase this is
   * non-empty while `text` is empty (reasoning-only phase). Once visible answer
   * text begins, `text` is non-empty. Optional for backward compatibility with
   * older relay payloads.
   */
  reasoning_content?: string;
  source: string;
  is_final: boolean;
  seq?: number;
  /** Spec 100: a sub-agent's thinking (reasoning only, `source` = its
   * handle). Never part of the manager's streamed turn. */
  worker?: boolean;
  /** Spec 195 (contract §2): the worker turn's dispatch and who started it.
   *  Absent on a worker's own turn (spec 129) and from older daemons. */
  dispatch_id?: string;
  initiator?: string;
}

export type ActivityCategory =
  | 'file_read'
  | 'file_write'
  | 'file_edit'
  | 'file_search'
  | 'content_search'
  | 'command_exec'
  | 'web_search'
  | 'web_fetch'
  | 'request_access'
  | 'agent_message'
  | 'tool_use'
  | 'tool_result'
  | 'agent_output'
  | 'network_blocked'
  | 'browser_automation'
  | 'credential_request';

export interface ActivityEvent {
  type: 'agent.activity';
  project_id: string;
  session_id?: string;
  id: string;
  category: ActivityCategory;
  description: string;
  tool_name: string;
  /** Parsed tool arguments (newer daemons) — lets the frontend render a
   * localized description instead of the English `description`. */
  arguments?: Record<string, unknown>;
  /** The tool call this event belongs to (newer daemons), on both the
   * tool-use and the tool_result event — pairs a result with its row. */
  tool_call_id?: string;
  /** tool_result only (newer daemons): the part of the result the capsule
   * shows (500 chars / 12 lines at most). */
  result_preview?: string;
  /** tool_result only, present when result_preview was cut: the full
   * result's size (chars in UTF-16 units) for the truncation footer. */
  result_total_chars?: number;
  result_total_lines?: number;
  /** Spec 100: set on a sub-agent's live tool call / result (`source` = its
   * handle). These ride `category: 'agent_output'`, which older frontends
   * drop on arrival. */
  worker_event?: 'tool_call' | 'tool_result';
  is_error?: boolean;
  /** Spec 195 (contract §2): with `worker_event`, the dispatch it belongs to. */
  dispatch_id?: string;
  initiator?: string;
  source: string;
  timestamp: string;
}

export interface StatusSummaryEvent {
  type: 'agent.status_summary';
  project_id: string;
  summary: string;
  timestamp: string;
}

export interface ApprovalRequestEvent {
  type: 'approval.request';
  project_id: string;
  session_id?: string;
  what: string;
  tool_name: string;
  tool_call_id: string;
  tool_args: Record<string, unknown>;
  recent_activity: ChatMessage[];
  reasoning?: string;
  /** Spec 117 D4: `"unsandboxed_run"` when the sandbox blocked a shell
   *  command and the agent may run it outside; `command` is the exact
   *  command, `reason` the detected denial. Absent on ordinary approvals. */
  kind?: string;
  command?: string;
  /** `unsandboxed_run` only: the program "Always allow" would allowlist, or
   *  `""` when it cannot be allowlisted. Absent from older daemons. */
  executable?: string;
  reason?: string;
  /** The asking agent's handle on a worker's approval (absent: Orbital's). */
  source?: string;
}

export interface ApprovalResolvedEvent {
  type: 'approval.resolved';
  project_id: string;
  session_id?: string;
  tool_call_id: string;
  resolution: 'approved' | 'denied';
  auto_denied?: boolean;
}

export interface SubAgentMessageEvent {
  type: 'chat.sub_agent_message';
  project_id: string;
  session_id?: string;
  content: string;
  source: string;
  timestamp: string;
  /** Spec 195 (contract §2). */
  dispatch_id?: string;
  initiator?: string;
}

/**
 * Sub-agent lifecycle broadcasts (Piece 3 Part D). `sub_agent.stopped`
 * carries the honest record of tracked background work the user stop
 * terminated.
 */
export interface SubAgentLifecycleEvent {
  type:
    | 'sub_agent.started'
    | 'sub_agent.completed'
    // Spec 129: a turn the worker started on its own ended.
    | 'sub_agent.continued'
    | 'sub_agent.error'
    | 'sub_agent.failed'
    | 'sub_agent.stopped'
    | 'sub_agent.turn_interrupted'
    // Every dispatch to a worker, warm or freshly spawned (spec 095).
    | 'sub_agent.dispatched';
  project_id: string;
  session_id?: string | null;
  handle: string;
  initiator?: string;
  /** Spec 195: `sub_agent.dispatched` — the dispatch, and the first 100
   *  characters of its brief (the card's title; absent from older daemons). */
  dispatch_id?: string;
  preview?: string;
  /** Batch 1214: `sub_agent.dispatched` of an Orbital worker — its model;
   *  spec 241: of an agent Claude Code started — its type and model. */
  model?: string;
  /** Spec 241: `sub_agent.dispatched` of a card — the whole brief. */
  prompt?: string;
  summary?: string;
  error?: string;
  reason?: string;
  background_terminated?: string[];
}

/** Spec 195 (contract §4): a queued pinned message was dropped before it went out. */
export interface SubAgentQueueDroppedEvent {
  type: 'sub_agent.queue_dropped';
  project_id: string;
  session_id?: string | null;
  handle: string;
  dispatch_id?: string;
  why?: string;
}

/** Spec 099 — one subscription rate-limit window. `used_pct` is 0..100;
 *  `resets_at` is ISO-8601, null when the source did not say. */
export type QuotaWindowKind = 'five_hour' | 'weekly' | 'weekly_opus' | 'weekly_sonnet';

export interface QuotaWindow {
  kind: QuotaWindowKind;
  used_pct: number;
  resets_at: string | null;
}

/** Spec 099 — the account-wide subscription quota for claude-code / codex,
 *  as the daemon last observed it (`observed_at`). */
export interface QuotaSnapshot {
  agent: string;
  observed_at: string;
  plan: string | null;
  limited: boolean;
  windows: QuotaWindow[];
  /** Spec 197: when the limit lifts (ISO-8601 UTC), null when unknown.
   *  Absent on an older daemon. Void once passed. */
  resets_at?: string | null;
}

/** One entry of GET /api/v2/agents/available. Everything past slug/name is
 *  optional: an older backend (dev Vite proxying the packaged app) may omit
 *  fields, and a missing `quota` means "no usage info", never "fine". */
export interface AgentAvailability {
  slug: string;
  name: string;
  /** The manifest's `beta`: a partly verified integration, tagged "Beta"
   *  where agents are chosen. Absent on an older daemon. */
  beta?: boolean;
  installed?: boolean;
  ready?: boolean;
  missing_credentials?: string[];
  quota?: QuotaSnapshot;
  /** Spec 116 D4: the installed CLI is older than the version Orbital can
   *  drive (`min_version`). Checked BEFORE the generic not-ready branch so
   *  the row says "update", never "login". `version` is the detected one. */
  version?: string | null;
  update_needed?: boolean;
  min_version?: string | null;
  /** Why it is not ready, when not: `{reason, detail}` (utils/agentIssue).
   *  Absent on an older daemon, which then reads "needs login". */
  not_ready?: { reason: string; detail?: string | null } | null;
  /** Spec 212: Claude Code / Codex only, `home` (the normal login) first.
   *  Absent on an older daemon and for agents without accounts; one element
   *  on an install that never added one. `quota` above stays the default
   *  account's snapshot (old clients); a client with `accounts` reads each
   *  account's own. */
  accounts?: AvailableAccount[];
  /** Whether it got the tool that hands work to other agents, as its last
   *  start at the top of a conversation showed. Absent = not known yet. */
  can_dispatch?: boolean;
}

/** Spec 212 — one account of an agent in GET /api/v2/agents/available.
 *  `signed_in`: the account can run at all. `avoided`: signed in but limited
 *  with a known reset, so Orbital's own picks skip it; a user pick never does.
 *  `label` is the display name (null when the vendor gave none); `email` is
 *  requested in the contract-changes file (absent = not sent). */
export interface AvailableAccount {
  id: string;
  label: string | null;
  email?: string | null;
  is_default: boolean;
  /** Null: not probed yet (no fact either way). */
  signed_in: boolean | null;
  avoided: boolean;
  quota?: QuotaSnapshot | null;
}

/** Spec 212 — one account row of GET /api/v2/settings/sub-agents. */
export interface SettingsAccount {
  id: string;
  label: string | null;
  email: string | null;
  plan: string | null;
  /** Null: not probed yet (no fact either way). */
  signed_in: boolean | null;
  unverified: boolean;
  auth_expired: boolean;
  is_default: boolean;
}

/** Spec 099 — the daemon's quota store changed (null = cleared). Global:
 *  sent to every client, never tied to a project or a chat. */
export interface QuotaUpdatedEvent {
  type: 'agent.quota_updated';
  agent: string;
  snapshot: QuotaSnapshot | null;
  /** Spec 212: whose snapshot; absent = `home` (the normal login). */
  account?: string;
}

/** Spec 212 — an account was added, signed in again, removed or made the
 *  default. Clients refetch the agent list, Settings and session params. */
export interface AccountsUpdatedEvent {
  type: 'agent.accounts_updated';
  agent: string;
}

/** Sub-agent status as reported by GET /agents/{id}/sub-agents/status.
 * 'background-running' = turn done but tracked background work is alive
 * (SDK claude-code only; other transports report two-state). */
export type SubAgentRunStatus = 'running' | 'background-running' | 'idle';

/** The daemon pushes a worker's status whenever it changes (one event per
 *  worker and change). `stopped` = the worker left the session. A newer
 *  daemon may send a value this build does not know; the chip renders it
 *  as idle. */
export interface SubAgentStatusEvent {
  type: 'sub_agent.status';
  project_id: string;
  session_id?: string | null;
  handle: string;
  display_name?: string;
  status: SubAgentRunStatus | 'stopped';
  /** The open turn waits on the user's approval (rides with `running`). */
  awaiting_approval?: boolean;
  background_commands?: string[];
  /** Spec 241: how many of `background_commands` no running card shows. */
  background_uncarded?: number;
  /** The worker's own permission mode as it reports it (2026-12-09). */
  permission_mode?: string | null;
}

/**
 * One entry in a sub-agent transcript, returned by
 * GET /api/v2/agents/{project_id}/sub-agents/{handle}/transcript (spec 009
 * §0.5, Task 4's contract). Read-only playback for the drill-in view.
 */
export interface SubAgentTranscriptEntry {
  source: string;
  content: string;
  timestamp: string;
  chunk_type: string;
}

export interface SubAgentTranscriptResult {
  handle: string;
  display_name: string;
  kind: 'worker' | 'cli';
  resumable: boolean;
  entries: SubAgentTranscriptEntry[];
  /**
   * The worker's own F2 session stem (spec 009 §0.5 Task D, issues 2+3):
   * lets the drill-in render the worker's chat history chat-shaped instead
   * of the flat transcript entries. Live via the fanout registry mid-batch,
   * disk fallback afterward; null for CLI handles and older fanouts that
   * predate the field.
   */
  session_uuid?: string | null;
}

/** Fanout task status vocabulary (spec 009 §0.5), reported per worker handle
 *  via `fanout.task_update`. */
export type FanoutTaskStatus = 'running' | 'completed' | 'error' | 'stalled' | 'interrupted';

/** One dispatched task, as carried by `fanout.started`. `session_uuid` is the
 *  worker's own F2 session stem (spec 009 §0.5 Task D) — null for CLI handles
 *  or older daemons that predate the field. */
export interface FanoutTaskDescriptor {
  handle: string;
  label: string;
  session_uuid?: string | null;
  /** Spec 134 Part B: set when the row is a background job (the card then
   *  shows the command, its state and a Cancel button instead of a
   *  drill-in). `handle` is the job id and `label` its command. */
  job?: JobRef;
}

/** A background job a card row points at (spec 134 Part B). */
export interface JobRef {
  project_id: string;
  job_id: string;
  agent?: string | null;
  /** Wall-clock ms the job ended, when known from history. */
  ended_at_ms?: number | null;
}

export interface FanoutStartedEvent {
  type: 'fanout.started';
  project_id: string;
  session_id?: string;
  fanout_id: string;
  tasks: FanoutTaskDescriptor[];
  /** 'jobs' for a background job group (spec 134 Part B). */
  kind?: 'jobs';
}

export interface FanoutTaskUpdateEvent {
  type: 'fanout.task_update';
  project_id: string;
  session_id?: string;
  fanout_id: string;
  handle: string;
  status: FanoutTaskStatus;
  /**
   * Wall-clock ms the task hit a terminal status, stamped server-side
   * (round 2, issue 1: per-task countdown). Absent on older daemons — the
   * frontend falls back to its own arrival-time stamp when the status is
   * terminal and this is missing.
   */
  completed_at_ms?: number;
}

/** One task's terminal snapshot as carried by `fanout.completed` (round 2:
 *  the event previously carried no per-task detail at all — every field here
 *  is additive on top of the pre-round-2 `{type, project_id, session_id,
 *  fanout_id}` shape). */
export interface FanoutCompletedTaskEntry {
  handle: string;
  label: string;
  status: FanoutTaskStatus;
  transcript_path?: string | null;
  completed_at_ms?: number;
  session_uuid?: string | null;
}

export interface FanoutCompletedEvent {
  type: 'fanout.completed';
  project_id: string;
  session_id?: string;
  fanout_id: string;
  tasks: FanoutCompletedTaskEntry[];
}

export interface UserMessageEvent {
  type: 'chat.user_message';
  project_id: string;
  session_id?: string;
  content: string;
  nonce: string;
  timestamp: string;
  /** Spec 230: a retry. Its row is stored, not drawn. */
  retry?: boolean;
}

/** Spec 230: the session was cut before its user message stamped `at`. */
export interface ChatRewoundEvent {
  type: 'chat.rewound';
  project_id: string;
  session_id?: string;
  at: string;
}

export interface AgentNotifyEvent {
  type: 'agent.notify';
  project_id: string;
  session_id?: string;
  title: string;
  body: string;
  urgency: 'high' | 'normal' | 'low';
  timestamp: string;
}

/**
 * Pending-input queue (spec 006): a message queued in a running session's own
 * queue started dispatching or was cancelled. Spec 155 removed the
 * cross-session `chat.pending_enqueued` (no session waits for another).
 */
export interface PendingDispatchedEvent {
  type: 'chat.pending_dispatched';
  project_id: string;
  /** The session whose queued message just started dispatching. */
  session_id: string;
  /** The dispatched batch's nonce (clears that nonce's waiting affordance).
   *  Nullable to mirror the backend (a pending entry may carry no nonce). */
  nonce: string | null;
}

export interface PendingCancelledEvent {
  type: 'chat.pending_cancelled';
  project_id: string;
  /** The session whose queued message was cancelled. */
  session_id: string;
  /** The cancelled entry's nonce (removes its optimistic bubble + map entry).
   *  Nullable to mirror the backend cancel-by-session path. */
  nonce: string | null;
  /** A message waiting behind an outside agent was removed (2026-11-24). */
  dispatch_id?: string | null;
}

// Direct installer links for the daemon's platform (null where Orbital ships
// no installer, or from an older daemon). The UI language picks one.
export interface UpdateInstallerLinks {
  global: string;
  china: string;
}

// Daemon-global update announce (agent_os/update_check.py) — once per newer
// released version; the UpdatePill renders it.
export interface UpdateAvailableEvent {
  type: 'update.available';
  version: string;
  url: string;
  installer?: UpdateInstallerLinks | null;
}

// Daemon-global sub-agent install job events (agent_os/agents/installer.py),
// broadcast while a POST /settings/sub-agents/{slug}/install job runs. The
// sub-agent settings card is the consumer; `line` is raw installer output
// (npm), so it is displayed verbatim and never translated.
export interface SubAgentInstallProgressEvent {
  type: 'sub_agent_install_progress';
  slug: string;
  job_id: string;
  line: string;
}

export interface SubAgentInstallDoneEvent {
  type: 'sub_agent_install_done';
  slug: string;
  job_id: string;
  version: string;
}

export interface SubAgentInstallFailedEvent {
  type: 'sub_agent_install_failed';
  slug: string;
  job_id: string;
  error: string;
}

// Daemon-global CLI login job events (agent_os/api/routes/settings.py), broadcast
// while a POST /settings/sub-agents/{slug}/login job runs. `line` is the CLI's own
// output with terminal escapes already stripped daemon-side (the claude login URL
// arrives wrapped in an OSC-8 hyperlink) — dynamic text, displayed verbatim and
// never translated.
export interface LoginProgressEvent {
  type: 'login.progress';
  slug: string;
  job_id: string;
  /** Spec 212: the account the job signs in; absent = `home`. */
  account_id?: string;
  line: string;
  /** Spec 116 D2: the Update job reuses the login event names; `kind`
   *  tells them apart. Absent on daemons before the update route = login. */
  kind?: 'login' | 'update';
}

// The CLI exited 0. `verified` is the post-run re-check of the manifest's
// credential check_command: false means the CLI claimed success but the auth
// probe still reports unconfigured ("signed in, but couldn't confirm") — NOT a
// failure, since a slow keychain write looks identical. Optional because older
// daemons emit this event without the field.
export interface LoginCompleteEvent {
  type: 'login.complete';
  slug: string;
  job_id: string;
  return_code: number;
  verified?: boolean;
  /** Spec 212: the account the job signed in (absent = `home`), and its row. */
  account_id?: string;
  account?: SettingsAccount;
  kind?: 'login' | 'update';
}

// The CLI exited non-zero, could not be spawned, or went idle past the timeout.
// Only one of `return_code` / `error` is present depending on which; `timed_out`
// is sent only on the idle-timeout path.
export interface LoginFailedEvent {
  type: 'login.failed';
  slug: string;
  job_id: string;
  /** Spec 212: absent = `home`. */
  account_id?: string;
  return_code?: number;
  error?: string;
  timed_out?: boolean;
  kind?: 'login' | 'update';
}

// Spec 193: the login CLI printed its manifest-declared prompt and now waits
// on stdin for a pasted value (agy's authorization code). The card shows one
// field; POST .../login-jobs/{job_id}/input writes it to the CLI.
export interface LoginInputNeededEvent {
  type: 'login.input_needed';
  slug: string;
  job_id: string;
  kind?: 'login' | 'update';
}

// Spec 136: a background sub-agent sweep (reason "status") or a late live
// model list (reason "models") changed what Settings shows. Daemon-global;
// open Settings screens refetch. Settings reads serve the previous sweep at
// once, so this is how they catch up.
export interface SubAgentsUpdatedEvent {
  type: 'sub_agents.updated';
  reason?: 'status' | 'models';
}

// The update card's rows changed (spec 232): read them again.
export interface AgentUpdatesChangedEvent {
  type: 'agent_updates.changed';
}

export interface TriggerCreatedEvent {
  type: 'trigger.created';
  project_id: string;
  trigger: Trigger;
}

export interface TriggerDeletedEvent {
  type: 'trigger.deleted';
  project_id: string;
  trigger_id: string;
}

/**
 * An existing trigger changed — enabled/disabled, or any field edited.
 * Distinct from created/deleted, which mean the record appeared or went away.
 * Before this event existed the toggle route announced a disable as
 * `trigger.deleted`, so a disabled automation vanished from every live list
 * until the next refetch.
 */
export interface TriggerUpdatedEvent {
  type: 'trigger.updated';
  project_id: string;
  trigger: Trigger;
}

export interface TriggerFiredEvent {
  type: 'trigger.fired';
  project_id: string;
  trigger_id: string;
  trigger_name: string;
  timestamp: string;
}

export interface TriggerSkippedEvent {
  type: 'trigger.skipped';
  project_id: string;
  trigger_id: string;
  trigger_name: string;
  reason: string;
  timestamp: string;
}

export interface StateRefreshLifecycleEvent {
  type: 'state_refresh.lifecycle';
  project_id: string;
  session_id?: string;
  status: 'in_progress' | 'done' | 'failed' | 'skipped';
  trigger: 'turn_count' | 'agent_decided' | 'agent_decided_coalesced' | 'token_pressure';
  timestamp: string;
}

export interface WorkspaceClaudemdWarningEvent {
  type: 'workspace_claudemd_warning';
  project_id: string;
  claudemd_path: string;
  content_hash: string;
  matched_token: string;
}

export interface QueueItemAddedEvent {
  type: 'queue.item_added';
  project_id: string;
  item_id: string;
}

export interface QueueItemEditedEvent {
  type: 'queue.item_edited';
  project_id: string;
  item_id: string;
}

export interface QueueItemRemovedEvent {
  type: 'queue.item_removed';
  project_id: string;
  item_id: string;
}

export interface QueueItemAdvancedEvent {
  type: 'queue.item_advanced';
  project_id: string;
  item_id: string;
  outcome: 'completed' | 'blocked' | 'interrupted';
}

export interface QueueStateChangedEvent {
  type: 'queue.state_changed';
  project_id: string;
  state: QueueRunState;
  /**
   * Why the queue is paused, when state === 'paused'. A CODE, never a display
   * string: 'user' for a manual/timed user pause, 'budget' for an enforcement
   * trip. null/absent when not paused. Carried so the UI can render a budget-
   * specific banner without re-reading config. Mirrors QueueState.pause_reason.
   */
  pause_reason?: 'user' | 'budget' | null;
}

export interface QueueReorderedEvent {
  type: 'queue.reordered';
  project_id: string;
}

/** One entry in a blocked-count snapshot: which project+session is blocked. */
export interface BlockedSessionEntry {
  project_id: string;
  session_id: string;
}

/**
 * One entry in the budget-paused-projects list: which project's queue is paused
 * for budget enforcement. Codes only (no spend numbers — the corner/Budget
 * section read those from GET /cost). Surfaced by GET /api/v2/blocked so the
 * sidebar Blocked surface can reason-code budget pauses distinctly from
 * approval-pending entries.
 */
export interface BudgetPausedProjectEntry {
  project_id: string;
}

/**
 * Global WS event fired whenever any session enters or leaves `pending_approval`.
 * Not scoped to a project — broadcast to all subscribers.
 */
export interface BlockedCountChangedEvent {
  type: 'blocked-count-changed';
  blocked_count: number;
  blocked_sessions: BlockedSessionEntry[];
  /**
   * Projects whose queue is currently paused for budget. Optional/back-compat:
   * absent on older daemons. Codes only — the sidebar reason-codes the marker.
   */
  budget_paused_projects?: BudgetPausedProjectEntry[];
}

/**
 * Management spend crossed the debounce threshold (≥1s) for a project's
 * current window. Display-only nudge: the Budget surface re-fetches GET /cost
 * rather than trusting the inline numbers. Carries the window + the
 * management spend/limit (ISO currency code) so a header corner can render
 * without a fetch if it wants. Sub-agent spend is NOT included (never
 * enforced).
 */
export interface BudgetSpendUpdatedEvent {
  type: 'budget.spend_updated';
  /** OPTIONAL — the daemon does not always stamp it. `SpendBroadcaster.submit`
   *  builds the payload as type/window/spend/limit/currency; the project id is
   *  the WS *routing* key (`WSManager.broadcast(project_id, payload)`), not a
   *  payload field. Declaring it required was a contract the backend never
   *  honored, and a consumer that trusted it (`useCost`) silently dropped every
   *  event. Consumers must presence-guard it. */
  project_id?: string;
  window: 'daily' | 'weekly' | 'monthly' | 'total';
  spend: number;
  limit: number | null;
  currency: string;
}

/** Spec 146: open asks changed in a project. */
export interface WorkbenchChangedEvent {
  type: 'workbench.changed';
  project_id: string;
}

/** Task sources (`components/sources/types.ts` holds the payload shapes). */
export interface SourcesChangedEvent {
  type: 'sources.changed';
  source: import('./components/sources/types').SourceSummary;
}
export interface SourcesRemovedEvent {
  type: 'sources.removed';
  source_id: string;
}
export interface SourcesEntryEvent {
  type: 'sources.entry';
  source_id: string;
  entry: import('./components/sources/types').HistoryEntry;
}
export interface SourcesQrEvent {
  type: 'sources.qr';
  qr_id: string;
  state: import('./components/sources/types').QrState;
  label?: string | null;
}

/** A project was created, changed, reordered or deleted (global; no payload). */
export interface ProjectsChangedEvent {
  type: 'projects.changed';
}

/** Spec 210: a phone was paired or removed (global; no payload). */
export interface PairingChangedEvent {
  type: 'pairing.changed';
}

/** Spec 211/240: the state of any-network phone access changed (global). */
export interface PhoneAnywhereChangedEvent {
  type: 'phone.anywhere.changed';
  state: import('./phone/anywhere').AnywhereState;
}

/** Spec 226: a contact or a request changed (global; no payload). */
export interface PeopleChangedEvent {
  type: 'people.changed';
}

export type WebSocketEvent =
  | AgentStatusEvent
  | PeopleChangedEvent
  | WorkbenchChangedEvent
  | SourcesChangedEvent
  | SourcesRemovedEvent
  | SourcesEntryEvent
  | SourcesQrEvent
  | BudgetSpendUpdatedEvent
  | StreamDeltaEvent
  | ActivityEvent
  | StatusSummaryEvent
  | ApprovalRequestEvent
  | ApprovalResolvedEvent
  | SubAgentMessageEvent
  | SubAgentLifecycleEvent
  | SubAgentQueueDroppedEvent
  | SubAgentStatusEvent
  | UserMessageEvent
  | ChatRewoundEvent
  | AgentNotifyEvent
  | PendingDispatchedEvent
  | PendingCancelledEvent
  | TriggerCreatedEvent
  | TriggerDeletedEvent
  | TriggerUpdatedEvent
  | TriggerFiredEvent
  | TriggerSkippedEvent
  | StateRefreshLifecycleEvent
  | WorkspaceClaudemdWarningEvent
  | QueueItemAddedEvent
  | QueueItemEditedEvent
  | QueueItemRemovedEvent
  | QueueItemAdvancedEvent
  | QueueStateChangedEvent
  | QueueReorderedEvent
  | BlockedCountChangedEvent
  | FanoutStartedEvent
  | FanoutTaskUpdateEvent
  | FanoutCompletedEvent
  | SubAgentInstallProgressEvent
  | SubAgentInstallDoneEvent
  | SubAgentInstallFailedEvent
  | LoginProgressEvent
  | LoginCompleteEvent
  | LoginFailedEvent
  | LoginInputNeededEvent
  | SubAgentsUpdatedEvent
  | AgentUpdatesChangedEvent
  | QuotaUpdatedEvent
  | AccountsUpdatedEvent
  | UpdateAvailableEvent
  | ProjectsChangedEvent
  | PairingChangedEvent
  | PhoneAnywhereChangedEvent;

// Queue resource types (mirror agent_os/queue/models.py)
export type QueueItemState = 'queued' | 'running' | 'done' | 'blocked';
export type QueueAttemptOutcome = 'completed' | 'blocked' | 'interrupted' | 'cancelled';
// Mirrors the backend QueueRunState enum (agent_os/queue/models.py):
// running = actively dispatching/working, paused = user-stopped, idle = nothing
// to dispatch. (Earlier frontend used 'draining'|'stopped', which never matched
// the backend and silently broke composer-gating + pause detection.)
export type QueueRunState = 'running' | 'paused' | 'idle';

export interface QueueAttempt {
  session_id: string;
  started_at: string;
  ended_at: string | null;
  outcome: QueueAttemptOutcome | null;
  summary: string | null;
  block_reason: string | null;
  /** Stable code for localizing block_reason; prose is the fallback for
   * old rows and agent-declared reasons. */
  block_reason_code?: string | null;
}

export interface QueueItem {
  id: string;
  content: string;
  file_refs: string[];
  priority: number;
  review_before_advance: boolean;
  state: QueueItemState;
  /**
   * Origin of the queue item. Backend currently emits only 'user' | 'upload'.
   * 'trigger' is a Phase 1B visual-only extension — the backend does NOT
   * populate this value yet; real wiring ships in a later batch.
   */
  source: 'user' | 'upload' | 'trigger';
  /**
   * Human-readable name of the trigger that spawned this item.
   * Only present when source === 'trigger'. Backend does not emit this yet
   * (Phase 1B visual-only; real wiring is a later batch).
   */
  trigger_name?: string;
  /**
   * Stable ID of the trigger that spawned this item.
   * Only present when source === 'trigger'. Backend does not emit this yet
   * (Phase 1B visual-only; real wiring is a later batch).
   */
  trigger_id?: string;
  attempts: QueueAttempt[];
  idempotency_key: string | null;
  interrupted_count: number;
  created_at: string;
  /**
   * Spec 079 — the sub-agent handle chosen to RUN this item, e.g. 'codex'.
   * Absent or null means Orbital (the management agent) runs it, which is the
   * default and what every item created before 079 carries.
   */
  agent?: string | null;
}

export interface QueueSnapshot {
  version: number;
  state: QueueRunState;
  items: QueueItem[];
  chat_session_id: string | null;
  /** UTC ISO deadline for a timed pause; null/absent = paused until resumed. */
  paused_until?: string | null;
  /**
   * Why the queue is paused, when state === 'paused'. A CODE, never a display
   * string: 'user' for a manual/timed user pause, 'budget' for an enforcement
   * trip. null/absent when not paused. Mirrors the backend QueueState field;
   * the queue snapshot serializes it via model_dump.
   */
  pause_reason?: 'user' | 'budget' | null;
}

export interface FileEntry {
  name: string;
  type: 'file' | 'directory';
  size?: number;
  modified_at?: number;
}

export interface DirectoryListing {
  path: string;
  entries: FileEntry[];
}

/** Spec 187: one row of `GET /projects/{pid}/files/recent`, newest first. */
export interface RecentFile {
  /** Workspace-relative, POSIX separators. */
  path: string;
  /** `st_mtime`, epoch seconds. */
  modified_at: number;
}

/** Spec 090 — document formats the client renders from raw bytes. */
export type DocumentFormat = 'pdf' | 'doc' | 'docx' | 'xlsx' | 'xls' | 'csv';

export interface FileContent {
  path: string;
  content: string;
  size: number;
  truncated: boolean;
  /** mtime + size, as the daemon computes it (absent on older daemons).
   *  Moves whenever the file changes; the panel's live refresh compares it. */
  revision?: string;
  type?: 'text' | 'image' | 'binary' | 'html' | 'document';
  mime?: string;
  download_url?: string;
  /** Spec 090 — present when `type === 'document'` (content is then empty). */
  format?: DocumentFormat;
  /** Spec 090 — raw-bytes route the document renderer fetches. */
  preview_url?: string;
  /** 2026-12-18 — an HTML file's page route (path in the URL path, `?v=` the
   *  revision): the panel's frame loads it so the page's relative links work.
   *  Absent for a phone, a file outside the project, and older daemons. */
  page_url?: string;
  /** Spec 090 — the daemon will not serve preview bytes (above the 50 MB ceiling). */
  preview_unavailable?: 'too_large';
  /** Spec 103 — the answer to a conditional re-read (`if_revision`) that
   *  matched: only `path` and `revision` are present, the caller keeps what it
   *  already holds. Older daemons ignore the param and send the full body. */
  unchanged?: boolean;
  /** 2026-12-16 — a file outside the project the chat named: read-only
   *  (no edit, no history), served by the `files/outside/*` routes. */
  outside?: boolean;
}

export interface PlatformStatus {
  status: string;
  platform: string;
  isolation_method: string;
  setup_complete: boolean;
  setup_issues: string[];
  supports_network_restriction: boolean;
  supports_folder_access: boolean;
  sandbox_username: string | null;
}

export interface FolderInfo {
  path: string;
  display_name: string;
  accessible: boolean;
  access_note: string | null;
}

/**
 * One rung of a fallback chain (global or per-project). Since spec 082 an
 * entry is a *card reference*: the client sends `{card_id}` and nothing else.
 * `provider` / `model` come back as null-safe convenience copies of the
 * referenced card so a list can be rendered without a second lookup — a
 * dangling id yields nulls. `base_url` / `api_key` / `sdk` are legacy
 * pre-082 fields, still tolerated on read, never sent.
 */
export interface FallbackModelEntry {
  card_id?: string | null;
  provider?: string | null;
  model?: string | null;
  base_url?: string | null;
  api_key?: string | null;
  sdk?: string;
}

export interface TriggerSchedule {
  cron: string;
  human: string;
  timezone: string;
}

export interface Trigger {
  id: string;
  name: string;
  enabled: boolean;
  type: 'schedule' | 'file_watch';
  schedule?: TriggerSchedule;
  watch_path?: string;
  patterns?: string[];
  recursive?: boolean;
  debounce_seconds?: number;
  task: string;
  autonomy: string | null;
  last_triggered: string | null;
  trigger_count: number;
  created_at: string;
  /**
   * Spec 079 — the sub-agent handle chosen to RUN this automation. Absent or
   * null means Orbital (the management agent) runs it, which is the default
   * and what every automation created before 079 carries.
   */
  agent?: string | null;
}

// ── Spec 065: file version history (routes under /files/history) ─────────

/** Who wrote a version, as the daemon recorded it (spec 065 §5.4). */
export interface HistoryAttrib {
  kind: 'baseline' | 'tool' | 'user' | 'orbital' | 'restore' | 'running' | 'outside' | 'closed';
  sessions?: Array<{ session_id: string; agents: string[]; name?: string | null }>;
  ambiguous?: boolean;
  worker?: string;
  by?: string;
  from_v?: number;
  from_ts?: string;
}

/** GET /files/history/status. `has_changes` gates every history surface (D10). */
export interface HistoryStatus {
  status: 'building' | 'watching' | 'unavailable';
  /** May hold an absolute path: never shown to the user. */
  reason?: string;
  has_changes: boolean;
  store_bytes?: number;
  tracked_files?: number;
  skipped?: { binary?: number; size?: number };
}

export interface HistoryVersion {
  v: number;
  ts: string;
  kind: 'baseline' | 'create' | 'modify' | 'delete' | 'restore';
  sha: string | null;
  prev_sha: string | null;
  size: number | null;
  added: number | null;
  removed: number | null;
  lines: number | null;
  attrib: HistoryAttrib;
  ambiguous: boolean;
  name: string | null;
  turn: { session_id: string; from_ts: number; to_ts: number | null } | null;
  /** Consecutive versions of the file in one turn of one session share it. */
  group: string;
  current: boolean;
}

/** GET /files/history?path= */
export interface FileHistoryList {
  path: string;
  status: HistoryStatus['status'];
  reason?: string;
  whole_file_only: boolean;
  versions: HistoryVersion[];
  skipped_reason?: 'binary' | 'size' | 'ignored' | 'missing' | null;
}

/** Version-level attribution of the lines a view tints. */
export interface HistoryEditor {
  v: number;
  ts: string;
  kind: HistoryAttrib['kind'];
  agents: string[];
  ambiguous: boolean;
  session_id: string | null;
  session_name: string | null;
  /** Ambiguous, outside, closed, user and restore versions tint grey. */
  neutral: boolean;
}

export interface HistoryViewLine {
  text: string;
  op: 'same' | 'add' | 'del';
  /** Index into `editors`, or null for unchanged lines. */
  editor: number | null;
}

/** GET /files/history/view */
export interface HistoryView {
  path: string;
  v: number;
  sha: string | null;
  from_v: number | null;
  from_sha: string | null;
  editors: HistoryEditor[];
  whole_file_only: boolean;
  size: number | null;
  from_size: number | null;
  lines: HistoryViewLine[];
  first_change: number | null;
}

export interface TurnFile {
  path: string;
  kind: 'create' | 'modify' | 'delete';
  added: number | null;
  removed: number | null;
  lines: number | null;
  /** What undo restores; null when the turn created the file. */
  before_sha: string | null;
  turn_sha: string | null;
  current_sha: string | null;
  before_size: number | null;
  turn_size: number | null;
  /** current_sha === turn_sha: nobody touched it since the turn. */
  clean: boolean;
  later_editor: HistoryEditor | null;
  ambiguous: boolean;
  whole_file_only: boolean;
  first_v: number;
  last_v: number;
  editor: HistoryEditor;
}

/** GET /files/history/turn */
export interface TurnFiles {
  status: HistoryStatus['status'];
  reason?: string;
  session_id: string;
  session_name?: string | null;
  from_ts?: string;
  to_ts?: string | null;
  files: TurnFile[];
  no_history: number;
}

export interface HistoryRestoreItem {
  path: string;
  /** Target content; null deletes (a file the turn created). */
  sha: string | null;
  /** The current hash the user reviewed; a mismatch is a `conflict`. */
  expect_sha: string | null;
  version?: number;
}

export interface HistoryRestoreResult {
  path: string;
  status: 'ok' | 'conflict' | 'busy' | 'refused';
  current_sha?: string | null;
  reason?: string;
  unchanged?: boolean;
}

/** Spec 154 §5.2: an open ask on a Workbench row. */
export interface WorkbenchFeedAsk {
  id: string;
  text: string;
  due: string | null;
  created: string | null;
  overdue: boolean;
  /** Choices the agent offered with the ask (item 160); [] when none. */
  options: string[];
  /** Markdown context under the question ("" when none). */
  detail: string;
  /**
   * Batch 1110 item 2: the goals card's "needs changes" option, when this
   * ask is that card. A tap on it prefills the reply instead of sending the
   * bare option, so the correction travels in one turn. Absent otherwise.
   */
  change_option?: string | null;
}

/** Why a finished session stopped (the left-off reader's causes). */
export interface WorkbenchFeedStop {
  cause: 'usage_limit' | 'model_unavailable' | 'network_auth' | 'interrupted' | 'no_reply' | string;
  /** ISO time a usage limit lifts, only while it is in the future. */
  resets_at: string | null;
}

/** Spec 154 §5.2: one row of `GET /api/v2/workbench/feed`. A row with no
 * `session_id` is an open ask no session opened. */
export interface WorkbenchFeedRow {
  project_id: string;
  session_id: string | null;
  session_uuid?: string | null;
  name: string | null;
  /** The session's pinned worker; null = Orbital. */
  agent: string | null;
  status: AgentRunStatus;
  worker_running: boolean;
  trigger_type?: string | null;
  last_user_at: string | null;
  last_reply_at: string | null;
  last_activity_at?: string | null;
  checked_reply_at: string | null;
  /** #207: marked unread by the user (absent on an older daemon). */
  marked_unread?: boolean;
  /** Spec 228, as on a session-list row. */
  reading?: SessionReading | null;
  first_reply_at?: string | null;
  ask: WorkbenchFeedAsk | null;
  /** First line of the last reply (finished rows only). */
  result_line: string | null;
  stop: WorkbenchFeedStop | null;
  /** Spec 180: Orbital chose this project when the task was sent (the card's
   *  ✦); cleared when the user opens the card or moves the session. */
  routed_by?: 'model' | 'agent' | 'fallback' | null;
  /** Task sources: the source this session came from (its mark on the card
   *  opens the Task sources panel at that entry); null for any other task. */
  source?: WorkbenchFeedSource | null;
  /** Session worktree: the git worktree this session works in (no move to
   *  another project is offered); null/absent for any other session. */
  worktree?: SessionWorktree | null;
  /**
   * Spec 222 §9a: what this session waits on the user for — a permission or
   * a question form from any agent, or an open ASKS.md ask. null = nothing;
   * absent on an older daemon (the row then reads `status` alone).
   */
  needs_you?: SessionNeedsYou | null;
  /** Spec 222 §9a: the worker's latest to-do list, only while working. */
  plan?: SessionPlan | null;
  /** Spec 222 §9a: when the running turn started (ISO), only while working. */
  turn_started_at?: string | null;
  /** Spec 222 §9a: the last turn failed or hit a usage limit; null otherwise. */
  last_turn?: SessionLastTurn | null;
}

/** 最近 / Recent (batch 1123): a recent session that is not live, from
 *  `GET /workbench/feed`'s `recent` (newest first; absent on an older daemon). */
export interface WorkbenchRecentRow {
  project_id: string;
  project_name: string;
  session_id: string;
  session_uuid?: string | null;
  /** The session-list name; null = untitled. */
  title: string | null;
  /** Logo slug; null = Orbital. */
  agent: string | null;
  updated_at: string;
  /** An imported native session not yet opened in Orbital. */
  imported?: boolean;
  /** 2026-12-17: the task source it came from (absent on an older daemon). */
  source?: WorkbenchFeedSource | null;
}

/** 2026-12-17: how a session arrived without the user typing it. */
export type ArrivalKind = 'source' | 'automation' | 'auto';

/** `GET /workbench/arrivals` (2026-12-17): one session that arrived without
 *  the user — a task source's task, an automation run, a send left on 自动 —
 *  with the facts a feed row carries for its state mark. */
export interface WorkbenchArrivalRow {
  project_id: string;
  session_id: string;
  session_uuid?: string | null;
  name: string | null;
  /** Logo slug; null = Orbital. */
  agent: string | null;
  kind: ArrivalKind;
  source: WorkbenchFeedSource | null;
  trigger_type?: string | null;
  /** When the session was made (ISO). */
  arrived_at: string;
  status: AgentRunStatus;
  worker_running: boolean;
  last_user_at: string | null;
  last_reply_at: string | null;
  last_activity_at?: string | null;
  checked_reply_at: string | null;
  marked_unread?: boolean;
  needs_you?: SessionNeedsYou | null;
  last_turn?: SessionLastTurn | null;
}

/** Task sources: where a Workbench row came from (`GET /workbench/feed`). */
export interface WorkbenchFeedSource {
  source_id: string;
  type: string;
  name: string;
  arrival_id: string | null;
  /** The source was removed since; the mark stays, it opens nothing. */
  removed?: boolean;
}

/** Session worktree (2026-12-03): a session's working folder when it is not
 *  the project folder. */
export interface SessionWorktree {
  path: string;
  branch: string | null;
}

/** `GET /agents/{pid}/sessions/{sid}/worktree` (`worktree` field): what a
 *  session's Orbital-made worktree still holds, for the delete dialog.
 *  `uncommitted`: changed/untracked files; `unmerged`: commits neither merged
 *  into the base nor on a remote; `removable`: deleting the session removes
 *  the worktree anyway. Null when there is nothing to say. */
export interface SessionWorktreeState {
  branch: string | null;
  uncommitted: number;
  unmerged: number;
  removable: boolean;
}

/** `GET /projects/{pid}/worktrees`: whether the composer offers a new
 *  worktree. `available: false` = the project folder is not in a git
 *  repository, or no git binary was found (no toggle is shown). The daemon
 *  also lists the repository's other checkouts (`worktrees`); the UI does
 *  not use them. */
export type WorktreeOptions =
  | { available: false }
  | {
      available: true;
      /** False for a repository without a commit (no new worktree). */
      can_create: boolean;
    };
