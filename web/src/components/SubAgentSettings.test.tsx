// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { act, render, screen, cleanup, fireEvent, waitFor, within } from '@testing-library/react';
import { LocaleProvider } from '../i18n/LocaleContext';

// Mock the config module's `api` helper so the component never touches the
// network. The mock returns whatever `mockEntries` is set to for the initial
// GET /api/v2/settings/sub-agents load.
const api = vi.fn();
vi.mock('../config', () => ({
  api: (...args: unknown[]) => api(...args),
}));

// Install progress arrives over the daemon-global WS. Keep a registry of the
// handlers the card subscribes so tests can emit events at it.
type WsHandler = (event: unknown) => void;
const wsHandlers = new Map<string, Set<WsHandler>>();
vi.mock('../hooks/useWebSocket', () => ({
  useWebSocket: () => ({
    on: (type: string, fn: WsHandler) => {
      if (!wsHandlers.has(type)) wsHandlers.set(type, new Set());
      wsHandlers.get(type)!.add(fn);
    },
    off: (type: string, fn: WsHandler) => {
      wsHandlers.get(type)?.delete(fn);
    },
    connectionState: 'connected',
    subscribe: vi.fn(),
  }),
}));

import SubAgentSettings from './SubAgentSettings';

function emit(type: string, payload: Record<string, unknown>) {
  act(() => {
    wsHandlers.get(type)?.forEach(fn => fn({ type, ...payload }));
  });
}

// A card subscribes to login.* in an effect that can run after its first
// paint on a loaded runner; an event emitted before that is dropped. The list
// holds one login.failed handler itself (the CLI-missing watcher), so two
// means the card is listening (see renderClaudeCodeLoginCard).
async function cardListening() {
  await waitFor(() => expect(wsHandlers.get('login.failed')?.size ?? 0).toBeGreaterThanOrEqual(2));
}

/** Open an agent's row: every row is folded until clicked (2026-12-14
 *  layout). A row under "Add more" opens that line first. */
async function openRow(slug: string) {
  const toggle = await screen.findByTestId(`sub-agent-row-toggle-${slug}`);
  const addList = screen.queryByTestId('sub-agent-add-list');
  if (addList && addList.contains(toggle) && addList.hidden) {
    fireEvent.click(screen.getByTestId('sub-agent-add-more'));
  }
  if (toggle.getAttribute('aria-expanded') !== 'true') fireEvent.click(toggle);
}

/** A long hint lives behind its ⓘ: open it and return the sign with its
 *  bubble, for a text assertion. */
function openHint(testId: string): HTMLElement {
  const sign = screen.getByTestId(testId);
  fireEvent.click(sign);
  return sign.parentElement as HTMLElement;
}

interface InstallInfo {
  supported: boolean;
  state: 'installed' | 'installing' | 'failed' | 'not_installed';
  job_id?: string | null;
  platforms?: string[];
}

interface CredentialSpec {
  key: string;
  label?: string | null;
  type?: string | null;
  required?: boolean;
  configured?: boolean;
  has_setup_command?: boolean;
}

interface Entry {
  slug: string;
  name: string;
  beta?: boolean;
  installed: boolean;
  binary_path: string | null;
  version: string | null;
  ready: boolean;
  dependencies_met: boolean;
  missing_dependencies: string[];
  credentials_configured: boolean;
  missing_credentials: string[];
  supports_login?: boolean;
  supports_logout?: boolean;
  setup_actions: unknown[];
  config: Record<string, string>;
  param_schema: Record<string, {
    allowed: string[] | null;
    default?: string | null;
    labels?: Record<string, string> | null;
  }>;
  install?: InstallInfo;
  emits_tool_activity?: boolean;
  credentials?: CredentialSpec[];
  credential_state?: 'configured' | 'missing' | 'unknown' | null;
  update_needed?: boolean;
  min_version?: string | null;
  supports_update?: boolean;
  auth_expired?: boolean;
  not_ready?: { reason: string; detail?: string | null } | null;
}

function makeEntry(overrides: Partial<Entry> = {}): Entry {
  return {
    slug: 'claude-code',
    name: 'Claude Code',
    installed: true,
    binary_path: '/usr/bin/claude',
    version: '1.0.0',
    ready: true,
    dependencies_met: true,
    missing_dependencies: [],
    credentials_configured: false,
    missing_credentials: ['claude_auth'],
    supports_login: true,
    setup_actions: [],
    config: {},
    param_schema: {},
    ...overrides,
  };
}

/** A not-installed dsh entry: Orbital-installable, API-key-only, silent. */
function makeDshEntry(overrides: Partial<Entry> = {}): Entry {
  return makeEntry({
    slug: 'dsh',
    name: 'DeepSeek Harness',
    installed: false,
    binary_path: null,
    version: null,
    ready: false,
    credentials_configured: false,
    missing_credentials: ['DEEPSEEK_API_KEY'],
    supports_login: false,
    install: { supported: true, state: 'not_installed', platforms: ['macos', 'linux'] },
    emits_tool_activity: false,
    credentials: [
      { key: 'DEEPSEEK_API_KEY', label: 'DeepSeek API Key', type: 'secret', required: true, configured: false, has_setup_command: false },
      { key: 'DEEPSEEK_BASE_URL', label: 'DeepSeek API Base URL', type: 'secret', required: false, configured: false, has_setup_command: false },
    ],
    ...overrides,
  });
}

afterEach(() => {
  cleanup();
  api.mockReset();
  wsHandlers.clear();
  localStorage.clear();
});

describe('SubAgentSettings', () => {
  beforeEach(() => {
    api.mockReset();
  });

  it('renders a not-installed bring-your-own agent as a Not-detected row (spec 115 D4)', async () => {
    api.mockResolvedValueOnce([
      makeEntry({ slug: 'claude-code', name: 'Claude Code', installed: true }),
      makeEntry({
        slug: 'antigravity',
        name: 'Antigravity',
        installed: false,
        binary_path: null,
      }),
    ]);

    render(<SubAgentSettings />);

    await waitFor(() => {
      expect(screen.getByText('Claude Code')).toBeInTheDocument();
    });
    // The not-installed agent used to vanish; now it sits under "Add more"
    // with a Connect button, and opens to the paste flow — no login or
    // config controls.
    const addRow = screen.getByTestId('sub-agent-row-antigravity');
    expect(screen.getByTestId('sub-agent-add-list')).toContainElement(addRow);
    expect(within(addRow).getByRole('button', { name: 'Connect', hidden: true })).toBeInTheDocument();
    await openRow('antigravity');
    const row = screen.getByTestId('sub-agent-not-detected-antigravity');
    expect(row).toHaveTextContent('Copy prompt');
    expect(row).toHaveTextContent('Paste into Antigravity');
    expect(within(row).queryByRole('combobox')).not.toBeInTheDocument();
    expect(within(row).queryByText('Sign in')).not.toBeInTheDocument();
    expect(within(row).getByTestId('sub-agent-locate-answer-antigravity')).toBeInTheDocument();
  });

  // ---- 2026-12-14 layout: compact rows, one signal each --------------------

  it('a working row shows its model and no status pills; the rest is folded', async () => {
    api.mockResolvedValueOnce([
      makeEntry({
        credentials_configured: true, missing_credentials: [],
        config: { model: 'opus' },
        param_schema: { model: { allowed: ['opus'], default: null, labels: { opus: 'Opus 5.5' } } },
      }),
    ]);
    render(<SubAgentSettings />);
    const row = await screen.findByTestId('sub-agent-row-claude-code');
    expect(within(row).getByTestId('sub-agent-row-model-claude-code')).toHaveTextContent('Opus 5.5');
    expect(row).not.toHaveTextContent('Installed');
    expect(row).not.toHaveTextContent('Signed in');
    expect(within(row).queryByRole('button', { name: 'Sign in' })).toBeNull();
    expect(within(row).queryByRole('combobox')).toBeNull();
    // Opening it shows the parameters, the account line and the slug line.
    await openRow('claude-code');
    expect(within(row).getByRole('combobox')).toBeInTheDocument();
    expect(row).toHaveTextContent('Signed in');
    expect(row).toHaveTextContent('claude-code');
    expect(row).toHaveTextContent('v1.0.0');
  });

  it('opens one row at a time, in place, and closes it again', async () => {
    api.mockResolvedValueOnce([
      makeEntry({ slug: 'a', name: 'Agent A', credentials_configured: true, missing_credentials: [] }),
      makeEntry({ slug: 'b', name: 'Agent B', credentials_configured: true, missing_credentials: [] }),
    ]);
    render(<SubAgentSettings />);
    await openRow('a');
    expect(screen.getByTestId('sub-agent-row-a')).toHaveAttribute('data-open', 'true');
    await openRow('b');
    expect(screen.getByTestId('sub-agent-row-a')).toHaveAttribute('data-open', 'false');
    expect(screen.getByTestId('sub-agent-row-b')).toHaveAttribute('data-open', 'true');
    fireEvent.click(screen.getByTestId('sub-agent-row-toggle-b'));
    expect(screen.getByTestId('sub-agent-row-b')).toHaveAttribute('data-open', 'false');
  });

  it('sorts working agents first, then the ones with a button, catalogue order within', async () => {
    api.mockResolvedValueOnce([
      makeEntry({ slug: 'a', name: 'Signed out A' }),
      makeEntry({ slug: 'b', name: 'Working B', credentials_configured: true, missing_credentials: [] }),
      makeEntry({ slug: 'c', name: 'Old C', credentials_configured: true, missing_credentials: [], update_needed: true }),
      makeEntry({ slug: 'd', name: 'Working D', credentials_configured: true, missing_credentials: [] }),
    ]);
    render(<SubAgentSettings />);
    await screen.findByTestId('sub-agent-row-a');
    const order = within(screen.getByTestId('sub-agent-installed-list'))
      .getAllByTestId(/^sub-agent-row-[a-z]$/).map(el => el.getAttribute('data-testid'));
    expect(order).toEqual(['sub-agent-row-b', 'sub-agent-row-d', 'sub-agent-row-a', 'sub-agent-row-c']);
    expect(screen.getByTestId('sub-agent-row-action-a')).toHaveTextContent('Sign in');
    expect(screen.getByTestId('sub-agent-row-action-c')).toHaveTextContent('Update');
  });

  it('the row button opens the row and hides while the same action is inside', async () => {
    api.mockResolvedValue([makeEntry()]);
    render(<SubAgentSettings />);
    const button = await screen.findByTestId('sub-agent-row-action-claude-code');
    expect(button).toHaveTextContent('Sign in');
    fireEvent.click(button);
    // It started the sign-in and opened the row; the button inside is the one left.
    await waitFor(() => expect(api).toHaveBeenCalledWith(
      '/api/v2/settings/sub-agents/claude-code/login', { method: 'POST' }));
    expect(screen.getByTestId('sub-agent-row-claude-code')).toHaveAttribute('data-open', 'true');
    expect(screen.queryByTestId('sub-agent-row-action-claude-code')).toBeNull();
    expect(screen.getByRole('button', { name: /^(Sign in|Starting login\.\.\.)$/ })).toBeInTheDocument();
  });

  it('"Add more" is folded under the installed card, absent with nothing to add, open with nothing installed', async () => {
    api.mockResolvedValueOnce([
      makeEntry({ credentials_configured: true, missing_credentials: [] }),
      makeEntry({ slug: 'grok', name: 'Grok Build', installed: false, binary_path: null }),
    ]);
    const { unmount } = render(<SubAgentSettings />);
    const toggle = await screen.findByTestId('sub-agent-add-more');
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(toggle).toHaveTextContent('Add more');
    expect(screen.getByTestId('sub-agent-add-list')).not.toBeVisible();
    fireEvent.click(toggle);
    expect(screen.getByTestId('sub-agent-add-list')).toBeVisible();
    unmount();

    api.mockResolvedValueOnce([makeEntry({ credentials_configured: true, missing_credentials: [] })]);
    const second = render(<SubAgentSettings />);
    await screen.findByTestId('sub-agent-row-claude-code');
    expect(screen.queryByTestId('sub-agent-add-more')).toBeNull();
    second.unmount();

    api.mockResolvedValueOnce([makeEntry({ slug: 'grok', name: 'Grok Build', installed: false, binary_path: null })]);
    render(<SubAgentSettings />);
    await screen.findByTestId('sub-agent-row-grok');
    expect(screen.queryByTestId('sub-agent-installed-list')).toBeNull();
    expect(screen.getByTestId('sub-agent-add-list')).toBeVisible();
  });

  it('a not-ready reason with no action shows its short label in place of the model', async () => {
    api.mockResolvedValueOnce([
      makeEntry({
        credentials_configured: true, missing_credentials: [], ready: false,
        not_ready: { reason: 'missing_dependency', detail: 'node not found' },
        param_schema: { model: { allowed: ['opus'], default: 'opus' } },
      }),
    ]);
    render(<SubAgentSettings />);
    const label = await screen.findByTestId('sub-agent-issue-claude-code');
    expect(label).toHaveTextContent('Missing dependency');
    expect(screen.queryByTestId('sub-agent-row-model-claude-code')).toBeNull();
    expect(screen.queryByTestId('sub-agent-row-action-claude-code')).toBeNull();
  });

  it('keeps the install helper out of the embedded view, and on the standalone page', async () => {
    // Embedded in Global Settings the helper notes ride behind the section's
    // ⓘ (GlobalSettings passes them as the description); only the standalone
    // page, which has no section heading, still prints them.
    api.mockResolvedValueOnce([makeEntry()]);
    const { unmount } = render(<SubAgentSettings />);
    await waitFor(() => {
      expect(screen.getByText('Claude Code')).toBeInTheDocument();
    });
    expect(
      screen.queryByText("Don't see an agent? Install its CLI, then Refresh."),
    ).not.toBeInTheDocument();
    unmount();

    api.mockResolvedValueOnce([makeEntry()]);
    render(<SubAgentSettings standalone />);
    await waitFor(() => {
      expect(
        screen.getByText("Don't see an agent? Install its CLI, then Refresh."),
      ).toBeInTheDocument();
    });
    // Refresh button remains.
    expect(screen.getByRole('button', { name: /refresh/i })).toBeInTheDocument();
  });

  it('hides the Login button when supports_login is false', async () => {
    api.mockResolvedValueOnce([
      makeEntry({
        slug: 'apikey-only',
        name: 'API Key Only',
        installed: true,
        credentials_configured: false,
        supports_login: false,
      }),
    ]);

    render(<SubAgentSettings />);

    await waitFor(() => {
      expect(screen.getByText('API Key Only')).toBeInTheDocument();
    });
    // The key it needs is the sign-in: the row's button opens the key field
    // and never starts a CLI login, which this agent does not have.
    fireEvent.click(screen.getByTestId('sub-agent-row-action-apikey-only'));
    expect(api).not.toHaveBeenCalledWith('/api/v2/settings/sub-agents/apikey-only/login', expect.anything());
    expect(screen.getByTestId('sub-agent-cred-input-claude_auth')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /^sign in$/i })).not.toBeInTheDocument();
  });

  // Spec 193: Antigravity signs in but has no logout command, so the card
  // must not offer a Logout the route would refuse.
  it('hides Logout when supports_logout is false', async () => {
    api.mockResolvedValueOnce([
      makeEntry({
        slug: 'no-logout-cli',
        name: 'No Logout CLI',
        credentials_configured: true,
        missing_credentials: [],
        supports_logout: false,
      }),
    ]);
    render(<SubAgentSettings />);
    await waitFor(() => expect(screen.getByText('No Logout CLI')).toBeInTheDocument());
    await openRow('no-logout-cli');
    expect(screen.getByText('Signed in')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /^sign out$/i })).not.toBeInTheDocument();
  });

  it('keeps Logout when supports_logout is true or absent (older daemon)', async () => {
    api.mockResolvedValueOnce([
      makeEntry({ slug: 'a', name: 'With Flag', credentials_configured: true,
        missing_credentials: [], supports_logout: true }),
      makeEntry({ slug: 'b', name: 'Without Flag', credentials_configured: true,
        missing_credentials: [] }),
    ]);
    render(<SubAgentSettings />);
    await waitFor(() => expect(screen.getByText('Without Flag')).toBeInTheDocument());
    // One row open at a time: each offers Sign out when opened.
    await openRow('a');
    expect(screen.getAllByRole('button', { name: /^sign out$/i })).toHaveLength(1);
    await openRow('b');
    expect(screen.getAllByRole('button', { name: /^sign out$/i })).toHaveLength(1);
  });

  it('shows the Login button when supports_login is true and not logged in', async () => {
    api.mockResolvedValueOnce([
      makeEntry({
        slug: 'claude-code',
        name: 'Claude Code',
        installed: true,
        credentials_configured: false,
        supports_login: true,
      }),
    ]);

    render(<SubAgentSettings />);

    await waitFor(() => {
      expect(screen.getByText('Claude Code')).toBeInTheDocument();
    });
    // The row's one button, and the same action inside once opened.
    expect(screen.getByRole('button', { name: /^sign in$/i })).toBeInTheDocument();
    await openRow('claude-code');
    expect(screen.getByRole('button', { name: /^sign in$/i })).toBeInTheDocument();
  });

  // The CLI finishes the OAuth handshake itself (the result travels
  // server-side), so the UI's whole job is: offer the URL if the browser did
  // not open, and be honest about an unconfirmed outcome.
  async function renderClaudeCodeLoginCard() {
    // mockResolvedValue, not ...Once: the login.complete handler fires
    // `void onChanged()`, which re-fetches the list. With a one-shot mock that
    // refetch resolves to undefined, the card unmounts and takes the notice
    // under test with it — a race the assertion happened to win on a warm
    // machine and lost on CI. A persistent mock returns the same entry, so the
    // card survives the refetch whenever it lands.
    api.mockResolvedValue([
      makeEntry({
        slug: 'claude-code',
        name: 'Claude Code',
        installed: true,
        credentials_configured: false,
        supports_login: true,
      }),
    ]);
    render(<SubAgentSettings />);
    await waitFor(() => expect(screen.getByText('Claude Code')).toBeInTheDocument());
    // The card subscribes to login.* in an effect that runs after the text
    // is on screen. An event emitted before that effect has run is simply
    // dropped, which is how `reports a failed login` went red on CI while
    // passing locally. The list itself holds one login.failed handler (the
    // CLI-missing watcher), so two means the card is listening.
    await waitFor(() => expect(wsHandlers.get('login.failed')?.size ?? 0).toBeGreaterThanOrEqual(2));
    await openRow('claude-code');
  }

  it('renders the streamed sign-in URL as a link', async () => {
    // jsdom has no clipboard; without one the copy button renders nothing.
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText: vi.fn(async () => undefined) }, configurable: true, writable: true,
    });
    await renderClaudeCodeLoginCard();

    emit('login.progress', {
      slug: 'claude-code',
      job_id: 'job-1',
      line: "If the browser didn't open, visit: https://claude.com/cai/oauth/authorize?code=true",
    });

    expect(screen.getByTestId('sub-agent-login-url-claude-code')).toHaveAttribute(
      'href',
      'https://claude.com/cai/oauth/authorize?code=true',
    );
    // Spec 204: when no browser window appears, the link can be copied.
    expect(screen.getByTestId('sub-agent-login-url-claude-code-copy')).toHaveAttribute(
      'aria-label',
      'Copy sign-in link',
    );
  });

  it('ignores login events for a different agent', async () => {
    await renderClaudeCodeLoginCard();

    emit('login.progress', { slug: 'other', job_id: 'job-9', line: 'visit: https://evil.test/x' });
    expect(screen.queryByTestId('sub-agent-login-url-claude-code')).not.toBeInTheDocument();
  });

  // Exit code 0 is NOT proof of a login — that is the whole bug this guards.
  // An unconfirmed result must read as "couldn't confirm", never as a failure.
  it('reports an unverified completion distinctly from a failure', async () => {
    await renderClaudeCodeLoginCard();

    emit('login.complete', {
      slug: 'claude-code',
      job_id: 'job-1',
      return_code: 0,
      verified: false,
    });

    const notice = screen.getByTestId('sub-agent-login-notice-claude-code');
    expect(notice).toHaveTextContent(/couldn't confirm/i);
    expect(notice).not.toHaveTextContent(/did not complete/i);
  });

  it('shows no notice when a completion is verified', async () => {
    await renderClaudeCodeLoginCard();

    emit('login.complete', {
      slug: 'claude-code',
      job_id: 'job-1',
      return_code: 0,
      verified: true,
    });

    expect(
      screen.queryByTestId('sub-agent-login-notice-claude-code'),
    ).not.toBeInTheDocument();
  });

  it('reports a failed login', async () => {
    await renderClaudeCodeLoginCard();

    emit('login.failed', { slug: 'claude-code', job_id: 'job-1', return_code: 1 });

    await waitFor(() =>
      expect(screen.getByTestId('sub-agent-login-notice-claude-code')).toHaveTextContent(
        /did not complete/i,
      ),
    );
  });

  it('shows the MiniMax Code sign-in note and internal-model-id hint', async () => {
    // MiniMax Code's CLI has no sign-in probe, so the daemon reports the
    // `unknown` credential state; the card must explain where to sign in
    // and how its model ids look rather than claiming a login.
    api.mockResolvedValueOnce([
      makeEntry({
        slug: 'minimax-code',
        name: 'MiniMax Code',
        credentials_configured: true,
        missing_credentials: [],
        supports_login: false,
        credential_state: 'unknown',
        param_schema: {
          model: { allowed: null, default: null },
        },
        credentials: [
          { key: 'minimax_auth', label: 'MiniMax account', type: 'oauth_cli', required: true, configured: true, has_setup_command: false },
        ],
      }),
    ]);

    render(<SubAgentSettings />);

    await waitFor(() => expect(screen.getByText('MiniMax Code')).toBeInTheDocument());
    await openRow('minimax-code');
    expect(screen.getByText(/Verify sign-in in MiniMax Code/)).toBeInTheDocument();
    expect(openHint('sub-agent-host-note-minimax-code')).toHaveTextContent(/mcode login/);
    expect(openHint('sub-agent-model-hint-minimax-code')).toHaveTextContent(/m:minimax:MiniMax-M3:v:thinking/);
    expect(screen.queryByRole('button', { name: /^sign in$/i })).toBeNull();
  });

  it('shows the Kimi Code model-alias hint and keeps the login flow', async () => {
    api.mockResolvedValueOnce([
      makeEntry({
        slug: 'kimi-code',
        name: 'Kimi Code',
        credentials_configured: false,
        missing_credentials: ['kimi_auth'],
        supports_login: true,
        param_schema: {
          model: { allowed: null, default: null },
        },
      }),
    ]);

    render(<SubAgentSettings />);

    await waitFor(() => expect(screen.getByText('Kimi Code')).toBeInTheDocument());
    await openRow('kimi-code');
    expect(openHint('sub-agent-model-hint-kimi-code')).toHaveTextContent(/kimi-code\/k3/);
    expect(screen.queryByTestId('sub-agent-host-note-kimi-code')).toBeNull();
    expect(screen.getByRole('button', { name: /^sign in$/i })).toBeInTheDocument();
  });

  it('tags a beta agent\'s name "Beta" and leaves the others untagged', async () => {
    api.mockResolvedValueOnce([
      // Not installed: the not-detected row carries the tag too.
      makeEntry({ slug: 'grok', name: 'Grok Build', beta: true, installed: false, binary_path: null, version: null }),
      makeEntry({ slug: 'qwen-code', name: 'Qwen Code', beta: true }),
      makeEntry({ slug: 'opencode', name: 'OpenCode', beta: false }),
      makeEntry({ slug: 'codex', name: 'Codex' }),
    ]);

    render(<SubAgentSettings />);

    await waitFor(() => expect(screen.getByText('Grok Build')).toBeInTheDocument());
    const badges = screen.getAllByTestId('beta-badge');
    expect(badges).toHaveLength(2);
    // Each tag sits on its own agent's row, next to the name.
    expect(badges[0]).toHaveTextContent('Beta');
    expect(badges[0].parentElement).toHaveTextContent('Qwen Code');
    expect(badges[1].parentElement).toHaveTextContent('Grok Build');
    expect(screen.getByTestId('sub-agent-row-grok')).toContainElement(badges[1]);
  });

  it('shows the OpenCode and Copilot model hints', async () => {
    const schema = {
      model: { allowed: null, default: null },
    };
    api.mockResolvedValueOnce([
      makeEntry({ slug: 'opencode', name: 'OpenCode', param_schema: schema }),
      makeEntry({ slug: 'copilot-cli', name: 'GitHub Copilot CLI', param_schema: schema }),
    ]);

    render(<SubAgentSettings />);

    await waitFor(() => expect(screen.getByText('OpenCode')).toBeInTheDocument());
    await openRow('opencode');
    expect(openHint('sub-agent-model-hint-opencode')).toHaveTextContent(/opencode models/);
    await openRow('copilot-cli');
    expect(openHint('sub-agent-model-hint-copilot-cli')).toHaveTextContent(/copilot help config/);
  });

  it('shows no permission row for an agent whose mode lives in the composer', async () => {
    // 2026-12-09: workers run on their own permission modes, picked in the
    // composer pill; Orbital's auto/ask switch and Claude Code's never-applied
    // row are gone from Settings.
    api.mockResolvedValueOnce([
      makeEntry({
        slug: 'cursor',
        name: 'Cursor',
        config: {},
        param_schema: { model: { allowed: null, default: null } },
      }),
    ]);

    render(<SubAgentSettings />);

    await waitFor(() => expect(screen.getByText('Cursor')).toBeInTheDocument());
    await openRow('cursor');
    expect(screen.queryByText('Permission mode')).toBeNull();
    expect(screen.queryByRole('combobox')).toBeNull();
  });

  it('renders Cursor settings in Simplified Chinese without translating model IDs', async () => {
    localStorage.setItem('orbital.locale', 'zh');
    api.mockResolvedValueOnce([
      makeEntry({
        slug: 'cursor',
        name: 'Cursor',
        credentials_configured: true,
        missing_credentials: [],
        config: { model: 'cursor-grok-4.5-low' },
        param_schema: {
          model: { allowed: null, default: null },
        },
      }),
    ]);

    render(
      <LocaleProvider>
        <SubAgentSettings />
      </LocaleProvider>,
    );

    await waitFor(() => expect(screen.getByText('Cursor')).toBeInTheDocument());
    // The row names the model untranslated; the field holds it too.
    expect(screen.getByTestId('sub-agent-row-model-cursor')).toHaveTextContent('cursor-grok-4.5-low');
    await openRow('cursor');
    expect(screen.getByText('模型')).toBeInTheDocument();
    expect(screen.getByDisplayValue('cursor-grok-4.5-low')).toBeInTheDocument();
  });

  it('keeps a stale saved model visible in the dropdown', async () => {
    // The codex model schema is live-populated from the account's model
    // list; a previously saved override may no longer be in it (that's how
    // the invalid `gpt-5.6` save was discovered). A <select> whose value has
    // no matching <option> renders BLANK — the user couldn't even see what
    // broken value is currently saved. The stale value must stay visible as
    // an option until they pick a valid one.
    api.mockResolvedValueOnce([
      makeEntry({
        slug: 'codex',
        name: 'Codex',
        config: { model: 'gpt-5.6' },
        param_schema: {
          model: { allowed: ['gpt-5.5', 'gpt-5.4-mini'], default: null },
        },
      }),
    ]);

    render(
      <LocaleProvider>
        <SubAgentSettings />
      </LocaleProvider>,
    );

    await waitFor(() => expect(screen.getByText('Codex')).toBeInTheDocument());
    await openRow('codex');
    const select = screen.getByRole('combobox') as HTMLSelectElement;
    expect(select.value).toBe('gpt-5.6');
    expect(screen.getByRole('option', { name: 'gpt-5.6' })).toBeInTheDocument();
    // The live options are still offered alongside it.
    expect(screen.getByRole('option', { name: 'gpt-5.5' })).toBeInTheDocument();
  });

  it('shows the CLI display names for live Claude Code models', async () => {
    // The daemon forwards claude's own model list with displayName labels:
    // the alias `opus` must read as "Opus 5.5", not the raw value, while an
    // option with no label (a saved legacy pin) falls back to its value.
    api.mockResolvedValueOnce([
      makeEntry({
        slug: 'claude-code',
        name: 'Claude Code',
        config: { model: 'claude-opus-4-8' },
        param_schema: {
          model: {
            allowed: ['opus', 'claude-fable-5-1[1m]', 'claude-opus-4-8'],
            default: null,
            labels: { opus: 'Opus 5.5', 'claude-fable-5-1[1m]': 'Fable 5.1' },
          },
        },
      }),
    ]);

    render(
      <LocaleProvider>
        <SubAgentSettings />
      </LocaleProvider>,
    );

    await waitFor(() => expect(screen.getByText('Claude Code')).toBeInTheDocument());
    await openRow('claude-code');
    const opus = screen.getByRole('option', { name: 'Opus 5.5' }) as HTMLOptionElement;
    expect(opus.value).toBe('opus');
    expect(screen.getByRole('option', { name: 'Fable 5.1' })).toBeInTheDocument();
    expect(screen.getByRole('option', { name: 'claude-opus-4-8' })).toBeInTheDocument();
    expect((screen.getByRole('combobox') as HTMLSelectElement).value).toBe('claude-opus-4-8');
  });
});

// ---------------------------------------------------------------------------
// Pi — credential state + host-permission disclosure
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Spec 116 — a Claude Code older than the floor needs an UPDATE, not a login
// ---------------------------------------------------------------------------

describe('SubAgentSettings — version floor / Update (spec 116)', () => {
  function oldClaude(overrides: Partial<Entry> = {}): Entry {
    return makeEntry({
      slug: 'claude-code',
      name: 'Claude Code',
      installed: true,
      version: '2.1.100 (Claude Code)',
      ready: false,
      // An old CLI has no `auth status` subcommand, so it reads signed-out too.
      credentials_configured: false,
      missing_credentials: ['claude_auth'],
      supports_login: true,
      update_needed: true,
      min_version: '2.1.114',
      supports_update: true,
      ...overrides,
    });
  }

  async function renderOldClaude(overrides: Partial<Entry> = {}) {
    api.mockResolvedValue([oldClaude(overrides)]);
    render(<SubAgentSettings />);
    await waitFor(() => expect(screen.getByText('Claude Code')).toBeInTheDocument());
    await cardListening();
    await openRow('claude-code');
  }

  it('the folded row offers Update and opens to the notice when clicked', async () => {
    api.mockResolvedValue([oldClaude()]);
    render(<SubAgentSettings />);
    const button = await screen.findByTestId('sub-agent-row-action-claude-code');
    expect(button).toHaveTextContent('Update');
    api.mockResolvedValueOnce({ job_id: 'upd1', slug: 'claude-code', status: 'running' });
    fireEvent.click(button);
    await waitFor(() => expect(api).toHaveBeenCalledWith(
      '/api/v2/settings/sub-agents/claude-code/update', expect.objectContaining({ method: 'POST' })));
    expect(screen.getByTestId('sub-agent-update-claude-code')).toBeInTheDocument();
  });

  it('shows the needs-update notice and an Update button, and no Login button', async () => {
    await renderOldClaude();
    const block = screen.getByTestId('sub-agent-update-claude-code');
    expect(block).toHaveTextContent('Claude Code v2.1.100 is too old; Orbital needs 2.1.114 or newer.');
    expect(block).not.toHaveTextContent('(Claude Code) is too old');
    expect(screen.getByRole('button', { name: /^update$/i })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /^sign in$/i })).not.toBeInTheDocument();
  });

  it('clicking Update POSTs the update route and shows the updating state', async () => {
    await renderOldClaude();
    api.mockResolvedValueOnce({ job_id: 'upd1', slug: 'claude-code', status: 'running' });

    fireEvent.click(screen.getByRole('button', { name: /^update$/i }));

    await waitFor(() => {
      expect(api).toHaveBeenCalledWith(
        '/api/v2/settings/sub-agents/claude-code/update',
        expect.objectContaining({ method: 'POST' }),
      );
    });
    await waitFor(() => {
      expect(screen.getByTestId('sub-agent-update-spinner-claude-code')).toBeInTheDocument();
    });
    expect(screen.getByRole('button', { name: /updating/i })).toBeDisabled();
  });

  it('an update that leaves the CLI below the floor shows the manual npm command', async () => {
    await renderOldClaude();

    emit('login.complete', {
      slug: 'claude-code', job_id: 'upd1', kind: 'update', return_code: 0, verified: false,
    });

    // findBy: the emitted event's re-render can land after this line on a
    // loaded CI runner (batch 1026 rc: red once, green 8/8 locally).
    const notice = await screen.findByTestId('sub-agent-update-notice-claude-code');
    expect(notice).toHaveTextContent(/did not complete/i);
    expect(notice).toHaveTextContent('npm install -g @anthropic-ai/claude-code@latest');
    // The login notice is a different surface and stays untouched.
    expect(screen.queryByTestId('sub-agent-login-notice-claude-code')).not.toBeInTheDocument();
  });

  it('a verified update clears the notice and refetches the entry', async () => {
    await renderOldClaude();
    api.mockClear();

    emit('login.complete', {
      slug: 'claude-code', job_id: 'upd1', kind: 'update', return_code: 0, verified: true,
    });

    expect(screen.queryByTestId('sub-agent-update-notice-claude-code')).not.toBeInTheDocument();
    await waitFor(() => expect(api).toHaveBeenCalledWith('/api/v2/settings/sub-agents'));
  });

  it('an updater that failed outright shows the failed notice', async () => {
    await renderOldClaude();
    emit('login.failed', { slug: 'claude-code', job_id: 'upd1', kind: 'update', return_code: 1 });
    expect(await screen.findByTestId('sub-agent-update-notice-claude-code')).toHaveTextContent(/did not complete/i);
  });

  it('an update that waits for the agent says so and is not running yet', async () => {
    await renderOldClaude();
    api.mockResolvedValueOnce({ job_id: 'upd1', slug: 'claude-code', status: 'waiting' });

    fireEvent.click(screen.getByRole('button', { name: /^update$/i }));

    await waitFor(() => {
      expect(screen.getByTestId('sub-agent-update-notice-claude-code')).toHaveTextContent(
        'Claude Code is in use. It will update after 10 minutes without use.',
      );
    });
    expect(screen.getByRole('button', { name: /^update$/i })).toBeEnabled();
    // It starts by itself later.
    emit('login.progress', { slug: 'claude-code', job_id: 'upd1', kind: 'update', line: 'npm' });
    await waitFor(() => {
      expect(screen.queryByTestId('sub-agent-update-notice-claude-code')).toBeNull();
    });
    expect(screen.getByTestId('sub-agent-update-spinner-claude-code')).toBeInTheDocument();
  });

  it('login events of kind update never touch the login notice or URL', async () => {
    await renderOldClaude();
    emit('login.progress', {
      slug: 'claude-code', job_id: 'upd1', kind: 'update',
      line: 'see https://example.test/release-notes',
    });
    expect(screen.queryByTestId('sub-agent-login-url-claude-code')).not.toBeInTheDocument();
  });

  it('renders the notice in Simplified Chinese', async () => {
    localStorage.setItem('orbital.locale', 'zh');
    api.mockResolvedValue([oldClaude({ version: '2.1.100' })]);
    render(
      <LocaleProvider>
        <SubAgentSettings />
      </LocaleProvider>,
    );
    await waitFor(() => expect(screen.getByText('Claude Code')).toBeInTheDocument());
    await openRow('claude-code');
    expect(screen.getByTestId('sub-agent-update-claude-code')).toHaveTextContent(
      'Claude Code 版本过旧（v2.1.100），需要 2.1.114 或更新。',
    );
    expect(screen.getByRole('button', { name: '更新' })).toBeInTheDocument();
  });

  it('a CLI at the floor keeps the Login button and no update block', async () => {
    api.mockResolvedValue([oldClaude({ version: '2.1.302', update_needed: false })]);
    render(<SubAgentSettings />);
    await waitFor(() => expect(screen.getByText('Claude Code')).toBeInTheDocument());
    expect(screen.queryByTestId('sub-agent-update-claude-code')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /^sign in$/i })).toBeInTheDocument();
  });
});

describe('SubAgentSettings — update removed the CLI (1018 bench item 5)', () => {
  const goneClaude = (): Entry => makeEntry({
    installed: false, binary_path: null, version: null, ready: false,
    update_needed: false, supports_update: true,
  });

  async function renderAndFailUpdate() {
    api.mockResolvedValue([makeEntry({
      version: '2.1.100 (Claude Code)', ready: false, update_needed: true,
      min_version: '2.1.114', supports_update: true,
    })]);
    render(<SubAgentSettings />);
    await waitFor(() => expect(screen.getByText('Claude Code')).toBeInTheDocument());
    // The daemon dropped its cached detection; the refetch reads "not installed".
    api.mockClear();
    api.mockResolvedValue([goneClaude()]);
    emit('login.failed', {
      slug: 'claude-code', job_id: 'upd1', kind: 'update', return_code: 1,
      reason: 'cli_missing_after_update', verified: false,
      manual_command: 'npm install -g @anthropic-ai/claude-code@latest',
    });
  }

  it('says the CLI is gone, names the npm command, and refetches at once', async () => {
    await renderAndFailUpdate();
    await waitFor(() => expect(api).toHaveBeenCalledWith('/api/v2/settings/sub-agents'));
    // The refetched entry is not installed, so the update block is gone, but
    // the notice must stay: it is the only thing telling the user why. The
    // agent moved to "Add more", which starts open with nothing installed.
    await waitFor(() => expect(screen.getByTestId('sub-agent-add-list')).toContainElement(
      screen.getByTestId('sub-agent-row-claude-code')));
    const notice = screen.getByTestId('sub-agent-update-missing-claude-code');
    expect(notice).toHaveTextContent(/no longer installed/i);
    expect(notice).toHaveTextContent('npm install -g @anthropic-ai/claude-code@latest');
    expect(screen.queryByTestId('sub-agent-update-claude-code')).not.toBeInTheDocument();
  });

  it('the notice stays through a still-missing refetch and clears once the CLI is back', async () => {
    await renderAndFailUpdate();
    await waitFor(() => expect(screen.getByTestId('sub-agent-add-list')).toContainElement(
      screen.getByTestId('sub-agent-row-claude-code')));
    expect(screen.getByTestId('sub-agent-update-missing-claude-code')).toBeInTheDocument();
    // The user reinstalls by hand and clicks Refresh.
    api.mockResolvedValue([makeEntry({ version: '2.1.302', update_needed: false })]);
    fireEvent.click(screen.getByRole('button', { name: /^refresh$/i }));
    await waitFor(() => {
      expect(screen.queryByTestId('sub-agent-update-missing-claude-code')).not.toBeInTheDocument();
    });
  });

  it('renders the missing-CLI notice in Simplified Chinese', async () => {
    localStorage.setItem('orbital.locale', 'zh');
    api.mockResolvedValue([makeEntry({
      version: '2.1.100', ready: false, update_needed: true,
      min_version: '2.1.114', supports_update: true,
    })]);
    render(
      <LocaleProvider>
        <SubAgentSettings />
      </LocaleProvider>,
    );
    await waitFor(() => expect(screen.getByText('Claude Code')).toBeInTheDocument());
    api.mockResolvedValue([goneClaude()]);
    emit('login.failed', {
      slug: 'claude-code', job_id: 'upd1', kind: 'update', return_code: 1,
      reason: 'cli_missing_after_update', verified: false,
    });
    const notice = await screen.findByTestId('sub-agent-update-missing-claude-code');
    expect(notice).toHaveTextContent('已不在本机');
    expect(notice).toHaveTextContent('npm install -g @anthropic-ai/claude-code@latest');
  });

  it('an ordinary update failure still shows the did-not-complete notice', async () => {
    api.mockResolvedValue([makeEntry({
      version: '2.1.100', ready: false, update_needed: true,
      min_version: '2.1.114', supports_update: true,
    })]);
    render(<SubAgentSettings />);
    await waitFor(() => expect(screen.getByText('Claude Code')).toBeInTheDocument());
    await cardListening();
    await openRow('claude-code');
    emit('login.failed', {
      slug: 'claude-code', job_id: 'upd1', kind: 'update', return_code: 1, reason: 'nonzero_exit',
    });
    expect(screen.getByTestId('sub-agent-update-notice-claude-code')).toHaveTextContent(/did not complete/i);
    expect(screen.queryByTestId('sub-agent-update-missing-claude-code')).not.toBeInTheDocument();
  });
});

describe('SubAgentSettings — honest status (2026-11-25)', () => {
  const REFUSAL = 'You do not have a valid license of this product. (#3501)';
  const refused = (overrides: Partial<Entry> = {}): Entry => makeEntry({
    slug: 'antigravity', name: 'Antigravity', version: '1.5.16',
    credentials_configured: true, missing_credentials: [], ready: false,
    not_ready: { reason: 'region_unavailable', detail: REFUSAL }, ...overrides,
  });

  it('a region-refused agent is signed in AND says it is not available, vendor words behind the sign', async () => {
    api.mockResolvedValue([refused()]);
    render(<SubAgentSettings />);
    await waitFor(() => expect(screen.getByText('Antigravity')).toBeInTheDocument());
    const pill = screen.getByTestId('sub-agent-issue-antigravity');
    expect(pill).toHaveTextContent('Not available in your region');
    await openRow('antigravity');
    expect(screen.getByText('Signed in')).toBeInTheDocument();
    expect(screen.queryByText(REFUSAL)).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId('sub-agent-issue-detail-antigravity'));
    expect(screen.getByText(REFUSAL)).toBeInTheDocument();
  });

  it('renders in Simplified Chinese', async () => {
    localStorage.setItem('orbital.locale', 'zh');
    api.mockResolvedValue([refused()]);
    render(
      <LocaleProvider>
        <SubAgentSettings />
      </LocaleProvider>,
    );
    await waitFor(() => expect(screen.getByText('Antigravity')).toBeInTheDocument());
    expect(screen.getByTestId('sub-agent-issue-antigravity')).toHaveTextContent('所在地区不可用');
  });

  it('an unknown reason still reads unavailable; reasons with their own place get no extra pill', async () => {
    api.mockResolvedValue([
      refused({ not_ready: { reason: 'some_new_reason', detail: null } }),
      makeEntry({ slug: 'codex', name: 'Codex', ready: false,
                  not_ready: { reason: 'signed_out', detail: null } }),
      makeEntry({ slug: 'cursor', name: 'Cursor', ready: false, credentials_configured: true,
                  missing_credentials: [], update_needed: true, min_version: '9.0',
                  not_ready: { reason: 'update_needed', detail: null } }),
    ]);
    render(<SubAgentSettings />);
    await waitFor(() => expect(screen.getByText('Antigravity')).toBeInTheDocument());
    expect(screen.getByTestId('sub-agent-issue-antigravity')).toHaveTextContent('Unavailable');
    expect(screen.queryByTestId('sub-agent-issue-codex')).not.toBeInTheDocument();
    expect(screen.queryByTestId('sub-agent-issue-cursor')).not.toBeInTheDocument();
  });

  it('a ready agent shows no issue', async () => {
    api.mockResolvedValue([refused({ ready: true, not_ready: null })]);
    render(<SubAgentSettings />);
    await waitFor(() => expect(screen.getByText('Antigravity')).toBeInTheDocument());
    expect(screen.queryByTestId('sub-agent-issue-antigravity')).not.toBeInTheDocument();
  });

  it('a not-detected agent offers its install command on the "Not installed yet?" line', async () => {
    api.mockResolvedValue([makeEntry({
      slug: 'antigravity', name: 'Antigravity', installed: false, binary_path: null,
      setup_actions: [{ action: 'install_agent', label: 'Install Antigravity', command: 'curl -fsSL https://antigravity.google/cli/install.sh | bash', blocking: true }],
    })]);
    render(<SubAgentSettings />);
    await openRow('antigravity');
    const line = await waitFor(() => screen.getByTestId('sub-agent-install-command-antigravity'));
    expect(line).toHaveTextContent('curl -fsSL https://antigravity.google/cli/install.sh | bash');
    const panel = screen.getByTestId('sub-agent-not-detected-antigravity');
    expect(panel).toHaveTextContent('Not installed yet?');
    expect(panel).toHaveTextContent('Paste into Antigravity');
  });
});

describe('SubAgentSettings — expired sign-in (1018 bench item 9)', () => {
  const expired = (overrides: Partial<Entry> = {}): Entry => makeEntry({
    version: '2.1.302', credentials_configured: true, missing_credentials: [],
    auth_expired: true, ...overrides,
  });

  it('offers Sign in on the row, and opens to the expired note instead of Signed in', async () => {
    api.mockResolvedValue([expired()]);
    render(<SubAgentSettings />);
    await waitFor(() => expect(screen.getByText('Claude Code')).toBeInTheDocument());
    expect(screen.getByTestId('sub-agent-row-action-claude-code')).toHaveTextContent('Sign in');
    await openRow('claude-code');
    expect(screen.queryByText('Signed in')).not.toBeInTheDocument();
    expect(screen.getByTestId('sub-agent-auth-expired-claude-code'))
      .toHaveTextContent('Claude Code rejected its saved sign-in on the last task. Sign in again.');
    expect(screen.getByRole('button', { name: /^sign in$/i })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /^sign out$/i })).not.toBeInTheDocument();
  });

  it('renders in Simplified Chinese', async () => {
    localStorage.setItem('orbital.locale', 'zh');
    api.mockResolvedValue([expired()]);
    render(
      <LocaleProvider>
        <SubAgentSettings />
      </LocaleProvider>,
    );
    await waitFor(() => expect(screen.getByText('Claude Code')).toBeInTheDocument());
    expect(screen.getByRole('button', { name: '登录' })).toBeInTheDocument();
    await openRow('claude-code');
    expect(screen.getByTestId('sub-agent-auth-expired-claude-code')).toHaveTextContent('上次任务中 Claude Code 的登录已失效');
  });

  it('a signed-in agent without the record keeps Logged in and Logout', async () => {
    api.mockResolvedValue([expired({ auth_expired: false })]);
    render(<SubAgentSettings />);
    await waitFor(() => expect(screen.getByText('Claude Code')).toBeInTheDocument());
    await openRow('claude-code');
    expect(screen.getByText('Signed in')).toBeInTheDocument();
    expect(screen.queryByTestId('sub-agent-auth-expired-claude-code')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /^sign out$/i })).toBeInTheDocument();
  });

  it('a logout the CLI refused says so (GitHub #50)', async () => {
    api.mockImplementation(async (path: string, opts?: { method?: string }) => (
      opts?.method === 'POST' && path.endsWith('/logout')
        ? { slug: 'claude-code', return_code: 1, stdout: '', stderr: 'not logged in here' }
        : [expired({ auth_expired: false })]
    ));
    render(<SubAgentSettings />);
    await openRow('claude-code');
    fireEvent.click(await screen.findByRole('button', { name: /^sign out$/i }));
    expect(await screen.findByText('not logged in here')).toBeInTheDocument();
  });
});

describe('SubAgentSettings — Pi', () => {
  function makePiEntry(overrides: Partial<Entry> = {}): Entry {
    return makeEntry({
      slug: 'pi',
      name: 'Pi',
      binary_path: '/opt/homebrew/bin/pi',
      version: '0.85.1',
      credentials_configured: true,
      missing_credentials: [],
      supports_login: false,
      config: {},
      param_schema: {
        model: { allowed: null, default: null },
        effort: { allowed: ['off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'], default: null },
      },
      credentials: [
        { key: 'PI_MODEL_PROVIDER_KEY', label: "Key for the configured model's provider", type: 'model_provider', required: true, configured: true, has_setup_command: false },
      ],
      credential_state: 'unknown',
      ...overrides,
    });
  }

  it('discloses host permissions and asks to verify sign-in in Pi', async () => {
    api.mockResolvedValueOnce([makePiEntry()]);
    render(<SubAgentSettings />);

    await waitFor(() => expect(screen.getByText('Pi')).toBeInTheDocument());
    await openRow('pi');
    expect(screen.getByText("Runs outside Orbital's sandbox")).toBeInTheDocument();
    expect(openHint('sub-agent-host-note-pi')).toHaveTextContent(/user account's permissions/);
    expect(screen.getByText('Verify sign-in in Pi')).toBeInTheDocument();
    expect(openHint('sub-agent-model-hint-pi')).toHaveTextContent(/provider\/model/);
    // Orbital owns neither a Pi login nor a Pi key field.
    expect(screen.queryByRole('button', { name: 'Sign in' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Sign out' })).toBeNull();
    expect(screen.queryByTestId('sub-agent-credentials-pi')).toBeNull();
  });

  it.each([
    ['configured', 'Credentials ready'],
    ['missing', 'No credentials for this model'],
  ] as const)('labels the %s credential state', async (state, label) => {
    api.mockResolvedValueOnce([
      makePiEntry({ credential_state: state, credentials_configured: state === 'configured' }),
    ]);
    render(<SubAgentSettings />);

    await openRow('pi');
    await waitFor(() => expect(screen.getByText(label)).toBeInTheDocument());
    expect(screen.queryByRole('button', { name: 'Sign in' })).toBeNull();
  });

  it('renders the Pi notes in Simplified Chinese', async () => {
    localStorage.setItem('orbital.locale', 'zh');
    api.mockResolvedValueOnce([makePiEntry()]);
    render(
      <LocaleProvider>
        <SubAgentSettings />
      </LocaleProvider>,
    );

    await waitFor(() => expect(screen.getByText('Pi')).toBeInTheDocument());
    await openRow('pi');
    expect(screen.getByText('不受 Orbital 沙箱约束')).toBeInTheDocument();
    expect(openHint('sub-agent-host-note-pi')).toHaveTextContent(/用户账户权限/);
    expect(screen.getByText('请在 Pi 中确认登录状态')).toBeInTheDocument();
    expect(screen.getByText('思考强度')).toBeInTheDocument();
  });

  it('leaves agents without a credential state on their sign-in line', async () => {
    api.mockResolvedValueOnce([makeEntry({ credentials_configured: true, missing_credentials: [] })]);
    render(<SubAgentSettings />);

    await waitFor(() => expect(screen.getByText('Claude Code')).toBeInTheDocument());
    await openRow('claude-code');
    expect(screen.getByText('Signed in')).toBeInTheDocument();
    expect(screen.queryByTestId('sub-agent-host-note-claude-code')).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// Orbital-managed install
// ---------------------------------------------------------------------------

const LIST_PATH = '/api/v2/settings/sub-agents';
// The page's first load carries `?check=1` (spec 200); every later one is bare.
const isList = (path: string) => path.split('?')[0] === LIST_PATH;
const listCallCount = () => api.mock.calls.filter(c => isList(c[0] as string)).length;

describe('SubAgentSettings — Orbital-managed install', () => {
  beforeEach(() => {
    api.mockReset();
    wsHandlers.clear();
  });

  /** List responses are consumed in order; the last one repeats. */
  function mockList(...responses: Entry[][]) {
    const queue = [...responses];
    api.mockImplementation(async (path: string) => {
      // The managed-credentials form probes the global LLM settings to decide
      // whether the provider-key checkbox can work at all.
      if (path === '/api/v2/settings') return { llm: { provider: 'deepseek', api_key_set: true } };
      if (isList(path)) return queue.length > 1 ? queue.shift()! : queue[0];
      if (path.endsWith('/install')) return { job_id: 'job-1', slug: 'dsh', state: 'installing' };
      throw new Error(`unexpected api call: ${path}`);
    });
  }

  it('lists a not-installed agent Orbital can install, with an Install button', async () => {
    mockList([makeDshEntry()]);

    render(<SubAgentSettings />);

    await waitFor(() => expect(screen.getByText('DeepSeek Harness')).toBeInTheDocument());
    expect(screen.getByRole('button', { name: 'Install' })).toBeInTheDocument();
  });

  it('shows a not-installed agent Orbital cannot install as Not detected, without an Install button', async () => {
    mockList([
      makeEntry({ slug: 'claude-code', name: 'Claude Code', installed: true }),
      makeDshEntry({
        slug: 'antigravity',
        name: 'Antigravity',
        // Bring-your-own everywhere: no platform list to be excluded from.
        install: { supported: false, state: 'not_installed', platforms: [] },
      }),
    ]);

    render(<SubAgentSettings />);

    await waitFor(() => expect(screen.getByText('Claude Code')).toBeInTheDocument());
    // Spec 115 D4: Connect, not Install.
    expect(screen.getByTestId('sub-agent-row-action-antigravity')).toHaveTextContent('Connect');
    await openRow('antigravity');
    expect(screen.getByTestId('sub-agent-not-detected-antigravity')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Install' })).not.toBeInTheDocument();
    expect(screen.queryByTestId('sub-agent-install-unsupported-antigravity')).not.toBeInTheDocument();
  });

  it('explains an unsupported platform instead of offering the button', async () => {
    mockList([
      makeDshEntry({
        install: { supported: false, state: 'not_installed', platforms: ['macos', 'linux'] },
      }),
    ]);

    render(<SubAgentSettings />);

    await openRow('dsh');
    await waitFor(() => expect(screen.getByTestId('sub-agent-install-unsupported-dsh')).toHaveTextContent(
      'Not yet supported on this platform.',
    ));
    expect(screen.queryByRole('button', { name: 'Install' })).not.toBeInTheDocument();
  });

  // Spec 127 D3: an Orbital-installed agent that is not installed and cannot
  // be (this host, or a failed run) keeps its card AND gets the locate card
  // beneath it, so a hand-installed launcher can still be wired up.
  it('adds the locate card under an unsupported-platform card (spec 127 D3)', async () => {
    mockList([
      makeDshEntry({
        install: { supported: false, state: 'not_installed', platforms: ['macos', 'linux'] },
      }),
    ]);

    render(<SubAgentSettings />);

    await openRow('dsh');
    // The explanation line stays, with the Connect panel under it.
    await waitFor(() => expect(screen.getByTestId('sub-agent-install-unsupported-dsh')).toBeInTheDocument());
    const row = screen.getByTestId('sub-agent-not-detected-dsh');
    expect(openHint('sub-agent-locate-hint-dsh')).toHaveTextContent(
      'Or point Orbital at a DeepSeek Harness you installed yourself: paste the launcher path (or the YAML an agent returns for it) below.',
    );
    // An ACP server cannot answer a prompt: no copy-a-prompt step.
    expect(row).not.toHaveTextContent('Copy prompt');
    expect(within(row).getByTestId('sub-agent-locate-answer-dsh')).toBeInTheDocument();
  });

  it('adds the locate card under a card whose Orbital install failed (spec 127 D3)', async () => {
    mockList([
      makeDshEntry({
        install: { supported: true, state: 'failed', job_id: 'job-1', platforms: ['macos', 'linux'] },
      }),
    ]);

    render(<SubAgentSettings />);

    await openRow('dsh');
    await waitFor(() => expect(screen.getByTestId('sub-agent-install-error-dsh')).toBeInTheDocument());
    // Retry stays on the row; the panel is the fallback, not a replacement.
    expect(screen.getByRole('button', { name: 'Retry install' })).toBeInTheDocument();
    expect(screen.getByTestId('sub-agent-not-detected-dsh')).toBeInTheDocument();
  });

  it('shows no locate card while an Orbital install is still on offer (spec 127 D3)', async () => {
    mockList([makeDshEntry()]);

    render(<SubAgentSettings />);

    await waitFor(() => expect(screen.getByRole('button', { name: 'Install' })).toBeInTheDocument());
    await openRow('dsh');
    expect(screen.queryByTestId('sub-agent-not-detected-dsh')).not.toBeInTheDocument();
  });

  it('shows no locate card for an installed Orbital-managed agent (spec 127 D3)', async () => {
    mockList([
      makeDshEntry({
        installed: true,
        binary_path: '/data/agents/dsh/node_modules/.bin/dsh-acp-demo',
        install: { supported: true, state: 'installed', platforms: ['macos', 'linux'] },
      }),
    ]);

    render(<SubAgentSettings />);

    await waitFor(() => expect(screen.getByText('DeepSeek Harness')).toBeInTheDocument());
    expect(screen.queryByTestId('sub-agent-not-detected-dsh')).not.toBeInTheDocument();
  });

  it('refetches after a failed install so the locate card appears (spec 127 D3)', async () => {
    mockList(
      [makeDshEntry()],
      [makeDshEntry({
        install: { supported: true, state: 'failed', job_id: 'job-1', platforms: ['macos', 'linux'] },
      })],
    );

    render(<SubAgentSettings />);
    fireEvent.click(await screen.findByRole('button', { name: 'Install' }));
    await waitFor(() =>
      expect(screen.getByTestId('sub-agent-install-spinner-dsh')).toBeInTheDocument(),
    );
    expect(screen.queryByTestId('sub-agent-not-detected-dsh')).not.toBeInTheDocument();

    emit('sub_agent_install_failed', { slug: 'dsh', job_id: 'job-1', error: 'npm ci failed with exit code 1' });

    await waitFor(() => expect(screen.getByTestId('sub-agent-not-detected-dsh')).toBeInTheDocument());
    // The live error text is kept over the generic "failed earlier" line.
    expect(screen.getByTestId('sub-agent-install-error-dsh')).toHaveTextContent(
      'npm ci failed with exit code 1',
    );
  });

  it('POSTs the install route and enters the installing state', async () => {
    mockList([makeDshEntry()]);

    render(<SubAgentSettings />);
    fireEvent.click(await screen.findByRole('button', { name: 'Install' }));

    await waitFor(() =>
      expect(screen.getByTestId('sub-agent-install-spinner-dsh')).toBeInTheDocument(),
    );
    expect(api).toHaveBeenCalledWith(`${LIST_PATH}/dsh/install`, { method: 'POST' });
    expect(screen.getByText('Installing...')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Install' })).not.toBeInTheDocument();
  });

  it('shows the latest progress line from the install job', async () => {
    mockList([makeDshEntry()]);

    render(<SubAgentSettings />);
    fireEvent.click(await screen.findByRole('button', { name: 'Install' }));
    await waitFor(() =>
      expect(screen.getByTestId('sub-agent-install-spinner-dsh')).toBeInTheDocument(),
    );

    emit('sub_agent_install_progress', { slug: 'dsh', job_id: 'job-1', line: 'added 12 packages' });
    expect(screen.getByTestId('sub-agent-install-progress-dsh')).toHaveTextContent(
      'added 12 packages',
    );

    emit('sub_agent_install_progress', { slug: 'dsh', job_id: 'job-1', line: 'added 480 packages' });
    expect(screen.getByTestId('sub-agent-install-progress-dsh')).toHaveTextContent(
      'added 480 packages',
    );
  });

  it('does not re-enter the installing state when the job fails before the POST resolves', async () => {
    // Spec 127 V4 on Windows (2026-10-22): the preflight ("no node on PATH")
    // fails within milliseconds, so `sub_agent_install_failed` reaches the
    // card over the WS before the 202 does. The spinner must not come back
    // beside the error.
    let resolvePost: (v: unknown) => void = () => {};
    api.mockImplementation(async (path: string) => {
      if (path === '/api/v2/settings') return { llm: { provider: 'deepseek', api_key_set: true } };
      if (isList(path)) return [makeDshEntry()];
      if (path.endsWith('/install')) return new Promise(r => { resolvePost = r; });
      throw new Error(`unexpected api call: ${path}`);
    });

    render(<SubAgentSettings />);
    fireEvent.click(await screen.findByRole('button', { name: 'Install' }));

    emit('sub_agent_install_failed', { slug: 'dsh', job_id: 'job-1', error: 'needs Node.js 20.12+' });
    await act(async () => {
      resolvePost({ job_id: 'job-1', slug: 'dsh', state: 'installing' });
    });

    expect(screen.getByTestId('sub-agent-install-error-dsh')).toHaveTextContent('needs Node.js 20.12+');
    expect(screen.queryByTestId('sub-agent-install-spinner-dsh')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Retry install' })).toBeInTheDocument();
  });

  it('ignores install events for a different agent', async () => {
    mockList([makeDshEntry()]);

    render(<SubAgentSettings />);
    await screen.findByRole('button', { name: 'Install' });

    emit('sub_agent_install_progress', { slug: 'other', job_id: 'job-9', line: 'noise' });
    expect(screen.queryByTestId('sub-agent-install-progress-dsh')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Install' })).toBeInTheDocument();
  });

  it('refetches the list when the install job completes', async () => {
    mockList(
      [makeDshEntry()],
      [makeDshEntry({
        installed: true,
        binary_path: '/data/agents/dsh/node_modules/.bin/dsh-acp-demo',
        version: '1.0.0',
        install: { supported: true, state: 'installed', platforms: ['macos', 'linux'] },
      })],
    );

    render(<SubAgentSettings />);
    fireEvent.click(await screen.findByRole('button', { name: 'Install' }));
    await waitFor(() =>
      expect(screen.getByTestId('sub-agent-install-spinner-dsh')).toBeInTheDocument(),
    );

    emit('sub_agent_install_done', { slug: 'dsh', job_id: 'job-1', version: '1.0.0' });

    await waitFor(() => expect(listCallCount()).toBe(2));
    // It moved up into the installed list, still open where it landed.
    await waitFor(() => expect(screen.getByTestId('sub-agent-installed-list'))
      .toContainElement(screen.getByTestId('sub-agent-row-dsh')));
    expect(screen.getByTestId('sub-agent-row-dsh')).toHaveAttribute('data-open', 'true');
    expect(screen.queryByTestId('sub-agent-install-dsh')).not.toBeInTheDocument();
  });

  it('surfaces a failed install with a retry', async () => {
    mockList([makeDshEntry()]);

    render(<SubAgentSettings />);
    fireEvent.click(await screen.findByRole('button', { name: 'Install' }));
    await waitFor(() =>
      expect(screen.getByTestId('sub-agent-install-spinner-dsh')).toBeInTheDocument(),
    );

    emit('sub_agent_install_failed', {
      slug: 'dsh', job_id: 'job-1', error: 'node 18.20.0 is older than the required 20.12',
    });

    expect(screen.getByTestId('sub-agent-install-error-dsh')).toHaveTextContent(
      'node 18.20.0 is older than the required 20.12',
    );
    expect(screen.getByRole('button', { name: 'Retry install' })).toBeInTheDocument();
  });

  it('explains a failure that happened before the page loaded', async () => {
    mockList([
      makeDshEntry({
        install: { supported: true, state: 'failed', job_id: 'job-1', platforms: ['macos', 'linux'] },
      }),
    ]);

    render(<SubAgentSettings />);

    await openRow('dsh');
    await waitFor(() => expect(screen.getByTestId('sub-agent-install-error-dsh')).toHaveTextContent(
      'The last install attempt failed.',
    ));
    expect(screen.getByRole('button', { name: 'Retry install' })).toBeInTheDocument();
  });

  it('resumes the progress display for a job already running at mount', async () => {
    // Page refresh mid-install: the entry carries the state, so the card must
    // not wait for the next WS line to look busy.
    mockList([
      makeDshEntry({
        install: {
          supported: true, state: 'installing', job_id: 'job-1',
          platforms: ['macos', 'linux'],
        },
      }),
    ]);

    render(<SubAgentSettings />);

    await waitFor(() =>
      expect(screen.getByTestId('sub-agent-install-spinner-dsh')).toBeInTheDocument(),
    );
    expect(screen.queryByRole('button', { name: 'Install' })).not.toBeInTheDocument();
    expect(api).not.toHaveBeenCalledWith(`${LIST_PATH}/dsh/install`, { method: 'POST' });
  });

  it('surfaces a rejected install request inline', async () => {
    api.mockImplementation(async (path: string) => {
      // The managed-credentials form probes the global LLM settings to decide
      // whether the provider-key checkbox can work at all.
      if (path === '/api/v2/settings') return { llm: { provider: 'deepseek', api_key_set: true } };
      if (isList(path)) return [makeDshEntry()];
      throw new Error('install already running for dsh');
    });

    render(<SubAgentSettings />);
    fireEvent.click(await screen.findByRole('button', { name: 'Install' }));

    await waitFor(() =>
      expect(screen.getByTestId('sub-agent-install-error-dsh')).toHaveTextContent(
        'install already running for dsh',
      ),
    );
    expect(screen.getByRole('button', { name: 'Retry install' })).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// Orbital-held API credentials + silent-until-done copy
// ---------------------------------------------------------------------------

describe('SubAgentSettings — managed credentials', () => {
  beforeEach(() => {
    api.mockReset();
    wsHandlers.clear();
  });

  const installedDsh = (overrides: Partial<Entry> = {}) => makeDshEntry({
    installed: true,
    binary_path: '/data/agents/dsh/node_modules/.bin/dsh-acp-demo',
    version: '1.0.0',
    install: { supported: true, state: 'installed', platforms: ['macos', 'linux'] },
    ...overrides,
  });

  it('renders a key field per declared credential for an agent with no login flow', async () => {
    api.mockResolvedValue([installedDsh()]);

    render(<SubAgentSettings />);
    await openRow('dsh');

    await waitFor(() => expect(screen.getByTestId('sub-agent-credentials-dsh')).toBeInTheDocument());
    expect(screen.getByTestId('sub-agent-cred-input-DEEPSEEK_API_KEY')).toHaveAttribute(
      'type', 'password',
    );
    expect(screen.getByTestId('sub-agent-cred-input-DEEPSEEK_BASE_URL')).toBeInTheDocument();
    // Required vs optional comes from the manifest, and the region-lock hint
    // rides the base-URL key.
    expect(screen.getByText(/DeepSeek API Base URL/)).toHaveTextContent('(optional)');
    expect(openHint('sub-agent-cred-hint-DEEPSEEK_BASE_URL')).toHaveTextContent(/region-locked/);
  });

  it('stays hidden for an agent with an interactive login flow', async () => {
    api.mockResolvedValue([
      makeEntry({
        slug: 'claude-code',
        name: 'Claude Code',
        supports_login: true,
        credentials: [{
          key: 'claude_auth',
          label: 'Claude subscription',
          type: 'oauth_cli',
          required: true,
          configured: false,
          has_setup_command: true,
        }],
      }),
    ]);

    render(<SubAgentSettings />);
    await openRow('claude-code');

    await waitFor(() => expect(screen.getByText('Claude Code')).toBeInTheDocument());
    expect(screen.queryByTestId('sub-agent-credentials-claude-code')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /^sign in$/i })).toBeInTheDocument();
  });

  it('leaves out a credential the agent ingests through its own CLI', async () => {
    // `has_setup_command` is the manifest's own signal that the key goes in
    // via the agent's login command, not a form Orbital renders.
    api.mockResolvedValue([installedDsh({
      credentials: [
        { key: 'DEEPSEEK_API_KEY', label: 'DeepSeek API Key', type: 'secret', required: true, configured: false },
        { key: 'CLI_OWNED_KEY', label: 'CLI-owned key', type: 'secret', required: false, configured: false, has_setup_command: true },
      ],
    })]);

    render(<SubAgentSettings />);
    await openRow('dsh');

    await waitFor(() => expect(screen.getByTestId('sub-agent-credentials-dsh')).toBeInTheDocument());
    expect(screen.getByTestId('sub-agent-cred-input-DEEPSEEK_API_KEY')).toBeInTheDocument();
    expect(screen.queryByTestId('sub-agent-cred-input-CLI_OWNED_KEY')).not.toBeInTheDocument();
  });

  it('falls back to the missing-credential keys when the daemon declares none', async () => {
    api.mockResolvedValue([installedDsh({
      credentials: undefined,
      missing_credentials: ['DEEPSEEK_API_KEY'],
    })]);

    render(<SubAgentSettings />);
    await openRow('dsh');

    await waitFor(() => expect(screen.getByTestId('sub-agent-credentials-dsh')).toBeInTheDocument());
    expect(screen.getByTestId('sub-agent-cred-input-DEEPSEEK_API_KEY')).toBeInTheDocument();
    expect(screen.queryByTestId('sub-agent-cred-input-DEEPSEEK_BASE_URL')).not.toBeInTheDocument();
  });

  it('POSTs a typed key as a write-only value', async () => {
    api.mockImplementation(async (path: string) => {
      // The managed-credentials form probes the global LLM settings to decide
      // whether the provider-key checkbox can work at all.
      if (path === '/api/v2/settings') return { llm: { provider: 'deepseek', api_key_set: true } };
      if (isList(path)) return [installedDsh()];
      return { slug: 'dsh', key: 'DEEPSEEK_API_KEY', set: true, masked: 'sk-1...cdef' };
    });

    render(<SubAgentSettings />);
    await openRow('dsh');
    const input = await screen.findByTestId('sub-agent-cred-input-DEEPSEEK_API_KEY');
    fireEvent.change(input, { target: { value: 'sk-12345678abcdef' } });
    fireEvent.click(screen.getByTestId('sub-agent-cred-save-DEEPSEEK_API_KEY'));

    await waitFor(() => expect(api).toHaveBeenCalledWith(`${LIST_PATH}/dsh/credential`, {
      method: 'POST',
      body: JSON.stringify({ key: 'DEEPSEEK_API_KEY', value: 'sk-12345678abcdef' }),
    }));
    // The field is cleared: the daemon never gives key text back.
    await waitFor(() => expect(
      screen.getByTestId('sub-agent-cred-input-DEEPSEEK_API_KEY'),
    ).toHaveValue(''));
  });

  it('sends use_llm_provider_key instead of a value when the box is checked', async () => {
    api.mockImplementation(async (path: string) => {
      // The managed-credentials form probes the global LLM settings to decide
      // whether the provider-key checkbox can work at all.
      if (path === '/api/v2/settings') return { llm: { provider: 'deepseek', api_key_set: true } };
      if (isList(path)) return [installedDsh()];
      return { slug: 'dsh', key: 'DEEPSEEK_API_KEY', set: true, masked: 'sk-1...cdef' };
    });

    render(<SubAgentSettings />);
    await openRow('dsh');
    fireEvent.click(await screen.findByTestId('sub-agent-cred-provider-dsh'));
    // With the provider key selected there is nothing to type.
    expect(screen.getByTestId('sub-agent-cred-input-DEEPSEEK_API_KEY')).toBeDisabled();
    fireEvent.click(screen.getByTestId('sub-agent-cred-save-DEEPSEEK_API_KEY'));

    await waitFor(() => expect(api).toHaveBeenCalledWith(`${LIST_PATH}/dsh/credential`, {
      method: 'POST',
      body: JSON.stringify({ key: 'DEEPSEEK_API_KEY', use_llm_provider_key: true }),
    }));
  });

  it('surfaces a 409 from the provider-key path inline', async () => {
    api.mockImplementation(async (path: string) => {
      // The managed-credentials form probes the global LLM settings to decide
      // whether the provider-key checkbox can work at all.
      if (path === '/api/v2/settings') return { llm: { provider: 'deepseek', api_key_set: true } };
      if (isList(path)) return [installedDsh()];
      throw new Error("the global LLM key belongs to provider 'kimi', not deepseek");
    });

    render(<SubAgentSettings />);
    await openRow('dsh');
    fireEvent.click(await screen.findByTestId('sub-agent-cred-provider-dsh'));
    fireEvent.click(screen.getByTestId('sub-agent-cred-save-DEEPSEEK_API_KEY'));

    await waitFor(() => expect(
      screen.getByTestId('sub-agent-cred-error-DEEPSEEK_API_KEY'),
    ).toHaveTextContent("belongs to provider 'kimi'"));
  });

  it('offers the provider-key box only to agents declaring that credential', async () => {
    api.mockResolvedValue([installedDsh({
      slug: 'other-agent',
      name: 'Other Agent',
      credentials: [
        { key: 'OTHER_API_KEY', label: 'Other API Key', type: 'secret', required: true, configured: false },
      ],
      missing_credentials: ['OTHER_API_KEY'],
    })]);

    render(<SubAgentSettings />);
    await openRow('other-agent');

    await waitFor(() =>
      expect(screen.getByTestId('sub-agent-credentials-other-agent')).toBeInTheDocument(),
    );
    expect(screen.getByTestId('sub-agent-cred-input-OTHER_API_KEY')).toBeInTheDocument();
    expect(screen.queryByTestId('sub-agent-cred-provider-other-agent')).not.toBeInTheDocument();
  });

  it('offers removal of a stored credential and no CLI logout', async () => {
    api.mockImplementation(async (path: string) => {
      // The managed-credentials form probes the global LLM settings to decide
      // whether the provider-key checkbox can work at all.
      if (path === '/api/v2/settings') return { llm: { provider: 'deepseek', api_key_set: true } };
      if (isList(path)) {
        return [installedDsh({
          credentials_configured: true,
          missing_credentials: [],
          credentials: [
            { key: 'DEEPSEEK_API_KEY', label: 'DeepSeek API Key', type: 'secret', required: true, configured: true },
          ],
        })];
      }
      return { slug: 'dsh', key: 'DEEPSEEK_API_KEY', set: false };
    });

    render(<SubAgentSettings />);
    await openRow('dsh');

    await waitFor(() => expect(screen.getByText('Stored')).toBeInTheDocument());
    // Logout drives the agent's own CLI; dsh has none.
    expect(screen.queryByRole('button', { name: /sign out/i })).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId('sub-agent-cred-remove-DEEPSEEK_API_KEY'));
    await waitFor(() => expect(api).toHaveBeenCalledWith(
      `${LIST_PATH}/dsh/credential/DEEPSEEK_API_KEY`,
      { method: 'DELETE' },
    ));
  });

  it('says so when the agent reports no tool activity', async () => {
    api.mockResolvedValue([installedDsh()]);

    render(<SubAgentSettings />);
    await openRow('dsh');

    await waitFor(() => expect(screen.getByTestId('sub-agent-silent-note-dsh')).toHaveTextContent(
      'Runs silently — activity appears only in the final answer.',
    ));
  });

  it('leaves the silent note off agents that do report tool activity', async () => {
    api.mockResolvedValue([installedDsh({ emits_tool_activity: true })]);

    render(<SubAgentSettings />);
    await openRow('dsh');

    await waitFor(() => expect(screen.getByText('DeepSeek Harness')).toBeInTheDocument());
    expect(screen.queryByTestId('sub-agent-silent-note-dsh')).not.toBeInTheDocument();
  });
});

// Codex used to be API-key-only in the UI: `codex login` (ChatGPT sign-in, the
// way most people use Codex) was advertised by the daemon but no button ever
// called it. Found on Windows v0.16.0: a signed-out codex could only be fixed
// from a terminal.
describe('SubAgentSettings — Codex sign-in', () => {
  async function renderSignedOutCodex() {
    api.mockResolvedValue([
      makeEntry({
        slug: 'codex',
        name: 'Codex',
        installed: true,
        credentials_configured: false,
        supports_login: true,
      }),
    ]);
    render(<SubAgentSettings />);
    await waitFor(() => expect(screen.getByText('Codex')).toBeInTheDocument());
    await openRow('codex');
  }

  it('offers ChatGPT login alongside the API key', async () => {
    await renderSignedOutCodex();
    expect(screen.getByRole('button', { name: 'Sign in' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Set API Key' })).toBeInTheDocument();
  });

  it('links the sign-in page, not the local callback server', async () => {
    await renderSignedOutCodex();
    // The card subscribes to login.progress in an effect; on a slow runner the
    // first paint can land before that effect, and an event emitted then is
    // simply dropped (CI run 38146434946). Wait for the subscription, and read
    // the link back through waitFor like the other WS-driven assertions.
    await waitFor(() => expect(wsHandlers.get('login.progress')?.size ?? 0).toBeGreaterThan(0));
    emit('login.progress', {
      slug: 'codex', job_id: 'job-c',
      line: 'Starting local login server on http://localhost:1455.',
    });
    expect(screen.queryByTestId('sub-agent-login-url-codex')).not.toBeInTheDocument();
    emit('login.progress', {
      slug: 'codex', job_id: 'job-c',
      line: 'https://auth.openai.com/oauth/authorize?response_type=code&client_id=app_X.',
    });
    await waitFor(() =>
      expect(screen.getByTestId('sub-agent-login-url-codex')).toHaveAttribute(
        'href',
        'https://auth.openai.com/oauth/authorize?response_type=code&client_id=app_X',
      ),
    );
  });

  it('does not show Login once codex is signed in', async () => {
    api.mockResolvedValue([
      makeEntry({ slug: 'codex', name: 'Codex', installed: true,
                  credentials_configured: true, supports_login: true }),
    ]);
    render(<SubAgentSettings />);
    await waitFor(() => expect(screen.getByText('Codex')).toBeInTheDocument());
    expect(screen.queryByRole('button', { name: 'Sign in' })).not.toBeInTheDocument();
    await openRow('codex');
    expect(screen.queryByRole('button', { name: 'Sign in' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Set API Key' })).not.toBeInTheDocument();
  });
});

describe('SubAgentSettings — desktop app sources', () => {
  beforeEach(() => {
    api.mockReset();
    wsHandlers.clear();
  });

  const DSH_URL = 'https://download.deepseek.com/desktop/dsh-latest-macos-arm64.dmg';

  function mockEntries(entries: Entry[]) {
    api.mockImplementation(async (path: string) => {
      if (path === '/api/v2/settings') return { llm: { provider: 'opencode', api_key_set: true } };
      if (isList(path)) return entries;
      throw new Error(`unexpected api call: ${path}`);
    });
  }

  /** dsh as the daemon reports it now: found inside DSH Desktop, ACP. */
  function desktopDsh(overrides: Record<string, unknown> = {}): Entry {
    return makeDshEntry({
      installed: true,
      binary_path: '/Applications/DeepSeek Harness.app/Contents/Resources/runtime/cli/bin/dsh',
      version: '0.2.1-rc.3',
      ready: true,
      credentials_configured: true,
      missing_credentials: [],
      install: { supported: false, state: 'installed', platforms: [] },
      emits_tool_activity: true,
      ...overrides,
      // Fields the shared Entry type predates.
      ...({
        source: { kind: 'desktop_app', label: 'DeepSeek Harness',
                  app_path: '/Applications/DeepSeek Harness.app', app_version: '0.2.1-rc.3' },
        handshake: { state: 'ok', detail: null },
        desktop_app: { label: 'DeepSeek Harness', download_url: DSH_URL },
        ...overrides,
      } as Partial<Entry>),
    });
  }

  it('a not-detected desktop-app agent leads with the vendor download link', async () => {
    mockEntries([makeDshEntry({
      install: { supported: false, state: 'not_installed', platforms: [] },
      ...({ desktop_app: { label: 'DeepSeek Harness', download_url: DSH_URL } } as Partial<Entry>),
    })]);
    render(<SubAgentSettings />);
    await openRow('dsh');
    const row = await screen.findByTestId('sub-agent-not-detected-dsh');
    const link = within(row).getByRole('link', { name: 'Install DeepSeek Harness' });
    expect(link).toHaveAttribute('href', DSH_URL);
    expect(link).toHaveAttribute('target', '_blank');
    expect(row).toHaveTextContent('Not installed yet?');
    // The path box is there, its wording for an app behind the ⓘ; an app
    // cannot answer a prompt, so there is no copy-a-prompt step.
    expect(openHint('sub-agent-locate-hint-dsh')).toHaveTextContent('Installed somewhere else? Paste the path to DeepSeek Harness');
    expect(row).not.toHaveTextContent('Copy prompt');
    expect(within(row).getByTestId('sub-agent-locate-answer-dsh')).toBeInTheDocument();
  });

  it('names the desktop app a detected agent comes from', async () => {
    mockEntries([desktopDsh()]);
    render(<SubAgentSettings />);
    await openRow('dsh');
    const chip = await screen.findByTestId('sub-agent-source-dsh');
    expect(chip).toHaveTextContent('From the DeepSeek Harness app');
    expect(chip).toHaveAttribute('title', '/Applications/DeepSeek Harness.app · 0.2.1-rc.3');
    expect(screen.queryByTestId('sub-agent-handshake-failed-dsh')).not.toBeInTheDocument();
    expect(screen.queryByTestId('sub-agent-silent-note-dsh')).not.toBeInTheDocument();
  });

  it('a key the desktop app holds is named, not offered as a field', async () => {
    mockEntries([desktopDsh({
      credentials: [
        { key: 'DEEPSEEK_API_KEY', label: 'DeepSeek API Key', type: 'secret', required: true,
          configured: true, has_setup_command: false, stored_by: 'DeepSeek Harness' },
        { key: 'DEEPSEEK_BASE_URL', label: 'DeepSeek API Base URL', type: 'secret', required: false,
          configured: false, has_setup_command: false, stored_by: null },
      ],
    })]);
    render(<SubAgentSettings />);
    await openRow('dsh');
    const owned = await screen.findByTestId('sub-agent-cred-stored-by-DEEPSEEK_API_KEY');
    expect(owned).toHaveTextContent('Saved in DeepSeek Harness');
    fireEvent.click(within(owned).getByRole('button'));
    expect(owned).toHaveTextContent('DeepSeek Harness uses its own copy of this key, so change it there.');
    expect(screen.queryByTestId('sub-agent-cred-input-DEEPSEEK_API_KEY')).not.toBeInTheDocument();
    // A key nobody else holds keeps Orbital's field.
    expect(screen.getByTestId('sub-agent-cred-input-DEEPSEEK_BASE_URL')).toBeInTheDocument();
  });

  it('a failed handshake says so in the agent\'s words and opens the locate row', async () => {
    mockEntries([desktopDsh({
      ready: false,
      handshake: { state: 'failed', detail: 'error: --profile <name> is required' },
    })]);
    render(<SubAgentSettings />);
    // The row's one signal is Fix; opening it leads with the problem.
    expect(await screen.findByTestId('sub-agent-row-action-dsh')).toHaveTextContent('Fix');
    fireEvent.click(screen.getByTestId('sub-agent-row-action-dsh'));
    const note = await screen.findByTestId('sub-agent-handshake-failed-dsh');
    expect(note).toHaveTextContent('DeepSeek Harness was found, but it did not answer Orbital, so it cannot be used yet.');
    expect(note).toHaveTextContent('error: --profile <name> is required');
    const panel = screen.getByTestId('sub-agent-not-detected-dsh');
    expect(openHint('sub-agent-locate-hint-dsh')).toHaveTextContent('Point Orbital at a different copy of DeepSeek Harness');
    // Fix is not an install: no "Not installed yet?" line.
    expect(panel).not.toHaveTextContent('Not installed yet?');
  });

  it('Change location opens the locate row under a working card and closes it again', async () => {
    mockEntries([desktopDsh()]);
    render(<SubAgentSettings />);
    await openRow('dsh');
    const change = await screen.findByTestId('sub-agent-locate-change-dsh');
    expect(screen.queryByTestId('sub-agent-not-detected-dsh')).not.toBeInTheDocument();
    fireEvent.click(change);
    expect(screen.getByTestId('sub-agent-not-detected-dsh')).not.toHaveTextContent('Not installed yet?');
    expect(openHint('sub-agent-locate-hint-dsh')).toHaveTextContent(
      'Point Orbital at a different copy of DeepSeek Harness');
    fireEvent.click(screen.getByTestId('sub-agent-locate-cancel-dsh'));
    expect(screen.queryByTestId('sub-agent-not-detected-dsh')).not.toBeInTheDocument();
    expect(screen.getByTestId('sub-agent-locate-change-dsh')).toBeInTheDocument();
  });

  it('dsh on its own providers: no key pill, a providers note, dsh-labelled models', async () => {
    mockEntries([desktopDsh({
      credentials: [
        { key: 'DEEPSEEK_API_KEY', label: 'DeepSeek API Key', type: 'secret', required: false,
          configured: false, has_setup_command: false, stored_by: null },
        { key: 'DEEPSEEK_BASE_URL', label: 'DeepSeek API Base URL', type: 'secret', required: false,
          configured: false, has_setup_command: false, stored_by: null },
      ],
      config: { model: 'opencode-go/deepseek-v4-pro' },
      param_schema: {
        model: {
          allowed: ['opencode-go/deepseek-v4-flash', 'opencode-go/deepseek-v4-pro'],
          default: null,
          labels: {
            'opencode-go/deepseek-v4-flash': 'OpenCode Go · DeepSeek V4 Flash',
            'opencode-go/deepseek-v4-pro': 'OpenCode Go · DeepSeek V4 Pro',
          },
        },
        effort: { allowed: ['off', 'high', 'max'], default: null,
                  labels: { off: 'Off', high: 'High', max: 'Max' } },
      },
    })]);
    render(<SubAgentSettings />);
    await openRow('dsh');
    await screen.findByTestId('sub-agent-host-note-dsh');
    expect(openHint('sub-agent-host-note-dsh')).toHaveTextContent(
      'Providers, keys and sign-ins are set up in DeepSeek Harness');
    // Whether dsh can serve a task is dsh's call: no "API key needed" pill.
    expect(screen.queryByText('API key needed')).not.toBeInTheDocument();
    expect(screen.queryByText('API key saved')).not.toBeInTheDocument();
    const [model] = screen.getAllByRole('combobox') as HTMLSelectElement[];
    expect(model.value).toBe('opencode-go/deepseek-v4-pro');
    expect(within(model).getByRole('option', { name: 'OpenCode Go · DeepSeek V4 Flash' })).toBeInTheDocument();
    // dsh offers no "low" for this route, so neither does the card.
    expect(screen.queryByRole('option', { name: 'low' })).not.toBeInTheDocument();
  });

  it('renders the desktop-app strings in Simplified Chinese', async () => {
    localStorage.setItem('orbital.locale', 'zh');
    mockEntries([desktopDsh({
      credentials: [
        { key: 'DEEPSEEK_API_KEY', label: 'DeepSeek API Key', type: 'secret', required: true,
          configured: true, has_setup_command: false, stored_by: 'DeepSeek Harness' },
      ],
    })]);
    render(<LocaleProvider><SubAgentSettings /></LocaleProvider>);
    await openRow('dsh');
    expect(await screen.findByTestId('sub-agent-source-dsh')).toHaveTextContent('来自 DeepSeek Harness 应用');
    expect(screen.getByTestId('sub-agent-cred-stored-by-DEEPSEEK_API_KEY')).toHaveTextContent(
      '已保存在 DeepSeek Harness 中');
    expect(screen.getByTestId('sub-agent-locate-change-dsh')).toHaveTextContent('更改位置');
  });

  /** Kimi Code as the daemon reports it with the desktop app installed and
   *  the npm CLI missing: bring-your-own, so the locate row, never "installed". */
  const KIMI_INSTALL = 'npm install -g @moonshot-ai/kimi-code';
  function kimiMissing(overrides: Record<string, unknown> = {}): Entry {
    return makeEntry({
      slug: 'kimi-code', name: 'Kimi Code', installed: false, binary_path: null,
      version: null, ready: false, credentials_configured: false,
      missing_credentials: ['kimi_auth'],
      install: { supported: false, state: 'not_installed', platforms: [] },
      setup_actions: [{ action: 'install_agent', label: 'Install Kimi Code',
                        command: KIMI_INSTALL, blocking: true }],
      ...({
        companion_app: { label: 'Kimi Code', app_path: '/Applications/Kimi Code.app',
                         app_version: '1.0.4' },
        ...overrides,
      } as Partial<Entry>),
    });
  }

  it('a found companion app leads the row with one line and the CLI install command', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.assign(navigator, { clipboard: { writeText } });
    mockEntries([kimiMissing()]);
    render(<SubAgentSettings />);
    await openRow('kimi-code');
    const row = await screen.findByTestId('sub-agent-not-detected-kimi-code');
    const block = within(row).getByTestId('sub-agent-companion-kimi-code');
    expect(block).toHaveTextContent(
      'Kimi Code app found. Install the command-line part to use it here.');
    expect(within(block).getByTestId('sub-agent-companion-command-kimi-code'))
      .toHaveTextContent(KIMI_INSTALL);
    fireEvent.click(within(block).getByTestId('sub-agent-companion-copy-kimi-code'));
    await waitFor(() => expect(writeText).toHaveBeenCalledWith(KIMI_INSTALL));
    expect(await within(block).findByText('Copied')).toBeInTheDocument();
    // Still not installed, and the paste flow stays below.
    expect(within(row).getByTestId('sub-agent-locate-answer-kimi-code')).toBeInTheDocument();
    // No download link: the app is already there.
    expect(within(row).queryByTestId('sub-agent-desktop-install-kimi-code')).not.toBeInTheDocument();
  });

  it('without the app the row is the plain locate card', async () => {
    mockEntries([kimiMissing({ companion_app: null })]);
    render(<SubAgentSettings />);
    await openRow('kimi-code');
    const row = await screen.findByTestId('sub-agent-not-detected-kimi-code');
    expect(within(row).queryByTestId('sub-agent-companion-kimi-code')).not.toBeInTheDocument();
    expect(row).not.toHaveTextContent('app found');
  });

  it('renders the companion line in Simplified Chinese', async () => {
    localStorage.setItem('orbital.locale', 'zh');
    mockEntries([kimiMissing()]);
    render(<LocaleProvider><SubAgentSettings /></LocaleProvider>);
    await openRow('kimi-code');
    expect(await screen.findByTestId('sub-agent-companion-kimi-code')).toHaveTextContent(
      '已找到 Kimi Code 应用，安装命令行组件后即可在这里使用。');
    expect(screen.getByTestId('sub-agent-companion-copy-kimi-code')).toHaveTextContent('复制');
  });
});

// Spec 136 A.2: Settings shows the last sweep at once; when the daemon's
// background sweep (or a late model list) changes it, `sub_agents.updated`
// arrives and the list refetches without dropping back to the spinner.
describe('SubAgentSettings — background status updates (spec 136)', () => {
  it('asks for a check on mount only; the push-driven refetch asks nothing (spec 200)', async () => {
    api.mockReset();
    api.mockResolvedValue([makeEntry()]);
    render(<SubAgentSettings />);
    await waitFor(() => expect(screen.getByText('Claude Code')).toBeInTheDocument());
    const listCalls = () => api.mock.calls.map(c => c[0] as string).filter(isList);
    expect(listCalls()).toEqual(['/api/v2/settings/sub-agents?check=1']);

    emit('sub_agents.updated', { reason: 'status' });
    await waitFor(() => expect(listCalls()).toHaveLength(2));
    expect(listCalls()[1]).toBe('/api/v2/settings/sub-agents');
  });

  it('refetches on sub_agents.updated and keeps the cards up meanwhile', async () => {
    let settle: (value: unknown) => void = () => {};
    api.mockResolvedValueOnce([makeEntry({ credentials_configured: false })]);
    render(<SubAgentSettings />);
    await waitFor(() => expect(screen.getByText('Claude Code')).toBeInTheDocument());
    await openRow('claude-code');
    expect(screen.getByText('Not signed in')).toBeInTheDocument();

    api.mockImplementationOnce(() => new Promise((resolve) => { settle = resolve; }));
    emit('sub_agents.updated', { reason: 'status' });
    expect(api).toHaveBeenLastCalledWith('/api/v2/settings/sub-agents');
    expect(screen.getByText('Claude Code')).toBeInTheDocument();
    expect(screen.queryByText('Loading sub-agents...')).toBeNull();

    await act(async () => {
      settle([makeEntry({ credentials_configured: true, missing_credentials: [] })]);
    });
    await waitFor(() => expect(screen.getByText('Signed in')).toBeInTheDocument());
  });

  it('stops listening when unmounted', async () => {
    api.mockResolvedValueOnce([makeEntry()]);
    const { unmount } = render(<SubAgentSettings />);
    await waitFor(() => expect(screen.getByText('Claude Code')).toBeInTheDocument());
    expect(wsHandlers.get('sub_agents.updated')?.size ?? 0).toBe(1);
    unmount();
    expect(wsHandlers.get('sub_agents.updated')?.size ?? 0).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// Spec 212 — several accounts under one agent (Claude Code and Codex)
// ---------------------------------------------------------------------------

describe('SubAgentSettings — accounts (spec 212)', () => {
  interface Acct {
    id: string; label: string | null; email: string | null; plan: string | null;
    signed_in: boolean; unverified: boolean; auth_expired: boolean; is_default: boolean;
  }
  const acct = (id: string, o: Partial<Acct> = {}): Acct => ({
    id, label: null, email: null, plan: null, signed_in: true, unverified: false,
    auth_expired: false, is_default: false, ...o,
  });
  const HOME = acct('home', { email: 'me@example.com', is_default: true });
  const B = acct('b', { label: '林小舟', email: 'lin@gmail.com' });

  const signedIn = (accounts: Acct[] | undefined, canAdd: boolean | undefined = true, o: Partial<Entry> = {}) => ({
    ...makeEntry({ credentials_configured: true, missing_credentials: [], ...o }),
    ...(accounts ? { accounts } : {}),
    ...(canAdd === undefined ? {} : { can_add_account: canAdd }),
  });

  let posts: string[] = [];
  function mount(entry: () => unknown, post: (path: string) => unknown = () => ({})) {
    posts = [];
    api.mockImplementation(async (path: string, opts?: { method?: string }) => {
      if (path === '/api/v2/agents/available') return [];
      if (opts?.method === 'POST') { posts.push(path); return post(path); }
      return [entry()];
    });
    render(<SubAgentSettings />);
  }
  const card = async () => {
    await waitFor(() => expect(screen.getByText('Claude Code')).toBeInTheDocument());
    await openRow('claude-code');
  };

  afterEach(() => { posts = []; });

  it("one account: today's card plus Add account, and nothing else", async () => {
    mount(() => signedIn([HOME]));
    await card();
    expect(screen.getByRole('button', { name: /^sign out$/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Add account' })).toBeInTheDocument();
    expect(screen.queryByTestId('sub-agent-accounts-claude-code')).toBeNull();
    expect(screen.queryByText('Default')).toBeNull();
  });

  it('no Add account while the normal login is signed out, or from a daemon without accounts', async () => {
    mount(() => signedIn([HOME], false));
    await card();
    expect(screen.queryByRole('button', { name: 'Add account' })).toBeNull();
    cleanup();
    // An older daemon: no `accounts`, no `can_add_account`.
    mount(() => makeEntry({ credentials_configured: true, missing_credentials: [] }));
    await card();
    expect(screen.queryByRole('button', { name: 'Add account' })).toBeNull();
  });

  it('Add account starts the account sign-in, and the browser link arrives for that job', async () => {
    mount(() => signedIn([HOME]), () => ({ job_id: 'j1', account_id: 'n1', status: 'running' }));
    await card();
    await cardListening();
    fireEvent.click(screen.getByRole('button', { name: 'Add account' }));
    await waitFor(() => expect(posts).toContain('/api/v2/settings/sub-agents/claude-code/accounts'));
    expect(await screen.findByText('Starting login...')).toBeInTheDocument();
    emit('login.progress', { slug: 'claude-code', job_id: 'j1', account_id: 'n1', line: 'visit https://claude.com/cai/oauth/authorize?x=1' });
    expect(screen.getByTestId('sub-agent-account-login-url-claude-code-n1')).toHaveAttribute('href', 'https://claude.com/cai/oauth/authorize?x=1');
    // The normal login's own link stays untouched.
    expect(screen.queryByTestId('sub-agent-login-url-claude-code')).toBeNull();
  });

  it('two accounts: a row each, the default marked, Add account under them', async () => {
    mount(() => signedIn([HOME, B]));
    await card();
    const list = screen.getByTestId('sub-agent-accounts-claude-code');
    const rows = within(list).getAllByTestId(/^sub-agent-account-row-/);
    expect(rows).toHaveLength(2);
    expect(rows[0].textContent).toContain('me@example.com');
    expect(rows[0].textContent).toContain('Default');
    expect(rows[1].textContent).toContain('林小舟');
    expect(rows[1].textContent).toContain('lin@gmail.com');
    expect(rows[1].textContent).not.toContain('Default');
    expect(within(list).getByRole('button', { name: 'Add account' })).toBeInTheDocument();
    // The card-level Logout gives way to the rows' own.
    expect(screen.queryByRole('button', { name: /^sign out$/i })).toBeNull();
  });

  it('⋯ on an added row: Make default and Logout go to that account', async () => {
    mount(() => signedIn([HOME, B]), (path) => (path.endsWith('/logout') ? { return_code: 0 } : { default: 'b' }));
    await card();
    const row = screen.getByTestId('sub-agent-account-row-b');
    fireEvent.click(within(row).getByRole('button', { name: 'More actions' }));
    fireEvent.click(screen.getByRole('menuitem', { name: 'Make default' }));
    await waitFor(() => expect(posts).toContain('/api/v2/settings/sub-agents/claude-code/accounts/b/default'));
    fireEvent.click(within(row).getByRole('button', { name: 'More actions' }));
    fireEvent.click(screen.getByRole('menuitem', { name: 'Sign out' }));
    await waitFor(() => expect(posts).toContain('/api/v2/settings/sub-agents/claude-code/accounts/b/logout'));
  });

  it('⋯ on the default row has Logout only; on home it is today\'s logout route', async () => {
    mount(() => signedIn([HOME, B]), () => ({ return_code: 0 }));
    await card();
    const row = screen.getByTestId('sub-agent-account-row-home');
    fireEvent.click(within(row).getByRole('button', { name: 'More actions' }));
    expect(screen.queryByRole('menuitem', { name: 'Make default' })).toBeNull();
    fireEvent.click(screen.getByRole('menuitem', { name: 'Sign out' }));
    await waitFor(() => expect(posts).toContain('/api/v2/settings/sub-agents/claude-code/logout'));
  });

  it('a row that needs login shows Login, which signs in inside that row', async () => {
    mount(() => signedIn([HOME, acct('b', { label: '林小舟', signed_in: false })]),
      () => ({ job_id: 'j2', account_id: 'b', status: 'running' }));
    await card();
    const row = screen.getByTestId('sub-agent-account-row-b');
    expect(row.textContent).toContain('Needs login');
    fireEvent.click(within(row).getByRole('button', { name: 'Sign in' }));
    await waitFor(() => expect(posts).toEqual(['/api/v2/settings/sub-agents/claude-code/accounts/b/login']));
  });

  it('an expired sign-in on a row reads Needs login with Login too', async () => {
    mount(() => signedIn([HOME, acct('b', { email: 'b@x.com', auth_expired: true })]));
    await card();
    const row = screen.getByTestId('sub-agent-account-row-b');
    expect(row.textContent).toContain('Needs login');
    expect(within(row).getByRole('button', { name: 'Sign in' })).toBeInTheDocument();
  });

  it('home signed out with an added account: the row stays, shows Login and keeps Default', async () => {
    mount(() => signedIn([acct('home', { email: 'me@example.com', is_default: true, signed_in: false }), B], false),
      () => ({ job_id: 'j3', status: 'running' }));
    await card();
    const row = screen.getByTestId('sub-agent-account-row-home');
    expect(row.textContent).toContain('Needs login');
    expect(row.textContent).toContain('Default');
    fireEvent.click(within(row).getByRole('button', { name: 'Sign in' }));
    // The normal login signs in where it always did.
    await waitFor(() => expect(posts).toEqual(['/api/v2/settings/sub-agents/claude-code/login']));
    expect(screen.queryByRole('button', { name: 'Add account' })).toBeNull();
    // One account is still signed in, so the folded row asks for nothing.
    fireEvent.click(screen.getByTestId('sub-agent-row-toggle-claude-code'));
    expect(screen.queryByTestId('sub-agent-row-action-claude-code')).toBeNull();
  });

  it('an unconfirmed sign-in is a row named "Account {n}" with the unverified line', async () => {
    mount(() => signedIn([HOME, acct('n1', { unverified: true, signed_in: false })]));
    await card();
    const row = screen.getByTestId('sub-agent-account-row-n1');
    expect(row.textContent).toContain('Account 2');
    expect(screen.getByTestId('sub-agent-account-unverified-n1').textContent)
      .toContain("Signed in, but couldn't confirm it yet");
  });

  it('renders the account rows in Simplified Chinese', async () => {
    localStorage.setItem('orbital.locale', 'zh');
    posts = [];
    api.mockImplementation(async (path: string) => (path === '/api/v2/agents/available' ? [] : [signedIn([HOME, acct('n1', { unverified: true, signed_in: false })])]));
    render(<LocaleProvider><SubAgentSettings /></LocaleProvider>);
    await card();
    expect(screen.getByTestId('sub-agent-account-row-home').textContent).toContain('默认');
    expect(screen.getByTestId('sub-agent-account-row-n1').textContent).toContain('账号 2');
    expect(screen.getByRole('button', { name: '添加账号' })).toBeInTheDocument();
  });

  it("an added account's login events never touch the normal login's notice", async () => {
    mount(() => signedIn([HOME, B]));
    await card();
    await cardListening();
    emit('login.failed', { slug: 'claude-code', job_id: 'j9', account_id: 'b', return_code: 1 });
    expect(screen.queryByTestId('sub-agent-login-notice-claude-code')).toBeNull();
    expect(screen.getByTestId('sub-agent-account-error-b').textContent).toContain('Login did not complete');
  });

  it('agent.accounts_updated refetches the list', async () => {
    mount(() => signedIn([HOME]));
    await card();
    const before = api.mock.calls.filter((c) => c[0] === '/api/v2/settings/sub-agents').length;
    emit('agent.accounts_updated', { agent: 'claude-code' });
    await waitFor(() => expect(api.mock.calls.filter((c) => c[0] === '/api/v2/settings/sub-agents').length).toBeGreaterThan(before));
  });
});
