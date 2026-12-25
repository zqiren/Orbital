// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * WelcomePage — the one-page first run (batch 1123).
 *
 * Covers the Start gate (a signed-out agent does not count), Start's writes
 * (the key-skipped flag without a key, the passing key saved and made the
 * default with one, the import of what is ticked, never `sub_agents_hidden`),
 * the projects by agent (2026-12-23): what Start counts is what is visibly
 * ticked, nothing unshown is imported; Add folder; and the two
 * error states that must not read as "nothing found" (the agent list fetch,
 * the history scan).
 *
 * The api client is mocked; the connect panel is a stub whose footer context
 * the test controls (ConnectPanel.test.tsx covers the panel itself).
 */

import { render, screen, waitFor, cleanup, fireEvent, act } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

const apiMock = vi.hoisted(() => vi.fn());
vi.mock('../../config', () => ({ api: apiMock, ApiError: class extends Error {} }));

const panel = vi.hoisted(() => ({
  connected: false,
  canSubmit: false,
  busy: false,
  error: null as string | null,
  submit: null as null | ((done: (card: Record<string, unknown>) => void, setBusy: (b: boolean) => void) => void),
}));
const STORED_CARD = { id: 'card_new', provider: 'deepseek', model: 'deepseek-v4-pro', is_default: false };
vi.mock('../connect/ConnectPanel', async () => {
  const React = await import('react');
  return {
    default: function Stub({ footer, onDone }: {
      footer: (ctx: Record<string, unknown>) => React.ReactNode;
      onDone: (card: Record<string, unknown>) => void;
    }) {
      const [busy, setBusy] = React.useState(false);
      return (
        <div data-testid="connect-panel-stub">
          {footer({
            connected: panel.connected,
            canSubmit: panel.canSubmit,
            busy: panel.busy || busy,
            error: panel.error,
            provider: 'deepseek',
            model: 'deepseek-v4-pro',
            submit: () => (panel.submit ? panel.submit(onDone, setBusy) : onDone(STORED_CARD)),
          })}
        </div>
      );
    },
  };
});
// 1219: Add folder's picker, as a button that picks a scratch folder.
vi.mock('../FolderBrowserPanel', () => ({
  default: ({ onSelect }: { onSelect: (p: string) => void }) => (
    <button type="button" data-testid="fake-browser" onClick={() => onSelect('/tmp/af/projects')}>pick</button>
  ),
}));
type WsHandler = (event: unknown) => void;
const wsHandlers = vi.hoisted(() => new Map<string, Set<(event: unknown) => void>>());
vi.mock('../../hooks/useWebSocket', () => ({
  useWebSocket: () => ({
    on: (type: string, fn: WsHandler) => {
      if (!wsHandlers.has(type)) wsHandlers.set(type, new Set());
      wsHandlers.get(type)!.add(fn);
    },
    off: (type: string, fn: WsHandler) => { wsHandlers.get(type)?.delete(fn); },
    connectionState: 'connected',
    subscribe: vi.fn(),
  }),
}));
function emit(type: string, payload: Record<string, unknown>) {
  act(() => { wsHandlers.get(type)?.forEach((fn) => fn({ type, ...payload })); });
}

import WelcomePage from './WelcomePage';
import { getBackgroundImport, resetBackgroundImportForTests } from '../../utils/backgroundImport';

interface Agent {
  slug: string; name: string; installed: boolean; credentials_configured: boolean;
  auth_expired?: boolean; supports_login?: boolean; ready?: boolean;
  not_ready?: { reason: string; detail?: string | null } | null;
  supports_update?: boolean; setup_actions?: Array<{ action: string; command: string | null }>;
}
const READY: Agent = { slug: 'claude-code', name: 'Claude Code', installed: true, credentials_configured: true };
const OUT: Agent = { slug: 'codex', name: 'Codex', installed: true, credentials_configured: true, auth_expired: true };
const MISSING: Agent = { slug: 'pi', name: 'Pi', installed: false, credentials_configured: false };

const ONE_PROJECT = {
  status: 'ready',
  candidates: [{
    source: 'claude-code', name: 'orbital-test', path: '/Users/x/orbital-test', session_count: 40,
    last_activity: '2026-10-26T08:00:00+00:00', by_agent: { 'claude-code': 40 },
  }],
  groups: [],
};
const NO_PROJECTS = { status: 'ready', candidates: [], groups: [] };

interface Routes {
  agents?: Agent[] | Error;
  importable?: unknown;
  apiKeySet?: boolean;
}

const telemetry: Array<Record<string, unknown>> = [];

function mockApi(r: Routes) {
  apiMock.mockImplementation(async (path: string, options?: RequestInit) => {
    if (path === '/api/v2/telemetry/event') {
      telemetry.push(JSON.parse(String(options?.body ?? '{}')));
      return undefined;
    }
    if (path === '/api/v2/settings' && options?.method === 'PUT') return {};
    if (path === '/api/v2/settings') return { llm: { api_key_set: r.apiKeySet ?? false } };
    if (path === '/api/v2/settings/sub-agents' || path === '/api/v2/settings/sub-agents/refresh') {
      if (r.agents instanceof Error) throw r.agents;
      return r.agents ?? [READY, MISSING];
    }
    if (path === '/api/v2/settings/cards') return { cards: [], default_card_id: null };
    if (path.startsWith('/api/v2/settings/cards/') && options?.method === 'PUT') return { default_card_id: 'card_new' };
    if (path === '/api/v2/onboarding/history') return { status: 'ready', sessions_total: 40, by_agent: { 'claude-code': 40 } };
    if (path === '/api/v2/onboarding/importable-projects') {
      if (r.importable instanceof Error) throw r.importable;
      return r.importable ?? ONE_PROJECT;
    }
    if (path === '/api/v2/onboarding/import') return { created: [], skipped: [] };
    if (path.startsWith('/api/v2/onboarding/folder-candidates')) {
      return {
        path: '/tmp/af/projects', key: '/tmp/af/projects', single: false,
        candidates: ['a', 'b', 'c'].map((n) => ({
          source: 'folder', name: n, path: `/tmp/af/projects/${n}`, session_count: 0, last_activity: null,
          already_imported: false, kind: 'folder', minor: false, is_git: false, by_agent: {}, preticked: true,
          key: `/tmp/af/projects/${n}`,
        })),
      };
    }
    return {};
  });
}

const calls = (path: string, method?: string) =>
  apiMock.mock.calls.filter(([p, o]) => p === path && (!method || o?.method === method));
const settingsPuts = () => calls('/api/v2/settings', 'PUT').map(([, o]) => JSON.parse(o.body));
const startBtn = () => screen.getByTestId('welcome-start') as HTMLButtonElement;
/** The project rows on screen that are ticked, by path. */
const ticked = () => [...document.querySelectorAll('li [role=checkbox][aria-checked=true]')]
  .map((el) => el.getAttribute('data-testid')!.replace('import-check-', ''));
const row = (path: string) => screen.getByTestId(`import-check-${path}`);
const agentsHead = () => {
  const el = screen.getByTestId('welcome-band-agents');
  return (el.tagName === 'BUTTON' ? el : el.querySelector('button')!) as HTMLButtonElement;
};
/** The band starts folded when there are projects to pick: open it by hand. */
const openAgents = () => fireEvent.click(agentsHead());
const heading = (group: string) => screen.getByTestId(`agent-projects-${group}`).querySelector('button')!;
/** The invariant: the button's number is the visible ticks. */
function startSaysWhatIsTicked() {
  const n = ticked().length;
  expect(startBtn().textContent).toBe(n === 0 ? 'Start' : `Import ${n} project${n === 1 ? '' : 's'} and start`);
}
async function importedBy(onComplete: ReturnType<typeof vi.fn>) {
  await waitFor(() => expect(startBtn().disabled).toBe(false));
  await act(async () => { fireEvent.click(startBtn()); });
  await waitFor(() => expect(onComplete).toHaveBeenCalled());
  return calls('/api/v2/onboarding/import', 'POST').map(([, o]) => JSON.parse(o.body));
}

beforeEach(() => {
  apiMock.mockReset();
  wsHandlers.clear();
  resetBackgroundImportForTests();
  telemetry.length = 0;
  Object.assign(panel, { connected: false, canSubmit: false, busy: false, error: null, submit: null });
});
afterEach(() => cleanup());

describe('WelcomePage — Start gate', () => {
  it('a signed-out agent does not open Start', async () => {
    mockApi({ agents: [OUT, MISSING] });
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => expect(screen.getByTestId('welcome-agent-login-codex')).toBeTruthy());
    expect(startBtn().disabled).toBe(true);
  });

  it('a ready agent opens it', async () => {
    mockApi({ agents: [READY, OUT] });
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => expect(startBtn().disabled).toBe(false));
    openAgents();
    expect(screen.getByTestId('welcome-agent-ready-claude-code')).toBeTruthy();
  });

  it('a connected Orbital Agent opens it with no agent at all', async () => {
    panel.connected = true;
    panel.canSubmit = true;
    mockApi({ agents: [MISSING] });
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => expect(startBtn().disabled).toBe(false));
  });
});

describe('WelcomePage — Start', () => {
  it('without a key: persists the skip flag, fires the import of what is ticked, then hands over', async () => {
    mockApi({});
    const onComplete = vi.fn();
    render(<WelcomePage onComplete={onComplete} />);
    await waitFor(() => expect(startBtn().textContent).toBe('Import 1 project and start'));
    await act(async () => { fireEvent.click(startBtn()); });
    await waitFor(() => expect(onComplete).toHaveBeenCalled());
    expect(settingsPuts()).toEqual([{ setup_api_key_skipped: true }]);
    const imp = calls('/api/v2/onboarding/import', 'POST');
    expect(imp).toHaveLength(1);
    expect(JSON.parse(imp[0][1].body)).toEqual({ folders: ['/Users/x/orbital-test'], groups: [] });
    // never writes the agents denylist
    expect(settingsPuts().some((b) => 'sub_agents_hidden' in b)).toBe(false);
    const steps = telemetry.filter((e) => e.event === 'wizard_step_reached').map((e) => (e.fields as { step: string }).step);
    expect(steps).toEqual(['agents', 'done']);
  });

  it('the agent heading clears its projects: the button says Start and nothing is imported', async () => {
    mockApi({});
    const onComplete = vi.fn();
    render(<WelcomePage onComplete={onComplete} />);
    await waitFor(() => row('/Users/x/orbital-test'));
    const check = heading('claude-code');
    expect(check.getAttribute('aria-checked')).toBe('true');
    fireEvent.click(check);
    expect(check.getAttribute('aria-checked')).toBe('false');
    expect(row('/Users/x/orbital-test').getAttribute('aria-checked')).toBe('false');
    expect(startBtn().textContent).toBe('Start');
    await act(async () => { fireEvent.click(startBtn()); });
    await waitFor(() => expect(onComplete).toHaveBeenCalled());
    expect(calls('/api/v2/onboarding/import')).toHaveLength(0);
  });

  it('with a passing key: saves it through the panel, makes it the default, no skip flag', async () => {
    panel.connected = true;
    panel.canSubmit = true;
    mockApi({ importable: NO_PROJECTS, apiKeySet: true });
    const onComplete = vi.fn();
    render(<WelcomePage onComplete={onComplete} />);
    await waitFor(() => expect(startBtn().disabled).toBe(false));
    await act(async () => { fireEvent.click(startBtn()); });
    await waitFor(() => expect(onComplete).toHaveBeenCalled());
    expect(calls('/api/v2/settings/cards/card_new/default', 'PUT')).toHaveLength(1);
    expect(settingsPuts()).toEqual([]);
    const steps = telemetry.filter((e) => e.event === 'wizard_step_reached').map((e) => (e.fields as { step: string }).step);
    expect(steps).toEqual(['agents', 'key', 'done']);
  });

  it('the panel goes busy, reports done, then idle before the settings check answers: Start still finishes', async () => {
    // The live order (ConnectPanel.save): submitting → onDone(card) → finally submitting=false,
    // while handleConnected is still awaiting GET /settings.
    panel.connected = true;
    panel.canSubmit = true;
    panel.submit = (done, setBusy) => {
      act(() => setBusy(true));
      setTimeout(() => {
        act(() => { done({ ...STORED_CARD, is_default: true }); setBusy(false); });
      }, 5);
    };
    mockApi({ importable: NO_PROJECTS, apiKeySet: true });
    const base = apiMock.getMockImplementation()!;
    apiMock.mockImplementation(async (path: string, o?: RequestInit) => {
      if (path === '/api/v2/settings' && !o?.method) await new Promise((r) => setTimeout(r, 40));
      return base(path, o);
    });
    const onComplete = vi.fn();
    render(<WelcomePage onComplete={onComplete} />);
    await waitFor(() => expect(startBtn().disabled).toBe(false));
    await act(async () => { fireEvent.click(startBtn()); });
    await waitFor(() => expect(onComplete).toHaveBeenCalled(), { timeout: 2000 });
  });

  it('a save that fails (busy, then idle, no done) gives Start back', async () => {
    panel.connected = true;
    panel.canSubmit = true;
    panel.submit = (_done, setBusy) => {
      act(() => setBusy(true));
      setTimeout(() => act(() => setBusy(false)), 5);
    };
    mockApi({ importable: NO_PROJECTS });
    const onComplete = vi.fn();
    render(<WelcomePage onComplete={onComplete} />);
    await waitFor(() => expect(startBtn().disabled).toBe(false));
    await act(async () => { fireEvent.click(startBtn()); });
    await waitFor(() => expect(startBtn().getAttribute('aria-busy')).toBeNull());
    expect(startBtn().disabled).toBe(false);
    expect(onComplete).not.toHaveBeenCalled();
  });

  it('hands over at once: the import runs in the background, Start never waits for it', async () => {
    mockApi({});
    const base = apiMock.getMockImplementation()!;
    // an import that never answers
    apiMock.mockImplementation(async (path: string, o?: RequestInit) => {
      if (path === '/api/v2/onboarding/import') return new Promise(() => {});
      return base(path, o);
    });
    const onComplete = vi.fn();
    render(<WelcomePage onComplete={onComplete} />);
    await waitFor(() => expect(startBtn().textContent).toBe('Import 1 project and start'));
    await act(async () => { fireEvent.click(startBtn()); });
    await waitFor(() => expect(onComplete).toHaveBeenCalled());
    expect(calls('/api/v2/onboarding/import', 'POST')).toHaveLength(1);
    expect(getBackgroundImport().status).toBe('pending');
  });

  it('a failed import does not hold the page: it hands over and the failure waits in the background', async () => {
    mockApi({});
    const base = apiMock.getMockImplementation()!;
    apiMock.mockImplementation(async (path: string, o?: RequestInit) => {
      if (path === '/api/v2/onboarding/import') throw new Error('boom');
      return base(path, o);
    });
    const onComplete = vi.fn();
    render(<WelcomePage onComplete={onComplete} />);
    await waitFor(() => expect(startBtn().textContent).toBe('Import 1 project and start'));
    await act(async () => { fireEvent.click(startBtn()); });
    await waitFor(() => expect(onComplete).toHaveBeenCalled());
    await waitFor(() => expect(getBackgroundImport().status).toBe('failed'));
    expect(getBackgroundImport().request).toEqual({ folders: ['/Users/x/orbital-test'], groups: [] });
  });

  it('a failed skip-flag write keeps the page and fires no import', async () => {
    mockApi({});
    const base = apiMock.getMockImplementation()!;
    apiMock.mockImplementation(async (path: string, o?: RequestInit) => {
      if (path === '/api/v2/settings' && o?.method === 'PUT') throw new Error('down');
      return base(path, o);
    });
    const onComplete = vi.fn();
    render(<WelcomePage onComplete={onComplete} />);
    await waitFor(() => expect(startBtn().textContent).toBe('Import 1 project and start'));
    await act(async () => { fireEvent.click(startBtn()); });
    await waitFor(() => expect(screen.getByTestId('welcome-start-error')).toBeTruthy());
    expect(onComplete).not.toHaveBeenCalled();
    expect(calls('/api/v2/onboarding/import')).toHaveLength(0);
    expect(startBtn().disabled).toBe(false);
  });
});

describe('WelcomePage — bands', () => {
  it('nothing detected: the Projects band is Add folder alone (no list, no tick box)', async () => {
    mockApi({ importable: NO_PROJECTS });
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => expect(startBtn().textContent).toBe('Start'));
    const band = await waitFor(() => screen.getByTestId('welcome-band-projects'));
    const add = await waitFor(() => screen.getByTestId('welcome-add-folder'));
    expect(band.contains(add)).toBe(true);
    expect(add.textContent).toBe('Add folder');
    expect(band.querySelectorAll('button')).toHaveLength(1);
    expect(screen.queryByTestId('agent-projects')).toBeNull();
    expect(screen.queryByTestId('welcome-projects-scanning')).toBeNull();
  });

  it('nothing detected, scan still running: the band says scanning, never Add folder first', async () => {
    mockApi({ importable: { status: 'scanning', candidates: [], groups: [] } });
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => expect(screen.getByTestId('welcome-projects-scanning')).toBeTruthy());
    expect(screen.queryByTestId('welcome-add-folder')).toBeNull();
  });

  it('nothing detected: Add folder lists its folders ticked under "Added by you"; Start imports what is left ticked', async () => {
    mockApi({ importable: NO_PROJECTS });
    const onComplete = vi.fn();
    render(<WelcomePage onComplete={onComplete} />);
    fireEvent.click(await waitFor(() => screen.getByTestId('welcome-add-folder')));
    await act(async () => { fireEvent.click(screen.getByTestId('fake-browser')); });
    expect(heading('added').textContent).toBe('Added by you');
    expect(heading('added').getAttribute('aria-checked')).toBe('true');
    expect(ticked()).toEqual(['a', 'b', 'c'].map((n) => `/tmp/af/projects/${n}`));
    // Another folder can still be added; the picker closed.
    expect(screen.getByTestId('welcome-add-folder')).toBeTruthy();
    expect(screen.queryByTestId('fake-browser')).toBeNull();
    fireEvent.click(row('/tmp/af/projects/b'));
    expect(heading('added').getAttribute('aria-checked')).toBe('mixed');
    await waitFor(() => expect(startBtn().textContent).toBe('Import 2 projects and start'));
    await act(async () => { fireEvent.click(startBtn()); });
    await waitFor(() => expect(onComplete).toHaveBeenCalled());
    const imp = calls('/api/v2/onboarding/import', 'POST');
    expect(imp).toHaveLength(1);
    expect(JSON.parse(imp[0][1].body)).toEqual({ folders: ['/tmp/af/projects/a', '/tmp/af/projects/c'], groups: [] });
  });

  it('nothing detected, folder added then everything unticked: the rows stay, Start imports nothing', async () => {
    mockApi({ importable: NO_PROJECTS });
    const onComplete = vi.fn();
    render(<WelcomePage onComplete={onComplete} />);
    fireEvent.click(await waitFor(() => screen.getByTestId('welcome-add-folder')));
    await act(async () => { fireEvent.click(screen.getByTestId('fake-browser')); });
    fireEvent.click(heading('added'));
    expect(heading('added').getAttribute('aria-checked')).toBe('false');
    expect(ticked()).toEqual([]);
    expect(row('/tmp/af/projects/a')).toBeTruthy();
    await waitFor(() => expect(startBtn().textContent).toBe('Start'));
    await act(async () => { fireEvent.click(startBtn()); });
    await waitFor(() => expect(onComplete).toHaveBeenCalled());
    expect(calls('/api/v2/onboarding/import')).toHaveLength(0);
  });

  it('nothing detected: a folder the daemon cannot read says so and keeps the picker open', async () => {
    mockApi({ importable: NO_PROJECTS });
    const base = apiMock.getMockImplementation()!;
    apiMock.mockImplementation(async (path: string, o?: RequestInit) => {
      if (path.startsWith('/api/v2/onboarding/folder-candidates')) throw new Error('403');
      return base(path, o);
    });
    render(<WelcomePage onComplete={vi.fn()} />);
    fireEvent.click(await waitFor(() => screen.getByTestId('welcome-add-folder')));
    await act(async () => { fireEvent.click(screen.getByTestId('fake-browser')); });
    expect(screen.getByTestId('welcome-add-folder-error').textContent).toBe("Can't open this folder");
    expect(screen.getByTestId('fake-browser')).toBeTruthy();
    expect(screen.queryByTestId('agent-projects')).toBeNull();
  });

  it('projects detected: Add folder is the line under the list', async () => {
    mockApi({});
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => row('/Users/x/orbital-test'));
    const band = screen.getByTestId('welcome-band-projects');
    const add = screen.getByTestId('welcome-add-folder');
    expect(band.contains(add)).toBe(true);
    expect(screen.getByTestId('agent-projects').compareDocumentPosition(add) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it('a scan error is shown in the band with Try again', async () => {
    mockApi({ importable: new Error('down') });
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => expect(screen.getByTestId('welcome-projects-error')).toBeTruthy());
    expect(screen.getByTestId('welcome-projects-retry')).toBeTruthy();
  });

  it('a failed agent list is a retry, not "none found"', async () => {
    mockApi({ agents: new Error('down') });
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => expect(screen.getByTestId('welcome-agents-error')).toBeTruthy());
    expect(screen.queryByTestId('welcome-agents-add')).toBeNull();
    expect(screen.queryByText('Installed but not found?')).toBeNull();
    expect(startBtn().disabled).toBe(true);
  });

  it('none installed: the quiet link opens the locate chips and the install line', async () => {
    mockApi({ agents: [MISSING] });
    render(<WelcomePage onComplete={vi.fn()} />);
    const link = await waitFor(() => screen.getByText('Installed but not found?'));
    fireEvent.click(link);
    expect(screen.getByTestId('welcome-locate-chip-pi')).toBeTruthy();
    expect(screen.getByTestId('welcome-install-line')).toBeTruthy();
  });

  it('Add folder beside found projects: Start counts the added folders and imports them', async () => {
    mockApi({});
    const onComplete = vi.fn();
    render(<WelcomePage onComplete={onComplete} />);
    await waitFor(() => row('/Users/x/orbital-test'));
    fireEvent.click(screen.getByTestId('welcome-add-folder'));
    await act(async () => { fireEvent.click(screen.getByTestId('fake-browser')); });
    expect(ticked()).toHaveLength(4);
    fireEvent.click(row('/tmp/af/projects/b'));
    startSaysWhatIsTicked();
    expect(startBtn().textContent).toBe('Import 3 projects and start');
    const [body] = await importedBy(onComplete);
    expect(body.folders.sort()).toEqual(['/Users/x/orbital-test', '/tmp/af/projects/a', '/tmp/af/projects/c']);
  });

  it('the Orbital band waits folded while the agents are checked, and opens when none is ready', async () => {
    mockApi({ agents: [OUT, MISSING] });
    const base = apiMock.getMockImplementation()!;
    let answer = () => {};
    const gate = new Promise<void>((r) => { answer = r; });
    apiMock.mockImplementation(async (path: string, o?: RequestInit) => {
      if (path === '/api/v2/settings/sub-agents') await gate;
      return base(path, o);
    });
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => row('/Users/x/orbital-test'));
    const expanded = () => screen.getByTestId('welcome-band-orb').querySelector('button')!.getAttribute('aria-expanded');
    expect(expanded()).toBe('false');
    await act(async () => { answer(); });
    await waitFor(() => expect(expanded()).toBe('true'));
  });

  it('with a ready agent the Orbital band is folded and opens by hand; Agents opened by hand stays open', async () => {
    mockApi({});
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => row('/Users/x/orbital-test'));
    fireEvent.click(agentsHead());
    await waitFor(() => expect(screen.getByTestId('welcome-agent-list')).toBeTruthy());
    const orb = () => screen.getByTestId('welcome-band-orb').querySelector('button')!;
    await waitFor(() => expect(orb().getAttribute('aria-expanded')).toBe('false'));
    fireEvent.click(orb());
    expect(orb().getAttribute('aria-expanded')).toBe('true');
    fireEvent.click(orb());
    expect(orb().getAttribute('aria-expanded')).toBe('false');
    expect(screen.getByTestId('welcome-agent-list')).toBeTruthy();
  });
});

describe('WelcomePage — the Agents band folds when there are projects to pick (2026-12-24)', () => {
  let watch: MutationObserver | undefined;
  afterEach(() => { watch?.disconnect(); watch = undefined; });
  /** Render with the two answers held back; every state the band was in. */
  function staged(r: Routes) {
    mockApi(r);
    const base = apiMock.getMockImplementation()!;
    const go: Record<string, () => void> = {};
    const gates = Object.fromEntries(['agents', 'rows'].map((k) => [k, new Promise<void>((res) => { go[k] = res; })]));
    apiMock.mockImplementation(async (path: string, o?: RequestInit) => {
      if (path === '/api/v2/settings/sub-agents') await gates.agents;
      if (path === '/api/v2/onboarding/importable-projects') await gates.rows;
      return base(path, o);
    });
    render(<WelcomePage onComplete={vi.fn()} />);
    const seen = [isOpen()];
    const note = () => { if (screen.queryByTestId('welcome-band-agents') && seen[seen.length - 1] !== isOpen()) seen.push(isOpen()); };
    watch = new MutationObserver(note);
    watch.observe(document.body, { childList: true, subtree: true, attributes: true });
    return { seen, answer: async (k: 'agents' | 'rows') => { await act(async () => { go[k](); }); note(); } };
  }
  const isOpen = () => agentsHead().getAttribute('aria-expanded') === 'true';

  it.each([
    ['agents', 'rows'], ['rows', 'agents'],
  ] as const)('ready + projects: folded from the first paint, whichever answers first (%s)', async (a, b) => {
    const p = staged({ agents: [READY, OUT, MISSING] });
    await p.answer(a);
    await p.answer(b);
    await waitFor(() => row('/Users/x/orbital-test'));
    expect(p.seen).toEqual([false]);
    expect(screen.getByTestId('welcome-agents-summary').textContent).toContain('1');
    fireEvent.click(agentsHead());
    expect(isOpen()).toBe(true);
    expect(screen.getByTestId('welcome-agent-list')).toBeTruthy();
  });

  it.each([
    ['no agent ready', { agents: [OUT, MISSING] }],
    ['nothing found', { importable: NO_PROJECTS }],
    ['neither', { agents: [OUT], importable: NO_PROJECTS }],
    ['the agent list failed', { agents: new Error('x') }],
    ['the scan failed', { importable: new Error('x') }],
  ])('%s: it opens once and stays open', async (_name, r) => {
    const p = staged(r as Routes);
    await p.answer('rows');
    await p.answer('agents');
    await waitFor(() => expect(isOpen()).toBe(true));
    expect(p.seen).toEqual([false, true]);
  });

  it('signing in on the open tiles does not fold them away', async () => {
    const routes: Routes = { agents: [OUT] };
    mockApi(routes);
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => row('/Users/x/orbital-test'));
    await waitFor(() => expect(isOpen()).toBe(true));
    routes.agents = [{ ...OUT, auth_expired: false }];
    await act(async () => { emit('login.complete', { slug: 'codex', job_id: 'j', kind: 'login' }); });
    await waitFor(() => expect(startBtn().disabled).toBe(false));
    expect(isOpen()).toBe(true);
  });
});

describe('WelcomePage — the projects by agent (2026-12-23)', () => {
  const c = (path: string, over: Record<string, unknown> = {}) => ({
    source: 'claude-code', name: path.split('/').pop(), path, key: path, session_count: 5, last_activity: null,
    already_imported: false, minor: false, by_agent: { 'claude-code': 5 }, preticked: false, ...over,
  });
  const native = (path: string, name: string, agent = 'codex', over: Record<string, unknown> = {}) =>
    c(path, { source: agent, name, group: agent, native: true, native_in: [agent], preticked: true, by_agent: {}, ...over });
  const LIST = {
    status: 'ready',
    candidates: [
      native('/w/desk', '氛围桌面', 'codex', { by_agent: { codex: 9, 'claude-code': 2 } }),
      native('/w/shop', 'Shop'),
      native('/w/tax', 'Tax 2026', 'claude-cowork'),
      c('/w/invoices', { group: 'claude-code' }),
      c('/w/tiny', { group: 'other', session_count: 1, minor: true }),
      c('/w/unlisted', { group: 'other', source: 'codex', by_agent: { codex: 9 } }),
    ],
    groups: [],
  };
  const fold = () => screen.getByTestId('agent-projects-other').querySelector('button')!;

  it("each agent's projects under its heading, own projects ticked, the rest in one fold", async () => {
    mockApi({ importable: LIST });
    const onComplete = vi.fn();
    render(<WelcomePage onComplete={onComplete} />);
    await waitFor(() => row('/w/desk'));
    expect(row('/w/desk').textContent).toContain('氛围桌面');
    expect([...document.querySelectorAll('[data-testid^=agent-projects-]')].map((e) => e.getAttribute('data-testid'))).toEqual(
      ['codex', 'claude-cowork', 'claude-code', 'other'].map((g) => `agent-projects-${g}`));
    expect(heading('claude-cowork').textContent).toBe('Claude Cowork');
    expect(heading('codex').getAttribute('aria-checked')).toBe('true');
    expect(heading('claude-code').getAttribute('aria-checked')).toBe('false');
    // Only the OTHER agents' marks on a row.
    expect([...row('/w/desk').querySelectorAll('[data-agent]')].map((e) => e.getAttribute('data-agent'))).toEqual(['claude-code']);
    expect(fold().textContent).toBe('2 other folders');
    expect(screen.queryByTestId('import-check-/w/tiny')).toBeNull();
    expect(ticked()).toEqual(['/w/desk', '/w/shop', '/w/tax']);
    startSaysWhatIsTicked();
    // A heading ticks and clears its own rows only.
    fireEvent.click(heading('codex'));
    expect(ticked()).toEqual(['/w/tax']);
    fireEvent.click(heading('claude-code'));
    expect(ticked()).toEqual(['/w/tax', '/w/invoices']);
    startSaysWhatIsTicked();
    expect(await importedBy(onComplete)).toEqual([{ folders: ['/w/tax', '/w/invoices'], groups: [] }]);
  });

  it('a payload without `group`: a ticked row is in the open, never counted unseen', async () => {
    // The coordinator's case: 5 candidates, 3 preticked, no group on any.
    mockApi({ importable: { status: 'ready', groups: [], candidates: [
      c('/w/a', { preticked: true }), c('/w/b', { preticked: true, source: 'codex' }), c('/w/c', { preticked: true }),
      c('/w/d'), c('/w/e'),
    ] } });
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => expect(startBtn().textContent).toBe('Import 3 projects and start'));
    expect(ticked().sort()).toEqual(['/w/a', '/w/b', '/w/c']);
    expect(fold().textContent).toBe('2 other folders');
    expect(screen.getByTestId('agent-projects-codex').contains(row('/w/b'))).toBe(true);
    // A click does not move the row.
    fireEvent.click(row('/w/a'));
    expect(screen.getByTestId('agent-projects-claude-code').contains(row('/w/a'))).toBe(true);
    startSaysWhatIsTicked();
  });

  it('the fold never closes over a ticked row', async () => {
    mockApi({ importable: LIST });
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => row('/w/desk'));
    fireEvent.click(fold());
    fireEvent.click(row('/w/tiny'));
    expect(screen.getByTestId('agent-projects-other').contains(row('/w/tiny'))).toBe(true);
    startSaysWhatIsTicked();
    fireEvent.click(fold()); // folds: the ticked one stays, the other goes
    expect(fold().getAttribute('aria-expanded')).toBe('false');
    expect(screen.queryByTestId('import-check-/w/unlisted')).toBeNull();
    expect(ticked()).toContain('/w/tiny');
    startSaysWhatIsTicked();
    fireEvent.click(row('/w/tiny')); // unticked under the pointer: still there
    expect(row('/w/tiny').getAttribute('aria-checked')).toBe('false');
    startSaysWhatIsTicked();
    fireEvent.click(fold());
    fireEvent.click(fold());
    expect(screen.queryByTestId('import-check-/w/tiny')).toBeNull();
  });

  it('imports nothing it does not show: groups, vaults, repos', async () => {
    mockApi({ importable: { ...LIST,
      candidates: [...LIST.candidates, c('/w/vault', { source: 'obsidian', preticked: true, by_agent: {} }),
        c('/w/repo', { source: 'git', preticked: true, by_agent: {} })],
      groups: [{ id: 'g1', session_count: 4, last_activity: null, by_agent: { codex: 4 }, reasons: [],
        suggested_folder: '/w/decks', members: [], preticked: true }],
    } });
    const onComplete = vi.fn();
    render(<WelcomePage onComplete={onComplete} />);
    await waitFor(() => row('/w/desk'));
    expect(screen.queryByTestId('import-check-/w/vault')).toBeNull();
    startSaysWhatIsTicked();
    expect(await importedBy(onComplete)).toEqual([{ folders: ['/w/desk', '/w/shop', '/w/tax'], groups: [] }]);
  });

  it('only vaults and groups on this computer reads as nothing found', async () => {
    mockApi({ importable: { status: 'ready', candidates: [c('/w/vault', { source: 'obsidian', group: 'other' })],
      groups: [{ id: 'g1', session_count: 4, last_activity: null, by_agent: {}, reasons: [], suggested_folder: '/w/d', members: [] }] } });
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => screen.getByTestId('welcome-add-folder'));
    expect(screen.queryByTestId('agent-projects')).toBeNull();
    expect(startBtn().textContent).toBe('Start');
  });

  it('a project already in Orbital says so and cannot be ticked', async () => {
    mockApi({ importable: { ...LIST, candidates: [native('/w/in', 'In', 'codex', { already_imported: true, preticked: false }), ...LIST.candidates] } });
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => row('/w/desk'));
    expect(row('/w/in').textContent).toContain('Already imported');
    fireEvent.click(row('/w/in'));
    expect(ticked()).not.toContain('/w/in');
    expect(heading('codex').getAttribute('aria-checked')).toBe('true');
    startSaysWhatIsTicked();
  });
});

describe('WelcomePage — the Projects band folds by hand', () => {
  const p = (path: string, group: string, over: Record<string, unknown> = {}) => ({
    source: group === 'other' ? 'codex' : group, name: path.split('/').pop(), path, key: path, session_count: 5, last_activity: null,
    already_imported: false, minor: false, by_agent: {}, preticked: true, group, ...over,
  });
  const LIST = { status: 'ready', groups: [], candidates: [
    p('/w/desk', 'codex'), p('/w/shop', 'codex'), p('/w/tax', 'claude-cowork'),
    p('/w/notes', 'pi', { preticked: false }), p('/w/tiny', 'other', { preticked: false }),
  ] };
  const band = () => screen.getByTestId('welcome-band-projects');
  const head = () => band().querySelector('button')!;
  const marks = () => [...head().querySelectorAll('[data-agent]')].map((e) => e.getAttribute('data-agent'));
  const folded = () => head().getAttribute('aria-expanded') === 'false';
  /** The number on the folded line is the one on Start. */
  function lineMatchesStart(n: number) {
    expect(head().textContent).toMatch(new RegExp(`^Import ${n} projects?$`));
    expect(startBtn().textContent).toBe(`Import ${n} project${n === 1 ? '' : 's'} and start`);
  }
  async function show(importable: unknown = LIST, agents?: Agent[]) {
    mockApi({ importable, agents });
    const onComplete = vi.fn();
    render(<WelcomePage onComplete={onComplete} />);
    await waitFor(() => row('/w/desk'));
    return onComplete;
  }

  it('starts open; folded it says what Start imports, with the marks of the agents ticked', async () => {
    await show();
    expect(head().textContent).toBe('Your projects');
    expect(folded()).toBe(false);
    fireEvent.click(head());
    expect(folded()).toBe(true);
    lineMatchesStart(3);
    expect(marks()).toEqual(['codex', 'claude-cowork']);
  });

  it('ticks survive folding and are what Start imports while folded', async () => {
    const onComplete = await show();
    fireEvent.click(row('/w/shop'));
    fireEvent.click(row('/w/tax'));
    fireEvent.click(head());
    lineMatchesStart(1);
    expect(marks()).toEqual(['codex']);
    fireEvent.click(head());
    expect(folded()).toBe(false);
    expect(ticked()).toEqual(['/w/desk']);
    fireEvent.click(head());
    expect(await importedBy(onComplete)).toEqual([{ folders: ['/w/desk'], groups: [] }]);
  });

  it('nothing ticked: the title alone', async () => {
    await show();
    fireEvent.click(heading('codex'));
    fireEvent.click(heading('claude-cowork'));
    fireEvent.click(head());
    expect(head().textContent).toBe('Your projects');
    expect(marks()).toEqual([]);
    expect(startBtn().textContent).toBe('Start');
  });

  it('at most 4 marks then "+k"; one mark for two agents that share it', async () => {
    await show({ ...LIST, candidates: ['codex', 'claude-code', 'claude-cowork', 'pi', 'opencode', 'cursor', 'antigravity']
      .map((g, i) => p(i === 0 ? '/w/desk' : `/w/${g}`, g)) });
    fireEvent.click(head());
    expect(marks()).toEqual(['codex', 'claude-code', 'pi', 'opencode']);
    expect(head().textContent).toBe('Import 7 projects+2');
  });

  it('a ticked "other" folder and an added one count, without a mark', async () => {
    await show();
    fireEvent.click(screen.getByTestId('agent-projects-other').querySelector('button')!);
    fireEvent.click(row('/w/tiny'));
    fireEvent.click(heading('codex'));
    fireEvent.click(screen.getByTestId('welcome-add-folder'));
    await act(async () => { fireEvent.click(screen.getByTestId('fake-browser')); });
    await waitFor(() => row('/tmp/af/projects/a'));
    fireEvent.click(head());
    lineMatchesStart(5);
    expect(marks()).toEqual(['claude-cowork']);
  });

  it('stays folded when the other bands move', async () => {
    await show();
    fireEvent.click(head());
    fireEvent.click(agentsHead());
    const orb = () => screen.getByTestId('welcome-band-orb').querySelector('button')!;
    fireEvent.click(orb());
    expect(orb().getAttribute('aria-expanded')).toBe('true');
    expect(folded()).toBe(true);
    fireEvent.click(orb());
    fireEvent.click(agentsHead());
    expect(folded()).toBe(true);
    lineMatchesStart(3);
  });

  it.each([
    ['scanning', { status: 'scanning', candidates: [], groups: [] }, 'welcome-projects-scanning'],
    ['nothing found', NO_PROJECTS, 'welcome-add-folder'],
    ['the scan failed', new Error('x'), 'welcome-projects-error'],
  ])('%s: no fold control', async (_name, importable, shown) => {
    mockApi({ importable });
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => screen.getByTestId(shown));
    expect(band().querySelector('[aria-expanded]:not([data-testid=welcome-add-folder])')).toBeNull();
    expect(band().textContent).not.toContain('Your projects');
  });
});

describe('WelcomePage — the sign-in link can be copied (spec 204)', () => {
  it('a running sign-in shows the link and a copy button outside the truncated link', async () => {
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText: vi.fn(async () => undefined) }, configurable: true, writable: true,
    });
    mockApi({ agents: [OUT, MISSING] });
    render(<WelcomePage onComplete={vi.fn()} />);
    fireEvent.click(await waitFor(() => screen.getByTestId('welcome-agent-login-codex')));
    await waitFor(() => expect(calls('/api/v2/settings/sub-agents/codex/login', 'POST')).toHaveLength(1));
    const url = 'https://auth.openai.com/oauth/authorize?response_type=code&state=s1';
    emit('login.progress', { slug: 'codex', job_id: 'j1', kind: 'login', line: `Starting local login server on http://localhost:1455. Visit ${url}` });
    const link = screen.getByTestId('welcome-agent-login-url-codex');
    expect(link).toHaveAttribute('href', url);
    const copy = screen.getByTestId('welcome-agent-login-url-codex-copy');
    expect(link.contains(copy)).toBe(false);
    expect(screen.getByTestId('welcome-agent-codex').contains(copy)).toBe(true);
  });
});

describe('WelcomePage — Antigravity (paste-the-code sign-in)', () => {
  const AGY_OUT: Agent = { slug: 'antigravity', name: 'Antigravity', installed: true, credentials_configured: false, supports_login: true };
  const AGY_IN: Agent = { ...AGY_OUT, credentials_configured: true };
  const AGY_MISSING: Agent = { ...AGY_OUT, installed: false };
  const CODEX_OUT: Agent = { slug: 'codex', name: 'Codex', installed: true, credentials_configured: false, supports_login: true };

  it('not installed: behind "add another agent", with its locate chip', async () => {
    mockApi({ agents: [READY, AGY_MISSING] });
    render(<WelcomePage onComplete={vi.fn()} />);
    openAgents();
    await waitFor(() => expect(screen.getByTestId('welcome-agent-ready-claude-code')).toBeTruthy());
    expect(screen.queryByTestId('welcome-agent-antigravity')).toBeNull();
    fireEvent.click(screen.getByTestId('welcome-agents-add'));
    expect(screen.getByTestId('welcome-locate-chip-antigravity')).toBeTruthy();
  });

  it('signed in: a quiet check, and it opens Start on its own', async () => {
    mockApi({ agents: [AGY_IN, MISSING] });
    render(<WelcomePage onComplete={vi.fn()} />);
    openAgents();
    await waitFor(() => expect(screen.getByTestId('welcome-agent-ready-antigravity')).toBeTruthy());
    expect(startBtn().disabled).toBe(false);
  });

  it('signed out: Sign in starts the job; the code field shows only once the CLI asks, posts the code, and the row turns ready', async () => {
    const routes: Routes = { agents: [AGY_OUT, MISSING] };
    mockApi(routes);
    render(<WelcomePage onComplete={vi.fn()} />);
    const signIn = await waitFor(() => screen.getByTestId('welcome-agent-login-antigravity'));
    expect(startBtn().disabled).toBe(true);
    fireEvent.click(signIn);
    await waitFor(() => expect(calls('/api/v2/settings/sub-agents/antigravity/login', 'POST')).toHaveLength(1));
    // The job runs, but the CLI has not asked for a code yet.
    expect(screen.queryByTestId('login-code-antigravity')).toBeNull();

    emit('login.input_needed', { slug: 'antigravity', job_id: 'job7', kind: 'login' });
    const row = screen.getByTestId('welcome-agent-antigravity');
    const input = screen.getByTestId('login-code-input-antigravity') as HTMLInputElement;
    expect(row.contains(input)).toBe(true);
    expect(input.placeholder).toBe('Paste the code');
    fireEvent.change(input, { target: { value: ' 4/0AbC ' } });
    fireEvent.click(screen.getByTestId('login-code-submit-antigravity'));
    await waitFor(() => expect(calls('/api/v2/settings/sub-agents/antigravity/login-jobs/job7/input', 'POST')).toHaveLength(1));
    const [, init] = calls('/api/v2/settings/sub-agents/antigravity/login-jobs/job7/input', 'POST')[0];
    expect(JSON.parse(init.body)).toEqual({ value: '4/0AbC' });
    await waitFor(() => expect(screen.queryByTestId('login-code-antigravity')).toBeNull());
    // Still signed out until the job reports it finished.
    expect(startBtn().disabled).toBe(true);

    routes.agents = [AGY_IN, MISSING];
    emit('login.complete', { slug: 'antigravity', job_id: 'job7', kind: 'login' });
    await waitFor(() => expect(screen.getByTestId('welcome-agent-ready-antigravity')).toBeTruthy());
    expect(startBtn().disabled).toBe(false);
  });

  it('a failed login hides the code field and says so', async () => {
    mockApi({ agents: [AGY_OUT, MISSING] });
    render(<WelcomePage onComplete={vi.fn()} />);
    fireEvent.click(await waitFor(() => screen.getByTestId('welcome-agent-login-antigravity')));
    await waitFor(() => expect(calls('/api/v2/settings/sub-agents/antigravity/login', 'POST')).toHaveLength(1));
    emit('login.input_needed', { slug: 'antigravity', job_id: 'job8', kind: 'login' });
    expect(screen.getByTestId('login-code-antigravity')).toBeTruthy();
    emit('login.failed', { slug: 'antigravity', job_id: 'job8', kind: 'login' });
    expect(screen.queryByTestId('login-code-antigravity')).toBeNull();
    expect(screen.getByTestId('welcome-agent-login-antigravity')).toBeTruthy();
    expect(screen.getByRole('alert').textContent).toBeTruthy();
  });

  it('a login that needs no code (Codex) never shows the field, and another agent\'s prompt is not its own', async () => {
    mockApi({ agents: [CODEX_OUT, AGY_OUT] });
    render(<WelcomePage onComplete={vi.fn()} />);
    fireEvent.click(await waitFor(() => screen.getByTestId('welcome-agent-login-codex')));
    await waitFor(() => expect(calls('/api/v2/settings/sub-agents/codex/login', 'POST')).toHaveLength(1));
    emit('login.input_needed', { slug: 'antigravity', job_id: 'other', kind: 'login' });
    expect(screen.queryByTestId('login-code-codex')).toBeNull();
    // Antigravity's own job was never started from here: no field for it either.
    expect(screen.queryByTestId('login-code-antigravity')).toBeNull();
  });
});

describe('WelcomePage — honest status (2026-11-25)', () => {
  const REFUSAL = 'You do not have a valid license of this product. (#3501)';
  const AGY_REFUSED: Agent = {
    slug: 'antigravity', name: 'Antigravity', installed: true, credentials_configured: true,
    supports_login: true, ready: false, not_ready: { reason: 'region_unavailable', detail: REFUSAL },
  };
  const issue = (slug: string) => screen.getByTestId(`welcome-agent-issue-${slug}`);

  it('a region-refused agent shows no check, says why, and does not open Start', async () => {
    mockApi({ agents: [AGY_REFUSED, MISSING] });
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => expect(issue('antigravity').textContent).toBe('Not available in your region'));
    expect(screen.queryByTestId('welcome-agent-ready-antigravity')).toBeNull();
    expect(screen.queryByTestId('welcome-agent-login-antigravity')).toBeNull();
    expect(startBtn().disabled).toBe(true);
    // The vendor's own words are behind the sign, not on screen.
    expect(screen.queryByText(REFUSAL)).toBeNull();
    fireEvent.click(screen.getByTestId('welcome-agent-issue-detail-antigravity'));
    expect(screen.getByText(REFUSAL)).toBeTruthy();
  });

  it('Check again on the row re-runs detection and the row follows the answer', async () => {
    let agents: Agent[] = [AGY_REFUSED, MISSING];
    apiMock.mockReset();
    mockApi({});
    const base = apiMock.getMockImplementation()!;
    apiMock.mockImplementation(async (path: string, o?: RequestInit) => {
      if (path === '/api/v2/settings/sub-agents') return agents;
      if (path === '/api/v2/settings/sub-agents/refresh') {
        agents = [{ ...AGY_REFUSED, ready: true, not_ready: null }, MISSING];
        return agents;
      }
      return base(path, o);
    });
    render(<WelcomePage onComplete={vi.fn()} />);
    fireEvent.click(await waitFor(() => screen.getByTestId('welcome-agent-recheck-antigravity')));
    await waitFor(() => expect(screen.getByTestId('welcome-agent-ready-antigravity')).toBeTruthy());
    expect(calls('/api/v2/settings/sub-agents/refresh', 'POST').length).toBe(1);
  });

  it('an agent the daemon finds signed out a moment later stops showing ready, no reload', async () => {
    let agents: Agent[] = [{ ...OUT, auth_expired: false, ready: true }, MISSING];
    mockApi({});
    const base = apiMock.getMockImplementation()!;
    apiMock.mockImplementation(async (path: string, o?: RequestInit) => (
      path === '/api/v2/settings/sub-agents' ? agents : base(path, o)));
    render(<WelcomePage onComplete={vi.fn()} />);
    // Ready with projects found: the agents fold to one line that shows it.
    await waitFor(() => expect(
      screen.getByTestId('welcome-agents-summary').querySelector('[data-agent="codex"]')).toBeTruthy());
    // Signed out with nothing else ready: the section opens by itself.
    agents = [{ ...OUT, auth_expired: false, credentials_configured: false, ready: false,
      not_ready: { reason: 'signed_out', detail: 'Authentication required' } }, MISSING];
    emit('sub_agents.updated', { reason: 'status' });
    await waitFor(() => expect(screen.getByTestId('welcome-agent-login-codex')).toBeTruthy());
    expect(screen.queryByTestId('welcome-agent-ready-codex')).toBeNull();
  });

  it('signed out with no login here: says so, with the agent\'s words and Check again', async () => {
    mockApi({ agents: [{
      slug: 'minimax-code', name: 'MiniMax Code', installed: true, credentials_configured: false,
      supports_login: false, ready: false,
      not_ready: { reason: 'signed_out', detail: 'Authentication required: Run `mcode login` and try again.' },
    }] });
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => expect(issue('minimax-code').textContent).toBe('Signed out'));
    expect(screen.getByTestId('welcome-agent-issue-detail-minimax-code')).toBeTruthy();
    expect(screen.getByTestId('welcome-agent-recheck-minimax-code')).toBeTruthy();
    expect(screen.queryByTestId('welcome-agent-key-minimax-code')).toBeNull();
  });

  it('every not-ready reason has a label, never a blank row', async () => {
    const reasons = ['update_needed', 'handshake_failed', 'missing_dependency', 'some_new_vendor_reason'];
    const agents: Agent[] = reasons.map((reason, i) => ({
      slug: `a${i}`, name: `Agent ${i}`, installed: true, credentials_configured: true,
      ready: false, not_ready: { reason, detail: null },
    }));
    // An older daemon: ready false with no reason at all.
    agents.push({ slug: 'old', name: 'Old', installed: true, credentials_configured: true, ready: false });
    mockApi({ agents });
    render(<WelcomePage onComplete={vi.fn()} />);
    await waitFor(() => expect(issue('a0').textContent).toBe('Needs update'));
    expect(issue('a1').textContent).toBe("Can't connect");
    expect(issue('a2').textContent).toBe('Missing dependency');
    expect(issue('a3').textContent).toBe('Unavailable');
    expect(issue('old').textContent).toBe('Unavailable');
    for (const a of agents) {
      const row = screen.getByTestId(`welcome-agent-${a.slug}`);
      expect(row.getAttribute('data-state')).toBe('off');
    }
  });

  it('a missing dependency can be checked again, and the agent turns ready', async () => {
    const agent = { slug: 'codex', name: 'Codex', installed: true, credentials_configured: true };
    mockApi({ agents: [{ ...agent, ready: false,
      not_ready: { reason: 'missing_dependency', detail: 'Node.js' } }] });
    render(<WelcomePage onComplete={vi.fn()} />);
    const again = await waitFor(() => screen.getByTestId('welcome-agent-recheck-codex'));
    mockApi({ agents: [{ ...agent, ready: true, not_ready: null }] });
    fireEvent.click(again);
    await waitFor(() => expect(screen.getByTestId('welcome-agent-ready-codex')).toBeTruthy());
  });

  it('a too-old agent offers Update, which runs its updater job', async () => {
    mockApi({ agents: [{
      slug: 'claude-code', name: 'Claude Code', installed: true, credentials_configured: true,
      ready: false, not_ready: { reason: 'update_needed', detail: null }, supports_update: true,
    }] });
    render(<WelcomePage onComplete={vi.fn()} />);
    fireEvent.click(await waitFor(() => screen.getByTestId('welcome-agent-update-claude-code')));
    await waitFor(() => expect(calls('/api/v2/settings/sub-agents/claude-code/update', 'POST').length).toBe(1));
    expect(screen.queryByTestId('welcome-agent-recheck-claude-code')).toBeNull();
  });

  it('a not-installed agent with an install command leads with it; the ask line says "already installed?"', async () => {
    mockApi({ agents: [READY, {
      slug: 'antigravity', name: 'Antigravity', installed: false, credentials_configured: false,
      setup_actions: [{ action: 'install_agent', command: 'curl -fsSL https://antigravity.google/cli/install.sh | bash' }],
    }] });
    render(<WelcomePage onComplete={vi.fn()} />);
    openAgents();
    fireEvent.click(await waitFor(() => screen.getByTestId('welcome-agents-add')));
    fireEvent.click(screen.getByTestId('welcome-locate-chip-antigravity'));
    expect(screen.getByTestId('sub-agent-install-command-antigravity').textContent)
      .toContain('antigravity.google/cli/install.sh');
    // Not "copy a prompt into Antigravity" as the way in: it is not there.
    expect(screen.queryByText('Copy a prompt into Antigravity and paste its answer below.')).toBeNull();
    expect(screen.getByText('Already installed? Copy a prompt into Antigravity and paste its answer below.')).toBeTruthy();
  });

  it('after Check again finds the agent, nothing of its locate card is left under the chips', async () => {
    let agents: Agent[] = [READY, { ...MISSING }, {
      slug: 'antigravity', name: 'Antigravity', installed: false, credentials_configured: false,
    }];
    apiMock.mockReset();
    mockApi({});
    const base = apiMock.getMockImplementation()!;
    apiMock.mockImplementation(async (path: string, o?: RequestInit) => {
      if (path === '/api/v2/settings/sub-agents') return agents;
      if (path === '/api/v2/settings/sub-agents/refresh') {
        agents = [READY, { ...MISSING }, {
          slug: 'antigravity', name: 'Antigravity', installed: true, credentials_configured: false, supports_login: true,
        }];
        return agents;
      }
      return base(path, o);
    });
    render(<WelcomePage onComplete={vi.fn()} />);
    openAgents();
    fireEvent.click(await waitFor(() => screen.getByTestId('welcome-agents-add')));
    fireEvent.click(screen.getByTestId('welcome-locate-chip-antigravity'));
    expect(screen.getByTestId('sub-agent-not-detected-antigravity')).toBeTruthy();
    fireEvent.click(screen.getByTestId('welcome-agents-recheck'));
    await waitFor(() => expect(screen.getByTestId('welcome-agent-login-antigravity')).toBeTruthy());
    expect(screen.queryByTestId('sub-agent-not-detected-antigravity')).toBeNull();
    expect(screen.queryByTestId('welcome-locate-chip-antigravity')).toBeNull();
    // The chips' container holds only the chips, Check again and nothing else.
    const missing = screen.getByTestId('welcome-agents-missing');
    expect(missing.querySelectorAll(':scope > div').length).toBe(1);
  });
});
