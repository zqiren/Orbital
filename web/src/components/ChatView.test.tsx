// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

// Regression: /agents/available was previously fetched in ChatView's mount
// effect, blocking chat render for up to 8 s on cold-cache calls. The fetch
// now lives in App-level state and is delivered to ChatView via the
// `agents` prop. These tests assert:
//   1. ChatView mount issues NO `/agents/available` request.
//   2. Typing `@` opens no mention menu, and `@slug …` goes to Orbital
//      verbatim with no target (spec 091 deleted the @mention path).
//
// Approach: mock `../config` to count calls per URL, mock the WebSocket and
// Agent hooks to no-op (they do network/event-bus work that's irrelevant
// here), mount ChatView, wait for the mount effect, then inspect the call
// log and rendered DOM.

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { act, useState } from 'react';
import { createRoot, type Root } from 'react-dom/client';

// React requires this flag to allow act(...) in a test runner. Vitest's
// jsdom environment doesn't set it; we opt in here.
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

import { __resetAskDraftsForTests } from '../hooks/useAskDrafts';

const apiCalls: string[] = [];
const apiWithTotalCalls: string[] = [];

// Spec 074 lock-race fix: the sessions pin PATCH is gated + logged so the
// serialize-behind-PATCH test can hold it open while a send fires.
let sessionsPatchGate: Promise<void> | null = null;
const sessionsPatchCalls: string[] = [];

// Bug #48 (fix C): per-request capture of the AbortSignal handed to
// apiWithTotal, plus an optional gate that holds /chat responses open so
// tests can assert in-flight behavior (cached paint, abort-on-switch).
const apiWithTotalSignals: (AbortSignal | undefined)[] = [];
let chatResponseGate: Promise<void> | null = null;

// Configurable /chat responses keyed by whether the request is the initial
// page (no offset) or a "Load earlier" page (offset present). Tests set these
// to drive ChatView's transform-once history rendering (FE-1/FE-2/FE-3).
let chatInitialResponse: { data: unknown[]; total: number } = { data: [], total: 0 };
let chatOlderResponse: { data: unknown[]; total: number } = { data: [], total: 0 };
// When set, answers every /chat history fetch instead of the two fixed
// responses above, so a test can serve a real limit/offset window over a
// stored-row list (the history-window tests).
let chatResponder: ((path: string) => { data: unknown[]; total: number }) | null = null;

// Legacy run-status `current_holder_session_id`. Spec 155: ChatView no longer
// reads it (sessions run in parallel; agentStatus is the viewed session's own),
// so tests that still set it prove it no longer matters.
let runStatusHolder: string | null = null;

// Configurable run-status last_terminal_event — drives the classified-error
// hydration (credential-error surfacing) after a reload.
let runStatusTerminalEvent: unknown = null;

// Configurable GET /pending-approval responder (receives the request path so
// a test can answer only for the session it scopes to). Default: none pending.
let pendingApprovalResponder: (path: string) => unknown = () => ({ pending: false });

// Spec 138: GET /projects/{pid}/left-off and the telemetry events posted.
let leftOffResponse: unknown = { last_time: null, unfinished: [] };
const telemetryEvents: string[] = [];
// Spec 153: GET /projects/{pid}/imported-notes.
let importedNotesResponse: unknown = { agent: 'claude-code', count: 0, folded: false, index_path: 'orbital/imported/claude-code/INDEX.md' };

// Keyless onboarding: GET /projects/{pid}/sessions (useSessions) answers this
// list, and PUT /projects/{pid} (the no-session sticky pin) is logged.
let sessionsListResponse: unknown[] = [];
// Spec 131 A: the idle catch-up (fetchLatestMessage) GETs the tail of
// /chat through `api` (not apiWithTotal). Tests set this to hand it a row.
let chatLatestResponse: unknown[] = [];
const projectPutCalls: Array<{ path: string; body: unknown }> = [];
// Spec 132: GET /projects/{pid}/skill-catalog (the `/` skill picker).
let skillCatalogResponse: unknown[] = [];
// Spec 185: the daemon's sub-agent status list per session, as GET
// /sub-agents/status answers it. Empty by default (the old catch-all answer).
const subAgentStatusBySession = new Map<string, Map<string, Record<string, unknown>>>();
// POST /sub-agents/{handle}/stop — logged; the daemon's StopResult answer.
const subAgentStopCalls: string[] = [];
// Spec 166: per-path answer (the `?worker=` pin), when a test sets one.
let skillCatalogResponder: ((path: string) => unknown[]) | null = null;
// Spec 065: GET /files/history/status and /files/history/turn. null = the
// route answers like every unknown path (an empty list), i.e. no history.
let historyStatusResponse: unknown = null;
let historyTurnResponse: unknown = null;
// Spec 156: POST /agents/{pid}/sessions/{sid}/fork — logged with its body;
// the responder answers (or throws an ApiError) per test.
const forkCalls: Array<{ path: string; body: { at?: string; name?: string; in_place?: boolean } }> = [];
let forkResponder: (path: string) => unknown = () => ({ session_id: 'fork1', session_uuid: 'fork1', target: null });
// Layout 2b: the composer's model picker reads GET /settings/sub-agents and
// GET /settings on mount; the context ring reads GET /sessions/{sid}/context.
// Default [] (the old catch-all answer: no workers' models, no cards).
let subAgentSettingsResponse: unknown = [];
let settingsResponse: unknown = [];
let contextResponse: unknown = [];
// Session worktree toggle: GET /projects/{pid}/worktrees. Default: the old
// catch-all answer (an empty list), which reads as no git (no toggle).
let worktreesResponder: (path: string) => unknown = () => [];

vi.mock('../config', () => ({
  api: vi.fn(async (path: string, opts?: { method?: string; body?: string }) => {
    apiCalls.push(path);
    if (opts?.method === 'PUT' && /^\/api\/v2\/projects\/[^/]+$/.test(path)) {
      projectPutCalls.push({ path, body: JSON.parse(opts.body ?? '{}') });
      return {};
    }
    if (!opts?.method && /\/projects\/[^/]+\/sessions$/.test(path)) {
      return sessionsListResponse;
    }
    if (path.endsWith('/left-off')) return leftOffResponse;
    if (path.endsWith('/imported-notes')) return importedNotesResponse;
    if (path === '/api/v2/telemetry/event') {
      telemetryEvents.push(JSON.parse(opts?.body ?? '{}').event);
      return undefined;
    }
    if (opts?.method === 'POST' && path.endsWith('/fork')) {
      forkCalls.push({ path, body: JSON.parse(opts.body ?? '{}') });
      return forkResponder(path);
    }
    // Session pin PATCH (spec 074) — gated for the lock-race test.
    if (opts?.method === 'PATCH' && path.includes('/sessions/')) {
      sessionsPatchCalls.push(path);
      if (sessionsPatchGate) await sessionsPatchGate;
      return {};
    }
    if (!opts?.method && path.includes('/skill-catalog')) {
      return skillCatalogResponder ? skillCatalogResponder(path) : skillCatalogResponse;
    }
    if (path.includes('/files/history/status') && historyStatusResponse) return historyStatusResponse;
    if (path.includes('/files/history/turn') && historyTurnResponse) return historyTurnResponse;
    // run-status returns the configured slot holder so ChatView can decide
    // whether the viewed session is the holder.
    if (path.includes('/run-status')) {
      return {
        project_id: 'p1',
        status: 'running',
        current_holder_session_id: runStatusHolder,
        last_terminal_event: runStatusTerminalEvent,
      };
    }
    // pending-approval: not pending unless a test installs a responder.
    if (path.includes('/pending-approval')) {
      return pendingApprovalResponder(path);
    }
    if (path.includes('/session-asks')) {
      return sessionAsksResponse;
    }
    if (opts?.method === 'POST' && /\/sub-agents\/[^/]+\/stop/.test(path)) {
      subAgentStopCalls.push(path);
      const handle = path.split('/sub-agents/')[1].split('/')[0];
      for (const m of subAgentStatusBySession.values()) {
        const a = m.get(handle);
        if (a) m.set(handle, { ...a, status: 'idle', background_commands: [] });
      }
      return { handle, status: 'stopped', background_terminated: [], warning: '' };
    }
    if (!opts?.method && path.includes('/sub-agents/status')) {
      const sid = new URLSearchParams(path.split('?')[1] ?? '').get('session_id') ?? '';
      return { session_id: sid || null, agents: [...(subAgentStatusBySession.get(sid)?.values() ?? [])] };
    }
    // /chat?limit=N (the idle catch-up / REST fallback).
    if (!opts?.method && /\/chat\?limit=\d+/.test(path)) {
      return chatLatestResponse;
    }
    if (!opts?.method && path === '/api/v2/settings/sub-agents') return subAgentSettingsResponse;
    if (!opts?.method && path === '/api/v2/settings') return settingsResponse;
    if (!opts?.method && path.endsWith('/context')) return contextResponse;
    // Spec 213: every chat path is a file here.
    if (opts?.method === 'POST' && path.endsWith('/files/check-paths')) {
      const { paths } = JSON.parse(opts.body ?? '{}') as { paths: string[] };
      return { results: Object.fromEntries(paths.map((p) => [p, { status: 'exact', matches: [p] }])) };
    }
    if (!opts?.method && path.endsWith('/worktrees')) return worktreesResponder(path);
    // Anything else → empty list.
    return [];
  }),
  apiWithTotal: vi.fn(async (path: string, opts?: { signal?: AbortSignal }) => {
    apiWithTotalCalls.push(path);
    apiWithTotalSignals.push(opts?.signal);
    // /chat?limit=... is the history fetch. An `offset=` param marks a
    // "Load earlier" page; otherwise it's the initial page.
    if (path.includes('/chat?limit=')) {
      if (chatResponseGate) await chatResponseGate;
      if (chatResponder) return chatResponder(path);
      if (path.includes('offset=')) return chatOlderResponse;
      return chatInitialResponse;
    }
    return { data: [], total: 0 };
  }),
  // Mirror the real ApiError(status, detail) shape — parseProviderError reads
  // `.detail` off instances of this class.
  ApiError: class ApiError extends Error {
    constructor(
      public status: number,
      public detail: string,
    ) {
      super(detail);
      this.name = 'ApiError';
    }
  },
  isRemotePhone: false,
  BASE_URL: 'http://localhost:8000',
  WS_URL: 'ws://localhost:8000/ws',
}));

// Minimal WS event bus so tests can dispatch live events into ChatView's
// registered handlers. ChatView calls on(type, fn)/off(type, fn).
type WsHandler = (event: unknown) => void;
const wsHandlers = new Map<string, Set<WsHandler>>();
function emitWs(type: string, event: unknown) {
  for (const fn of wsHandlers.get(type) ?? []) fn(event);
}
function resetWs() {
  wsHandlers.clear();
  wsConnectionState = 'connected';
}
// The socket's state as useWebSocket reports it; a test flips it and
// re-renders to model a drop and a reconnect (1214 B2).
let wsConnectionState: 'connected' | 'connecting' | 'disconnected' = 'connected';

vi.mock('../hooks/useWebSocket', () => ({
  useWebSocket: () => ({
    on: (type: string, fn: WsHandler) => {
      if (!wsHandlers.has(type)) wsHandlers.set(type, new Set());
      wsHandlers.get(type)!.add(fn);
    },
    off: (type: string, fn: WsHandler) => {
      wsHandlers.get(type)?.delete(fn);
    },
    connectionState: wsConnectionState,
    subscribe: () => {},
  }),
}));

// Per-test override slot for cancelMessage. The default resolves; tests
// that need rejection or controlled timing replace this between renders.
let cancelMessageMock: (...args: unknown[]) => Promise<unknown> = async () => undefined;
// Records cancelMessage calls (args), so "Run now" tests can assert it fired
// exactly once with the holder and injectMessage zero times.
const cancelMessageCalls: unknown[][] = [];
// Records the args of the most recent injectMessage call so tests can assert
// the viewed sessionId is threaded through. Replaceable per-test for slot_held.
let injectMessageMock: (...args: unknown[]) => Promise<unknown> = async () => undefined;
const injectCalls: unknown[][] = [];
// Records startAgent calls so the auto-start test can assert it does NOT fire
// on a session switch.
const startAgentCalls: string[] = [];
// Pending-input queue (spec 006): GET /pending recovery + cancelPendingInput.
let sessionAsksResponse: { asks: unknown[] } = { asks: [] };
let getPendingMock: (projectId: string) => Promise<unknown> = async () => ({
  holder: null,
  pending: [],
});
// v3: cancel/dequeue is server-authoritative — it returns `removed` so recall
// knows whether it pulled back a still-queued entry (true) or the message had
// already dispatched (false). Default: removed a live entry.
let cancelPendingInputMock: (...args: unknown[]) => Promise<unknown> = async () => ({
  status: 'cancelled',
  removed: true,
});
const cancelPendingInputCalls: unknown[][] = [];
// The queue block's send now (2026-11-24).
let sendPendingNowMock: (...args: unknown[]) => Promise<unknown> = async () => ({ status: 'sent', sent: true });
const sendPendingNowCalls: unknown[][] = [];
const approveToolCallCalls: unknown[][] = [];

// Return a STABLE instance so useAgent's functions keep referential identity
// across renders (the real hook wraps them in useCallback). The session-load
// effect now depends on reconcilePending → getPending; a fresh object per
// render would re-run it every render and break the "exactly one /chat fetch"
// assertions.
vi.mock('../hooks/useAgent', () => {
  const inst = {
    injectMessage: vi.fn((...args: unknown[]) => {
      injectCalls.push(args);
      return injectMessageMock(...args);
    }),
    startAgent: vi.fn(async (projectId: string) => {
      startAgentCalls.push(projectId);
      return undefined;
    }),
    cancelMessage: vi.fn((...args: unknown[]) => {
      cancelMessageCalls.push(args);
      return cancelMessageMock(...args);
    }),
    newSession: vi.fn(async () => undefined),
    getPending: vi.fn((projectId: string) => getPendingMock(projectId)),
    cancelPendingInput: vi.fn((...args: unknown[]) => {
      cancelPendingInputCalls.push(args);
      return cancelPendingInputMock(...args);
    }),
    sendPendingNow: vi.fn((...args: unknown[]) => {
      sendPendingNowCalls.push(args);
      return sendPendingNowMock(...args);
    }),
    // ApprovalCard answers through these (spec 117 card test below).
    approveToolCall: vi.fn((...args: unknown[]) => {
      approveToolCallCalls.push(args);
      return Promise.resolve({});
    }),
    denyToolCall: vi.fn(async () => ({})),
  };
  return { useAgent: () => inst };
});

// Per-test queue state (real backend vocab: running|paused|idle). 'running' =
// active (composer disabled); 'idle'/'paused' = normal composer visible. Tests
// override queueState as needed.
let queueState: 'running' | 'paused' | 'idle' = 'idle';
const stopQueueMock = vi.fn(async () => undefined);

vi.mock('../hooks/useQueue', () => ({
  useQueue: () => ({
    snapshot: { state: queueState, version: 1, items: [], chat_session_id: null },
    loading: false,
    error: null,
    refresh: vi.fn(),
    addItem: vi.fn(),
    removeItem: vi.fn(),
    editItem: vi.fn(),
    stopQueue: stopQueueMock,
    resumeQueue: vi.fn(),
  }),
}));

// Composer attachments upload through the shared useAttachments hook. Stub the
// network call only — humanSize stays real (AttachmentChip renders with it).
let uploadFileMock: (...args: unknown[]) => Promise<{ path: string; size: number }> =
  async () => ({ path: 'uploads/notes.txt', size: 4 });
vi.mock('../lib/attachment-upload', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/attachment-upload')>();
  return { ...actual, uploadFile: (...args: unknown[]) => uploadFileMock(...args) };
});

// Spec 100 §3.4.8 render-count spy: the real ChatMessage, counting renders
// per message content, so a test can prove an unchanged row did not
// re-render when a live update touched another one.
const chatMessageRenders = new Map<string, number>();
vi.mock('./ChatMessage', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./ChatMessage')>();
  const { createElement } = await import('react');
  const Real = actual.default;
  function CountingChatMessage(props: Parameters<typeof Real>[0]) {
    const key = props.message.content ?? '';
    chatMessageRenders.set(key, (chatMessageRenders.get(key) ?? 0) + 1);
    return createElement(Real, props);
  }
  return { ...actual, default: CountingChatMessage };
});

// Spec 171 A7/A8: render counters for two memoised components. The counter
// goes INSIDE the real React.memo (same memo object, inner function wrapped),
// so it counts renders the memo let through — what the tests assert on. A
// component that is not memoised is counted on every parent render.
const memoRenders = { pin: 0, stream: 0, streamTexts: [] as string[] };
type AnyComponent = (props: never) => unknown;
function countInsideMemo<T>(real: T, count: (props: never) => void): T {
  const memoObj = real as unknown as { $$typeof?: symbol; type?: AnyComponent };
  const inner = (memoObj.$$typeof === Symbol.for('react.memo') ? memoObj.type : real) as AnyComponent;
  function Counting(props: never) {
    count(props);
    return inner(props);
  }
  return (memoObj.$$typeof === Symbol.for('react.memo')
    ? { ...memoObj, type: Counting }
    : Counting) as unknown as T;
}
vi.mock('./PinTargetSelect', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./PinTargetSelect')>();
  return { ...actual, default: countInsideMemo(actual.default, () => { memoRenders.pin += 1; }) };
});
vi.mock('./StreamingMessage', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./StreamingMessage')>();
  return {
    ...actual,
    default: countInsideMemo(actual.default, (props: never) => {
      memoRenders.stream += 1;
      memoRenders.streamTexts.push((props as { text: string }).text);
    }),
  };
});

import { __resetFileHistoryStores } from '../hooks/useFileHistory';
import { __resetConversationModels } from '../hooks/useConversationModels';
import { setAgentAvailability } from '../hooks/useAgentAvailability';
import { __setFirstSend, noteSent } from '../hooks/useFirstSend';
import ChatView, {
  appendLiveReasoning,
  appendLiveStatus,
  endWorkerBlocks,
  WORKER_SETTLE_MS,
  WORKER_STATUS_POLL_MS,
  __clearChatHistoryCacheForTests,
} from './ChatView';
import { __clearSkillCatalogCacheForTests } from '../lib/skill-catalog';
// Spec 078 §5.4 — the composer reads annotation drafts out of the per-session
// store the panel writes into; the tests seed it directly.
import {
  __resetAnnotationsStore,
  __seedAnnotations,
} from '../hooks/useAnnotations';
import type { Annotation } from '../utils/annotations';
import { formatQuotes } from '../utils/annotations';
import { markFreshSession } from '../utils/freshSession';
import { useAgent } from '../hooks/useAgent';
import type { DisplayItem } from '../utils/chatTransform';
import type { WorkerPanelTarget } from '../utils/dispatchCardsStore';
import type { Project } from '../types';
import { OpenPathContext, PathProjectContext } from './filePreviewContext';
import { appendPastedBlocks } from '../lib/pasted-text';
import { LocaleProvider } from '../i18n/LocaleContext';
import { __resetVoiceStore, type VoiceSnapshot } from '../voice/voiceStore';
// Producer↔renderer parity fixture (backlog #23 D2 / #27) — the same file the
// transform tests and the pytest read. See the marker-row tests at the end.
import subAgentMarkerFixturesData from '../utils/subAgentMarkerFixtures.json';

const project: Project = {
  project_id: 'p1',
  name: 'Test',
  workspace: 'C:/tmp/p1',
  model: '',
  api_key: '',
  base_url: null,
  autonomy: 'check_in',
  instructions: '',
};

let container: HTMLDivElement;
let root: Root;

// The previous test's view must not keep running into this one (it would
// react to the shared checked-state store being reset below).
afterEach(() => {
  act(() => root?.unmount());
  container?.remove();
});

beforeEach(() => {
  apiCalls.length = 0;
  apiWithTotalCalls.length = 0;
  sessionsPatchGate = null;
  sessionsPatchCalls.length = 0;
  apiWithTotalSignals.length = 0;
  chatResponseGate = null;
  __clearChatHistoryCacheForTests();
  __resetAnnotationsStore();
  __resetAskDraftsForTests();
  injectCalls.length = 0;
  startAgentCalls.length = 0;
  cancelMessageCalls.length = 0;
  cancelPendingInputCalls.length = 0;
  injectMessageMock = async () => undefined;
  cancelMessageMock = async () => undefined;
  getPendingMock = async () => ({ holder: null, pending: [] });
  sessionAsksResponse = { asks: [] };
  cancelPendingInputMock = async () => ({ status: 'cancelled', removed: true });
  sendPendingNowCalls.length = 0;
  sendPendingNowMock = async () => ({ status: 'sent', sent: true });
  runStatusHolder = null;
  runStatusTerminalEvent = null;
  pendingApprovalResponder = () => ({ pending: false });
  leftOffResponse = { last_time: null, unfinished: [] };
  importedNotesResponse = { agent: 'claude-code', count: 0, folded: false, index_path: 'orbital/imported/claude-code/INDEX.md' };
  telemetryEvents.length = 0;
  sessionsListResponse = [];
  chatLatestResponse = [];
  projectPutCalls.length = 0;
  skillCatalogResponse = [];
  skillCatalogResponder = null;
  subAgentStatusBySession.clear();
  subAgentStopCalls.length = 0;
  historyStatusResponse = null;
  historyTurnResponse = null;
  forkCalls.length = 0;
  forkResponder = () => ({ session_id: 'fork1', session_uuid: 'fork1', target: null });
  subAgentSettingsResponse = [];
  settingsResponse = [];
  contextResponse = [];
  worktreesResponder = () => [];
  for (const k of Object.keys(localStorage)) {
    if (k.startsWith('orbital.newWorktree.')) localStorage.removeItem(k);
  }
  __resetConversationModels();
  __resetFileHistoryStores();
  __clearSkillCatalogCacheForTests();
  chatInitialResponse = { data: [], total: 0 };
  chatOlderResponse = { data: [], total: 0 };
  chatResponder = null;
  queueState = 'idle';
  stopQueueMock.mockClear();
  resetWs();
  container = document.createElement('div');
  document.body.appendChild(container);
  root = createRoot(container);
});

/** Spec 171 A7: manager stream text commits on the next animation frame. */
async function nextAnimationFrame() {
  await act(async () => {
    await new Promise((r) => requestAnimationFrame(() => r(null)));
  });
}

async function flushEffects() {
  // useEffect runs after commit; awaiting a microtask + a macrotask is
  // sufficient for our synchronous mocks to resolve.
  await act(async () => {
    await Promise.resolve();
    await new Promise((r) => setTimeout(r, 0));
  });
}

describe('ChatView mount-effect: /agents/available is not fetched', () => {
  it('does NOT call /agents/available on mount (regression)', async () => {
    await act(async () => {
      root.render(
        <ChatView
          projectId="p1"
          project={project}
          agentStatus="idle"
          agents={[]}
          sessionId="s1"
        />,
      );
    });
    await flushEffects();

    const agentsAvailableCalls = [...apiCalls, ...apiWithTotalCalls].filter(
      (p) => p.includes('/agents/available'),
    );
    expect(agentsAvailableCalls).toEqual([]);
  });

  it('issues exactly one /chat?limit= fetch on mount, scoped to the active session', async () => {
    await act(async () => {
      root.render(
        <ChatView
          projectId="p1"
          project={project}
          agentStatus="idle"
          agents={[]}
          sessionId="s1"
        />,
      );
    });
    await flushEffects();

    const chatCalls = apiWithTotalCalls.filter((p) => p.includes('/chat?limit='));
    expect(chatCalls.length).toBe(1);
    expect(chatCalls[0]).toContain('/api/v2/agents/p1/chat?limit=100');
    expect(chatCalls[0]).toContain('session_id=s1');
  });
});

describe('ChatView composer has no @-mention path (spec 091)', () => {
  it('typing @ opens no mention menu', async () => {
    await renderChat({
      sessionId: 's1',
      agents: [
        { slug: 'reviewer', name: 'Code Reviewer' },
        { slug: 'planner', name: 'Planner' },
      ],
    });
    await flushEffects();

    await act(async () => { typeInComposer('@'); });

    // The installed agents are listed only inside the pin menu, which stays
    // closed — nothing suggests a slug for the `@`.
    const text = container.textContent ?? '';
    expect(text).not.toContain('Code Reviewer');
    expect(text).not.toContain('@reviewer');
    expect(container.querySelector('[role="listbox"]')).toBeNull();
  });

  it('sends "@slug …" to Orbital verbatim, with no target', async () => {
    await renderChat({
      agentStatus: 'idle',
      sessionId: 's1',
      agents: [{ slug: 'codex', name: 'Codex' }],
    });
    await flushEffects();

    await act(async () => { typeInComposer('@codex fix the login bug'); });
    const send = container.querySelector(
      'button[aria-label="Send"]',
    ) as HTMLButtonElement;
    await act(async () => { send.click(); });
    await flushEffects();

    expect(injectCalls.length).toBe(1);
    // injectMessage(projectId, content, target, nonce, attachments, sessionId, pinned)
    expect(injectCalls[0][1]).toBe('@codex fix the login bug');
    expect(injectCalls[0][2]).toBeUndefined();
    expect(injectCalls[0][6]).toBe(false);
  });
});

describe('ChatView Stop button: isCancelling optimistic state', () => {
  beforeEach(() => {
    // Reset to the default happy-path resolver between tests.
    cancelMessageMock = async () => undefined;
    vi.useRealTimers();
  });

  function renderRunning() {
    return act(async () => {
      root.render(
        <ChatView
          projectId="p1"
          project={project}
          agentStatus="running"
          agents={[]}
          sessionId="s1"
        />,
      );
    });
  }

  // Spec 155 (B4): Stop stops the VIEWED session, never "the holder" — even
  // when run-status names another running session of the project.
  it('Stop cancels the viewed session even while another session runs', async () => {
    runStatusHolder = 'sess-other-running';
    await act(async () => {
      root.render(
        <ChatView projectId="p1" project={project} agentStatus="running" agents={[]} sessionId="s-b" />,
      );
    });
    await flushEffects();
    cancelMessageCalls.length = 0;
    const stop = container.querySelector('button[aria-label="Stop"]') as HTMLButtonElement;
    await act(async () => {
      stop.click();
      await Promise.resolve();
    });
    expect(cancelMessageCalls).toEqual([['p1', 's-b']]);
  });

  it('sets aria-label="Cancelling" synchronously on Stop click and dims the stop square', async () => {
    // Make cancelMessage hang so isCancelling stays true long enough to observe.
    cancelMessageMock = () => new Promise(() => {});
    await renderRunning();
    await flushEffects();

    const stop = container.querySelector('button[aria-label="Stop"]') as HTMLButtonElement;
    expect(stop).toBeTruthy();

    await act(async () => {
      stop.click();
    });

    // The same button now has aria-label="Cancelling" and is disabled.
    const cancelling = container.querySelector('button[aria-label="Cancelling"]') as HTMLButtonElement;
    expect(cancelling).toBeTruthy();
    expect(cancelling.disabled).toBe(true);

    // Send option B (2026-11-24): the stop square dims while it stops.
    expect(cancelling.classList.contains('is-pending')).toBe(true);

    // Textarea is disabled while cancelling.
    const textarea = container.querySelector('textarea') as HTMLTextAreaElement;
    expect(textarea.disabled).toBe(true);
  });

  it('clears isCancelling when agentStatus transitions to idle (WS-driven)', async () => {
    cancelMessageMock = () => new Promise(() => {});
    await renderRunning();
    await flushEffects();

    const stop = container.querySelector('button[aria-label="Stop"]') as HTMLButtonElement;
    await act(async () => {
      stop.click();
    });
    expect(container.querySelector('button[aria-label="Cancelling"]')).toBeTruthy();

    // Simulate the agent.status:idle WS broadcast by re-rendering with idle.
    await act(async () => {
      root.render(
        <ChatView
          projectId="p1"
          project={project}
          agentStatus="idle"
          agents={[]}
          sessionId="s1"
        />,
      );
    });
    await flushEffects();

    // The Stop button area is gone (running/waiting branch no longer renders);
    // the textarea is back to enabled and no spinner is visible.
    const textarea = container.querySelector('textarea') as HTMLTextAreaElement;
    expect(textarea.disabled).toBe(false);
    expect(container.querySelector('button[aria-label="Cancelling"]')).toBeNull();
  });

  it('clears isCancelling after a 10s timeout and shows a retry notice', async () => {
    vi.useFakeTimers();
    cancelMessageMock = () => new Promise(() => {});
    await renderRunning();
    // Effects ran with real timers up to render time; let pending effects flush
    // before swapping in fake timers' clock for the 10s wait.
    await act(async () => {
      await Promise.resolve();
    });

    const stop = container.querySelector('button[aria-label="Stop"]') as HTMLButtonElement;
    await act(async () => {
      stop.click();
    });
    expect(container.querySelector('button[aria-label="Cancelling"]')).toBeTruthy();

    // Advance fake timers past the 10s fallback.
    await act(async () => {
      vi.advanceTimersByTime(10_000);
    });

    // Optimistic state cleared; notice visible.
    expect(container.querySelector('button[aria-label="Cancelling"]')).toBeNull();
    expect(container.querySelector('button[aria-label="Stop"]')).toBeTruthy();
    const notice = container.querySelector('[role="status"]');
    expect(notice?.textContent ?? '').toContain('Cancel took longer than expected');
    vi.useRealTimers();
  });

  it('clears isCancelling immediately on POST failure and surfaces an error notice', async () => {
    // Reject the cancel POST.
    cancelMessageMock = () => Promise.reject(new Error('network down'));
    await renderRunning();
    await flushEffects();

    const stop = container.querySelector('button[aria-label="Stop"]') as HTMLButtonElement;
    await act(async () => {
      stop.click();
      // Let the rejection settle.
      await Promise.resolve();
      await Promise.resolve();
    });

    // Optimistic state is dropped; failure notice is visible.
    expect(container.querySelector('button[aria-label="Cancelling"]')).toBeNull();
    expect(container.querySelector('button[aria-label="Stop"]')).toBeTruthy();
    const notice = container.querySelector('[role="status"]');
    expect(notice?.textContent ?? '').toContain('Cancel request failed');
  });
});

// ─── T5: session-aware ChatView ────────────────────────────────────────────

/** Set a textarea's value through the native setter so React's onChange fires. */
function typeInComposer(text: string) {
  const textarea = container.querySelector('textarea') as HTMLTextAreaElement;
  const setter = Object.getOwnPropertyDescriptor(
    HTMLTextAreaElement.prototype,
    'value',
  )!.set!;
  setter.call(textarea, text);
  textarea.dispatchEvent(new Event('input', { bubbles: true }));
}

/** Dispatch a bubbling native keydown on the composer so React's delegated
 *  onKeyDown (handleKeyDown) runs — used for the ↑-to-recall tests. */
function pressKey(key: string) {
  const textarea = container.querySelector('textarea') as HTMLTextAreaElement;
  textarea.dispatchEvent(
    new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }),
  );
}

function renderChat(props: {
  agentStatus?: string;
  sessionId?: string;
  initialDraft?: string;
  initialSkill?: 'automate';
  onDraftConsumed?: () => void;
  agents?: Array<{ slug: string; name: string }>;
  project?: Project;
  onRefreshProject?: (id: string) => void;
  onOpenWorker?: (target: WorkerPanelTarget) => void;
}) {
  return act(async () => {
    root.render(
      <ChatView
        projectId="p1"
        project={props.project ?? project}
        onRefreshProject={props.onRefreshProject}
        onOpenWorker={props.onOpenWorker}
        agentStatus={(props.agentStatus ?? 'idle') as never}
        agents={props.agents ?? []}
        sessionId={props.sessionId}
        initialDraft={props.initialDraft}
        initialSkill={props.initialSkill}
        onDraftConsumed={props.onDraftConsumed}
      />,
    );
  });
}

describe('ChatView: starters in a project before the first message', () => {
  const TWO = [{ slug: 'claude-code', name: 'Claude Code' }, { slug: 'codex', name: 'Codex' }];
  const THREE = ["Help me bring my agents' notes into this project's shared memory", 'Ask every agent to say hi', 'What did I last work on here?'];
  const rows = () => Array.from(container.querySelectorAll<HTMLButtonElement>('[data-testid="starters"] button'));
  const texts = () => rows().map((c) => c.textContent);

  beforeEach(() => {
    localStorage.removeItem('orbital:everSent');
    __setFirstSend('before');
    setAgentAvailability(TWO.map((a) => ({ ...a, installed: true, ready: true })));
    // A conversation imported from another agent is not a message sent here.
    sessionsListResponse = [
      { session_id: 'old', session_uuid: 'old', status: 'idle', last_terminal_event: null, origin: 'imported' },
    ];
  });
  afterEach(() => { setAgentAvailability([]); sessionsListResponse = []; localStorage.removeItem('orbital:everSent'); __setFirstSend(); });

  it('an empty chat offers them, and a click FILLS the composer without sending', async () => {
    await renderChat({ sessionId: undefined, agents: TWO });
    await flushEffects();
    expect(texts()).toEqual(THREE);

    const postsBefore = apiWithTotalCalls.length;
    await act(async () => { rows()[2].click(); });
    const textarea = container.querySelector('textarea') as HTMLTextAreaElement;
    expect(textarea.value).toBe(THREE[2]);
    expect(apiWithTotalCalls.length).toBe(postsBefore);
  });

  it('on the project page they sit right above the composer, and go with the first message', async () => {
    await act(async () => {
      root.render(
        <ChatView projectId="p1" project={project} agentStatus={'idle' as never} agents={TWO}
          sessionId={undefined} landing={<div data-testid="tree" />} />,
      );
    });
    await flushEffects();
    expect(texts()).toEqual(THREE);
    const row = container.querySelector('[data-testid="starters"]')!;
    const box = container.querySelector('[data-testid="composer-box"]')!;
    expect(row.compareDocumentPosition(box) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    await act(async () => { noteSent(); });
    expect(rows()).toEqual([]);
  });

  it('an empty project: the greeting, the composer, then questions that need no past work; one box throughout', async () => {
    const show = (landingStart: 'unknown' | 'empty' | 'untouched' | 'used') => act(async () => {
      root.render(
        <ChatView projectId="p1" project={project} agentStatus={'idle' as never} agents={TWO}
          sessionId={undefined} landing={<div data-testid="tree" />} landingStart={landingStart} />,
      );
    });
    const NEW = ['Help me set the goals for this project', 'Ask every agent to say hi'];
    const follows = (a: string, b: string) => !!(container.querySelector(a)!
      .compareDocumentPosition(container.querySelector(b)!) & Node.DOCUMENT_POSITION_FOLLOWING);
    await show('unknown');
    await flushEffects();
    expect(rows()).toEqual([]);
    const textarea = container.querySelector('textarea');

    await show('empty');
    expect(texts()).toEqual(NEW);
    expect(follows('[data-testid="landing-greeting"]', '[data-testid="composer-box"]')).toBe(true);
    expect(follows('[data-testid="composer-box"]', '[data-testid="starters"]')).toBe(true);

    // Files in the folder and no session: the page has its tree, the composer its foot.
    await show('untouched');
    expect(texts()).toEqual(['Read the files here and tell me what this project is about', 'Ask every agent to say hi', 'What was I working on last week?']);
    expect(container.querySelector('[data-testid="landing-greeting"]')).toBeNull();
    expect(follows('[data-testid="starters"]', '[data-testid="composer-box"]')).toBe(true);

    await show('used');
    expect(texts()).toEqual(THREE);
    // The text box is never remounted: words and caret survive the move.
    expect(container.querySelector('textarea')).toBe(textarea);
  });

  it('does not offer them in Quick Tasks (no "this folder" / "this project" there)', async () => {
    await act(async () => {
      root.render(
        <ChatView
          projectId="p1"
          project={{ ...project, is_scratch: true }}
          agentStatus={'idle' as never}
          agents={[]}
          sessionId={undefined}
        />,
      );
    });
    await flushEffects();
    expect(container.textContent ?? '').toContain('No messages yet');
    expect(rows()).toEqual([]);
  });
});

describe('T5 ChatView: per-session history load', () => {
  it('loads /chat scoped to the active session and reloads when sessionId changes', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();

    let chatCalls = apiWithTotalCalls.filter((p) => p.includes('/chat?limit='));
    expect(chatCalls.length).toBe(1);
    expect(chatCalls[0]).toContain('session_id=s1');

    // Switch to a different session — history reloads with the new id.
    await renderChat({ sessionId: 's2' });
    await flushEffects();

    chatCalls = apiWithTotalCalls.filter((p) => p.includes('/chat?limit='));
    expect(chatCalls.length).toBe(2);
    expect(chatCalls[1]).toContain('session_id=s2');
  });

  it('a session holding only a failed run\'s row shows the failure, not "No messages yet"', async () => {
    // An import's background read whose key was rejected: the file holds
    // only the loop's LLM-error row, and the banner's in-memory event is
    // gone after a daemon restart (run-status answers none).
    chatInitialResponse = {
      data: [{
        role: 'system',
        content: 'LLM error (non-recoverable): invalid x-api-key. Stopping.',
        source: 'management',
        timestamp: '2026-11-11T10:00:00Z',
      }],
      total: 1,
    };
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    expect(container.textContent ?? '').not.toContain('No messages yet');
    const row = container.querySelector('[data-testid="sub-agent-activity"]');
    expect(row?.getAttribute('data-action')).toBe('failed');
    expect(row?.textContent ?? '').toContain('invalid x-api-key');
  });

  it('does NOT fetch /chat history when no session is resolved (sessionId undefined)', async () => {
    await renderChat({ sessionId: undefined });
    await flushEffects();

    const chatCalls = apiWithTotalCalls.filter((p) => p.includes('/chat?limit='));
    expect(chatCalls.length).toBe(0);
    // Empty state is shown, not a perpetual loading skeleton.
    expect(container.textContent ?? '').toContain('No messages yet');
  });
});

describe('T5 ChatView: per-session composer draft', () => {
  it('preserves the draft per session across a switch (type in A, switch to B, back to A)', async () => {
    await renderChat({ sessionId: 'A' });
    await flushEffects();

    // Type a draft into session A.
    await act(async () => {
      typeInComposer('hello from A');
    });
    let textarea = container.querySelector('textarea') as HTMLTextAreaElement;
    expect(textarea.value).toBe('hello from A');

    // Switch to session B — composer is empty (no draft for B yet).
    await renderChat({ sessionId: 'B' });
    await flushEffects();
    textarea = container.querySelector('textarea') as HTMLTextAreaElement;
    expect(textarea.value).toBe('');

    // Type a draft into B.
    await act(async () => {
      typeInComposer('hello from B');
    });
    textarea = container.querySelector('textarea') as HTMLTextAreaElement;
    expect(textarea.value).toBe('hello from B');

    // Switch back to A — A's draft is restored.
    await renderChat({ sessionId: 'A' });
    await flushEffects();
    textarea = container.querySelector('textarea') as HTMLTextAreaElement;
    expect(textarea.value).toBe('hello from A');

    // And back to B — B's draft is restored.
    await renderChat({ sessionId: 'B' });
    await flushEffects();
    textarea = container.querySelector('textarea') as HTMLTextAreaElement;
    expect(textarea.value).toBe('hello from B');
  });
});

describe('ChatView: one-shot composer prefill (route.draft / initialDraft, Workbench doorway spec 2026-07-24)', () => {
  it('seeds the composer with initialDraft when sessionId is already resolved, focused with the cursor at the end', async () => {
    const onDraftConsumed = vi.fn();
    await renderChat({ sessionId: 's1', initialDraft: 'Workbench · "do the thing"\n\n', onDraftConsumed });
    await flushEffects();

    const textarea = container.querySelector('textarea') as HTMLTextAreaElement;
    expect(textarea.value).toBe('Workbench · "do the thing"\n\n');
    expect(document.activeElement).toBe(textarea);
    expect(textarea.selectionStart).toBe(textarea.value.length);
    expect(textarea.selectionEnd).toBe(textarea.value.length);
    expect(onDraftConsumed).toHaveBeenCalledTimes(1);
  });

  it('survives the sessionId undefined→resolved transition (ChatTab async default-session resolution) without being blanked', async () => {
    // Mirrors the real navigation: WorkbenchPage sets route WITHOUT a
    // sessionId, so ChatView first mounts with sessionId=undefined; ChatTab
    // resolves a default session a tick later and the sessionId prop flips
    // to defined. The per-session draft map has no entry for that session
    // (never visited before) — naively that would blank the composer.
    const draft = 'Workbench · "do the thing"\n\n';
    await renderChat({ sessionId: undefined, initialDraft: draft });
    await flushEffects();
    let textarea = container.querySelector('textarea') as HTMLTextAreaElement;
    expect(textarea.value).toBe(draft);

    // Session resolves (same initialDraft prop — ChatTab doesn't change it).
    await renderChat({ sessionId: 's1', initialDraft: draft });
    await flushEffects();
    textarea = container.querySelector('textarea') as HTMLTextAreaElement;
    expect(textarea.value).toBe(draft);
  });

  it('does NOT discard a user edit made while sessionId is still resolving (critical fix: async-resolution overwrite)', async () => {
    // Same setup as the transition test above, but the user types something
    // ELSE into the composer during the window before ChatTab's async
    // default-session resolution completes. The session-swap effect must not
    // stomp that edit with the original (now stale) seeded draft when
    // sessionId finally resolves.
    const draft = 'Workbench · "do the thing"\n\n';
    await renderChat({ sessionId: undefined, initialDraft: draft });
    await flushEffects();

    await act(async () => {
      typeInComposer('actually, let me write something completely different');
    });
    let textarea = container.querySelector('textarea') as HTMLTextAreaElement;
    expect(textarea.value).toBe('actually, let me write something completely different');

    // Session resolves — same initialDraft prop, exactly as ChatTab would
    // pass (it doesn't re-derive or change it on this transition).
    await renderChat({ sessionId: 's1', initialDraft: draft });
    await flushEffects();
    textarea = container.querySelector('textarea') as HTMLTextAreaElement;
    expect(textarea.value).toBe('actually, let me write something completely different');
  });

  it('does NOT re-apply the draft on a later re-render with the same initialDraft (applies once, preserves user edits)', async () => {
    const draft = 'Workbench · "do the thing"\n\n';
    await renderChat({ sessionId: 's1', initialDraft: draft });
    await flushEffects();

    await act(async () => {
      typeInComposer('actually let me rewrite this');
    });
    let textarea = container.querySelector('textarea') as HTMLTextAreaElement;
    expect(textarea.value).toBe('actually let me rewrite this');

    // Parent re-renders with the SAME initialDraft prop (e.g. unrelated
    // App-level state change before route.draft is cleared) — must not stomp
    // the user's edit.
    await renderChat({ sessionId: 's1', initialDraft: draft });
    await flushEffects();
    textarea = container.querySelector('textarea') as HTMLTextAreaElement;
    expect(textarea.value).toBe('actually let me rewrite this');
  });

  it('does not auto-send or spawn a session when a draft is applied', async () => {
    await renderChat({ sessionId: undefined, initialDraft: 'Workbench · "do the thing"\n\n' });
    await flushEffects();
    await renderChat({ sessionId: 's1', initialDraft: 'Workbench · "do the thing"\n\n' });
    await flushEffects();

    expect(injectCalls.length).toBe(0);
    expect(startAgentCalls.length).toBe(0);
  });

  it('when no initialDraft is provided, behaves exactly as before (empty composer, no callback)', async () => {
    const onDraftConsumed = vi.fn();
    await renderChat({ sessionId: 's1', onDraftConsumed });
    await flushEffects();

    const textarea = container.querySelector('textarea') as HTMLTextAreaElement;
    expect(textarea.value).toBe('');
    expect(onDraftConsumed).not.toHaveBeenCalled();
  });
});

describe('ChatView: strict session_id event routing (seam 3 / Phase 3)', () => {
  // Live events are routed STRICTLY by session_id. A handler renders an event
  // iff event.session_id === the viewed sessionId. There is no viewingHolder
  // heuristic and no default-to-show path: an event for another session, or
  // with no session_id, is dropped. runStatusHolder is irrelevant to routing
  // now — these tests prove routing follows session_id, not the holder.

  it('renders a stream delta whose session_id matches the viewed session', async () => {
    runStatusHolder = 's1';
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      emitWs('chat.stream_delta', {
        type: 'chat.stream_delta',
        project_id: 'p1',
        session_id: 's1',
        text: 'streamed-token-XYZ',
        source: 'assistant',
        is_final: false,
      });
    });
    await nextAnimationFrame();

    expect(container.textContent ?? '').toContain('streamed-token-XYZ');
  });

  it('renders a matching-session delta even when the holder is unresolved (null)', async () => {
    // Routing is by session_id, not holder: a delta stamped for the viewed
    // session renders regardless of whether fetchHolder has resolved yet.
    // (Replaces the old "lenient null-holder window" behavior, which has been
    // removed because it defaulted to SHOW and leaked across sessions.)
    runStatusHolder = null;
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      emitWs('chat.stream_delta', {
        type: 'chat.stream_delta',
        project_id: 'p1',
        session_id: 's1',
        text: 'window-token-ABC',
        source: 'assistant',
        is_final: false,
      });
    });
    await nextAnimationFrame();

    expect(container.textContent ?? '').toContain('window-token-ABC');
  });

  it('does NOT render a stream delta with no session_id (no default-to-show)', async () => {
    runStatusHolder = 's1';
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      emitWs('chat.stream_delta', {
        type: 'chat.stream_delta',
        project_id: 'p1',
        // session_id deliberately omitted — must be dropped, never shown.
        text: 'nosession-token-NOPE',
        source: 'assistant',
        is_final: false,
      });
    });

    expect(container.textContent ?? '').not.toContain('nosession-token-NOPE');
  });

  it('does NOT render a stream delta stamped for a DIFFERENT session (even the holder)', async () => {
    // The holder is s2 but we view s1. s2's delta must not leak into s1's pane.
    runStatusHolder = 's2';
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      emitWs('chat.stream_delta', {
        type: 'chat.stream_delta',
        project_id: 'p1',
        session_id: 's2',
        text: 'other-session-token-XYZ',
        source: 'assistant',
        is_final: false,
      });
    });

    expect(container.textContent ?? '').not.toContain('other-session-token-XYZ');
  });

  it('does NOT render a live activity capsule for a DIFFERENT session', async () => {
    runStatusHolder = 's2';
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      emitWs('agent.activity', {
        type: 'agent.activity',
        project_id: 'p1',
        session_id: 's2',
        category: 'file_read',
        tool_name: 'Read',
        description: 'reading secret-file.txt',
        id: 'act-1',
        timestamp: new Date().toISOString(),
      });
    });

    expect(container.querySelector('[data-testid="agent_run"]')).toBeNull();
    expect(container.textContent ?? '').not.toContain('secret-file.txt');
  });

  it('renders a live activity capsule for the viewed session', async () => {
    runStatusHolder = 's1';
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      emitWs('agent.activity', {
        type: 'agent.activity',
        project_id: 'p1',
        session_id: 's1',
        category: 'file_read',
        tool_name: 'Read',
        description: 'reading visible-file.txt',
        id: 'act-2',
        timestamp: new Date().toISOString(),
      });
    });

    expect(container.querySelector('[data-testid="agent_run"]')).toBeTruthy();
    expect(container.textContent ?? '').toContain('visible-file.txt');
  });

  it('does NOT render a live capsule row for the fanout tool call', async () => {
    runStatusHolder = 's1';
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      emitWs('agent.activity', {
        type: 'agent.activity',
        project_id: 'p1',
        session_id: 's1',
        category: 'tool_use',
        tool_name: 'fanout',
        description: 'fanout: 3 tasks',
        id: 'act-fanout-1',
        timestamp: new Date().toISOString(),
      });
    });

    expect(container.textContent ?? '').not.toContain('fanout: 3 tasks');
  });

  it('MULTI-SESSION LEAK TEST: no event type leaks from session s2 into s1 — and s1 events still render', async () => {
    // Covers stream_delta PLUS the two formerly-always-on handlers (approval
    // request + agent.notify). None may default to "show": an event for s2
    // must never appear while viewing s1, and s1's own events must render.
    runStatusHolder = 's1';
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();

    // --- s2 events: must all be dropped ---
    await act(async () => {
      emitWs('chat.stream_delta', {
        type: 'chat.stream_delta', project_id: 'p1', session_id: 's2',
        text: 'LEAK-DELTA-s2', source: 'assistant', is_final: false,
      });
      emitWs('approval.request', {
        type: 'approval.request', project_id: 'p1', session_id: 's2',
        what: 'LEAK-APPROVAL-s2', tool_name: 'shell', tool_call_id: 'tc-s2',
        tool_args: {}, recent_activity: [],
      });
      emitWs('agent.notify', {
        type: 'agent.notify', project_id: 'p1', session_id: 's2',
        title: 'LEAK-NOTIFY-s2', body: 'should not show', urgency: 'normal',
        timestamp: new Date().toISOString(),
      });
    });
    await nextAnimationFrame();

    const afterS2 = container.textContent ?? '';
    expect(afterS2).not.toContain('LEAK-DELTA-s2');
    expect(afterS2).not.toContain('LEAK-APPROVAL-s2');
    expect(afterS2).not.toContain('LEAK-NOTIFY-s2');

    // --- s1 events: must all render (proves routing isn't just dropping everything) ---
    await act(async () => {
      emitWs('chat.stream_delta', {
        type: 'chat.stream_delta', project_id: 'p1', session_id: 's1',
        text: 'SHOW-DELTA-s1', source: 'assistant', is_final: false,
      });
      emitWs('approval.request', {
        type: 'approval.request', project_id: 'p1', session_id: 's1',
        // shell would render through the localized activity template
        // ("Ran: {command}") and swallow the marker — use a command arg so
        // the marker survives the derived sentence.
        what: 'SHOW-APPROVAL-s1', tool_name: 'shell', tool_call_id: 'tc-s1',
        tool_args: { command: 'SHOW-APPROVAL-s1' }, recent_activity: [],
      });
      emitWs('agent.notify', {
        type: 'agent.notify', project_id: 'p1', session_id: 's1',
        title: 'SHOW-NOTIFY-s1', body: 'visible', urgency: 'normal',
        timestamp: new Date().toISOString(),
      });
    });
    await nextAnimationFrame();

    const afterS1 = container.textContent ?? '';
    expect(afterS1).toContain('SHOW-DELTA-s1');
    expect(afterS1).toContain('SHOW-APPROVAL-s1');
    expect(afterS1).toContain('SHOW-NOTIFY-s1');
    // And the s2 events are STILL absent after rendering s1's.
    expect(afterS1).not.toContain('LEAK-DELTA-s2');
    expect(afterS1).not.toContain('LEAK-APPROVAL-s2');
    expect(afterS1).not.toContain('LEAK-NOTIFY-s2');
  });
});

describe('ChatView: fanout worker messages do not leak into main chat (spec 009 §0.5-8)', () => {
  // Fanout workers are ephemeral task executors (worker:<fanout_id>-<index>
  // handles), not persistent collaborators — their live turn output is
  // surfaced only via the fanout progress card / join summary, never as a
  // main-chat bubble. This mirrors SubAgentStatusBar's own `worker:` filter
  // (chips bar), which already excludes them.

  it('does NOT render a chat.sub_agent_message whose source is a worker: handle', async () => {
    runStatusHolder = 's1';
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      emitWs('chat.sub_agent_message', {
        type: 'chat.sub_agent_message',
        project_id: 'p1',
        session_id: 's1',
        content: 'WORKER-LEAK-TEXT should never render',
        source: 'worker:abcd1234-0',
        timestamp: new Date().toISOString(),
      });
    });

    expect(container.textContent ?? '').not.toContain('WORKER-LEAK-TEXT');
  });

  it('still renders a chat.sub_agent_message from a non-worker (persistent) sub-agent handle', async () => {
    runStatusHolder = 's1';
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      emitWs('chat.sub_agent_message', {
        type: 'chat.sub_agent_message',
        project_id: 'p1',
        session_id: 's1',
        content: 'CLAUDE-CODE-REPLY visible text',
        source: 'claude-code',
        timestamp: new Date().toISOString(),
      });
    });

    expect(container.textContent ?? '').toContain('CLAUDE-CODE-REPLY visible text');
  });
});

// The chat composer's attachment machinery lives in the shared
// useAttachments hook (spec 053). These guard the ChatView side of that
// extraction: the chips still render, send is still gated on in-flight
// uploads, and the uploaded path still ships inline as an <attached_files>
// block — chat's wire format, which the queue path deliberately does NOT use.
describe('ChatView composer attachments', () => {
  /** Pick a file through the hidden composer file input. */
  function pickFile(name = 'notes.txt') {
    const input = container.querySelector(
      '[data-testid="attachment-file-input"]',
    ) as HTMLInputElement;
    const file = new File(['abcd'], name, { type: 'text/plain' });
    Object.defineProperty(input, 'files', { value: [file], configurable: true });
    input.dispatchEvent(new Event('change', { bubbles: true }));
  }

  it('renders a chip and sends the uploaded path inline as an attachments block', async () => {
    uploadFileMock = async () => ({ path: 'uploads/notes.txt', size: 4 });
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      pickFile();
    });
    await flushEffects();

    expect(container.querySelector('[data-testid="chip-strip"]')).toBeTruthy();
    expect(container.querySelector('[data-testid="chip-check"]')).toBeTruthy();

    await act(async () => {
      typeInComposer('look at this');
    });
    const send = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    await act(async () => {
      send.click();
      await Promise.resolve();
    });

    expect(injectCalls.length).toBe(1);
    // injectMessage(projectId, content, target, nonce, attachments, sessionId)
    expect(injectCalls[0][4]).toEqual([
      { path: 'uploads/notes.txt', mime: 'text/plain', size: 4 },
    ]);
    // Composer chips clear on send, and the optimistic bubble renders the
    // attachment — which only happens if the client-built block went inline.
    expect(container.querySelector('[data-testid="chip-strip"]')).toBeNull();
    expect(container.textContent ?? '').toContain('notes.txt');
  });

  it('desktop app: the attach button picks by local path and sends it marked local, no upload', async () => {
    let uploaded = false;
    uploadFileMock = async () => { uploaded = true; return { path: 'uploads/x', size: 1 }; };
    const big = 50 * 1024 * 1024;
    (window as unknown as { pywebview: unknown }).pywebview = { api: {
      pick_folder: async () => null,
      pick_files: async () => [{ path: '/Users/me/big.bin', name: 'big.bin', size: big, mime: 'application/octet-stream' }],
    } };
    try {
      await renderChat({ agentStatus: 'idle', sessionId: 's1' });
      await flushEffects();
      const attach = container.querySelector('button[aria-label="Attach files"]') as HTMLButtonElement;
      await act(async () => { attach.click(); await Promise.resolve(); });
      await flushEffects();
      const chip = container.querySelector('[data-testid="chip-strip"] [data-testid="attachment-chip"]');
      expect(chip?.getAttribute('data-local')).toBe('true');
      expect(chip?.getAttribute('title')).toBe('/Users/me/big.bin');
      // Nothing to confirm: no "uploaded" check on a path chip.
      expect(container.querySelector('[data-testid="chip-strip"] [data-testid="chip-check"]')).toBeNull();
      await act(async () => { typeInComposer('how big?'); });
      const send = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
      await act(async () => { send.click(); await Promise.resolve(); });
      expect(injectCalls.length).toBe(1);
      expect(injectCalls[0][4]).toEqual([
        { path: '/Users/me/big.bin', mime: 'application/octet-stream', size: big, local: true },
      ]);
      expect(uploaded).toBe(false);
      expect(container.textContent ?? '').toContain('big.bin');
    } finally {
      delete (window as unknown as { pywebview?: unknown }).pywebview;
    }
  });

  it('a failed chip beside a good one blocks Send, says why, and unblocks when removed', async () => {
    let n = 0;
    uploadFileMock = async () => {
      n += 1;
      if (n === 1) throw new Error('boom');
      return { path: 'uploads/good.txt', size: 4 };
    };
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    await act(async () => { typeInComposer('here are the cards'); });
    await act(async () => { pickFile(); });
    await flushEffects();
    await act(async () => { pickFile(); });
    await flushEffects();
    expect(container.querySelectorAll('[data-testid="chip-strip"] [data-testid="attachment-chip"]')).toHaveLength(2);

    const send = () => container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    expect(send().disabled).toBe(true);
    expect(send().getAttribute('data-tip')).toBe('A file failed to attach. Remove it or retry');
    expect(container.querySelector('[data-testid="attach-error"]')?.textContent).toBe('A file failed to attach. Remove it or retry');
    // Enter does not get around it.
    const ta = container.querySelector('textarea') as HTMLTextAreaElement;
    await act(async () => {
      ta.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
      await Promise.resolve();
    });
    expect(injectCalls.length).toBe(0);
    expect(ta.value).toBe('here are the cards');

    const remove = container.querySelector('[data-testid="chip-strip"] button[aria-label="Remove attachment"]') as HTMLButtonElement;
    await act(async () => { remove.click(); });
    expect(container.querySelector('[data-testid="attach-error"]')).toBeNull();
    expect(send().disabled).toBe(false);
    await act(async () => { send().click(); await Promise.resolve(); });
    expect(injectCalls.length).toBe(1);
    expect(injectCalls[0][4]).toHaveLength(1);
  });

  it('disables Send while an upload is in flight', async () => {
    uploadFileMock = () => new Promise(() => {}); // never settles
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      typeInComposer('waiting on the upload');
    });
    await act(async () => {
      pickFile();
    });
    await flushEffects();

    expect(container.querySelector('[data-testid="chip-spinner"]')).toBeTruthy();
    const send = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    expect(send.disabled).toBe(true);
    await act(async () => {
      send.click();
      await Promise.resolve();
    });
    expect(injectCalls.length).toBe(0);
  });

  /** Paste plain text into the composer the way a browser does. */
  function pasteText(text: string): Event {
    const ta = container.querySelector('textarea') as HTMLTextAreaElement;
    const ev = new Event('paste', { bubbles: true, cancelable: true });
    Object.defineProperty(ev, 'clipboardData', {
      value: { items: [], getData: (type: string) => (type === 'text/plain' ? text : '') },
    });
    ta.dispatchEvent(ev);
    return ev;
  }

  it('a long paste is a chip; it is sent inside the content, after the words, not as an attachment', async () => {
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    const long = Array(80).fill('stack frame').join('\n');
    let ev: Event | null = null;
    await act(async () => { ev = pasteText(long); });
    expect(ev!.defaultPrevented).toBe(true);
    expect((container.querySelector('textarea') as HTMLTextAreaElement).value).toBe('');
    expect(container.querySelector('[data-testid="chip-strip"] [data-pasted="true"]')).toBeTruthy();
    await act(async () => { typeInComposer('why'); });
    const send = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    await act(async () => { send.click(); await Promise.resolve(); });
    expect(injectCalls.length).toBe(1);
    expect(injectCalls[0][1]).toBe(appendPastedBlocks('why', [long]));
    expect(injectCalls[0][4]).toBeUndefined();
    // The bubble shows a chip, not the wall of text.
    expect(container.querySelector('[data-testid="chip-strip"]')).toBeNull();
    const bubble = container.querySelector('[data-testid="user-message"]');
    expect(bubble?.querySelector('[data-pasted="true"]')).toBeTruthy();
    expect(bubble?.textContent ?? '').not.toContain('stack frame');
  });

  it('a short paste stays text; a paste-only message can be sent', async () => {
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    let ev: Event | null = null;
    await act(async () => { ev = pasteText('short'); });
    expect(ev!.defaultPrevented).toBe(false);
    expect(container.querySelector('[data-testid="chip-strip"]')).toBeNull();
    const long = 'q'.repeat(3000);
    await act(async () => { pasteText(long); });
    const send = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    expect(send.disabled).toBe(false);
    await act(async () => { send.click(); await Promise.resolve(); });
    expect(injectCalls.length).toBe(1);
    expect(injectCalls[0][1]).toBe(appendPastedBlocks('', [long]));
  });

  it('a send that queues comes back on edit with its pasted chip, not duplicated in the text', async () => {
    injectMessageMock = async () => ({ status: 'queued_same_session' });
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    const long = 'r'.repeat(2500);
    await act(async () => { pasteText(long); });
    await act(async () => { typeInComposer('later'); });
    const send = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    await act(async () => { send.click(); await Promise.resolve(); });
    await flushEffects();
    expect(container.querySelector('[data-testid="queue-row-chip"]')?.textContent).toContain('Pasted text');
    const edit = container.querySelector('[data-testid="queue-row-edit"]') as HTMLButtonElement;
    await act(async () => { edit.click(); await Promise.resolve(); });
    await flushEffects();
    expect((container.querySelector('textarea') as HTMLTextAreaElement).value).toBe('later');
    const chips = container.querySelectorAll('[data-testid="chip-strip"] [data-pasted="true"]');
    expect(chips.length).toBe(1);
  });
});

describe('T5 ChatView: inject targets the viewed session', () => {
  it('passes the viewed sessionId as the 6th injectMessage argument', async () => {
    runStatusHolder = 's1';
    await renderChat({ agentStatus: 'idle', sessionId: 's7' });
    await flushEffects();

    await act(async () => {
      typeInComposer('do the thing');
    });
    // Click the Send button (idle branch).
    const send = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    await act(async () => {
      send.click();
      await Promise.resolve();
    });

    expect(injectCalls.length).toBe(1);
    // injectMessage(projectId, content, target, nonce, attachments, sessionId)
    const args = injectCalls[0];
    expect(args[0]).toBe('p1');
    expect(args[1]).toBe('do the thing');
    expect(args[5]).toBe('s7');
  });

  // Spec 155: sessions of a project run in parallel. The viewed session's
  // own status drives the composer, so a send to an idle session while
  // ANOTHER session runs is a normal send: Send (not Queue), no waiting card,
  // no Run now — the 202 queued_pending_slot / slot_held contract is gone.
  it('a send to an idle session while another session runs is a normal send', async () => {
    injectMessageMock = async () => ({ status: 'started' });
    await renderChat({ agentStatus: 'idle', sessionId: 's-b' });
    await flushEffects();
    await act(async () => {
      typeInComposer('second session task');
    });
    const send = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    expect(send).toBeTruthy();
    expect([...container.querySelectorAll('button')].some(
      (b) => (b.textContent ?? '').trim() === 'Queue')).toBe(false);
    await act(async () => {
      send.click();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(injectCalls.length).toBe(1);
    expect(injectCalls[0][5]).toBe('s-b');
    expect(container.textContent ?? '').toContain('second session task');
    expect(container.querySelector('[data-testid="pending-input-notice"]')).toBeNull();
    expect(container.textContent ?? '').not.toContain('Waiting for other sessions');
    expect(container.querySelector('[data-testid="pending-input-notice-run-now"]')).toBeNull();
    expect(container.querySelector('[data-testid="slot-held-notice"]')).toBeNull();
  });
});

// ─── Spec 006: pending-input queue (frontend §3h, tests 13-19) ─────────────

// Spec 074 hidden-response bug (manual-verification, 2026-08-31): a pinned
// worker's live response bubble lives ONLY in `items` (handleSubAgentMessage
// never mirrors it into rawMessages), and a pinned dispatch keeps the
// management loop idle/holderless — so the Bug29-D2 reseed gate never
// protects it. The next send pushes the optimistic row into rawMessages and
// the wholesale reseed wipes the previous response. Fix: a sub-agent
// terminal event for the viewed session triggers the existing catch-up
// refetch, whose /chat response carries the server-synthesized bubble.
describe('Spec 074: pinned worker response survives the next send (terminal catch-up)', () => {
  const userRow = {
    role: 'user',
    content: 'check the announcements',
    timestamp: '2026-08-31T09:02:29Z',
  };
  const markerRow = {
    role: 'system',
    source: 'daemon',
    content:
      '[Sub-agent] Message sent to codex: "check the announcements". ' +
      'Transcript: /ws/orbital/sub_agents/codex/abc.jsonl',
    timestamp: '2026-08-31T09:02:35Z',
  };
  const syntheticRow = {
    role: 'assistant',
    content: 'codex full answer about the memory announcement',
    source: 'sub_agent',
    sub_agent_handle: 'codex',
    sub_agent_tool_rows: [],
    sub_agent_duration: 2.0,
    timestamp: '2026-08-31T09:02:35Z',
    session_id: 's1',
  };
  const terminalRow = {
    role: 'system',
    source: 'daemon',
    content:
      '[Sub-agent] codex completed. Summary: codex full answer about the ' +
      'memory announcement. Transcript: /ws/orbital/sub_agents/codex/abc.jsonl.',
    timestamp: '2026-08-31T09:04:45Z',
  };

  it('refetches /chat on sub_agent.completed and keeps the response visible after a subsequent send', async () => {
    // Server truth BEFORE completion: no synthetic bubble yet.
    chatInitialResponse = { data: [userRow, markerRow], total: 2 };
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    const fetchesAfterMount = apiWithTotalCalls.length;

    // Live: the worker's response arrives over WS (items-only bubble).
    await act(async () => {
      emitWs('chat.sub_agent_message', {
        type: 'chat.sub_agent_message',
        project_id: 'p1',
        session_id: 's1',
        content: 'codex full answer about the memory announcement',
        source: 'codex',
        timestamp: '2026-08-31T09:04:44Z',
      });
    });
    expect(container.textContent ?? '').toContain('codex full answer');

    // The turn closes server-side: /chat now serves the synthetic bubble.
    chatInitialResponse = {
      data: [userRow, markerRow, syntheticRow, terminalRow],
      total: 4,
    };
    await act(async () => {
      emitWs('sub_agent.completed', {
        type: 'sub_agent.completed',
        project_id: 'p1',
        session_id: 's1',
        handle: 'codex',
        summary: 'codex full answer about the memory announcement',
      });
    });
    await flushEffects();
    // The terminal event triggered the catch-up refetch.
    expect(apiWithTotalCalls.length).toBeGreaterThan(fetchesAfterMount);

    // Subsequent send: the reseed must not hide the previous response.
    await act(async () => {
      typeInComposer('follow-up question');
    });
    const send = container.querySelector(
      'button[aria-label="Send"]',
    ) as HTMLButtonElement;
    await act(async () => {
      send.click();
      await Promise.resolve();
      await Promise.resolve();
    });
    await flushEffects();

    expect(container.textContent ?? '').toContain('codex full answer');
  });

  it('ignores terminal events for other sessions (strict session routing)', async () => {
    chatInitialResponse = { data: [userRow, markerRow], total: 2 };
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    const fetchesAfterMount = apiWithTotalCalls.length;

    await act(async () => {
      emitWs('sub_agent.completed', {
        type: 'sub_agent.completed',
        project_id: 'p1',
        session_id: 'OTHER',
        handle: 'codex',
        summary: 'irrelevant',
      });
    });
    await flushEffects();
    expect(apiWithTotalCalls.length).toBe(fetchesAfterMount);
  });
});

// Spec 138: the left-off cards take the examples' place in a new session's
// empty chat; a card opens its session through the parent, and picking a
// different agent there before the first send is reported once.
describe('Spec 138: left-off cards in the empty chat', () => {
  const LAST = { session_id: 'imp_codex_1', agent: 'codex', user_text: 'add a hide list', at: new Date().toISOString(), git: null };

  it('replaces the example prompts when the project has history, and a card opens its session', async () => {
    leftOffResponse = { last_time: LAST, unfinished: [] };
    const onOpenSession = vi.fn();
    await act(async () => {
      root.render(
        <ChatView projectId="p1" project={project} agentStatus={'idle' as never} agents={[]} sessionId="s-new" onOpenSession={onOpenSession} />,
      );
    });
    await flushEffects();
    expect(container.querySelector('[data-testid="chat-empty-examples"]')).toBeNull();
    const card = container.querySelector('[data-testid="left-off-last"]') as HTMLButtonElement;
    expect(card.textContent).toContain('add a hide list');
    await act(async () => { card.click(); });
    expect(onOpenSession).toHaveBeenCalledWith('imp_codex_1');
  });

  it('reports agent_switch_after_open when the pin changes in the opened session before a send', async () => {
    leftOffResponse = { last_time: LAST, unfinished: [] };
    const agents = [{ slug: 'claude-code', name: 'Claude Code' }];
    const onOpenSession = vi.fn();
    const draw = (sessionId: string) => act(async () => {
      root.render(
        <ChatView projectId="p1" project={project} agentStatus={'idle' as never} agents={agents} sessionId={sessionId} onOpenSession={onOpenSession} />,
      );
    });
    await draw('s-new');
    await flushEffects();
    await act(async () => { (container.querySelector('[data-testid="left-off-last"]') as HTMLButtonElement).click(); });
    // The parent navigates to the opened session.
    await draw('imp_codex_1');
    await flushEffects();

    const pick = async (label: string) => {
      await act(async () => { (container.querySelector('[data-testid="pin-target-select"] > button') as HTMLButtonElement).click(); });
      const option = Array.from(container.querySelectorAll('[role="option"]')).find((el) => el.textContent?.includes(label)) as HTMLButtonElement;
      await act(async () => { option.click(); });
    };
    await pick('Claude Code');
    expect(telemetryEvents.filter((e) => e === 'agent_switch_after_open')).toHaveLength(1);
    // Once per open.
    await pick('Orbital');
    expect(telemetryEvents.filter((e) => e === 'agent_switch_after_open')).toHaveLength(1);
  });
});

// Spec 153: an imported project opens on the cards, and the private-notes card
// sits above the left-off cards. Spec 167: no project gets a scan offer.
describe('Spec 153: imported project first screen', () => {
  const imported = { ...project, is_empty_workspace: false, imported: true, available_workers: ['claude-code', 'codex'] };

  it('shows the notes card above the left-off cards', async () => {
    importedNotesResponse = { agent: 'claude-code', count: 145, folded: true, index_path: 'orbital/imported/claude-code/INDEX.md' };
    leftOffResponse = { last_time: { session_id: 'imp_codex_1', agent: 'codex', user_text: 'add a hide list', at: new Date().toISOString(), git: null }, unfinished: [] };
    await act(async () => {
      root.render(<ChatView projectId="p1" project={imported} agentStatus={'idle' as never} agents={[]} />);
    });
    await flushEffects();
    expect([...container.querySelectorAll('button')].some((b) => /^skip$/i.test((b.textContent ?? '').trim()))).toBe(false);
    const card = container.querySelector('[data-testid="private-notes-card"]');
    expect(card?.textContent).toContain('145 memories');
    const leftOff = container.querySelector('[data-testid="left-off"]');
    expect(leftOff).not.toBeNull();
    // Above: the card precedes the left-off block in document order.
    expect(card!.compareDocumentPosition(leftOff!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it('a new project on a folder with files opens on the empty chat: no Scan / Skip card', async () => {
    importedNotesResponse = { agent: 'claude-code', count: 145, folded: true, index_path: 'orbital/imported/claude-code/INDEX.md' };
    await act(async () => {
      root.render(<ChatView projectId="p1" project={{ ...project, is_empty_workspace: false }} agentStatus={'idle' as never} agents={[]} />);
    });
    await flushEffects();
    const labels = [...container.querySelectorAll('button')].map((b) => (b.textContent ?? '').trim());
    expect(labels.some((l) => /^(skip|scan)$/i.test(l))).toBe(false);
    expect(container.textContent ?? '').toContain('No messages yet');
    expect(container.querySelector('[data-testid="private-notes-card"]')).toBeNull();
  });
});

// Spec 074 lock-race (manual-verification bug, 2026-08-31): picking a pin
// target fires a fire-and-forget PATCH that write-locks the session JSONL
// server-side; a send landing inside that burst was rejected with the
// message dropped. handleSend must serialize behind the in-flight PATCH.
describe('Spec 074: send serializes behind the in-flight pin PATCH', () => {
  it('holds the inject until the pin PATCH settles, then dispatches pinned', async () => {
    let releasePatch!: () => void;
    sessionsPatchGate = new Promise<void>((r) => { releasePatch = r; });

    await renderChat({
      agentStatus: 'idle',
      sessionId: 's1',
      agents: [{ slug: 'claude-code', name: 'Claude Code' }],
    });
    await flushEffects();

    // Open the pin dropdown and pick the worker — fires the (gated) PATCH.
    const pinToggle = container.querySelector(
      '[data-testid="pin-target-select"] > button',
    ) as HTMLButtonElement;
    await act(async () => { pinToggle.click(); });
    const option = Array.from(
      container.querySelectorAll('[role="option"]'),
    ).find((el) => el.textContent?.includes('Claude Code')) as HTMLButtonElement;
    expect(option).toBeTruthy();
    await act(async () => { option.click(); });
    expect(sessionsPatchCalls.length).toBe(1);

    await act(async () => { typeInComposer('hi worker'); });
    const send = container.querySelector(
      'button[aria-label="Send"]',
    ) as HTMLButtonElement;
    await act(async () => {
      send.click();
      await Promise.resolve();
      await Promise.resolve();
    });

    // PATCH still in flight → the inject must NOT have fired yet.
    expect(injectCalls.length).toBe(0);

    await act(async () => {
      releasePatch();
      await Promise.resolve();
    });
    await flushEffects();

    // PATCH settled → the send goes out, pinned to the picked worker.
    expect(injectCalls.length).toBe(1);
    // injectMessage(projectId, content, target, nonce, attachments, sessionId, pinned)
    expect(injectCalls[0][1]).toBe('hi worker');
    expect(injectCalls[0][2]).toBe('claude-code');
    expect(injectCalls[0][6]).toBe(true);
  });
});

// Spec 096: ChatView is mounted once per PROJECT, so its spinner state
// outlives a session switch. "Thinking..." and the pinned-send dots belong to
// the session doing the work; every other session's pane must stay quiet,
// and switching back must bring them back.
describe('Spec 096: live indicators stay on the session doing the work', () => {
  const thinkingVisible = () => (container.textContent ?? '').includes('Thinking...');
  const workerDotsVisible = () => (container.textContent ?? '').includes('●●●');

  // Spec 155: agentStatus is the VIEWED session's own status (App keeps one
  // per session), so switching sessions switches the status with it.
  it('shows Thinking only on the session that runs, across a switch away and back', async () => {
    await renderChat({ agentStatus: 'idle', sessionId: 'A' });
    await flushEffects();
    await renderChat({ agentStatus: 'running', sessionId: 'A' });
    await flushEffects();
    expect(thinkingVisible()).toBe(true);

    // The regression: an idle session showed the running session's spinner.
    await renderChat({ agentStatus: 'idle', sessionId: 'B' });
    await flushEffects();
    expect(thinkingVisible()).toBe(false);

    await renderChat({ agentStatus: 'running', sessionId: 'A' });
    await flushEffects();
    expect(thinkingVisible()).toBe(true);

    await renderChat({ agentStatus: 'idle', sessionId: 'A' });
    await flushEffects();
    expect(thinkingVisible()).toBe(false);
  });

  it('shows Thinking on mount straight into a running turn (mid-run reload)', async () => {
    await renderChat({ agentStatus: 'running', sessionId: 'A' });
    await flushEffects();
    expect(thinkingVisible()).toBe(true);
  });

  it('shows no Thinking after a mid-run reload on an idle session', async () => {
    await renderChat({ agentStatus: 'idle', sessionId: 'B' });
    await flushEffects();
    expect(thinkingVisible()).toBe(false);
  });

  it('two sessions running at once both show Thinking', async () => {
    await renderChat({ agentStatus: 'running', sessionId: 'A' });
    await flushEffects();
    expect(thinkingVisible()).toBe(true);
    await renderChat({ agentStatus: 'running', sessionId: 'B' });
    await flushEffects();
    expect(thinkingVisible()).toBe(true);
  });

  it('keeps Thinking on the holder while it is waiting on its workers', async () => {
    runStatusHolder = 'A';
    await renderChat({ agentStatus: 'idle', sessionId: 'A' });
    await flushEffects();
    await renderChat({ agentStatus: 'running', sessionId: 'A' });
    await flushEffects();
    await renderChat({ agentStatus: 'waiting', sessionId: 'A' });
    await flushEffects();
    expect(thinkingVisible()).toBe(true);
  });

  it('shows the pinned-send dots only on the session that sent', async () => {
    let releaseInject!: () => void;
    injectMessageMock = () =>
      new Promise((resolve) => {
        releaseInject = () => resolve({ status: 'Message sent to claude-code.' });
      });
    await renderChat({
      agentStatus: 'idle',
      sessionId: 'A',
      agents: [{ slug: 'claude-code', name: 'Claude Code' }],
    });
    await flushEffects();

    const pinToggle = container.querySelector(
      '[data-testid="pin-target-select"] > button',
    ) as HTMLButtonElement;
    await act(async () => { pinToggle.click(); });
    const option = Array.from(
      container.querySelectorAll('[role="option"]'),
    ).find((el) => el.textContent?.includes('Claude Code')) as HTMLButtonElement;
    await act(async () => { option.click(); });
    await act(async () => { typeInComposer('hi worker'); });
    const send = container.querySelector(
      'button[aria-label="Send"]',
    ) as HTMLButtonElement;
    await act(async () => {
      send.click();
      await Promise.resolve();
      await Promise.resolve();
    });
    await flushEffects();
    expect(injectCalls.length).toBe(1);
    expect(workerDotsVisible()).toBe(true);

    // The inject is still in flight (slow relay) when the user switches.
    await renderChat({
      agentStatus: 'idle',
      sessionId: 'B',
      agents: [{ slug: 'claude-code', name: 'Claude Code' }],
    });
    await flushEffects();
    expect(workerDotsVisible()).toBe(false);

    await renderChat({
      agentStatus: 'idle',
      sessionId: 'A',
      agents: [{ slug: 'claude-code', name: 'Claude Code' }],
    });
    await flushEffects();
    expect(workerDotsVisible()).toBe(true);

    await act(async () => { releaseInject(); });
    await flushEffects();
    expect(workerDotsVisible()).toBe(false);
  });

  // 2026-12-02: the dots are the worker's row, so they carry its mark and its
  // display name (they showed Orbital's mark over the slug).
  it('the pinned-send dots carry the worker\u2019s mark and display name', async () => {
    let releaseInject!: () => void;
    injectMessageMock = () =>
      new Promise((resolve) => {
        releaseInject = () => resolve({ status: 'Message sent to claude-code.' });
      });
    await renderChat({
      agentStatus: 'idle',
      sessionId: 'A',
      agents: [{ slug: 'claude-code', name: 'Claude Code' }],
    });
    await flushEffects();
    const pinToggle = container.querySelector(
      '[data-testid="pin-target-select"] > button',
    ) as HTMLButtonElement;
    await act(async () => { pinToggle.click(); });
    const option = Array.from(
      container.querySelectorAll('[role="option"]'),
    ).find((el) => el.textContent?.includes('Claude Code')) as HTMLButtonElement;
    await act(async () => { option.click(); });
    await act(async () => { typeInComposer('hi worker'); });
    const send = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    await act(async () => {
      send.click();
      await Promise.resolve();
      await Promise.resolve();
    });
    await flushEffects();
    const row = container.querySelector('[data-testid="worker-typing"]') as HTMLElement;
    expect(row).not.toBeNull();
    const avatar = row.querySelector('[data-testid="message-avatar"]') as HTMLElement;
    expect(avatar.getAttribute('data-agent-handle')).toBe('claude-code');
    expect(row.querySelector('[data-testid="worker-typing-name"]')?.textContent).toBe('Claude Code');
    await act(async () => { releaseInject(); });
    await flushEffects();
  });
});

describe('ChatView: the composer queue block (spec 006, 2026-11-24)', () => {
  // A queued message is a row inside the composer, not a bubble in the chat,
  // until it is really sent. Seed rows through GET /pending (the reconnect
  // path), or send while running.
  async function seedQueued(entries: Array<Record<string, unknown> & { nonce: string; content: string }>, sessionId = 's1') {
    getPendingMock = async () => ({
      holder: null,
      pending: entries.map((e, i) => ({
        session_id: sessionId, position: i + 1, kind: 'same', ...e,
      })),
    });
    await renderChat({ agentStatus: 'running', sessionId });
    await flushEffects();
  }

  async function sendQueued(text: string, sessionId = 's1') {
    injectMessageMock = async () => ({ status: 'queued_same_session' });
    await renderChat({ agentStatus: 'running', sessionId });
    await flushEffects();
    await act(async () => {
      typeInComposer(text);
    });
    const btn = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    await act(async () => {
      btn.click();
      await Promise.resolve();
      await Promise.resolve();
    });
    return injectCalls[injectCalls.length - 1][3] as string; // the nonce
  }

  const rows = () => [...container.querySelectorAll('[data-testid="queue-row"]')];
  const rowTexts = () => rows().map((r) => r.querySelector('[data-testid="queue-row-text"]')?.textContent ?? '');
  /** Text in the chat column (the queue block excluded). */
  const chatText = () => {
    const clone = container.cloneNode(true) as HTMLElement;
    clone.querySelector('[data-testid="queue-block"]')?.remove();
    clone.querySelector('textarea')?.remove();
    return clone.textContent ?? '';
  };
  const click = async (el: Element | null) => {
    await act(async () => {
      (el as HTMLButtonElement).click();
      await Promise.resolve();
      await Promise.resolve();
    });
  };

  it('a message sent while the agent runs is a row, not a bubble', async () => {
    await sendQueued('queued while running');
    expect(rowTexts()).toEqual(['queued while running']);
    expect(chatText()).not.toContain('queued while running');
  });

  it('chat.pending_dispatched moves it from the block into the chat', async () => {
    const nonce = await sendQueued('hello again');
    await act(async () => {
      emitWs('chat.pending_dispatched', {
        type: 'chat.pending_dispatched', project_id: 'p1', session_id: 's1', nonce,
      });
    });
    expect(rows()).toHaveLength(0);
    expect(chatText()).toContain('hello again');
  });

  it('dispatch of one row leaves the others', async () => {
    await seedQueued([{ nonce: 'n-first', content: 'first queued' }, { nonce: 'n-dispatch', content: 'second queued' }]);
    expect(rowTexts()).toEqual(['first queued', 'second queued']);
    await act(async () => {
      emitWs('chat.pending_dispatched', {
        type: 'chat.pending_dispatched', project_id: 'p1', session_id: 's1', nonce: 'n-dispatch',
      });
    });
    expect(rowTexts()).toEqual(['first queued']);
  });

  it('a dispatch for another session does not touch this block', async () => {
    await sendQueued('hello B');
    await act(async () => {
      emitWs('chat.pending_dispatched', {
        type: 'chat.pending_dispatched', project_id: 'p1', session_id: 's-other', nonce: 'whatever',
      });
    });
    expect(rowTexts()).toEqual(['hello B']);
  });

  it('switching away and back rebuilds the rows from GET /pending, with no bubble', async () => {
    await sendQueued('hello B');
    getPendingMock = async () => ({
      holder: null,
      pending: [{ session_id: 's1', nonce: 'n-recovered', content: 'hello B', position: 1, kind: 'same' }],
    });
    await renderChat({ agentStatus: 'idle', sessionId: 's2' });
    await flushEffects();
    expect(rows()).toHaveLength(0);
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    expect(rowTexts()).toEqual(['hello B']);
    expect(chatText()).not.toContain('hello B');
  });

  it('a long wait keeps the nonce: the persisted echo draws no duplicate', async () => {
    vi.useFakeTimers();
    try {
      getPendingMock = async () => ({
        holder: null,
        pending: [{ session_id: 's1', nonce: 'n-long', content: 'long-wait-msg', position: 1, kind: 'same' }],
      });
      await renderChat({ agentStatus: 'running', sessionId: 's1' });
      await act(async () => { await Promise.resolve(); await Promise.resolve(); });
      await act(async () => {
        vi.advanceTimersByTime(40_000);
        emitWs('chat.user_message', {
          type: 'chat.user_message', project_id: 'p1', session_id: 's1',
          content: 'unrelated', nonce: 'n-unrelated', timestamp: new Date().toISOString(),
        });
      });
      await act(async () => {
        emitWs('chat.pending_dispatched', {
          type: 'chat.pending_dispatched', project_id: 'p1', session_id: 's1', nonce: 'n-long',
        });
        emitWs('chat.user_message', {
          type: 'chat.user_message', project_id: 'p1', session_id: 's1',
          content: 'long-wait-msg', nonce: 'n-long', timestamp: new Date().toISOString(),
        });
      });
      expect(chatText().split('long-wait-msg').length - 1).toBe(1);
    } finally {
      vi.useRealTimers();
    }
  });

  it('edit pulls it back into the composer and out of the queue', async () => {
    await seedQueued([{ nonce: 'n-tap', content: 'tap-me' }]);
    await click(container.querySelector('[data-testid="queue-row-edit"]'));
    expect(cancelPendingInputCalls[0]).toEqual(['p1', 's1', 'n-tap']);
    expect((container.querySelector('textarea') as HTMLTextAreaElement).value).toBe('tap-me');
    expect(rows()).toHaveLength(0);
  });

  it('edit keeps a draft and puts the message on a new line after it', async () => {
    await seedQueued([{ nonce: 'n-d', content: 'queued words' }]);
    await act(async () => { typeInComposer('my draft'); });
    await click(container.querySelector('[data-testid="queue-row-edit"]'));
    expect((container.querySelector('textarea') as HTMLTextAreaElement).value).toBe('my draft\nqueued words');
  });

  it('edit restores the attachments as chips', async () => {
    await seedQueued([{
      nonce: 'n-att',
      content: '<attached_files>\n- uploads/shot.png (image/png, 3 B)\n</attached_files>\n\nplease look',
      text: 'please look',
      attachments: [{ path: 'uploads/shot.png', mime: 'image/png', size: 3 }],
    }]);
    expect(rowTexts()).toEqual(['please look']);
    expect(container.querySelector('[data-testid="queue-row-chip"]')?.textContent).toContain('shot.png');
    await click(container.querySelector('[data-testid="queue-row-edit"]'));
    expect((container.querySelector('textarea') as HTMLTextAreaElement).value).toBe('please look');
    expect(container.querySelector('[data-testid="chip-strip"]')?.textContent ?? '').toContain('shot.png');
  });

  it('an old entry whose chips cannot be rebuilt offers no edit; ↑ moves the caret', async () => {
    await seedQueued([{
      nonce: 'n-old',
      content: '<attached_files>\n- /tmp/a.png (image/png, 1.2 KB)\n</attached_files>\n\nplease look',
    }]);
    expect(rowTexts()).toEqual(['please look']);
    expect(container.querySelector('[data-testid="queue-row-edit"]')).toBeNull();
    await act(async () => { pressKey('ArrowUp'); await Promise.resolve(); });
    expect(cancelPendingInputCalls.length).toBe(0);
  });

  it('↑ in an empty composer edits the newest row', async () => {
    vi.useFakeTimers();
    try {
      vi.setSystemTime(new Date('2026-06-30T00:00:00.000Z'));
      getPendingMock = async () => ({
        holder: null,
        pending: [{ session_id: 's1', nonce: 'n-older', content: 'older-msg', position: 1, kind: 'same' }],
      });
      injectMessageMock = async () => ({ status: 'queued_same_session' });
      await renderChat({ agentStatus: 'running', sessionId: 's1' });
      await act(async () => { await Promise.resolve(); await Promise.resolve(); });
      vi.setSystemTime(new Date('2026-06-30T00:00:05.000Z'));
      await act(async () => { typeInComposer('newer-msg'); });
      await click(container.querySelector('button[aria-label="Send"]'));
      const newerNonce = injectCalls[injectCalls.length - 1][3];
      await act(async () => { pressKey('ArrowUp'); await Promise.resolve(); await Promise.resolve(); });
      expect(cancelPendingInputCalls.length).toBe(1);
      expect(cancelPendingInputCalls[0][2]).toBe(newerNonce);
      expect((container.querySelector('textarea') as HTMLTextAreaElement).value).toBe('newer-msg');
    } finally {
      vi.useRealTimers();
    }
  });

  it('↑ does nothing when the composer has text', async () => {
    await seedQueued([{ nonce: 'n-ne', content: 'pending-msg' }]);
    await act(async () => { typeInComposer('half-typed'); });
    await act(async () => { pressKey('ArrowUp'); await Promise.resolve(); });
    expect(cancelPendingInputCalls.length).toBe(0);
    expect(rows()).toHaveLength(1);
  });

  it('↑ does nothing when a dropdown is open (its guard runs first)', async () => {
    await seedQueued([{ nonce: 'n-dd', content: 'pending-dd' }]);
    await act(async () => { typeInComposer('@'); });
    await act(async () => { pressKey('ArrowUp'); await Promise.resolve(); });
    expect(cancelPendingInputCalls.length).toBe(0);
  });

  it('removed:false (it already went out) loads nothing and drops the row', async () => {
    cancelPendingInputMock = async () => ({ status: 'cancelled', removed: false });
    await seedQueued([{ nonce: 'n-race', content: 'already-running' }]);
    await act(async () => { pressKey('ArrowUp'); await Promise.resolve(); await Promise.resolve(); });
    expect(cancelPendingInputCalls.length).toBe(1);
    expect((container.querySelector('textarea') as HTMLTextAreaElement).value).toBe('');
    expect(rows()).toHaveLength(0);
  });

  it('delete removes the row and leaves the composer alone', async () => {
    await seedQueued([{ nonce: 'n-del', content: 'drop me' }]);
    await act(async () => { typeInComposer('draft stays'); });
    await click(container.querySelector('[data-testid="queue-row-delete"]'));
    expect(cancelPendingInputCalls[0]).toEqual(['p1', 's1', 'n-del']);
    expect(rows()).toHaveLength(0);
    expect((container.querySelector('textarea') as HTMLTextAreaElement).value).toBe('draft stays');
  });

  // 2026-12-25: a step can be long, so its row offers it too; the run goes on.
  it("send now of a row behind this chat's own agent names it by nonce", async () => {
    await seedQueued([{ nonce: 'n-now', content: 'next step please' }]);
    expect(rowTexts()).toEqual(['next step please']);
    const sendNow = container.querySelector('[data-testid="queue-row-send-now"]');
    expect(sendNow?.getAttribute('aria-label')).toBe('Send now');
    await click(sendNow);
    expect(sendPendingNowCalls).toEqual([['p1', 's1', { nonce: 'n-now' }]]);
    expect(rowTexts()).toEqual(['next step please']); // until the daemon says so
    await act(async () => {
      emitWs('chat.pending_dispatched', {
        type: 'chat.pending_dispatched', project_id: 'p1', session_id: 's1', nonce: 'n-now',
      });
    });
    expect(rows()).toHaveLength(0);
    expect(chatText()).toContain('next step please');
  });

  it('send now: the partial reply lands above the message that cut it short', async () => {
    chatInitialResponse = { data: [{ role: 'user', content: 'write the guide', source: 'user', timestamp: '2026-12-25T10:00:00Z' }], total: 1 };
    await seedQueued([{ nonce: 'n-cut', content: 'use kilometres' }]);
    const delta = (text: string, is_final = false) => emitWs('chat.stream_delta', {
      type: 'chat.stream_delta', project_id: 'p1', session_id: 's1', text, reasoning_content: '',
      source: 'management', is_final, seq: 1,
    });
    await act(async () => { delta('Half of the '); });
    await act(async () => {
      // One socket burst, before React renders in between.
      delta('answer');
      delta('', true);
      emitWs('chat.pending_dispatched', {
        type: 'chat.pending_dispatched', project_id: 'p1', session_id: 's1', nonce: 'n-cut',
      });
    });
    await flushEffects();
    const text = chatText() ?? '';
    expect(text).toContain('Half of the answer');
    expect(text.indexOf('Half of the answer')).toBeLessThan(text.indexOf('use kilometres'));
  });

  it('a plain "queued" answer (the wait state) is a normal bubble, no row', async () => {
    injectMessageMock = async () => ({ status: 'queued' });
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    await act(async () => { typeInComposer('wait state msg'); });
    await click(container.querySelector('button[aria-label="Send"]'));
    expect(rows()).toHaveLength(0);
    expect(chatText()).toContain('wait state msg');
  });

  // ─── behind an outside agent ────────────────────────────────────────────

  async function sendHeld(text: string, dispatchId: string) {
    injectMessageMock = async () => ({ status: 'queued_behind', handle: 'codex', dispatch_id: dispatchId, position: 1, held: true });
    await renderChat({ sessionId: 's1', project: { ...project, effective_pinned_target: 'codex' } as Project, agents: [{ slug: 'codex', name: 'Codex' }] });
    await flushEffects();
    await act(async () => { typeInComposer(text); });
    await click(container.querySelector('button[aria-label="Send"]'));
    await flushEffects();
  }

  it('a held send behind a worker is a row with its logo, then a bubble when dispatched', async () => {
    await sendHeld('footer page numbers', 'h1');
    expect(rowTexts()).toEqual(['footer page numbers']);
    expect(container.querySelector('[data-testid="queue-row-agent"]')?.getAttribute('aria-label')).toContain('Codex');
    expect(chatText()).not.toContain('footer page numbers');
    await act(async () => {
      emitWs('sub_agent.dispatched', {
        type: 'sub_agent.dispatched', project_id: 'p1', session_id: 's1', handle: 'codex',
        initiator: 'user_pinned', dispatch_id: 'h1',
      });
    });
    expect(rows()).toHaveLength(0);
    expect(chatText()).toContain('footer page numbers');
  });

  it('edit and delete of a worker row name it by dispatch id', async () => {
    await sendHeld('to codex', 'h2');
    await click(container.querySelector('[data-testid="queue-row-edit"]'));
    expect(cancelPendingInputCalls[0]).toEqual(['p1', 's1', undefined, 'h2']);
    expect((container.querySelector('textarea') as HTMLTextAreaElement).value).toBe('to codex');
    expect(rows()).toHaveLength(0);
  });

  it('send now of a worker row names it by dispatch id', async () => {
    await sendHeld('right now codex', 'h3');
    await click(container.querySelector('[data-testid="queue-row-send-now"]'));
    expect(sendPendingNowCalls[0]).toEqual(['p1', 's1', { dispatchId: 'h3' }]);
  });

  it('send now of a worker message already gone drops its row', async () => {
    sendPendingNowMock = async () => ({ status: 'gone', sent: false });
    await sendHeld('gone already', 'h-gone');
    await click(container.querySelector('[data-testid="queue-row-send-now"]'));
    expect(rows()).toHaveLength(0);
  });

  // ─── steering: queue first, send now steers (2026-12-01) ────────────────

  async function sendHeldSteering(text: string, dispatchId: string) {
    injectMessageMock = async () => ({ status: 'queued_behind', handle: 'codex', dispatch_id: dispatchId, position: 1, held: true, steers: true });
    await renderChat({ sessionId: 's1', project: { ...project, effective_pinned_target: 'codex' } as Project, agents: [{ slug: 'codex', name: 'Codex' }] });
    await flushEffects();
    await act(async () => { typeInComposer(text); });
    await click(container.querySelector('button[aria-label="Send"]'));
    await flushEffects();
  }

  it('a send to a busy worker that steers is a queue row, not a bubble', async () => {
    await sendHeldSteering('also say BANANA', 'h-s');
    expect(rowTexts()).toEqual(['also say BANANA']);
    expect(chatText()).not.toContain('also say BANANA');
    const sendNow = container.querySelector('[data-testid="queue-row-send-now"]');
    expect(sendNow?.getAttribute('aria-label')).toBe('Send now');
    expect(container.querySelector('[data-testid="queue-row-edit"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="queue-row-delete"]')).not.toBeNull();
  });

  it('send now steers it: the bubble enters the chat and its row goes', async () => {
    await sendHeldSteering('also say KIWI', 'h-k');
    await click(container.querySelector('[data-testid="queue-row-send-now"]'));
    expect(sendPendingNowCalls[0]).toEqual(['p1', 's1', { dispatchId: 'h-k' }]);
    expect(rowTexts()).toEqual(['also say KIWI']);          // until the daemon says so
    await act(async () => {
      emitWs('sub_agent.dispatched', {
        type: 'sub_agent.dispatched', project_id: 'p1', session_id: 's1', handle: 'codex',
        dispatch_id: 'h-k', steered: true,
      });
    });
    expect(rows()).toHaveLength(0);
    expect(chatText()).toContain('also say KIWI');
  });

  it('a worker row that cannot steer says stop and send now', async () => {
    await sendHeld('to a busy codex', 'h-ns');
    expect(container.querySelector('[data-testid="queue-row-send-now"]')?.getAttribute('aria-label'))
      .toBe('Stop and send now');
  });

  it('after a reload a steering worker row still says send now', async () => {
    getPendingMock = async () => ({
      holder: null,
      pending: [{
        session_id: 's1', nonce: 'n-ws', content: 'held for codex', text: 'held for codex', position: 1,
        kind: 'worker', dispatch_id: 'h-ws', handle: 'codex', queued_at: '2026-11-24T10:00:00Z', steers: true,
      }],
    });
    await renderChat({ sessionId: 's1', agents: [{ slug: 'codex', name: 'Codex' }] });
    await flushEffects();
    expect(rowTexts()).toEqual(['held for codex']);
    expect(container.querySelector('[data-testid="queue-row-send-now"]')?.getAttribute('aria-label')).toBe('Send now');
  });

  it('a held worker row comes back after a reload', async () => {
    getPendingMock = async () => ({
      holder: null,
      pending: [{
        session_id: 's1', nonce: 'n-w', content: 'held for codex', text: 'held for codex', position: 1,
        kind: 'worker', dispatch_id: 'h4', handle: 'codex', queued_at: '2026-11-24T10:00:00Z',
      }],
    });
    await renderChat({ sessionId: 's1', agents: [{ slug: 'codex', name: 'Codex' }] });
    await flushEffects();
    expect(rowTexts()).toEqual(['held for codex']);
    expect(rows()[0].getAttribute('data-kind')).toBe('worker');
  });

  it('after a reload both kinds keep the order they were queued in', async () => {
    getPendingMock = async () => ({
      holder: null,
      pending: [
        { session_id: 's1', nonce: 'n-a', content: 'own early', position: 1, kind: 'same', queued_at: '2026-11-24T10:00:01Z' },
        { session_id: 's1', nonce: 'n-b', content: 'own late', position: 2, kind: 'same', queued_at: '2026-11-24T10:00:05Z' },
        { session_id: 's1', nonce: 'n-w', content: 'worker middle', position: 1, kind: 'worker',
          dispatch_id: 'h9', handle: 'codex', queued_at: '2026-11-24T10:00:03Z' },
      ],
    });
    await renderChat({ agentStatus: 'running', sessionId: 's1', agents: [{ slug: 'codex', name: 'Codex' }] });
    await flushEffects();
    expect(rowTexts()).toEqual(['own early', 'worker middle', 'own late']);
  });

  it('a removal from another device (pending_cancelled with dispatch id) drops the row', async () => {
    await sendHeld('elsewhere', 'h5');
    await act(async () => {
      emitWs('chat.pending_cancelled', {
        type: 'chat.pending_cancelled', project_id: 'p1', session_id: 's1', nonce: null, dispatch_id: 'h5',
      });
    });
    expect(rows()).toHaveLength(0);
  });

  // ─── the send slot (option B) ───────────────────────────────────────────

  it('one slot: idle Send (disabled while empty); running Stop when empty, Send once there is text', async () => {
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    const send = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    expect(send.disabled).toBe(true);
    expect(container.querySelector('button[aria-label="Stop"]')).toBeNull();
    await act(async () => { typeInComposer('idle text'); });
    expect((container.querySelector('button[aria-label="Send"]') as HTMLButtonElement).disabled).toBe(false);
    expect(container.querySelector('button[aria-label="Stop"]')).toBeNull();
    await act(async () => { typeInComposer(''); });
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    const stop = container.querySelector('button[aria-label="Stop"]') as HTMLButtonElement;
    expect(stop).not.toBeNull();
    // The shortcut is named only in the hover label: the name, then the key.
    expect(stop.getAttribute('data-tip')).toBe('Stop');
    expect(stop.getAttribute('data-tip-keys')).toBe('escape');
    expect(stop).not.toHaveAttribute('title');
    expect(stop.textContent ?? '').toBe('');
    expect(container.querySelector('button[aria-label="Send"]')).toBeNull();
    await act(async () => { typeInComposer('more'); });
    expect(container.querySelector('button[aria-label="Stop"]')).toBeNull();
    expect((container.querySelector('button[aria-label="Send"]') as HTMLButtonElement).disabled).toBe(false);
    await act(async () => { typeInComposer(''); });
    expect(container.querySelector('button[aria-label="Stop"]')).not.toBeNull();
    expect([...container.querySelectorAll('button')].some((b) => (b.textContent ?? '').trim() === 'Queue')).toBe(false);
  });

  // ─── Esc stops the turn ─────────────────────────────────────────────────

  function pressEsc(init: KeyboardEventInit = {}) {
    const textarea = container.querySelector('textarea') as HTMLTextAreaElement;
    textarea.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true, ...init }));
  }

  it('Esc in the composer stops the running turn, with or without text', async () => {
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    cancelMessageCalls.length = 0;
    await act(async () => { pressEsc(); await Promise.resolve(); });
    expect(cancelMessageCalls).toEqual([['p1', 's1']]);
  });

  it('Esc with text typed stops too and keeps the text', async () => {
    cancelMessageMock = () => new Promise(() => {});
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    await act(async () => { typeInComposer('keep me'); });
    cancelMessageCalls.length = 0;
    await act(async () => { pressEsc(); await Promise.resolve(); });
    expect(cancelMessageCalls.length).toBe(1);
    expect((container.querySelector('textarea') as HTMLTextAreaElement).value).toBe('keep me');
  });

  it('Esc does nothing when the agent is idle', async () => {
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    cancelMessageCalls.length = 0;
    await act(async () => { pressEsc(); await Promise.resolve(); });
    expect(cancelMessageCalls.length).toBe(0);
  });

  it('Esc during IME composition does not stop', async () => {
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    cancelMessageCalls.length = 0;
    await act(async () => { pressEsc({ isComposing: true }); await Promise.resolve(); });
    await act(async () => { pressEsc({ keyCode: 229 } as KeyboardEventInit); await Promise.resolve(); });
    expect(cancelMessageCalls.length).toBe(0);
  });

  it('Esc closes the slash menu instead of stopping', async () => {
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    await act(async () => { typeInComposer('/'); });
    cancelMessageCalls.length = 0;
    await act(async () => { pressEsc(); await Promise.resolve(); });
    expect(cancelMessageCalls.length).toBe(0);
  });

  it('Esc is left to an open dialog, menu or sheet', async () => {
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    cancelMessageCalls.length = 0;
    for (const html of [
      '<div role="dialog"></div>', '<div role="listbox"></div>', '<div role="menu"></div>',
      '<div data-testid="turn-undo-sheet"></div>', '<button aria-haspopup="true" aria-expanded="true"></button>',
    ]) {
      const host = document.createElement('div');
      host.innerHTML = html;
      document.body.appendChild(host);
      await act(async () => { pressEsc(); await Promise.resolve(); });
      host.remove();
    }
    expect(cancelMessageCalls.length).toBe(0);
  });

  it('a closed drawer that stays mounted (aria-hidden dialog) does not block Esc', async () => {
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    const host = document.createElement('div');
    host.innerHTML = '<div role="dialog" aria-hidden="true" inert=""></div>';
    document.body.appendChild(host);
    cancelMessageCalls.length = 0;
    await act(async () => { pressEsc(); await Promise.resolve(); });
    host.remove();
    expect(cancelMessageCalls.length).toBe(1);
  });

  it('an Esc another handler already took (defaultPrevented) does not stop', async () => {
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    const taken = (e: KeyboardEvent) => { if (e.key === 'Escape') e.preventDefault(); };
    document.addEventListener('keydown', taken, true);
    cancelMessageCalls.length = 0;
    await act(async () => { pressEsc(); await Promise.resolve(); });
    document.removeEventListener('keydown', taken, true);
    expect(cancelMessageCalls.length).toBe(0);
  });
});

describe('item 160: an open ask takes the composer, Claude Code style', () => {
  const ASK = { id: 'abc123', text: 'Keep the 9,800 creator?', due: null as string | null, options: [] as string[], detail: '' };
  const CHOICE = { id: 'def456', text: 'Which venue?', due: null as string | null, options: ['Rooftop', 'Hall'], detail: '' };

  let sent: unknown[] = [];
  function sendCall() {
    return { content: sent[1] as string, answering: sent[8] as { id: string; words: string } | undefined };
  }

  async function withAsk(sessionAsks = [ASK]) {
    sessionAsksResponse = { asks: sessionAsks };
    sent = [];
    injectMessageMock = async (...args: unknown[]) => { sent = args; return undefined; };
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
  }

  async function type(text: string) {
    const box = container.querySelector('textarea') as HTMLTextAreaElement;
    await act(async () => {
      const set = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')!.set!;
      set.call(box, text);
      box.dispatchEvent(new Event('input', { bubbles: true }));
    });
    await act(async () => {
      box.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    });
    await flushEffects();
  }

  it('the card takes the head of the composer, and typing under it answers the ask (item 160)', async () => {
    await withAsk();
    expect(container.querySelector('[data-testid="ask-card-text"]')?.textContent).toContain('Keep the 9,800 creator?');
    expect([...container.querySelectorAll('button')].find((b) => b.textContent === 'Reply')).toBeUndefined();
    expect(container.querySelector('textarea')?.getAttribute('placeholder')).toBe('Your call…');
    await type('Keep them');
    const body = sendCall();
    expect(body.answering).toEqual({ id: 'abc123', words: 'Keep them' });
    expect(body.content).toContain('Keep them');
    expect(body.content).toContain('already closed');
    // The answered ask leaves the composer at once, before the feed agrees.
    expect(container.querySelector('[data-testid="ask-card"]')).toBeNull();
  });

  it('spec 169 D: the goals file in the card\'s detail is a file card that opens the right panel', async () => {
    const onOpenPath = vi.fn();
    sessionAsksResponse = { asks: [{
      ...ASK, text: '这样理解对吗？', options: ['对', '需要改'],
      detail: '[project_goals.md](orbital/instructions/project_goals.md)\n\n1. Ship the deck',
    }] };
    await act(async () => {
      root.render(
        <OpenPathContext.Provider value={onOpenPath}>
          <PathProjectContext.Provider value="p1">
            <ChatView projectId="p1" project={project} agentStatus={'idle' as never} agents={[]} sessionId="s1" />
          </PathProjectContext.Provider>
        </OpenPathContext.Provider>,
      );
    });
    await flushEffects();
    // The link waits for the batch check (spec 213): one 50 ms window.
    await act(async () => { await new Promise((r) => setTimeout(r, 80)); });
    const detail = container.querySelector('[data-testid="ask-card-detail"]')!;
    const card = [...detail.querySelectorAll('button')].find((b) => (b.textContent ?? '').includes('project_goals.md'));
    expect(card).toBeTruthy();
    await act(async () => { card!.click(); });
    expect(onOpenPath).toHaveBeenCalledWith('orbital/instructions/project_goals.md');
  });

  it('clicking an option answers the ask with it, in one gesture', async () => {
    await withAsk([CHOICE]);
    expect(container.querySelector('textarea')?.getAttribute('placeholder')).toBe('Or in your own words…');
    const pill = [...container.querySelectorAll('[data-testid="ask-card-option"]')]
      .find((b) => b.textContent === 'Hall') as HTMLButtonElement;
    await act(async () => { pill.click(); });
    await flushEffects();
    const body = sendCall();
    expect(body.answering).toEqual({ id: 'def456', words: 'Hall' });
    expect(body.content).toContain('Which venue?');
    expect(body.content).toContain('Hall');
    expect(container.querySelector('[data-testid="ask-card"]')).toBeNull();
  });

  it('typing under an ask with options answers it in the user\'s own words', async () => {
    await withAsk([CHOICE]);
    await type('Neither, the park');
    expect(sendCall().answering).toEqual({ id: 'def456', words: 'Neither, the park' });
  });

  // ---- two or more open asks: one card, one Send ----

  const WHEN = { id: 'fed789', text: 'How many seats?', due: '2027-01-05' as string | null, options: [] as string[], detail: 'The **hall** holds 60.' };
  const listed = () => [...container.querySelectorAll<HTMLElement>('[data-testid="ask-list-item"]')].map((el) => el.dataset.ask);
  const field = (id: string) => container.querySelector<HTMLTextAreaElement>(`[data-ask="${id}"] textarea`)!;
  const option = (id: string, label: string) => [...container.querySelectorAll<HTMLButtonElement>(`[data-ask="${id}"] [data-testid="ask-list-option"]`)]
    .find((b) => b.textContent === label)!;
  const sendButton = () => container.querySelector<HTMLButtonElement>('[data-testid="composer-send"]')!;
  const composerLine = () => container.querySelector<HTMLTextAreaElement>('[data-testid="composer-input"] textarea')!;
  async function fill(box: HTMLTextAreaElement, text: string) {
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')!.set!.call(box, text);
      box.dispatchEvent(new Event('input', { bubbles: true }));
    });
  }
  async function press(el: HTMLElement) {
    await act(async () => { el.click(); });
    await flushEffects();
  }
  async function asksNow(next: Array<typeof ASK>) {
    sessionAsksResponse = { asks: next };
    await act(async () => { window.dispatchEvent(new Event('orbital:workbench-changed')); });
    await flushEffects();
  }
  const frame = () => act(async () => { await new Promise((r) => requestAnimationFrame(() => r(null))); });

  it('two or more open asks are all on the card, and one Send delivers the filled answers together', async () => {
    await withAsk([ASK, CHOICE, WHEN]);
    expect(listed()).toEqual(['abc123', 'def456', 'fed789']);
    expect(container.textContent).toContain('by 2027-01-05');
    expect(sendButton().disabled).toBe(true);
    await fill(field('abc123'), 'Keep them');
    await press(option('def456', 'Hall'));
    expect(option('def456', 'Hall').getAttribute('aria-pressed')).toBe('true');
    expect(sent).toEqual([]);
    await fill(field('fed789'), '  ');
    await press(sendButton());
    const body = sendCall();
    expect(body.answering).toEqual([{ id: 'abc123', words: 'Keep them' }, { id: 'def456', words: 'Hall' }]);
    expect(body.content).toBe(
      '[Answer to ask abc123, already closed: "Keep the 9,800 creator?"]\nKeep them\n\n'
      + '[Answer to ask def456, already closed: "Which venue?"]\nHall');
    // The blank one stays, alone now: the plain one-ask card.
    expect(listed()).toEqual([]);
    expect(container.querySelector('[data-testid="ask-card-text"]')?.textContent).toContain('How many seats?');
  });

  it('the asks show one at a time: a tap on an option goes to the next, Previous and Next move without answering', async () => {
    await withAsk([CHOICE, ASK, WHEN]);
    const shown = () => [...container.querySelectorAll<HTMLElement>('[data-testid="ask-list-item"][data-current]')].map((el) => el.dataset.ask);
    const count = () => container.querySelector('[data-testid="ask-list-count"]')!.textContent;
    const nav = (which: 'back' | 'next') => container.querySelector<HTMLButtonElement>(`[data-testid="ask-list-${which}"]`)!;
    expect(shown()).toEqual(['def456']);
    expect(count()).toBe('1 / 3');
    expect(nav('back').disabled).toBe(true);
    expect(field('abc123').closest('section')!.className).toBe('hidden');
    // Picked: the next ask shows, nothing is sent, and the choice is kept.
    await press(option('def456', 'Hall'));
    expect(shown()).toEqual(['abc123']);
    expect(count()).toBe('2 / 3');
    expect(sent).toEqual([]);
    await press(nav('next'));
    expect(shown()).toEqual(['fed789']);
    expect(nav('next').disabled).toBe(true);
    await press(nav('back'));
    await press(nav('back'));
    expect(shown()).toEqual(['def456']);
    expect(option('def456', 'Hall').getAttribute('aria-pressed')).toBe('true');
    // Clearing a choice stays on its ask.
    await press(option('def456', 'Hall'));
    expect(shown()).toEqual(['def456']);
    // The one skipped stays open: Send delivers only the answered one.
    await press(option('def456', 'Rooftop'));
    await press(sendButton());
    expect(sendCall().answering).toEqual({ id: 'def456', words: 'Rooftop' });
  });

  it('Enter shows the next ask and never sends while one is still without an answer', async () => {
    await withAsk([ASK, CHOICE, WHEN]);
    const shown = () => [...container.querySelectorAll<HTMLElement>('[data-testid="ask-list-item"][data-current]')].map((el) => el.dataset.ask);
    const enter = async (box: HTMLElement) => {
      await act(async () => {
        box.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
      });
      await frame();
    };
    await fill(field('abc123'), 'Keep them');
    await enter(field('abc123'));
    expect(shown()).toEqual(['def456']);
    // Enter on an ask left blank goes on too; the last one wraps to the blank one.
    await enter(field('def456'));
    expect(shown()).toEqual(['fed789']);
    await fill(field('fed789'), '40');
    await enter(field('fed789'));
    expect(shown()).toEqual(['def456']);
    expect(sent).toEqual([]);
    // The only blank one: Enter in it stays, and still sends nothing.
    await enter(field('def456'));
    expect(shown()).toEqual(['def456']);
    expect(sent).toEqual([]);
    // Every ask answered: now Enter sends them all.
    await fill(field('def456'), 'Hall');
    await enter(field('def456'));
    await flushEffects();
    expect((sendCall().answering as unknown as unknown[]).length).toBe(3);
  });

  it('a second tap clears an option; an option and words go together', async () => {
    await withAsk([ASK, CHOICE]);
    await press(option('def456', 'Hall'));
    await press(option('def456', 'Hall'));
    expect(option('def456', 'Hall').getAttribute('aria-pressed')).toBe('false');
    expect(sendButton().disabled).toBe(true);
    await press(option('def456', 'Rooftop'));
    await fill(field('def456'), 'if it does not rain');
    await press(sendButton());
    expect(sendCall().answering).toEqual({ id: 'def456', words: 'Rooftop\nif it does not rain' });
  });

  it('Enter goes to the next ask without an answer and sends once none is left; an IME Enter does neither', async () => {
    await withAsk([ASK, CHOICE]);
    const enter = (box: HTMLElement, init: KeyboardEventInit = {}) => act(async () => {
      box.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true, ...init }));
    });
    await fill(field('abc123'), '保留');
    await enter(field('abc123'), { isComposing: true });
    await frame();
    expect(document.activeElement).not.toBe(field('def456'));
    await enter(field('abc123'));
    await frame();
    expect(document.activeElement).toBe(field('def456'));
    expect(sent).toEqual([]);
    await fill(field('def456'), 'Hall');
    await enter(field('def456'));
    await flushEffects();
    expect((sendCall().answering as unknown as unknown[]).length).toBe(2);
  });

  it('Done and Not needed close one ask; Later sets all of them aside', async () => {
    await withAsk([ASK, CHOICE, WHEN]);
    const button = (root: ParentNode, label: string) => [...root.querySelectorAll('button')].find((b) => b.textContent === label)!;
    sessionAsksResponse = { asks: [ASK, WHEN] };
    await press(button(container.querySelector('[data-ask="def456"]')!, 'Not needed'));
    expect(listed()).toEqual(['abc123', 'fed789']);
    const exits = apiCalls.filter((c) => c.includes('/entries/def456/exit'));
    expect(exits).toHaveLength(1);
    await press(button(container, 'Later'));
    expect(container.querySelector('[data-testid="ask-list"], [data-testid="ask-card"]')).toBeNull();
  });

  it('an ask arriving while the first is being answered keeps the words, on its own field', async () => {
    await withAsk([ASK]);
    await fill(composerLine(), 'Keep th');
    composerLine().focus();
    composerLine().setSelectionRange(4, 4);
    await asksNow([ASK, CHOICE]);
    await frame();
    expect(field('abc123').value).toBe('Keep th');
    expect(document.activeElement).toBe(field('abc123'));
    expect(field('abc123').selectionStart).toBe(4);
    expect(composerLine().value).toBe('');
  });

  it('the card does not change shape in the middle of an IME word', async () => {
    await withAsk([ASK]);
    const box = composerLine();
    await act(async () => { box.dispatchEvent(new CompositionEvent('compositionstart', { bubbles: true })); });
    await fill(box, 'bao');
    await asksNow([ASK, CHOICE]);
    expect(listed()).toEqual([]);
    expect(composerLine().value).toBe('bao');
    await fill(box, '保留');
    await act(async () => { box.dispatchEvent(new CompositionEvent('compositionend', { bubbles: true })); });
    await flushEffects();
    expect(listed()).toEqual(['abc123', 'def456']);
    expect(field('abc123').value).toBe('保留');
  });

  it('an ask that closes elsewhere keeps its started answer, and another one changes nothing', async () => {
    await withAsk([ASK, CHOICE]);
    await fill(field('def456'), 'the park');
    await asksNow([CHOICE]);
    expect(field('def456').value).toBe('the park');
    await asksNow([]);
    expect(field('def456').value).toBe('the park');
    await press(sendButton());
    expect(sendCall().answering).toEqual({ id: 'def456', words: 'the park' });
    expect(container.querySelector('[data-testid="ask-list"]')).toBeNull();
  });

  it('a plain draft typed before the asks came waits under them and is not sent with the answers', async () => {
    await withAsk([]);
    await fill(composerLine(), 'my own message');
    await asksNow([ASK, CHOICE]);
    await fill(field('abc123'), 'Keep');
    await fill(field('def456'), 'Hall');
    await press(sendButton());
    expect(sendCall().content).not.toContain('my own message');
    expect(composerLine().value).toBe('my own message');
  });

  it('started answers stay with their session', async () => {
    await withAsk([ASK, CHOICE]);
    await fill(field('abc123'), 'Keep');
    // Another session, whose own asks have not been read yet.
    sessionAsksResponse = { asks: [WHEN, { ...CHOICE, id: 'aaa111' }] };
    await renderChat({ agentStatus: 'idle', sessionId: 's2' });
    await flushEffects();
    expect(listed()).toEqual(['fed789', 'aaa111']);
    expect([...container.querySelectorAll<HTMLTextAreaElement>('[data-testid="ask-list-field"]')].map((f) => f.value)).toEqual(['', '']);
    sessionAsksResponse = { asks: [ASK, CHOICE] };
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    expect(field('abc123').value).toBe('Keep');
  });

  it('a send that fails puts the answers back on the card', async () => {
    await withAsk([ASK, CHOICE]);
    injectMessageMock = async () => { throw new Error('offline'); };
    await fill(field('abc123'), 'Keep');
    await press(option('def456', 'Hall'));
    await press(sendButton());
    expect(field('abc123').value).toBe('Keep');
    expect(option('def456', 'Hall').getAttribute('aria-pressed')).toBe('true');
  });

  it('the goals card\'s "needs changes" asks for the words in its own field', async () => {
    const goals = { ...CHOICE, id: 'aaa222', text: '这样理解对吗？', options: ['对', '需要改'], change_option: '需要改' };
    await withAsk([ASK, goals]);
    await press(option('aaa222', '需要改'));
    await frame();
    expect(field('aaa222').value).toBe('需要改：');
    expect(document.activeElement).toBe(field('aaa222'));
  });

  // ---- a queued answer taken back ----

  const rowButton = (which: 'edit' | 'delete') => container.querySelector<HTMLButtonElement>(`[data-testid="queue-row-${which}"]`)!;
  const askListOrCard = () => container.querySelector('[data-testid="ask-list"], [data-testid="ask-card"]');
  /** The agent is working: the answers queue, and their asks are gone. */
  async function queueAnswers(fillIn: () => Promise<void>, open = [ASK, CHOICE], left: (typeof ASK)[] = []) {
    sessionAsksResponse = { asks: open };
    injectMessageMock = async (...args: unknown[]) => {
      sent = args;
      sessionAsksResponse = { asks: left };
      return { status: 'queued_same_session' };
    };
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    await fillIn();
    await press(sendButton());
  }
  function takeBack(reopened: Array<{ id: string; answer: string }>, asks: (typeof ASK)[]) {
    cancelPendingInputMock = async () => {
      sessionAsksResponse = { asks };
      return { status: 'cancelled', removed: true, reopened };
    };
  }

  it('the queued row reads as the answers, and deleting it brings the card back empty', async () => {
    await queueAnswers(async () => {
      await fill(field('abc123'), 'Keep');
      await press(option('def456', 'Hall'));
    });
    expect(container.querySelector('[data-testid="queue-row-text"]')?.textContent).toBe('Keep · Hall');
    expect(askListOrCard()).toBeNull();
    takeBack([{ id: 'abc123', answer: 'Keep' }, { id: 'def456', answer: 'Hall' }], [ASK, CHOICE]);
    await press(rowButton('delete'));
    expect(listed()).toEqual(['abc123', 'def456']);
    expect(field('abc123').value).toBe('');
    expect(option('def456', 'Hall').getAttribute('aria-pressed')).toBe('false');
  });

  it('editing it puts each answer back on its ask', async () => {
    await queueAnswers(async () => {
      await fill(field('abc123'), 'Keep');
      await press(option('def456', 'Hall'));
      await fill(field('def456'), 'if free');
    });
    takeBack([{ id: 'abc123', answer: 'Keep' }, { id: 'def456', answer: 'Hall\nif free' }], [ASK, CHOICE]);
    await press(rowButton('edit'));
    expect(field('abc123').value).toBe('Keep');
    expect(option('def456', 'Hall').getAttribute('aria-pressed')).toBe('true');
    expect(field('def456').value).toBe('if free');
    expect(document.activeElement).toBe(field('abc123'));
    expect(composerLine().value).toBe('');
  });

  it('editing the answer to the only ask puts it back under that ask', async () => {
    await queueAnswers(async () => { await fill(composerLine(), 'Keep them'); }, [ASK]);
    takeBack([{ id: 'abc123', answer: 'Keep them' }], [ASK]);
    await press(rowButton('edit'));
    expect(container.querySelector('[data-testid="ask-card-text"]')?.textContent).toContain('Keep the 9,800 creator?');
    expect(composerLine().value).toBe('Keep them');
  });

  it('an ask closed some other way stays closed: its words come back as a plain draft', async () => {
    await queueAnswers(async () => {
      await fill(field('abc123'), 'Keep');
      await press(option('def456', 'Hall'));
    }, [ASK, CHOICE, WHEN] as (typeof ASK)[], [WHEN]);
    takeBack([{ id: 'def456', answer: 'Hall' }], [CHOICE, WHEN]);
    // Meanwhile the ask that stayed is being answered in the composer.
    await fill(composerLine(), 'about 40');
    await press(rowButton('edit'));
    expect(listed().sort()).toEqual(['def456', 'fed789']);
    expect(field('fed789').value).toBe('about 40');
    expect(option('def456', 'Hall').getAttribute('aria-pressed')).toBe('true');
    expect(composerLine().value).toBe('Keep');
  });

  it('a message that already went out brings nothing back', async () => {
    await queueAnswers(async () => { await fill(field('abc123'), 'Keep'); await press(option('def456', 'Hall')); });
    cancelPendingInputMock = async () => ({ status: 'cancelled', removed: false });
    await press(rowButton('edit'));
    expect(askListOrCard()).toBeNull();
    expect(composerLine().value).toBe('');
  });

  it('after a reload the row and its answers come from the daemon', async () => {
    getPendingMock = async () => ({ holder: null, pending: [{
      session_id: 's1', nonce: 'nq', kind: 'same', position: 1, queued_at: '2026-12-25T00:00:00Z',
      content: '[Answer to ask abc123, already closed: "Keep the 9,800 creator?"]\nKeep\n\n'
        + '[Answer to ask def456, already closed: "Which venue?"]\nHall',
      text: '[Answer to ask abc123, already closed: "Keep the 9,800 creator?"]\nKeep\n\n'
        + '[Answer to ask def456, already closed: "Which venue?"]\nHall',
      answers: [{ id: 'abc123', answer: 'Keep' }, { id: 'def456', answer: 'Hall' }],
    }] });
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    expect(container.querySelector('[data-testid="queue-row-text"]')?.textContent).toBe('Keep · Hall');
    takeBack([{ id: 'abc123', answer: 'Keep' }, { id: 'def456', answer: 'Hall' }], [ASK, CHOICE]);
    await press(rowButton('edit'));
    expect(field('abc123').value).toBe('Keep');
    // The option is only known once the ask is read again; it is tapped then.
    expect(option('def456', 'Hall').getAttribute('aria-pressed')).toBe('true');
  });

  it('Later hides only the asks open then: an ask the agent opens afterwards takes the composer', async () => {
    await withAsk([ASK]);
    const later = [...container.querySelectorAll('button')].find((b) => b.textContent === 'Later')!;
    await act(async () => { later.click(); });
    expect(container.querySelector('[data-testid="ask-card"]')).toBeNull();
    sessionAsksResponse = { asks: [ASK, CHOICE] };
    await act(async () => { window.dispatchEvent(new Event('orbital:workbench-changed')); });
    await flushEffects();
    expect(container.querySelector('[data-testid="ask-card-text"]')?.textContent).toContain('Which venue?');
  });

  it('the composer becomes the card: no attach button or pin under an ask; Later brings them back', async () => {
    await withAsk([CHOICE]);
    const attach = () => container.querySelector('button[aria-label="Attach files"]');
    expect(attach()).toBeNull();
    const later = [...container.querySelectorAll('button')].find((b) => b.textContent === 'Later')!;
    await act(async () => { later.click(); });
    expect(attach()).not.toBeNull();
  });

  it('Later puts the plain composer back: typing is a normal message and closes nothing', async () => {
    await withAsk();
    const later = [...container.querySelectorAll('button')].find((b) => b.textContent === 'Later')!;
    await act(async () => { later.click(); });
    expect(container.querySelector('[data-testid="ask-card"]')).toBeNull();
    await type('something else entirely');
    const body = sendCall();
    expect(body.content).toBe('something else entirely');
    expect(body.answering).toBeUndefined();
  });
});

describe('spec 142: a held message survives switching back', () => {
  it('draws the row /pending restores while this session holds the slot and items are seeded', async () => {
    chatInitialResponse = {
      data: [
        { role: 'user', content: 'first question', source: 'user', timestamp: '2026-10-30T00:00:00Z' },
        { role: 'assistant', content: 'first answer', source: 'management', timestamp: '2026-10-30T00:00:01Z' },
      ],
      total: 2,
    };
    runStatusHolder = 's1';
    // /pending answers only after history is drawn and the seed guard is armed.
    let releasePending!: () => void;
    const gate = new Promise<void>((r) => { releasePending = r; });
    getPendingMock = async () => {
      await gate;
      return {
        holder: 's1',
        pending: [{ session_id: 's1', nonce: 'n-held', content: 'held message', position: 0, kind: 'same' }],
      };
    };
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    expect(container.textContent ?? '').toContain('first answer');
    expect(container.textContent ?? '').not.toContain('held message');

    releasePending();
    await flushEffects();
    // The composer queue block (2026-11-24): a queued message is a row, not
    // a bubble, until it is sent.
    const row = container.querySelector('[data-testid="queue-row"]');
    expect(row?.textContent ?? '').toContain('held message');
  });
});

// ─────────────────────────────────────────────────────────────────────────
// Bug29 D2: a message sent WHILE the agent is mid-turn pushes the optimistic
// user bubble into rawMessages. That recomputes historyItems and (before this
// fix) triggered the seed effect's wholesale setItems(historyItems) reseed,
// which wiped every in-flight overlay item not backed by rawMessages — the live
// capsule's tool rows, streamed reasoning, sub-agent bubbles, and any final that
// was just finalized by handleSend. The seed effect now skips the reseed while
// the viewed session's turn is in flight and there is rendered content to keep.
// ─────────────────────────────────────────────────────────────────────────
describe('Bug29 D2: mid-turn send preserves the live overlay', () => {
  function findQueueButton(): HTMLButtonElement {
    return (
      (container.querySelector('button[aria-label="Send"]') as HTMLButtonElement | null) ??
      ([...container.querySelectorAll('button')].find(
        (b) => (b.textContent ?? '').trim() === 'Queue',
      ) as HTMLButtonElement)
    );
  }

  // Seed s1 with one history line, view it as the running/waiting HOLDER, then
  // emit a tool activity so a live capsule renders. Asserts the pre-send state
  // (capsule + its tool row visible) as the baseline the send must preserve.
  async function seedHistoryAndLiveCapsule(status: string) {
    runStatusHolder = 's1';
    chatInitialResponse = {
      data: [
        {
          role: 'user',
          content: 'earlier question',
          source: 'user',
          timestamp: '2026-07-23T00:00:00.000Z',
        },
      ],
      total: 1,
    };
    await renderChat({ agentStatus: status, sessionId: 's1' });
    await flushEffects();
    await act(async () => {
      emitWs('agent.activity', {
        type: 'agent.activity',
        project_id: 'p1',
        session_id: 's1',
        category: 'file_read',
        tool_name: 'Read',
        description: 'reading live-tool-file.txt',
        id: 'act-d2',
        timestamp: new Date().toISOString(),
      });
    });
    expect(container.querySelector('[data-testid="agent_run"]')).toBeTruthy();
    expect(container.textContent ?? '').toContain('live-tool-file.txt');
  }

  async function sendMidTurn(text: string) {
    await act(async () => {
      typeInComposer(text);
    });
    const btn = findQueueButton();
    await act(async () => {
      btn.click();
      await Promise.resolve();
      await Promise.resolve();
    });
  }

  // The capsule collapses when handleSend finalizes it (it is no longer the
  // last/running item), so surface its preserved tool row by expanding it.
  async function expandCapsuleAndAssertToolRow(capsule: HTMLElement) {
    await act(async () => {
      (capsule.querySelector('button') as HTMLButtonElement).click();
      await Promise.resolve();
    });
    expect(container.textContent ?? '').toContain('live-tool-file.txt');
  }

  it('keeps the live capsule tool rows on a queued_same_session send', async () => {
    injectMessageMock = async () => ({ status: 'queued_same_session' });
    await seedHistoryAndLiveCapsule('running');
    await sendMidTurn('mid-turn message');

    // a. the optimistic user bubble renders.
    expect(container.textContent ?? '').toContain('mid-turn message');
    // b. the live capsule survived the rawMessages-push reseed (the bug wiped
    //    the whole capsule element).
    const capsule = container.querySelector('[data-testid="agent_run"]') as HTMLElement | null;
    expect(capsule).toBeTruthy();
    await expandCapsuleAndAssertToolRow(capsule!);
    // earlier persisted history is intact too.
    expect(container.textContent ?? '').toContain('earlier question');
  });

  it('keeps the live capsule tool rows on a wait-state {"status":"queued"} send', async () => {
    injectMessageMock = async () => ({ status: 'queued' });
    await seedHistoryAndLiveCapsule('waiting');
    await sendMidTurn('wait-state message');

    expect(container.textContent ?? '').toContain('wait-state message');
    const capsule = container.querySelector('[data-testid="agent_run"]') as HTMLElement | null;
    expect(capsule).toBeTruthy();
    await expandCapsuleAndAssertToolRow(capsule!);
  });

  it('tab-switch mid-turn to the running holder renders the NEW session history (criterion c)', async () => {
    // View s1 (holder, running) with history + a live capsule overlay.
    await seedHistoryAndLiveCapsule('running');
    // Switch to s2, itself the running holder, with its own distinct history.
    runStatusHolder = 's2';
    chatInitialResponse = {
      data: [
        {
          role: 'user',
          content: 's2-only-history',
          source: 'user',
          timestamp: '2026-07-23T01:00:00.000Z',
        },
      ],
      total: 1,
    };
    await renderChat({ agentStatus: 'running', sessionId: 's2' });
    await flushEffects();

    // The new session's history replaced s1's stale overlay — the skip must not
    // strand the prior session's content when the viewed session changes.
    expect(container.textContent ?? '').toContain('s2-only-history');
    expect(container.textContent ?? '').not.toContain('earlier question');
    expect(container.textContent ?? '').not.toContain('live-tool-file.txt');
  });
});

describe('T5 ChatView: opening a project never auto-starts an agent', () => {
  it('does not call startAgent on open, regardless of session/agent state', async () => {
    // Supervisor model: opening a project is pure navigation. The agent only
    // starts when the user sends a message — never automatically. The legacy
    // auto-start useEffect (which fired on first open of an empty session) was
    // removed.
    await renderChat({ agentStatus: 'idle', sessionId: 's1' }); // empty + idle
    await flushEffects();
    expect(startAgentCalls.length).toBe(0);

    // Switching to another empty session must not auto-start either.
    await renderChat({ agentStatus: 'idle', sessionId: 's2' });
    await flushEffects();
    expect(startAgentCalls.length).toBe(0);

    // Switching back is still inert.
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    expect(startAgentCalls.length).toBe(0);
  });
});

// ─── T6: queue-active composer gating ─────────────────────────────────────

describe('T6 ChatView: queue-active composer gating', () => {
  it('renders ComposerDisabledPrompt instead of the textarea when the queue is running', async () => {
    // Regression for the queue-state vocab mismatch: backend reports 'running'
    // (not 'draining'). queueActive must be driven by the REAL backend value.
    queueState = 'running';
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    // The composer-disabled prompt must be present.
    const prompt = container.querySelector('[data-testid="composer-disabled-prompt"]');
    expect(prompt).toBeTruthy();
    expect(prompt?.textContent ?? '').toContain('Pause queue to start chatting.');

    // The normal textarea must NOT be present.
    const textarea = container.querySelector('textarea');
    expect(textarea).toBeNull();
  });

  it('renders the normal composer textarea when the queue is paused', async () => {
    queueState = 'paused';
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    // Normal textarea should be present.
    const textarea = container.querySelector('textarea');
    expect(textarea).toBeTruthy();

    // The disabled prompt should NOT be present.
    const prompt = container.querySelector('[data-testid="composer-disabled-prompt"]');
    expect(prompt).toBeNull();
  });

  it('renders the normal composer textarea when the queue is idle', async () => {
    // 'idle' (run-mode but nothing to dispatch) is NOT active — the composer
    // stays usable. (A new project's queue defaults to idle, so this is the
    // common case that the old 'draining' check wrongly disabled in product.)
    queueState = 'idle';
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    expect(container.querySelector('textarea')).toBeTruthy();
    expect(container.querySelector('[data-testid="composer-disabled-prompt"]')).toBeNull();
  });

  it('gating applies regardless of which session is viewed (project-level)', async () => {
    queueState = 'running';
    // Session A
    await renderChat({ agentStatus: 'idle', sessionId: 'A' });
    await flushEffects();
    expect(container.querySelector('[data-testid="composer-disabled-prompt"]')).toBeTruthy();
    expect(container.querySelector('textarea')).toBeNull();

    // Session B — queue is still running, same behaviour
    await renderChat({ agentStatus: 'idle', sessionId: 'B' });
    await flushEffects();
    expect(container.querySelector('[data-testid="composer-disabled-prompt"]')).toBeTruthy();
    expect(container.querySelector('textarea')).toBeNull();
  });

  it('clicking the pause button in ComposerDisabledPrompt calls stopQueue', async () => {
    queueState = 'running';
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    const btn = container.querySelector(
      '[data-testid="composer-pause-queue-btn"]',
    ) as HTMLButtonElement;
    expect(btn).toBeTruthy();

    await act(async () => {
      btn.click();
      await Promise.resolve();
    });

    expect(stopQueueMock).toHaveBeenCalledTimes(1);
  });

  it('shows normal composer when queue transitions from running to paused', async () => {
    // Start with queue active
    queueState = 'running';
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    expect(container.querySelector('[data-testid="composer-disabled-prompt"]')).toBeTruthy();

    // Queue paused — re-render with updated state
    queueState = 'paused';
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    expect(container.querySelector('textarea')).toBeTruthy();
    expect(container.querySelector('[data-testid="composer-disabled-prompt"]')).toBeNull();
  });
});

// ─── Frontend chat-rendering fixes (FE-1 / FE-2 / FE-3) ────────────────────

const TS = '2026-05-08T10:00:00Z';
const TS2 = '2026-05-08T10:00:01Z';
const TS3 = '2026-05-08T10:00:02Z';
const TS4 = '2026-05-08T10:00:03Z';

function tc(id: string, name: string, args = '{}') {
  return { id, type: 'function', function: { name, arguments: args } };
}

describe('FE-3 ChatView: trailing capsule spinner reflects active-running state', () => {
  it('idle session ending on a tool result renders a completed capsule (no spinner)', async () => {
    // A historical/idle session whose final turn ended on tool activity.
    // The viewed session is NOT the holder (runStatusHolder null + idle), so
    // isActivelyRunning is false → the trailing capsule must be completed.
    runStatusHolder = null;
    chatInitialResponse = {
      data: [
        { role: 'user', content: 'go', source: 'user', timestamp: TS },
        {
          role: 'assistant',
          content: null,
          source: 'management',
          timestamp: TS2,
          reasoning_content: 'reading',
          tool_calls: [tc('c1', 'read')],
        },
        { role: 'tool', content: 'r1', source: 'management', timestamp: TS3, tool_call_id: 'c1' },
      ],
      total: 3,
    };
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    const capsule = container.querySelector('[data-testid="agent_run"]');
    expect(capsule).toBeTruthy();
    expect(capsule?.getAttribute('data-capsule-status')).toBe('completed');
    // No running spinner anywhere in the capsule.
    expect(capsule?.querySelector('.animate-spin')).toBeNull();
  });

  it('idle session ending on a system message renders a completed capsule (no spinner)', async () => {
    runStatusHolder = null;
    chatInitialResponse = {
      data: [
        { role: 'user', content: 'go', source: 'user', timestamp: TS },
        {
          role: 'assistant',
          content: null,
          source: 'management',
          timestamp: TS2,
          tool_calls: [tc('c1', 'agent_message')],
        },
        { role: 'tool', content: 'unknown', source: 'management', timestamp: TS3, tool_call_id: 'c1' },
        { role: 'system', content: 'Repetitive action detected.', source: 'management', timestamp: TS4 },
      ],
      total: 4,
    };
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    const capsule = container.querySelector('[data-testid="agent_run"]');
    expect(capsule).toBeTruthy();
    expect(capsule?.getAttribute('data-capsule-status')).toBe('completed');
    expect(capsule?.querySelector('.animate-spin')).toBeNull();
  });

  it('actively-running holder session keeps the trailing capsule running (spinner shown)', async () => {
    // The viewed session IS the holder and the agent is running →
    // isActivelyRunning true → trailing capsule stays running with a spinner.
    runStatusHolder = 's1';
    chatInitialResponse = {
      data: [
        { role: 'user', content: 'go', source: 'user', timestamp: TS },
        {
          role: 'assistant',
          content: null,
          source: 'management',
          timestamp: TS2,
          reasoning_content: 'working',
          tool_calls: [tc('c1', 'shell')],
        },
        { role: 'tool', content: 'r1', source: 'management', timestamp: TS3, tool_call_id: 'c1' },
      ],
      total: 3,
    };
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();

    const capsule = container.querySelector('[data-testid="agent_run"]');
    expect(capsule).toBeTruthy();
    expect(capsule?.getAttribute('data-capsule-status')).toBe('running');
    expect(capsule?.querySelector('.animate-spin')).toBeTruthy();
  });
});

describe('ChatView: capsule expand-by-default behavior', () => {
  it('a tool-only capsule (no reasoning) renders COLLAPSED on idle', async () => {
    runStatusHolder = null;
    chatInitialResponse = {
      data: [
        { role: 'user', content: 'go', source: 'user', timestamp: TS },
        {
          // No reasoning_content — only tool calls. Capsule stays collapsed.
          role: 'assistant',
          content: null,
          source: 'management',
          timestamp: TS2,
          tool_calls: [tc('c1', 'read', '{"path":"a.txt"}')],
        },
        { role: 'tool', content: 'TOOL-RESULT-HIDDEN', source: 'management', timestamp: TS3, tool_call_id: 'c1' },
        { role: 'assistant', content: 'done', source: 'management', timestamp: TS4 },
      ],
      total: 4,
    };
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    // Tool result is inside the collapsed capsule body — not in the DOM.
    expect(container.textContent ?? '').not.toContain('TOOL-RESULT-HIDDEN');
  });

  it('a content-null capsule WITH reasoning renders COLLAPSED on idle (locked decision: completed ⇒ collapsed)', async () => {
    // LOCKED PRODUCT DECISION (2026-06-03): a COMPLETED turn that reasoned
    // renders as a COLLAPSED reasoning capsule (clean summary). It only expands
    // while actively RUNNING. This session is IDLE (runStatusHolder = null), so
    // the reasoning body must be hidden behind the collapsed capsule. (This test
    // previously asserted reasoning was visible-by-default under the old
    // contract — rewritten to the new invariant.)
    runStatusHolder = null;
    chatInitialResponse = {
      data: [
        { role: 'user', content: 'go', source: 'user', timestamp: TS },
        {
          role: 'assistant',
          content: null,
          source: 'management',
          timestamp: TS2,
          reasoning_content: 'REASONING-HIDDEN-WHEN-COLLAPSED deciding which file to read',
          tool_calls: [tc('c1', 'read', '{"path":"a.txt"}')],
        },
        { role: 'tool', content: 'TOOL-RESULT-HIDDEN', source: 'management', timestamp: TS3, tool_call_id: 'c1' },
        { role: 'assistant', content: 'done', source: 'management', timestamp: TS4 },
      ],
      total: 4,
    };
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    // Completed ⇒ collapsed: the reasoning text is inside the collapsed capsule
    // body and not rendered in the DOM. The capsule itself is still present
    // (the turn never vanishes) and the final answer is visible.
    expect(container.textContent ?? '').not.toContain('REASONING-HIDDEN-WHEN-COLLAPSED');
    expect(container.textContent ?? '').not.toContain('TOOL-RESULT-HIDDEN');
    expect(container.textContent ?? '').toContain('done');
  });
});

describe('FE-1 ChatView: transform-once pairs tool results across page seams', () => {
  it('pairs a boundary tool result after "Load earlier" instead of dropping it', async () => {
    // Initial page (most-recent 50) starts with the tool result whose
    // tool_call lives in the OLDER page. With per-page transform this result
    // would be an orphan and dropped; transform-once on the full raw list
    // pairs it correctly once both pages are loaded.
    runStatusHolder = null;
    chatInitialResponse = {
      data: [
        // Boundary tool result (its call is in the older page).
        { role: 'tool', content: 'SEAM-RESULT-CONTENT', source: 'management', timestamp: TS3, tool_call_id: 'seam' },
        { role: 'assistant', content: 'continuing', source: 'management', timestamp: TS4 },
      ],
      // total must exceed loadedOffset (CHAT_PAGE_SIZE=100) so hasMore is true
      // and the "Load earlier" button renders.
      total: 120,
    };
    chatOlderResponse = {
      data: [
        { role: 'user', content: 'older question', source: 'user', timestamp: TS },
        {
          role: 'assistant',
          content: null,
          source: 'management',
          timestamp: TS2,
          reasoning_content: 'reading across the seam',
          tool_calls: [tc('seam', 'read', '{"path":"seam.txt"}')],
        },
      ],
      total: 120,
    };

    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    // Before loading earlier, the boundary result has no matching call → it is
    // an orphan and not paired into any capsule (capsule render shows it only
    // when paired). The "Load earlier" button is present because hasMore.
    const loadMoreBtn = Array.from(container.querySelectorAll('button')).find((b) =>
      (b.textContent ?? '').toLowerCase().includes('load earlier'),
    ) as HTMLButtonElement | undefined;
    expect(loadMoreBtn).toBeTruthy();

    await act(async () => {
      loadMoreBtn!.click();
      await Promise.resolve();
    });
    await flushEffects();

    // After the older page loads, the full raw list is transformed once and
    // the seam tool_call_row is paired with its result. Expand the capsule to
    // surface the paired result content.
    const capsule = container.querySelector('[data-testid="agent_run"]') as HTMLElement | null;
    expect(capsule).toBeTruthy();
    // This capsule carries reasoning, so it is expanded by default (its id is
    // seeded into expandedCapsules) and its tool rows are already present. Only
    // click the header to expand if it happens to be collapsed — clicking an
    // already-expanded capsule would collapse it and hide the tool rows.
    if (!capsule!.querySelector('.border-t')) {
      await act(async () => {
        (capsule!.querySelector('button') as HTMLButtonElement).click();
        await Promise.resolve();
      });
    }
    // Now expand each tool row (skipping the header) to reveal the paired result.
    const toolRowButtons = (Array.from(capsule!.querySelectorAll('button')) as HTMLButtonElement[]).slice(1);
    await act(async () => {
      for (const b of toolRowButtons) {
        if (!b.disabled) b.click();
      }
      await Promise.resolve();
    });

    // The paired result content is now surfaced — proving the seam tool result
    // was paired (received), not dropped as an orphan.
    expect(container.textContent ?? '').toContain('SEAM-RESULT-CONTENT');
  });
});

// Live-reasoning anchoring: the live stream must emit an agent header before a
// fresh reasoning capsule (parity with chatTransform FE-A3), so live "thinking"
// shows the agent avatar instead of floating under the user message — and, in
// cold-start (no preceding user message), is attributed to the management agent.
describe('appendLiveReasoning — agent header anchor', () => {
  it('cold-start (empty list): inserts a management header before the capsule', () => {
    const out = appendLiveReasoning([], 'thinking…', '2026-06-08T00:00:00Z', 'management');
    expect(out).toHaveLength(2);
    const header = out[0];
    expect(header.type).toBe('agent_message');
    if (header.type === 'agent_message') {
      expect(header.isHeaderOnly).toBe(true);
      expect(header.source).toBe('management');
    }
    expect(out[1].type).toBe('agent_run');
  });

  it('normal turn: reasoning after a user message inserts an agent header (not glued to the user message)', () => {
    const prev: DisplayItem[] = [
      { type: 'user_message', content: 'hi', timestamp: '2026-06-08T00:00:00Z' },
    ];
    const out = appendLiveReasoning(prev, 'thinking…', '2026-06-08T00:00:01Z', 'management');
    expect(out).toHaveLength(3);
    expect(out[0].type).toBe('user_message');
    expect(out[1].type).toBe('agent_message');
    if (out[1].type === 'agent_message') expect(out[1].isHeaderOnly).toBe(true);
    expect(out[2].type).toBe('agent_run');
  });

  it('extending the running capsule does NOT emit a second header', () => {
    const first = appendLiveReasoning([], 'think a', '2026-06-08T00:00:00Z', 'management');
    const second = appendLiveReasoning(first, ' think b', '2026-06-08T00:00:01Z', 'management');
    expect(second.filter((i) => i.type === 'agent_message' && i.isHeaderOnly).length).toBe(1);
    expect(second.filter((i) => i.type === 'agent_run').length).toBe(1);
    const cap = second.find((i) => i.type === 'agent_run');
    expect(cap?.type).toBe('agent_run');
    if (cap && cap.type === 'agent_run') {
      expect(cap.items).toHaveLength(1);
      const block = cap.items[0];
      expect(block.type).toBe('reasoning_block');
      if (block.type === 'reasoning_block') {
        expect(block.content).toBe('think a think b');
      }
    }
  });
});

describe('ChatView: full-history reconcile after a turn settles (TASK-history-reconcile-after-turn)', () => {
  // Captured bug: a session that starts EMPTY is carried entirely by the WS
  // overlay + limit=1 fallback; the full-history limit=100 reconcile never
  // fires, so middle assistant turns silently disappear from the view while
  // remaining in the backend (DIAGNOSIS-history-loss-subcause.md). After the
  // VIEWED session's turn settles, the view must reconcile against full history.
  const FULL_HISTORY = [
    { role: 'user', content: 'Q1-what-is-it', timestamp: '2026-06-15T15:41:38.000000+00:00', session_id: 's1' },
    { role: 'assistant', content: 'A1-MIDDLE-ANSWER-UNIQUE', timestamp: '2026-06-15T15:42:49.000000+00:00', session_id: 's1', source: 'assistant' },
    { role: 'user', content: 'Q2-side-effects', timestamp: '2026-06-15T15:43:04.000000+00:00', session_id: 's1' },
    { role: 'assistant', content: 'A2-LATEST-ANSWER', timestamp: '2026-06-15T15:43:26.000000+00:00', session_id: 's1', source: 'assistant' },
  ];
  const initialChatCalls = () =>
    apiWithTotalCalls.filter((p) => p.includes('/chat?limit=') && !p.includes('offset=')).length;

  it('reconciles the viewed session against full history after its turn settles', async () => {
    // Reproduce the captured condition: session starts EMPTY and the holder is
    // unresolved (null) at the running transition, so the wasRunningRef/viewing
    // latch never fires via the agentStatus path.
    runStatusHolder = null;
    chatInitialResponse = { data: [], total: 0 };

    // 1. Mount idle, empty session -> items=[] (initial limit=100 load).
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    // 2. Agent starts running; viewing is false (holder null), so the running
    //    branch does NOT latch wasRunningRef.
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();

    // 3. A stream delta arrives for the VIEWED session (definitive proof it is
    //    streaming). The overlay does NOT contain the middle answer.
    await act(async () => {
      emitWs('chat.stream_delta', {
        type: 'chat.stream_delta',
        project_id: 'p1',
        session_id: 's1',
        text: 'A2-LATEST streaming token',
        source: 'assistant',
        is_final: false,
      });
    });
    await flushEffects();

    // 4. Backend now holds the FULL persisted history (all 4 messages).
    chatInitialResponse = { data: FULL_HISTORY, total: FULL_HISTORY.length };
    const before = initialChatCalls();

    // 5. The turn settles: running -> idle.
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    // (a) A full-history reconcile fired for the viewed session after the turn.
    expect(initialChatCalls()).toBeGreaterThan(before);
    expect(
      apiWithTotalCalls.some(
        (p) => p.includes('/chat?limit=') && p.includes('session_id=s1') && !p.includes('offset='),
      ),
    ).toBe(true);

    // (b) The view now contains ALL turns, including the middle answer the
    //     overlay lacked -- not just the latest.
    expect(container.textContent ?? '').toContain('A1-MIDDLE-ANSWER-UNIQUE');
  });

  it('does NOT reconcile when switching to a different idle session mid-turn (no fetch storm)', async () => {
    // s1 is the running holder and is being viewed; the user switches to view
    // idle s2 BEFORE s1 finishes. When s1 then goes idle, no full-history
    // reconcile must fire (the "was streaming" latch must reset on switch).
    runStatusHolder = 's1';
    chatInitialResponse = { data: [], total: 0 };

    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      emitWs('chat.stream_delta', {
        type: 'chat.stream_delta',
        project_id: 'p1',
        session_id: 's1',
        text: 's1 streaming',
        source: 'assistant',
        is_final: false,
      });
    });
    await flushEffects();

    // Switch to view s2 (idle) while s1 is still the running holder.
    await renderChat({ agentStatus: 'running', sessionId: 's2' });
    await flushEffects();
    const before = initialChatCalls();

    // s1's loop ends -> project agentStatus goes idle while viewing s2.
    await renderChat({ agentStatus: 'idle', sessionId: 's2' });
    await flushEffects();

    // No spurious reconcile fired on the idle transition after the switch.
    expect(initialChatCalls()).toBe(before);
  });
});

describe('credential-error surfacing (AgentErrorNotice)', () => {
  it('shows the notice when agent.status error arrives for the viewed session', async () => {
    await act(async () => {
      root.render(
        <ChatView
          projectId="p1"
          project={project}
          agentStatus="idle"
          agents={[]}
          sessionId="s1"
        />,
      );
    });
    await flushEffects();
    expect(container.querySelector('[data-testid="agent-error-notice"]')).toBeNull();

    await act(async () => {
      emitWs('agent.status', {
        type: 'agent.status',
        project_id: 'p1',
        status: 'error',
        reason: 'No LLM API key configured',
        error_code: 'missing_api_key',
        session_id: 's1',
        source: 'management',
      });
    });
    const notice = container.querySelector('[data-testid="agent-error-notice"]');
    expect(notice).not.toBeNull();
    expect(notice!.textContent).toMatch(/API key/i);
    expect(notice!.textContent).toContain('No LLM API key configured');
  });

  it('Open Settings lands on the LLM providers section, not the top of Settings (F3)', async () => {
    const opened: CustomEvent[] = [];
    const listener = (e: Event) => opened.push(e as CustomEvent);
    window.addEventListener('open-global-settings', listener);
    try {
      await act(async () => {
        root.render(
          <ChatView projectId="p1" project={project} agentStatus="idle" agents={[]} sessionId="s1" />,
        );
      });
      await flushEffects();
      await act(async () => {
        emitWs('agent.status', {
          type: 'agent.status', project_id: 'p1', status: 'error', reason: 'Invalid credential',
          error_code: 'invalid_api_key', session_id: 's1', source: 'management',
        });
      });
      await act(async () => {
        (container.querySelector('[data-testid="agent-error-notice-settings"]') as HTMLButtonElement).click();
      });
      expect(opened.map((e) => e.detail)).toEqual([{ section: 'llm' }]);
    } finally {
      window.removeEventListener('open-global-settings', listener);
    }
  });

  it('clears the notice when a new run starts (non-error status)', async () => {
    await act(async () => {
      root.render(
        <ChatView
          projectId="p1"
          project={project}
          agentStatus="idle"
          agents={[]}
          sessionId="s1"
        />,
      );
    });
    await flushEffects();
    await act(async () => {
      emitWs('agent.status', {
        type: 'agent.status',
        project_id: 'p1',
        status: 'error',
        reason: 'x',
        error_code: 'missing_api_key',
        session_id: 's1',
      });
    });
    expect(container.querySelector('[data-testid="agent-error-notice"]')).not.toBeNull();
    await act(async () => {
      emitWs('agent.status', {
        type: 'agent.status',
        project_id: 'p1',
        status: 'running',
        session_id: 's1',
      });
    });
    expect(container.querySelector('[data-testid="agent-error-notice"]')).toBeNull();
  });

  it('hydrates the notice from run-status last_terminal_event on mount', async () => {
    runStatusTerminalEvent = {
      type: 'error',
      details: 'No LLM API key configured',
      error_code: 'missing_api_key',
      timestamp: '2026-07-17T00:00:00Z',
    };
    await act(async () => {
      root.render(
        <ChatView
          projectId="p1"
          project={project}
          agentStatus="idle"
          agents={[]}
          sessionId="s1"
        />,
      );
    });
    await flushEffects();
    const notice = container.querySelector('[data-testid="agent-error-notice"]');
    expect(notice).not.toBeNull();
    expect(notice!.textContent).toMatch(/API key/i);
  });

});

describe('Spec 107 FE-1: a freshly minted session id does not fetch history', () => {
  const SKELETON = '.animate-pulse.h-12';
  const chatFetchesFor = (sid: string) =>
    apiWithTotalCalls.filter((p) => p.includes('/chat?limit=') && p.includes(`session_id=${sid}`));

  it('a marked id renders the empty state with no /chat request and no skeleton', async () => {
    // Hold any history fetch open forever: if the load effect still issues
    // one for the minted id, the pane would sit on the skeleton (the bug).
    chatResponseGate = new Promise<void>(() => {});
    markFreshSession('p1', 'fresh_1');
    await renderChat({ sessionId: 'fresh_1' });
    // Right after commit, before any fetch could settle: no skeleton.
    expect(container.querySelector(SKELETON)).toBeNull();
    await flushEffects();
    expect(container.querySelector(SKELETON)).toBeNull();
    expect(chatFetchesFor('fresh_1').length).toBe(0);
    expect(container.textContent ?? '').toContain('No messages yet');
  });

  it('the mark is consumed: switching away and back fetches normally', async () => {
    markFreshSession('p1', 'fresh_2');
    await renderChat({ sessionId: 'fresh_2' });
    await flushEffects();
    expect(chatFetchesFor('fresh_2').length).toBe(0);

    await renderChat({ sessionId: 's_other' });
    await flushEffects();
    await renderChat({ sessionId: 'fresh_2' });
    await flushEffects();
    // By now the file may exist on disk — the normal fetch runs.
    expect(chatFetchesFor('fresh_2').length).toBe(1);
  });

  it('an unmarked unknown id still fetches (today\'s behaviour)', async () => {
    await renderChat({ sessionId: 'unknown_9' });
    await flushEffects();
    expect(chatFetchesFor('unknown_9').length).toBe(1);
  });

  it('typing /new no longer mints a session: it is sent as text (spec 132)', async () => {
    const { newSession } = useAgent();
    await renderChat({ sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      typeInComposer('/new');
    });
    await flushEffects();
    expect(container.textContent ?? '').not.toContain('Start a fresh session');
    await act(async () => {
      pressKey('Enter');
    });
    await flushEffects();

    expect(newSession).not.toHaveBeenCalled();
    expect(injectCalls).toHaveLength(1);
    expect(injectCalls[0][1]).toBe('/new');
  });
});

// Spec 167: the user speaks first. Opening a project, empty or not, starts
// nothing; the goals come from the first run's record turn.
describe('Spec 167: work first', () => {
  it('opening an empty or a non-empty project sends nothing and starts no agent', async () => {
    for (const isEmpty of [true, false]) {
      await act(async () => {
        root.render(
          <ChatView projectId="p1" project={{ ...project, is_empty_workspace: isEmpty }} agentStatus="idle" agents={[]} />,
        );
      });
      await flushEffects();
    }
    expect(injectCalls).toEqual([]);
    expect(startAgentCalls).toEqual([]);
    expect(container.querySelector('[data-testid="onboarding-error"]')).toBeNull();
  });
});

// --------------------------------------------------------------------------
// Sub-agent lifecycle marker rows, end to end (backlog #27). The transform's
// own parity tests (utils/chatTransform.test.ts + the paired pytest) prove a
// marker PARSES; they cannot see what the user is told about it, and that is
// where the second half of this bug lived: the label chain here ended in an
// unguarded `/* failed */` fallback, so a marker that parsed correctly still
// rendered as "failed". These tests close that gap by driving the same
// fixture file through the real component.
// --------------------------------------------------------------------------

const markerFixtures = subAgentMarkerFixturesData as Array<{
  shape: string;
  /** `null`: a shape the chat deliberately draws no row for (the "sent" marker). */
  action: string | null;
  content: string;
}>;

function sysRow(content: string) {
  return {
    role: 'system',
    content,
    source: 'management',
    session_id: 's1',
    timestamp: new Date().toISOString(),
  };
}

describe('ChatView: [Sub-agent] lifecycle marker rows (backlog #27)', () => {
  it('renders a row for EVERY producer shape in the parity fixture, except the ones it hides', async () => {
    chatInitialResponse = {
      data: markerFixtures.map((f) => sysRow(f.content)),
      total: markerFixtures.length,
    };
    await renderChat({ sessionId: 's1' });
    await flushEffects();

    const shown = markerFixtures.filter((f) => f.action !== null);
    expect(shown.length).toBeLessThan(markerFixtures.length);
    const rows = [...container.querySelectorAll('[data-testid="sub-agent-activity"]')];
    expect(rows.length).toBe(shown.length);
    expect(rows.map((r) => r.getAttribute('data-action'))).toEqual(
      shown.map((f) => f.action),
    );
  });

  it('a pinned turn shows no sent / completed line around the reply; a later failure keeps its line', async () => {
    // 2026-11-29: "codex 已发送: …" repeated the user's bubble above it and
    // "codex 已完成: …" the reply above it.
    const meta = { initiator: 'user_pinned', dispatch_id: 'd1', handle: 'codex', transcript_path: '/t/codex.jsonl', suppress_wake: true };
    chatInitialResponse = {
      data: [
        { role: 'user', content: "how's it now?", target: 'codex', session_id: 's1', timestamp: '2026-11-29T09:00:00Z' },
        { ...sysRow('[Sub-agent] Message sent to codex: "how\'s it now?". Transcript: /t/codex.jsonl'), _meta: meta, timestamp: '2026-11-29T09:00:01Z' },
        { role: 'assistant', content: 'The page loads now.', source: 'sub_agent', sub_agent_handle: 'codex', sub_agent_duration: 2, session_id: 's1', timestamp: '2026-11-29T09:00:02Z' },
        {
          ...sysRow('[Sub-agent] codex completed. Summary: The page loads now. Transcript: /t/codex.jsonl.'),
          _meta: { event: 'sub_agent_terminal', kind: 'completed', handle: 'codex', reply: 'The page loads now.', suppress_wake: true },
          timestamp: '2026-11-29T09:00:03Z',
        },
        { ...sysRow('[Sub-agent] codex failed: adapter crashed.'), timestamp: '2026-11-29T09:00:04Z' },
      ],
      total: 5,
    };
    await renderChat({ sessionId: 's1' });
    await flushEffects();

    const text = container.textContent ?? '';
    expect(text).toContain('The page loads now.');
    expect(text).not.toMatch(/sent:|completed:/);
    const rows = [...container.querySelectorAll('[data-testid="sub-agent-activity"]')];
    expect(rows.map((r) => r.getAttribute('data-action'))).toEqual(['failed']);
  });

  it('a user stop is never labelled a failure, and says what it killed', async () => {
    // The whole point of #27's second half: before the exhaustive switch,
    // 'stopped' fell through to the failed copy and the timeline told the
    // user their own stop request had failed.
    chatInitialResponse = {
      data: [
        sysRow(
          '[Sub-agent] claude-code stopped by user. Terminated 2 background ' +
            'process(es): npm run dev; python server.py. This background work did NOT complete.',
        ),
      ],
      total: 1,
    };
    await renderChat({ sessionId: 's1' });
    await flushEffects();

    const row = container.querySelector('[data-testid="sub-agent-activity"]');
    expect(row).not.toBeNull();
    const text = row!.textContent ?? '';
    expect(text).not.toMatch(/fail/i);
    expect(text).toContain('stopped by you');
    // The destroyed background work is the part the user did not ask for,
    // so it must be on the row, not swallowed.
    expect(text).toContain('2');
    expect(text).toContain('npm run dev');
  });

  it('a blocked sub-agent shows its question, never the agent-facing instructions', async () => {
    chatInitialResponse = {
      data: [
        sysRow(
          '[Sub-agent] claude-code requires input (question): Which file should I edit? ' +
            'Respond on the same in-flight request with agent_message(action="respond", ' +
            'agent="claude-code", interaction_id="int-1", ...). For a free-form question, ' +
            'put the answer in message. Do not send a new task.',
        ),
      ],
      total: 1,
    };
    await renderChat({ sessionId: 's1' });
    await flushEffects();

    const row = container.querySelector('[data-testid="sub-agent-activity"]');
    expect(row).not.toBeNull();
    const text = row!.textContent ?? '';
    expect(text).toContain('Which file should I edit?');
    expect(text).not.toContain('agent_message(');
    expect(text).not.toContain('Do not send a new task');
    // Spec 145: the question is something to read, so it takes the normal
    // text colour, not the 2.9:1 accent fill.
    expect(row!.className).toContain('text-primary');
    expect(row!.className).not.toContain('text-accent');
  });

  it('tones rank by severity: lost work and interruptions warn, a plain stop does not', async () => {
    chatInitialResponse = {
      data: [
        sysRow('[Sub-agent] claude-code stopped by user.'),
        sysRow(
          '[Sub-agent] claude-code teardown terminated 1 live background process(es): ' +
            'npm run dev. This background work did NOT complete.',
        ),
        sysRow(
          '[Sub-agent] claude-code was stopped before completing its current task ' +
            '(turn interrupted — e.g. an approval denied with stop). No result was ' +
            'produced. The agent remains available. Transcript: /x/y.jsonl',
        ),
        sysRow('[Sub-agent] claude-code stopped with error: boom'),
      ],
      total: 4,
    };
    await renderChat({ sessionId: 's1' });
    await flushEffects();

    const byAction = Object.fromEntries(
      [...container.querySelectorAll('[data-testid="sub-agent-activity"]')].map((r) => [
        r.getAttribute('data-action'),
        r.className,
      ]),
    );
    // A stop the user asked for is not an alarm.
    expect(byAction['stopped']).toContain('text-secondary');
    expect(byAction['background_lost']).toContain('text-warning-text');
    expect(byAction['interrupted']).toContain('text-warning-text');
    expect(byAction['error']).toContain('text-error-text');
  });

  // backlog #35a: the three things the borrowed `failed` shape got wrong.
  it('a dropped queued message warns in amber and claims no failed dispatch', async () => {
    chatInitialResponse = {
      data: [
        sysRow(
          '[Sub-agent] claude-code queued message dropped: agent stopped before dispatch.',
        ),
      ],
      total: 1,
    };
    await renderChat({ sessionId: 's1' });
    await flushEffects();

    const row = container.querySelector('[data-testid="sub-agent-activity"]');
    expect(row).not.toBeNull();
    expect(row!.getAttribute('data-action')).toBe('queue_dropped');
    // Amber, not red: the user's own stop is the usual cause and nothing
    // malfunctioned — but a message of theirs was thrown away, so not neutral.
    expect(row!.className).toContain('text-warning-text');
    expect(row!.className).not.toContain('text-error');

    const text = row!.textContent ?? '';
    expect(text).toContain('agent stopped before dispatch');
    expect(text).not.toMatch(/fail/i);
    // on_failed's hardcoded tail claimed a dispatch that never happened.
    expect(text).not.toContain('The dispatched task did not complete');
    // "failed: queued message dropped: …" rendered two colons in a row.
    expect(text).not.toMatch(/:\s*[^:]*:\s/);
  });
});

// backlog #44: during a streaming response the user must be able to scroll up
// to read earlier content without the transcript snapping back to the bottom on
// every token. These tests stub the scroll container's geometry (jsdom cannot
// measure real layout) and drive stream deltas through the existing emitWs bus.
describe('ChatView: scroll-up during streaming (backlog #44)', () => {
  let rafSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    // Run requestAnimationFrame callbacks synchronously so scrollToBottom's
    // scrollTop write is observable within the same act() flush.
    rafSpy = vi
      .spyOn(window, 'requestAnimationFrame')
      .mockImplementation((cb: FrameRequestCallback) => {
        cb(0);
        return 0;
      });
  });

  afterEach(() => {
    rafSpy.mockRestore();
  });

  /** Give the scroll container measurable geometry with a writable scrollTop. */
  function stubScrollGeometry(
    el: HTMLElement,
    scrollHeight: number,
    clientHeight: number,
    scrollTop: number,
  ) {
    let top = scrollTop;
    Object.defineProperty(el, 'scrollHeight', { configurable: true, get: () => scrollHeight });
    Object.defineProperty(el, 'clientHeight', { configurable: true, get: () => clientHeight });
    Object.defineProperty(el, 'scrollTop', {
      configurable: true,
      get: () => top,
      set: (v: number) => {
        top = v;
      },
    });
  }

  function getScrollEl(): HTMLElement {
    const el = container.querySelector('div.overflow-y-auto') as HTMLElement | null;
    expect(el).not.toBeNull();
    return el!;
  }

  /** Simulate a genuine user scroll-up. The mount reset arms the ~150ms
   *  programmatic-scroll guard, so wait past it first — a real user scrolls
   *  well after the session has settled. */
  async function userScrollTo(scrollEl: HTMLElement, scrollTop: number) {
    await act(async () => {
      await new Promise((r) => setTimeout(r, 160));
    });
    scrollEl.scrollTop = scrollTop;
    await act(async () => {
      scrollEl.dispatchEvent(new Event('scroll', { bubbles: true }));
    });
  }

  it('does NOT snap back and surfaces the jump-to-latest pill after the user scrolls up', async () => {
    runStatusHolder = 's1';
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();

    const scrollEl = getScrollEl();
    // Tall content, short viewport, parked at the very top (user scrolled up).
    stubScrollGeometry(scrollEl, 1000, 500, 0);
    await userScrollTo(scrollEl, 0);

    // A stream delta arrives for the viewed session.
    await act(async () => {
      emitWs('chat.stream_delta', {
        type: 'chat.stream_delta',
        project_id: 'p1',
        session_id: 's1',
        text: 'streamed-token-SCROLL',
        source: 'assistant',
        is_final: false,
      });
    });

    // Content rendered, but the viewport stayed where the user left it.
    expect(container.textContent ?? '').toContain('streamed-token-SCROLL');
    expect(scrollEl.scrollTop).toBe(0);

    // The arrow-only pill appears (no count in its label).
    const pill = container.querySelector('[data-testid="jump-to-latest"]');
    expect(pill).not.toBeNull();
    expect(pill!.getAttribute('aria-label')).toBe('Jump to latest');
    expect(pill!.textContent ?? '').not.toMatch(/\d/);
  });

  it('clicking the pill jumps to the bottom and resumes auto-follow', async () => {
    runStatusHolder = 's1';
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();

    const scrollEl = getScrollEl();
    stubScrollGeometry(scrollEl, 1000, 500, 0);
    await userScrollTo(scrollEl, 0);
    await act(async () => {
      emitWs('chat.stream_delta', {
        type: 'chat.stream_delta',
        project_id: 'p1',
        session_id: 's1',
        text: 'first-token',
        source: 'assistant',
        is_final: false,
      });
    });

    const pill = container.querySelector('[data-testid="jump-to-latest"]') as HTMLElement;
    expect(pill).not.toBeNull();

    // Click the pill -> forced jump to the bottom.
    await act(async () => {
      pill.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    });

    expect(scrollEl.scrollTop).toBe(1000);
    // Follow resumed: the pill is gone.
    expect(container.querySelector('[data-testid="jump-to-latest"]')).toBeNull();

    // A subsequent delta now keeps the view pinned to the bottom (auto-follow).
    await act(async () => {
      emitWs('chat.stream_delta', {
        type: 'chat.stream_delta',
        project_id: 'p1',
        session_id: 's1',
        text: 'second-token',
        source: 'assistant',
        is_final: false,
      });
    });
    expect(scrollEl.scrollTop).toBe(1000);
    expect(container.querySelector('[data-testid="jump-to-latest"]')).toBeNull();
  });
});

describe('Bug #48: session-switch history cache + fetch abort', () => {
  const S1_MSG = {
    role: 'user',
    content: 'cached-s1-message',
    source: 'user',
    timestamp: '2026-08-11T00:00:00.000Z',
  };

  function renderSession(sessionId: string) {
    return act(async () => {
      root.render(
        <ChatView
          projectId="p1"
          project={project}
          agentStatus="idle"
          agents={[]}
          sessionId={sessionId}
        />,
      );
    });
  }

  it('switch-back paints cached history immediately (no skeleton) and revalidates in the background', async () => {
    chatInitialResponse = { data: [S1_MSG], total: 1 };
    await renderSession('s1');
    await flushEffects();
    expect(container.textContent).toContain('cached-s1-message');

    // Switch away to s2 (empty history) — s1's transcript leaves the DOM.
    chatInitialResponse = { data: [], total: 0 };
    await renderSession('s2');
    await flushEffects();
    expect(container.textContent).not.toContain('cached-s1-message');

    // Hold the revalidate fetch open, then switch back to s1: the cached
    // transcript must already be visible while the refetch is in flight
    // (i.e. no loading skeleton replacing the pane).
    let releaseChat!: () => void;
    chatResponseGate = new Promise<void>((r) => {
      releaseChat = r;
    });
    chatInitialResponse = { data: [S1_MSG], total: 1 };
    await renderSession('s1');
    expect(container.textContent).toContain('cached-s1-message');

    // Release the gate — the background revalidate for s1 must have fired
    // (initial load + revalidate = exactly two s1 history fetches).
    releaseChat();
    chatResponseGate = null;
    await flushEffects();
    const s1Fetches = apiWithTotalCalls.filter(
      (p) => p.includes('/chat?limit=') && p.includes('session_id=s1'),
    );
    expect(s1Fetches.length).toBe(2);
    expect(container.textContent).toContain('cached-s1-message');
  });

  it('switching away aborts the in-flight history fetch', async () => {
    let releaseChat!: () => void;
    chatResponseGate = new Promise<void>((r) => {
      releaseChat = r;
    });
    chatInitialResponse = { data: [S1_MSG], total: 1 };
    await renderSession('s1');

    const s1Index = apiWithTotalCalls.findIndex(
      (p) => p.includes('/chat?limit=') && p.includes('session_id=s1'),
    );
    expect(s1Index).toBeGreaterThanOrEqual(0);
    const s1Signal = apiWithTotalSignals[s1Index];
    expect(s1Signal).toBeDefined();
    expect(s1Signal!.aborted).toBe(false);

    // Switching sessions must abort the superseded request, not merely
    // ignore its result.
    await renderSession('s2');
    expect(s1Signal!.aborted).toBe(true);

    releaseChat();
    chatResponseGate = null;
    await flushEffects();
  });
});

// Mid-run transcript loss (investigation 2026-08-15). The module-level
// chatHistoryCache is only ever written by the session-load effect —
// refreshRawMessages (the running→idle catch-up) and the live WS appends never
// write back. So an entry can go stale, and a remount mid-run repaints that
// stale snapshot. The seed effect's mid-turn skip then refuses to replace
// `items` for the rest of the turn, pinning the stale paint until a full page
// reload clears the module cache.
//
// The Bug #48 tests above pass only because they run at agentStatus="idle",
// where the mid-turn skip never arms.
describe('mid-run remount: stale history cache pins the transcript', () => {
  const ROUND_1 = {
    role: 'user',
    content: 'round-one-message',
    source: 'user',
    timestamp: '2026-08-15T06:26:23.698Z',
  };
  const ROUND_2 = {
    role: 'user',
    content: 'round-two-message',
    source: 'user',
    timestamp: '2026-08-15T06:28:03.403Z',
  };

  function renderChatView(agentStatus: 'idle' | 'running') {
    return act(async () => {
      root.render(
        <ChatView
          projectId="p1"
          project={project}
          agentStatus={agentStatus}
          agents={[]}
          sessionId="s1"
        />,
      );
    });
  }

  function remountFresh() {
    // A tab switch (Queue tab and back) unmounts ChatView. Per-instance refs
    // reset; the module-level chatHistoryCache survives — that asymmetry is
    // the bug's precondition.
    return act(async () => {
      root.unmount();
      container.remove();
      container = document.createElement('div');
      document.body.appendChild(container);
      root = createRoot(container);
    });
  }

  it('renders a round persisted after the cache entry was written', async () => {
    // 1. First view of s1 while idle: only round 1 exists. This is what
    //    populates chatHistoryCache with a one-round snapshot.
    runStatusHolder = 's1';
    chatInitialResponse = { data: [ROUND_1], total: 1 };
    await renderChatView('idle');
    await flushEffects();
    expect(container.textContent).toContain('round-one-message');

    await remountFresh();

    // 2. Round 2 has since been sent and persisted, and its turn is still in
    //    flight with s1 holding the slot.
    chatInitialResponse = { data: [ROUND_1, ROUND_2], total: 2 };

    // 3. Switch back mid-run, holding the revalidate open so the holder fetch
    //    settles first. That is the real ordering: the cache is consulted, then
    //    the holder resolves, then fresh history lands — which is precisely
    //    when the skip is armed.
    let releaseChat!: () => void;
    chatResponseGate = new Promise<void>((r) => {
      releaseChat = r;
    });
    await renderChatView('running');
    await flushEffects();
    // Option C: the stale one-round snapshot must NOT be painted while the turn
    // is in flight — painting it is what arms the seed effect's mid-turn skip
    // and pins the stale transcript for the rest of the turn. The pane shows
    // the skeleton and waits for the real fetch. This mid-run switch-back flash
    // is the accepted cost of the fix, scoped strictly to turn-in-flight.
    expect(container.textContent).not.toContain('round-one-message');
    expect(container.querySelector('.animate-pulse')).not.toBeNull();

    releaseChat();
    chatResponseGate = null;
    await flushEffects();

    // The revalidate returned BOTH rounds and they are on disk, so BOTH must
    // render. Before the fix the mid-turn skip dropped round 2 until a full
    // page reload cleared the module cache.
    expect(container.textContent).toContain('round-one-message');
    expect(container.textContent).toContain('round-two-message');
  });

  // The stale-EMPTY half of the same defect, provable at idle so it is
  // independent of the mid-turn guard above. A session id is minted before the
  // first inject, and the backend legitimately returns [] for an id that has
  // not materialized yet — so a first view caches `messages: []`. The cache-hit
  // paint then called setItems([]) on that entry, hard-blanking a pane whose
  // session has since filled up, for the whole duration of the revalidate.
  // An empty entry is now treated as a miss: skeleton, then real history.
  it('does not blank the pane from a cache entry written before the session materialized', async () => {
    runStatusHolder = null;
    chatInitialResponse = { data: [], total: 0 };
    await renderChatView('idle');
    await flushEffects();
    expect(container.textContent).not.toContain('round-one-message');

    await remountFresh();

    // The session has materialized since; its history is no longer empty.
    chatInitialResponse = { data: [ROUND_1], total: 1 };
    let releaseChat!: () => void;
    chatResponseGate = new Promise<void>((r) => {
      releaseChat = r;
    });
    await renderChatView('idle');
    await flushEffects();

    // Mid-revalidate: a loading skeleton, not a pane blanked by the empty entry.
    expect(container.querySelector('.animate-pulse')).not.toBeNull();

    releaseChat();
    chatResponseGate = null;
    await flushEffects();

    expect(container.textContent).toContain('round-one-message');
  });

  // Control: the identical stale-cache flow at idle. This passes today, which
  // isolates the defect — a stale cache entry alone is survivable because the
  // revalidate reseeds `items`. It is the mid-turn skip that makes the stale
  // paint permanent for the duration of the turn.
  it('recovers from the same stale cache entry when no turn is in flight', async () => {
    runStatusHolder = 's1';
    chatInitialResponse = { data: [ROUND_1], total: 1 };
    await renderChatView('idle');
    await flushEffects();
    expect(container.textContent).toContain('round-one-message');

    await remountFresh();

    chatInitialResponse = { data: [ROUND_1, ROUND_2], total: 2 };
    let releaseChat!: () => void;
    chatResponseGate = new Promise<void>((r) => {
      releaseChat = r;
    });
    await renderChatView('idle');
    await flushEffects();

    releaseChat();
    chatResponseGate = null;
    await flushEffects();

    expect(container.textContent).toContain('round-two-message');
  });
});

// ─── Spec 078 §5.4: the annotation chip and the send path ──────────────────
//
// The panel stages quotes into a per-session store; the composer shows them as
// a chip, lets the note be edited, and on send appends the quotes block to the
// message and uploads the marked-up PNG as an attachment.

const browserAnnotation: Annotation = {
  n: 1,
  kind: 'browser',
  pageTitle: 'Queue',
  box: { x: 10, y: 20, w: 100, h: 40 },
  note: 'click this one, not the ad',
  imageDataUrl: 'data:image/png;base64,AAAA',
};
const textAnnotation: Annotation = {
  n: 2,
  kind: 'text',
  path: 'web/src/components/QueueHeader.tsx',
  text: 'const pending = 0;',
  lines: [14, 14],
  note: '',
};

/** jsdom has no canvas backend — fake just enough for renderAnnotatedPng. */
function installAnnotationRenderMocks() {
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
    drawImage: () => {},
    strokeRect: () => {},
    fillRect: () => {},
    fillText: () => {},
    lineWidth: 0,
    strokeStyle: '',
    fillStyle: '',
    font: '',
    textBaseline: '',
  } as unknown as CanvasRenderingContext2D);
  vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((cb) => {
    (cb as BlobCallback)(new Blob(['png'], { type: 'image/png' }));
  });
  Object.defineProperty(HTMLImageElement.prototype, 'src', {
    configurable: true,
    set(this: HTMLImageElement) {
      queueMicrotask(() => this.onload?.(new Event('load')));
    },
    get: () => 'data:image/png;base64,AAAA',
  });
  Object.defineProperty(HTMLImageElement.prototype, 'naturalWidth', {
    configurable: true,
    get: () => 400,
  });
  Object.defineProperty(HTMLImageElement.prototype, 'naturalHeight', {
    configurable: true,
    get: () => 300,
  });
}

function uninstallAnnotationRenderMocks() {
  vi.restoreAllMocks();
  for (const prop of ['src', 'naturalWidth', 'naturalHeight']) {
    delete (HTMLImageElement.prototype as unknown as Record<string, unknown>)[prop];
  }
}

function chipButton(): HTMLButtonElement | null {
  return container.querySelector('[data-testid="annotation-chip"]');
}

describe('Spec 078 ChatView: the annotation chip', () => {
  afterEach(() => {
    uninstallAnnotationRenderMocks();
  });

  it('renders no chip when the session has no annotations', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    expect(chipButton()).toBeNull();
  });

  it('counts the staged annotations, singular and plural', async () => {
    __seedAnnotations('s1', [browserAnnotation]);
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    expect(chipButton()?.textContent).toContain('1 annotation');

    __resetAnnotationsStore();
    __seedAnnotations('s2', [browserAnnotation, textAnnotation]);
    await renderChat({ sessionId: 's2' });
    await flushEffects();
    expect(chipButton()?.textContent).toContain('2 annotations');
  });

  // 2026-09-05, from the installer: "when i do the browser annotation, where
  // did it go?" — the panel stays usable while the queue runs, but the chip
  // lived inside the composer card, which ComposerDisabledPrompt replaces.
  // The annotation was staged with nothing on screen to show for it.
  it('still shows the chip while the queue owns the composer', async () => {
    queueState = 'running';
    __seedAnnotations('s1', [browserAnnotation]);
    await renderChat({ sessionId: 's1' });
    await flushEffects();

    expect(container.querySelector('[data-testid="composer-disabled-prompt"]')).toBeTruthy();
    expect(chipButton()?.textContent).toContain('1 annotation');
    // And it is still the working control, not a read-only echo.
    await act(async () => {
      chipButton()!.click();
    });
    expect(container.querySelector('[data-testid="annotation-list"]')).toBeTruthy();
  });

  it(`shows only THIS session's annotations`, async () => {
    __seedAnnotations('other', [browserAnnotation]);
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    expect(chipButton()).toBeNull();
  });

  it('expands into a list, edits a note, and removes an annotation', async () => {
    __seedAnnotations('s1', [browserAnnotation, textAnnotation]);
    await renderChat({ sessionId: 's1' });
    await flushEffects();

    expect(container.querySelector('[data-testid="annotation-list"]')).toBeNull();
    await act(async () => {
      chipButton()!.click();
    });
    const list = container.querySelector('[data-testid="annotation-list"]')!;
    expect(list.querySelectorAll('li').length).toBe(2);
    // The summary is the page title / the path + lines — dynamic content.
    expect(list.textContent).toContain('Queue');
    expect(list.textContent).toContain('QueueHeader.tsx:14-14');

    // The note is editable from the chip, so a hasty note can be fixed.
    const noteInput = list.querySelectorAll('input')[1] as HTMLInputElement;
    const setter = Object.getOwnPropertyDescriptor(
      HTMLInputElement.prototype,
      'value',
    )!.set!;
    await act(async () => {
      setter.call(noteInput, 'use the short label');
      noteInput.dispatchEvent(new Event('input', { bubbles: true }));
    });

    const remove = list.querySelector('button[aria-label="Remove annotation [1]"]') as HTMLButtonElement;
    await act(async () => {
      remove.click();
    });
    expect(chipButton()?.textContent).toContain('1 annotation');
    expect(
      container.querySelector('[data-testid="annotation-list"]')!.querySelectorAll('li').length,
    ).toBe(1);
  });

  // 2026-10-28: in the composer the chip is an inline capsule at the start of
  // the input, after the skill capsule; its list opens as a popover.
  it('is an inline capsule inside the input box, after the skill capsule; the list is a popover', async () => {
    skillCatalogResponse = [
      { key: 'task-planning', name: 'Task Planning', description: 'Plan', path: '/s/task/SKILL.md', dir_name: 'task' },
    ];
    __seedAnnotations('s1', [browserAnnotation]);
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    const row = container.querySelector('[data-testid="composer-input"] [data-testid="composer-capsules"]')!;
    expect(row.contains(chipButton())).toBe(true);
    expect(container.querySelector('[data-testid="annotation-strip"]')).toBeNull();
    expect((container.querySelector('textarea') as HTMLTextAreaElement).placeholder).toBe('');

    await act(async () => { typeInComposer('/tas'); });
    await flushEffects();
    const ev = new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true });
    await act(async () => { (container.querySelector('textarea') as HTMLTextAreaElement).dispatchEvent(ev); });
    await flushEffects();
    const skill = row.querySelector('[data-testid="composer-skill-chip"]')!;
    expect(skill).toBeTruthy();
    // Skill first, then the annotation capsule, in one row.
    expect(skill.compareDocumentPosition(chipButton()!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();

    await act(async () => { chipButton()!.click(); });
    const popover = container.querySelector('[data-testid="annotation-popover"]')!;
    expect(popover).toBeTruthy();
    expect(popover.getAttribute('role')).toBe('dialog');
    expect(popover.querySelector('[data-testid="annotation-list"]')).toBeTruthy();
    // Anchored to the capsule (above it), not expanding the box.
    expect(chipButton()!.parentElement!.contains(popover)).toBe(true);
    expect(popover.className).toContain('bottom-full');
    // Esc closes it.
    await act(async () => {
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    });
    expect(container.querySelector('[data-testid="annotation-popover"]')).toBeNull();
  });

  it('the popover stays inside a phone screen: it slides left by exactly its overflow', async () => {
    const innerWidth = window.innerWidth;
    Object.defineProperty(window, 'innerWidth', { value: 390, configurable: true, writable: true });
    const original = HTMLElement.prototype.getBoundingClientRect;
    const spy = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      const box = (left: number, width: number) =>
        ({ x: left, y: 0, left, top: 0, width, height: 20, right: left + width, bottom: 20, toJSON() {} }) as DOMRect;
      if (this.getAttribute('data-testid') === 'annotation-popover') return box(200, 342);
      if (this.querySelector(':scope > [data-testid="annotation-chip"]')) return box(200, 40);
      return original.call(this);
    });
    try {
      __seedAnnotations('s1', [browserAnnotation]);
      await renderChat({ sessionId: 's1' });
      await flushEffects();
      await act(async () => { chipButton()!.click(); });
      const popover = container.querySelector('[data-testid="annotation-popover"]') as HTMLElement;
      // 200 + 342 − (390 − 12) = 164px over the edge → slides 164px left.
      expect(popover.style.transform).toBe('translateX(-164px)');
      // The capsule says the full count to assistive tech even when it shows only the number.
      expect(chipButton()).toHaveAttribute('aria-label', '1 annotation');
    } finally {
      spy.mockRestore();
      Object.defineProperty(window, 'innerWidth', { value: innerWidth, configurable: true, writable: true });
    }
  });

  it('enables Send on annotations alone, with no typed text', async () => {
    __seedAnnotations('s1', [textAnnotation]);
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    const send = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    expect(send.disabled).toBe(false);
  });
});

describe('Spec 078 ChatView: sending annotations', () => {
  beforeEach(() => {
    installAnnotationRenderMocks();
  });
  afterEach(() => {
    uninstallAnnotationRenderMocks();
  });

  it('appends the quotes block, uploads the marked-up PNG, attaches it, and clears', async () => {
    const uploadArgs: unknown[] = [];
    uploadFileMock = async (...args: unknown[]) => {
      uploadArgs.push(args[0]);
      return { path: 'uploads/2026-annotation-1.png', size: 3 };
    };
    __seedAnnotations('s1', [browserAnnotation, textAnnotation]);
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      typeInComposer('which one do I click?');
    });
    const send = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    await act(async () => {
      send.click();
      await Promise.resolve();
    });
    await flushEffects();

    expect(injectCalls.length).toBe(1);
    // injectMessage(projectId, content, target, nonce, attachments, sessionId)
    const content = injectCalls[0][1] as string;
    expect(content).toBe(
      `which one do I click?\n\n${formatQuotes([browserAnnotation, textAnnotation])}`,
    );

    // Only the image-bearing annotation is uploaded, under annotation-<n>.png.
    expect(uploadArgs.length).toBe(1);
    const params = uploadArgs[0] as { file: File; projectId: string };
    expect(params.file.name).toBe('annotation-1.png');
    expect(params.file.type).toBe('image/png');
    expect(params.projectId).toBe('p1');

    // …and rides the attachments list, so the backend's <attached_files>
    // prefix names it and the agent's read tool can see the marked-up image.
    expect(injectCalls[0][4]).toEqual([
      { path: 'uploads/2026-annotation-1.png', mime: 'image/png', size: 3 },
    ]);

    // The drafts are consumed by the send.
    expect(chipButton()).toBeNull();
  });

  it('sends the quotes block alone when the composer is empty', async () => {
    __seedAnnotations('s1', [textAnnotation]);
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    const send = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    await act(async () => {
      send.click();
      await Promise.resolve();
    });
    await flushEffects();

    expect(injectCalls.length).toBe(1);
    expect(injectCalls[0][1]).toBe(formatQuotes([textAnnotation]));
    expect(injectCalls[0][4]).toBeUndefined();
  });

  it('still sends the quotes when the PNG upload fails, and says so', async () => {
    uploadFileMock = async () => {
      throw new Error('upload exploded');
    };
    __seedAnnotations('s1', [browserAnnotation]);
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    const send = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    await act(async () => {
      send.click();
      await Promise.resolve();
    });
    await flushEffects();

    // The coordinates + the note carry the meaning without the image.
    expect(injectCalls.length).toBe(1);
    expect(injectCalls[0][1]).toBe(formatQuotes([browserAnnotation]));
    expect(injectCalls[0][4]).toBeUndefined();
    expect(container.textContent ?? '').toContain('Upload failed');
  });

  it('renders the sent message with the chip, hiding the quotes behind it', async () => {
    uploadFileMock = async () => ({ path: 'uploads/a.png', size: 3 });
    __seedAnnotations('s1', [browserAnnotation]);
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      typeInComposer('which one?');
    });
    const send = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    await act(async () => {
      send.click();
      await Promise.resolve();
    });
    await flushEffects();

    const bubble = container.querySelector('[data-testid="user-message"]')!;
    expect(bubble.textContent).toContain('which one?');
    // The block itself is folded away until the chip is clicked.
    expect(bubble.textContent).not.toContain('box 10,20');
    const messageChip = bubble.querySelector(
      '[data-testid="message-annotation-chip"]',
    ) as HTMLButtonElement;
    expect(messageChip.textContent).toContain('1 annotation');
    await act(async () => {
      messageChip.click();
    });
    expect(
      container.querySelector('[data-testid="message-annotation-quotes"]')!.textContent,
    ).toBe(formatQuotes([browserAnnotation]));
  });
});

// Live tool rows show their result without leaving the session. The daemon's
// tool_result event now carries the tool_call_id and a capped preview of the
// result (activity_translator.py); before, every row expanded mid-turn said
// "no result content" until the session was reopened.
describe('ChatView: live tool rows show their result', () => {
  const now = () => new Date().toISOString();

  function toolUse(toolCallId: string | undefined, toolName: string, args: Record<string, unknown>, id: string) {
    return {
      type: 'agent.activity',
      project_id: 'p1',
      session_id: 's1',
      id,
      category: toolName === 'agent_message' ? 'agent_message' : 'tool_use',
      tool_name: toolName,
      description: `Using ${toolName}`,
      arguments: args,
      ...(toolCallId ? { tool_call_id: toolCallId } : {}),
      source: 'management',
      timestamp: now(),
    };
  }

  function toolResult(toolCallId: string, extra: Record<string, unknown> = {}) {
    return {
      type: 'agent.activity',
      project_id: 'p1',
      session_id: 's1',
      id: `res-${toolCallId}`,
      category: 'tool_result',
      description: 'Tool result received',
      tool_name: toolCallId,
      source: 'management',
      timestamp: now(),
      ...extra,
    };
  }

  function rows(): HTMLElement[] {
    return [...container.querySelectorAll('[data-testid="tool-call-row"]')] as HTMLElement[];
  }

  async function expand(row: HTMLElement) {
    await act(async () => {
      (row.querySelector('button') as HTMLButtonElement).click();
    });
  }

  async function startRunning() {
    runStatusHolder = 's1';
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
  }

  it('pairs each result to its own row by tool_call_id, even out of order', async () => {
    await startRunning();
    await act(async () => {
      emitWs('agent.activity', toolUse('call_a', 'read', { path: 'a.md' }, 'ev-a'));
      emitWs('agent.activity', toolUse('call_b', 'shell', { command: 'ls' }, 'ev-b'));
      // The FIRST call's result arrives while the second is still pending —
      // positional "latest pending" pairing would have put it on row b.
      emitWs('agent.activity', toolResult('call_a', { tool_call_id: 'call_a', result_preview: 'A-CONTENT' }));
    });
    const [rowA, rowB] = rows();
    expect((rowB.querySelector('button') as HTMLButtonElement).disabled).toBe(true);
    await expand(rowA);
    expect(rowA.textContent).toContain('A-CONTENT');

    await act(async () => {
      emitWs('agent.activity', toolResult('call_b', { tool_call_id: 'call_b', result_preview: 'B-CONTENT' }));
    });
    await expand(rows()[1]);
    expect(rows()[1].textContent).toContain('B-CONTENT');
    expect(rows()[0].textContent).not.toContain('B-CONTENT');
  });

  it('a capped preview reports the full result size in the footer', async () => {
    await startRunning();
    await act(async () => {
      emitWs('agent.activity', toolUse('call_a', 'read', { path: 'big.log' }, 'ev-a'));
      emitWs('agent.activity', toolResult('call_a', {
        tool_call_id: 'call_a',
        result_preview: 'x'.repeat(500),
        result_total_chars: 9000,
        result_total_lines: 1,
      }));
    });
    await expand(rows()[0]);
    expect(rows()[0].textContent).toContain('x'.repeat(500) + '…');
    expect(rows()[0].textContent).toContain('first 500 chars · result is 9000 chars total');
  });

  it('a result for a call with no row (e.g. the fanout ack) leaves other pending rows alone', async () => {
    await startRunning();
    await act(async () => {
      emitWs('agent.activity', toolUse('call_a', 'read', { path: 'a.md' }, 'ev-a'));
      emitWs('agent.activity', toolResult('call_fanout', { tool_call_id: 'call_fanout', result_preview: 'Fanout f1 started' }));
    });
    expect((rows()[0].querySelector('button') as HTMLButtonElement).disabled).toBe(true);
  });

  it('an older daemon (no tool_call_id, no preview) still marks the latest row received', async () => {
    await startRunning();
    await act(async () => {
      emitWs('agent.activity', toolUse(undefined, 'read', { path: 'a.md' }, 'ev-a'));
      emitWs('agent.activity', toolResult('call_a'));
    });
    await expand(rows()[0]);
    expect(rows()[0].textContent).toContain('no result content');
  });

  it('an agent_message row shows the target agent and the full message above the result', async () => {
    const brief = 'Audit the billing module.\n\n' + 'Check every rounding path. '.repeat(60) + 'END-OF-BRIEF';
    await startRunning();
    await act(async () => {
      emitWs('agent.activity', toolUse(
        'call_d', 'agent_message', { action: 'send', agent: 'claude-code', message: brief }, 'ev-d',
      ));
    });
    const row = rows()[0];
    expect(row.textContent).toContain('Messaged: @claude-code');
    // The message is known before the ack arrives, so the row opens already.
    await expand(row);
    expect(rows()[0].textContent).toContain('Message to @claude-code');
    expect(rows()[0].textContent).toContain('END-OF-BRIEF');

    await act(async () => {
      emitWs('agent.activity', toolResult('call_d', {
        tool_call_id: 'call_d',
        result_preview: 'Dispatched to claude-code. Awaiting completion.',
      }));
    });
    const text = rows()[0].textContent ?? '';
    expect(text).toContain('Dispatched to claude-code. Awaiting completion.');
    expect(text.indexOf('END-OF-BRIEF')).toBeLessThan(text.indexOf('Dispatched to claude-code'));
  });

  it('a reloaded agent_message row shows the persisted message', async () => {
    const brief = 'Write the release notes. PERSISTED-BRIEF';
    chatInitialResponse = {
      data: [
        { role: 'user', content: 'delegate', source: 'user', timestamp: '2026-09-19T10:00:00Z' },
        {
          role: 'assistant', content: null, source: 'management', timestamp: '2026-09-19T10:00:01Z',
          tool_calls: [{
            id: 'call_d', type: 'function',
            function: { name: 'agent_message', arguments: JSON.stringify({ action: 'send', agent: 'codex', message: brief }) },
          }],
        },
        {
          role: 'tool', content: 'Dispatched to codex. Awaiting completion.', source: 'management',
          timestamp: '2026-09-19T10:00:02Z', tool_call_id: 'call_d',
        },
        { role: 'assistant', content: 'Sent.', source: 'management', timestamp: '2026-09-19T10:00:03Z' },
      ],
      total: 4,
    };
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    const capsule = container.querySelector('[data-testid="agent_run"]') as HTMLElement;
    await act(async () => {
      (capsule.querySelector('button') as HTMLButtonElement).click();
    });
    await expand(rows()[0]);
    const text = rows()[0].textContent ?? '';
    expect(text).toContain('Message to @codex');
    expect(text).toContain('PERSISTED-BRIEF');
    expect(text).toContain('Dispatched to codex. Awaiting completion.');
  });
});

// ---------------------------------------------------------------------------
// Spec 100: a pinned worker's tool calls and thinking, live in the chat
// ---------------------------------------------------------------------------

function workerTool(extra: Record<string, unknown>) {
  return {
    type: 'agent.activity',
    project_id: 'p1',
    session_id: 's1',
    id: `ev-${Math.random().toString(36).slice(2)}`,
    category: 'agent_output',
    worker_event: 'tool_call',
    description: 'Using Read',
    tool_name: 'Read',
    source: 'claude-code',
    timestamp: new Date().toISOString(),
    ...extra,
  };
}

function capsules() {
  return Array.from(container.querySelectorAll('[data-testid="agent_run"]'));
}

describe('Spec 100: live worker capsule', () => {
  it('renders a worker tool call with its arguments and pairs its result by id', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      emitWs('agent.activity', workerTool({
        tool_call_id: 'tu1', arguments: { file_path: 'C:/tmp/p1/notes.txt' },
      }));
    });

    expect(capsules()).toHaveLength(1);
    expect(capsules()[0].getAttribute('data-capsule-status')).toBe('running');
    const row = container.querySelector('[data-testid="tool-call-row"]')!;
    expect(row.textContent).toContain('Read');
    expect(row.textContent).toContain('notes.txt');

    await act(async () => {
      emitWs('agent.activity', workerTool({
        worker_event: 'tool_result', tool_call_id: 'tu1', result_preview: 'hello from disk',
        description: 'Tool result received',
      }));
    });
    await act(async () => {
      (row.querySelector('button') as HTMLButtonElement).click();
    });
    expect(container.textContent).toContain('hello from disk');
  });

  it('updates a row in place when the same call arrives again (codex completion, ACP progress)', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      emitWs('agent.activity', workerTool({ tool_name: 'Terminal', tool_call_id: 'k1', source: 'cursor' }));
      emitWs('agent.activity', workerTool({
        tool_name: 'Terminal', tool_call_id: 'k1', source: 'cursor', arguments: { command: 'ls -la' },
      }));
    });

    const rows = container.querySelectorAll('[data-testid="tool-call-row"]');
    expect(rows).toHaveLength(1);
    expect(rows[0].textContent).toContain('ls -la');
  });

  it('renders worker thinking from a worker stream delta, batched per frame', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      for (const part of ['Plan: ', 'read the ', 'notes.']) {
        emitWs('chat.stream_delta', {
          type: 'chat.stream_delta', project_id: 'p1', session_id: 's1', text: '',
          reasoning_content: part, source: 'codex', is_final: false, worker: true,
        });
      }
      await new Promise((r) => setTimeout(r, 40));
    });

    expect(capsules()).toHaveLength(1);
    expect(container.textContent).toContain('Plan: read the notes.');
  });

  it('keeps worker rows out of a running manager capsule', async () => {
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      emitWs('agent.activity', {
        type: 'agent.activity', project_id: 'p1', session_id: 's1', id: 'm1',
        category: 'file_read', tool_name: 'read', arguments: { path: 'mgr.txt' },
        description: 'Reading mgr.txt', source: 'management', timestamp: new Date().toISOString(),
      });
      emitWs('agent.activity', workerTool({ tool_call_id: 'w1', arguments: { file_path: 'worker.txt' } }));
    });

    const runs = capsules();
    expect(runs).toHaveLength(2);
    expect(runs[0].textContent).toContain('mgr.txt');
    expect(runs[0].textContent).not.toContain('worker.txt');
    expect(runs[1].textContent).toContain('worker.txt');
  });

  it('closes the worker capsule when the worker speaks', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      emitWs('agent.activity', workerTool({ tool_call_id: 'tu1', arguments: { file_path: 'a' } }));
      emitWs('chat.sub_agent_message', {
        type: 'chat.sub_agent_message', project_id: 'p1', session_id: 's1',
        content: 'Found it.', source: 'claude-code', timestamp: new Date().toISOString(),
      });
    });

    expect(capsules()[0].getAttribute('data-capsule-status')).toBe('completed');
    expect(container.textContent).toContain('Found it.');
  });

  it('drops worker events for fanout workers and legacy agent_output echoes', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      emitWs('agent.activity', workerTool({ source: 'worker:f1-0', tool_call_id: 'x' }));
      emitWs('agent.activity', {
        type: 'agent.activity', project_id: 'p1', session_id: 's1', id: 'legacy',
        category: 'agent_output', description: 'some text', tool_name: '',
        source: 'claude-code', timestamp: new Date().toISOString(),
      });
      emitWs('chat.stream_delta', {
        type: 'chat.stream_delta', project_id: 'p1', session_id: 's1', text: '',
        reasoning_content: 'fanout thought', source: 'worker:f1-0', is_final: false, worker: true,
      });
      await new Promise((r) => setTimeout(r, 40));
    });

    expect(capsules()).toHaveLength(0);
    expect(container.textContent).not.toContain('fanout thought');
  });

  it('a reload mid-run shows the in-flight capsule, and live events extend it', async () => {
    chatInitialResponse = {
      data: [
        {
          role: 'assistant', content: '', source: 'sub_agent', timestamp: '2026-09-27T00:00:00Z',
          sub_agent_handle: 'codex', sub_agent_in_flight: true, sub_agent_duration: 0,
          sub_agent_tool_rows: [{
            name: 'commandExecution', timestamp: '2026-09-27T00:00:00Z', duration_seconds: 0,
            tool_call_id: 'c1', arguments: { command: 'ls' },
          }],
        },
      ],
      total: 1,
    };
    await renderChat({ sessionId: 's1' });
    await flushEffects();

    expect(capsules()).toHaveLength(1);
    expect(capsules()[0].getAttribute('data-capsule-status')).toBe('running');

    await act(async () => {
      emitWs('agent.activity', workerTool({
        source: 'codex', tool_name: 'commandExecution', worker_event: 'tool_result',
        tool_call_id: 'c1', result_preview: 'a.txt',
      }));
      emitWs('agent.activity', workerTool({
        source: 'codex', tool_name: 'commandExecution', tool_call_id: 'c2',
        arguments: { command: 'cat a.txt' },
      }));
    });

    expect(capsules()).toHaveLength(1);
    const rows = container.querySelectorAll('[data-testid="tool-call-row"]');
    expect(rows).toHaveLength(2);
    expect(rows[1].textContent).toContain('cat a.txt');
  });
});

describe('Spec 100: a live update re-renders only the row it changed', () => {
  it('appending a worker row or a bubble does not re-render the earlier messages', async () => {
    chatMessageRenders.clear();
    const history = ['alpha-unique', 'beta-unique', 'gamma-unique'].map((content, i) => ({
      role: 'assistant', content, source: 'management', timestamp: `2026-09-27T00:00:0${i}Z`,
    }));
    chatInitialResponse = { data: history, total: history.length };
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    expect(container.textContent).toContain('gamma-unique');
    const before = new Map(chatMessageRenders);

    await act(async () => {
      emitWs('agent.activity', workerTool({ tool_call_id: 'tu1', arguments: { file_path: 'a' } }));
    });
    await act(async () => {
      emitWs('agent.activity', workerTool({ tool_call_id: 'tu2', arguments: { file_path: 'b' } }));
    });
    await act(async () => {
      emitWs('chat.sub_agent_message', {
        type: 'chat.sub_agent_message', project_id: 'p1', session_id: 's1',
        content: 'delta-unique', source: 'claude-code', timestamp: new Date().toISOString(),
      });
    });

    for (const content of ['alpha-unique', 'beta-unique', 'gamma-unique']) {
      expect(chatMessageRenders.get(content)).toBe(before.get(content));
    }
    expect(chatMessageRenders.get('delta-unique')).toBeGreaterThan(0);
  });
});

describe('The history cache keeps the recent sessions only', () => {
  const open = async (sid: string) => {
    await renderChat({ sessionId: sid });
    await flushEffects();
  };
  /** Opens `sid` with its fetch held: true when its chat shows at once. */
  const paintsAtOnce = async (sid: string) => {
    let release!: () => void;
    chatResponseGate = new Promise<void>((r) => { release = r; });
    await renderChat({ sessionId: sid });
    const shown = (container.textContent ?? '').includes(`text-of-${sid}.`);
    release();
    chatResponseGate = null;
    await flushEffects();
    expect(container.textContent).toContain(`text-of-${sid}.`);
    return shown;
  };

  it('a recent session shows at once; one 20 sessions back loads as a first visit', async () => {
    chatResponder = (path: string) => {
      const sid = /session_id=([^&]+)/.exec(path)![1];
      return { data: [{ role: 'user', content: `text-of-${sid}.`, source: 'user', timestamp: TS }], total: 1 };
    };
    for (let i = 0; i <= 20; i++) await open(`c${i}`);
    expect(await paintsAtOnce('c1')).toBe(true);
    expect(await paintsAtOnce('c0')).toBe(false);
  });
});

// ─── Spec 105 P2: the composer auto-resize must not force two layouts per key ──

describe('Spec 105: composer auto-resize writes the height only when it changes', () => {
  /** Mock the textarea's content height and record every `style.height` write. */
  function instrumentComposer(initialScrollHeight: number) {
    const ta = container.querySelector('textarea') as HTMLTextAreaElement;
    const state = { scrollHeight: initialScrollHeight, height: ta.style.height, writes: [] as string[] };
    Object.defineProperty(ta, 'scrollHeight', { configurable: true, get: () => state.scrollHeight });
    Object.defineProperty(ta.style, 'height', {
      configurable: true,
      get: () => state.height,
      set: (v: string) => { state.writes.push(v); state.height = v; },
    });
    return state;
  }

  async function type(text: string) {
    await act(async () => { typeInComposer(text); });
  }

  it('a growing single-line keystroke never resets to auto, and an unchanged height writes nothing', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    const s = instrumentComposer(24);

    await type('h');
    expect(s.writes).toEqual(['24px']);
    s.writes.length = 0;

    await type('he');
    await type('hel');
    expect(s.writes).toEqual([]); // same line count → zero layout work
  });

  it('growth onto a new line is picked up from scrollHeight without the auto reset', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    const s = instrumentComposer(24);
    await type('h');
    s.writes.length = 0;

    s.scrollHeight = 44; // the text now wraps to two lines
    await type('he');
    expect(s.writes).toEqual(['44px']);
  });

  it('shorter text collapses to auto first so the textarea can shrink back', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    const s = instrumentComposer(44);
    await type('hello world');
    s.writes.length = 0;

    s.scrollHeight = 24;
    await type('hello worl'); // one char deleted
    expect(s.writes).toEqual(['auto', '24px']);
  });

  it('removing a newline resets even when the text got longer (paste over a multi-line draft)', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    const s = instrumentComposer(44);
    await type('ab\nc');
    s.writes.length = 0;

    s.scrollHeight = 24;
    await type('abcde');
    expect(s.writes).toEqual(['auto', '24px']);
  });

  it('the height is capped at 160px and a longer draft past the cap writes nothing more', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    const s = instrumentComposer(500);
    await type('x');
    expect(s.writes).toEqual(['160px']);
    s.writes.length = 0;
    s.scrollHeight = 520;
    await type('xy');
    expect(s.writes).toEqual([]);
  });
});

// Spec 117 D5: the approval card renders kind `unsandboxed_run` with the
// command, the detected reason and the three answers, each posting its
// response_payload through the existing approve route.
describe('ChatView: unsandboxed_run approval card (spec 117)', () => {
  it('renders the command and three answers, and "Allow once" approves with once', async () => {
    runStatusHolder = 's1';
    approveToolCallCalls.length = 0;
    await renderChat({ agentStatus: 'pending_approval', sessionId: 's1' });
    await flushEffects();

    await act(async () => {
      emitWs('approval.request', {
        type: 'approval.request', project_id: 'p1', session_id: 's1',
        what: 'Run outside the sandbox', tool_name: 'shell', tool_call_id: 'tc-unsb',
        tool_args: { command: 'git push origin main' }, recent_activity: [],
        kind: 'unsandboxed_run', command: 'git push origin main',
        reason: 'Seatbelt denied file-read-data ~/.ssh/config',
      });
    });

    const text = container.textContent ?? '';
    expect(text).toContain('git push origin main');
    expect(text).toContain('Seatbelt denied file-read-data ~/.ssh/config');
    const buttons = Array.from(container.querySelectorAll('button')).map((b) => b.textContent);
    expect(buttons).toContain('Allow once');
    expect(buttons).toContain('Always allow git in this project');
    expect(buttons).toContain('Turn off Safe mode for this project');
    expect(buttons).toContain('Deny');

    const once = Array.from(container.querySelectorAll('button')).find((b) => b.textContent === 'Allow once')!;
    await act(async () => { once.click(); });
    expect(approveToolCallCalls).toEqual([['p1', 'tc-unsb', undefined, undefined, 's1', 'once']]);
    // A resolved live approval leaves the list (the history row, when the
    // session JSONL carries it, is what shows "Approved" later).
    expect(container.textContent ?? '').not.toContain('Allow once');
  });
});

// Windows bench 2026-10-19: an `unsandboxed_run` approval raised while the
// user had Project Settings open (ChatView unmounted, the WS event missed)
// showed no card on returning to the chat until a full reload. Every remount
// and every viewed-session change must rehydrate from GET /pending-approval.
describe('ChatView: pending approval rehydrates on remount / session change', () => {
  const UNSANDBOXED = {
    pending: true,
    what: 'Run outside the sandbox',
    tool_name: 'shell',
    tool_call_id: 'tc-unsb-remount',
    tool_args: { command: 'git push origin main' },
    recent_activity: [],
    kind: 'unsandboxed_run',
    command: 'git push origin main',
    reason: 'Sandbox denied network access',
  };

  // The backend scopes the lookup: only a request for s1 sees the approval.
  function pendingOnlyForS1(path: string) {
    return path.includes('session_id=s1') ? UNSANDBOXED : { pending: false };
  }

  function remountFresh() {
    return act(async () => {
      root.unmount();
      container.remove();
      container = document.createElement('div');
      document.body.appendChild(container);
      root = createRoot(container);
    });
  }

  function hasCard() {
    return Array.from(container.querySelectorAll('button')).some(
      (b) => b.textContent === 'Allow once',
    );
  }

  it('shows the card after a settings round-trip (unmount → remount)', async () => {
    // 1. Chat open, nothing pending; history is cached.
    chatInitialResponse = {
      data: [{ role: 'user', content: 'hello', source: 'user', timestamp: '2026-10-19T01:00:00Z' }],
      total: 1,
    };
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    expect(hasCard()).toBe(false);

    // 2. Settings opens (ChatView unmounts); the approval is raised meanwhile.
    await remountFresh();
    pendingApprovalResponder = pendingOnlyForS1;

    // 3. Back to chat: header already says pending_approval.
    await renderChat({ agentStatus: 'pending_approval', sessionId: 's1' });
    await flushEffects();
    await flushEffects();
    expect(hasCard()).toBe(true);
    expect(container.textContent ?? '').toContain('git push origin main');
  });

  it('shows the card when the viewed session resolves after mount', async () => {
    pendingApprovalResponder = pendingOnlyForS1;
    // ChatTab can mount ChatView before route.sessionId resolves.
    await renderChat({ agentStatus: 'pending_approval', sessionId: undefined });
    await flushEffects();
    expect(hasCard()).toBe(false);

    await renderChat({ agentStatus: 'pending_approval', sessionId: 's1' });
    await flushEffects();
    await flushEffects();
    expect(hasCard()).toBe(true);
  });

  it('a chat with no session yet never asks, so it cannot show another chat\'s card', async () => {
    // An older daemon answers a session-less request with any chat's approval.
    pendingApprovalResponder = () => UNSANDBOXED;
    await renderChat({ agentStatus: 'pending_approval', sessionId: undefined });
    await flushEffects();
    await flushEffects();
    expect(apiCalls.filter((p) => p.includes('/pending-approval'))).toEqual([]);
    expect(hasCard()).toBe(false);
  });

  it('drops an answer that names another session, keeps the viewed one\'s', async () => {
    pendingApprovalResponder = () => ({ ...UNSANDBOXED, session_id: 's2' });
    await renderChat({ agentStatus: 'pending_approval', sessionId: 's1' });
    await flushEffects();
    await flushEffects();
    expect(hasCard()).toBe(false);

    await renderChat({ agentStatus: 'pending_approval', sessionId: 's2' });
    await flushEffects();
    await flushEffects();
    expect(hasCard()).toBe(true);
  });

  it('threads the daemon executable from the REST payload into the card', async () => {
    pendingApprovalResponder = (path) =>
      path.includes('session_id=s1')
        ? { ...UNSANDBOXED, command: 'cmd /c curl.exe x', executable: 'curl.exe' }
        : { pending: false };
    await renderChat({ agentStatus: 'pending_approval', sessionId: 's1' });
    await flushEffects();
    await flushEffects();
    const labels = Array.from(container.querySelectorAll('button')).map((b) => b.textContent);
    expect(labels).toContain('Always allow curl.exe in this project');
    expect(labels).not.toContain('Always allow cmd in this project');
  });

  it('threads executable "" from the WS event: no "Always allow"', async () => {
    await renderChat({ agentStatus: 'pending_approval', sessionId: 's1' });
    await flushEffects();
    await act(async () => {
      emitWs('approval.request', {
        type: 'approval.request', project_id: 'p1', session_id: 's1',
        what: 'Run outside the sandbox', tool_name: 'shell', tool_call_id: 'tc-chain',
        tool_args: { command: 'git pull && npm i' }, recent_activity: [],
        kind: 'unsandboxed_run', command: 'git pull && npm i', executable: '',
        reason: 'Sandbox denied network access',
      });
    });
    expect(hasCard()).toBe(true);
    const labels = Array.from(container.querySelectorAll('button')).map((b) => b.textContent ?? '');
    expect(labels.some((l) => l.startsWith('Always allow'))).toBe(false);
  });

  it('shows the card when switching to the session that is paused on it', async () => {
    pendingApprovalResponder = pendingOnlyForS1;
    await renderChat({ agentStatus: 'pending_approval', sessionId: 's2' });
    await flushEffects();
    expect(hasCard()).toBe(false);

    await renderChat({ agentStatus: 'pending_approval', sessionId: 's1' });
    await flushEffects();
    await flushEffects();
    expect(hasCard()).toBe(true);
  });
});

// Windows bench 2026-10-19: a failed pinned send showed only the generic
// "Failed to send message" until a reload rendered the persisted
// `sub_agent_dispatch_failed` row. The row must reach the open chat live:
// via the daemon's `sub_agent.failed` broadcast, and (fallback for a missed
// event) via a refetch when the pinned inject itself rejects.
describe('ChatView: pinned dispatch failure row appears without a reload', () => {
  const FAILURE_ROW = {
    role: 'system',
    source: 'daemon',
    content: '[Sub-agent] claude-code could not start: Error: too old',
    timestamp: '2026-10-19T02:00:01Z',
    _meta: {
      event: 'sub_agent_dispatch_failed',
      handle: 'claude-code',
      dispatch_id: 's1:abcd1234',
      suppress_wake: true,
    },
  };
  const USER_ROW = {
    role: 'user', content: 'hi worker', target: 'claude-code', source: 'user',
    timestamp: '2026-10-19T02:00:00Z',
  };

  function chatFetchCount() {
    return apiWithTotalCalls.filter((p) => p.includes('/chat?limit=')).length;
  }

  it('refetches the viewed session on a sub_agent.failed broadcast', async () => {
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    const before = chatFetchCount();
    expect(container.textContent ?? '').not.toContain('claude-code');

    chatInitialResponse = { data: [USER_ROW, FAILURE_ROW], total: 2 };
    await act(async () => {
      emitWs('sub_agent.failed', {
        type: 'sub_agent.failed', project_id: 'p1', session_id: 's1',
        handle: 'claude-code', reason: 'Error: too old',
      });
    });
    await flushEffects();

    expect(chatFetchCount()).toBe(before + 1);
    // The persisted failure row renders as a [Sub-agent] marker row.
    expect(container.textContent ?? '').toContain('claude-code');
  });

  it('refetches the chat when the pinned inject rejects (missed broadcast)', async () => {
    injectMessageMock = async () => {
      throw new Error('Failed to dispatch to claude-code: Error: too old');
    };
    await renderChat({
      agentStatus: 'idle',
      sessionId: 's1',
      agents: [{ slug: 'claude-code', name: 'Claude Code' }],
    });
    await flushEffects();

    const pinToggle = container.querySelector(
      '[data-testid="pin-target-select"] > button',
    ) as HTMLButtonElement;
    await act(async () => { pinToggle.click(); });
    const option = Array.from(container.querySelectorAll('[role="option"]'))
      .find((el) => el.textContent?.includes('Claude Code')) as HTMLButtonElement;
    await act(async () => { option.click(); });
    await flushEffects();

    const before = chatFetchCount();
    chatInitialResponse = { data: [USER_ROW, FAILURE_ROW], total: 2 };
    await act(async () => { typeInComposer('hi worker'); });
    const send = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    await act(async () => { send.click(); });
    await flushEffects();

    expect(injectCalls.length).toBe(1);
    expect(injectCalls[0][2]).toBe('claude-code');
    // Generic composer error stays (404 contract unchanged) …
    expect(container.textContent ?? '').toContain('Failed to send message');
    // … and the canonical history is refetched so the failure row lands.
    expect(chatFetchCount()).toBeGreaterThan(before);
  });
});


// --------------------------------------------------------------------------
// Keyless onboarding + per-project sticky pin (contract §3/§4/§5)
// --------------------------------------------------------------------------
describe('Keyless: the composer pin falls back to the project pin', () => {
  const CODEX = [{ slug: 'codex', name: 'Codex' }, { slug: 'claude-code', name: 'Claude Code' }];
  const keyless: Project = {
    ...project,
    manager_ready: false,
    default_pinned_target: null,
    effective_pinned_target: 'codex',
  };
  const pinTrigger = () =>
    container.querySelector('[data-testid="pin-target-select"] > button') as HTMLButtonElement;
  const pinnedHandle = () =>
    pinTrigger().querySelector('[data-testid="pin-mark"]')?.getAttribute('data-agent-handle') ?? null;
  const placeholder = () =>
    (container.querySelector('textarea') as HTMLTextAreaElement).placeholder;
  async function send(text: string) {
    await act(async () => { typeInComposer(text); });
    const btn = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    await act(async () => { btn.click(); });
    await flushEffects();
  }

  it('a minted session with no record shows and sends to effective_pinned_target', async () => {
    await renderChat({ sessionId: 's_new', agents: CODEX, project: keyless });
    await flushEffects();
    expect(pinnedHandle()).toBe('codex');
    expect(pinTrigger().disabled).toBe(false);
    // The product name, never the slug.
    // No catalog here (Codex lists no commands), so no "/" half (2026-11-29).
    expect(placeholder()).toBe('Message Codex');

    await send('hello');
    expect(injectCalls).toHaveLength(1);
    // injectMessage(projectId, content, target, nonce, attachments, sessionId, pinned)
    expect(injectCalls[0][2]).toBe('codex');
    expect(injectCalls[0][5]).toBe('s_new');
    expect(injectCalls[0][6]).toBe(true);
  });

  it('a session record wins over the project pin, an explicit null included', async () => {
    sessionsListResponse = [
      { session_id: 's_old', session_uuid: 'u_old', status: 'idle', last_terminal_event: null, pinned_target: null },
      { session_id: 's_cc', session_uuid: 'u_cc', status: 'idle', last_terminal_event: null, pinned_target: 'claude-code' },
    ];
    await renderChat({ sessionId: 's_old', agents: CODEX, project: { ...project, effective_pinned_target: 'codex' } });
    await flushEffects();
    expect(pinnedHandle()).toBeNull();

    await renderChat({ sessionId: 's_cc', agents: CODEX, project: { ...project, effective_pinned_target: 'codex' } });
    await flushEffects();
    expect(pinnedHandle()).toBe('claude-code');
  });

  it('with no session minted yet the pin is enabled when the project has one, and the first send goes to it', async () => {
    await renderChat({ sessionId: undefined, agents: CODEX, project: keyless });
    await flushEffects();
    expect(pinTrigger().disabled).toBe(false);
    expect(pinnedHandle()).toBe('codex');

    await send('first message');
    expect(injectCalls).toHaveLength(1);
    expect(injectCalls[0][2]).toBe('codex');
    expect(injectCalls[0][5]).toBeUndefined();
    expect(injectCalls[0][6]).toBe(true);
  });

  // 2026-11-12: a brand-new project (key present, no session yet) used to
  // hold the switcher disabled until 新建会话 — the first message could not
  // go to a worker.
  const keyed: Project = { ...project, manager_ready: true, default_pinned_target: null, effective_pinned_target: null };

  it('with no session and no project pin (a key exists) the pin is enabled', async () => {
    await renderChat({ sessionId: undefined, agents: CODEX, project: keyed });
    await flushEffects();
    expect(pinTrigger().disabled).toBe(false);
    expect(pinnedHandle()).toBeNull();
  });

  it('with a key and no session, picking a worker then sending starts the session on that worker', async () => {
    await renderChat({ sessionId: undefined, agents: CODEX, project: keyed });
    await flushEffects();
    await act(async () => { pinTrigger().click(); });
    const option = Array.from(container.querySelectorAll('[role="option"]'))
      .find((el) => el.textContent?.includes('Codex')) as HTMLButtonElement;
    await act(async () => { option.click(); });
    await flushEffects();
    expect(pinnedHandle()).toBe('codex');
    expect(projectPutCalls).toEqual([
      { path: '/api/v2/projects/p1', body: { default_pinned_target: 'codex' } },
    ]);

    await send('first message');
    expect(injectCalls).toHaveLength(1);
    expect(injectCalls[0][2]).toBe('codex');
    expect(injectCalls[0][5]).toBeUndefined();
    expect(injectCalls[0][6]).toBe(true);
  });

  it('with a key and no session, picking Orbital again sends to Orbital', async () => {
    await renderChat({ sessionId: undefined, agents: CODEX, project: keyed });
    await flushEffects();
    for (const name of ['Codex', 'Orbital']) {
      await act(async () => { pinTrigger().click(); });
      const option = Array.from(container.querySelectorAll('[role="option"]'))
        .find((el) => el.textContent?.includes(name)) as HTMLButtonElement;
      await act(async () => { option.click(); });
      await flushEffects();
    }
    expect(pinnedHandle()).toBeNull();
    expect(projectPutCalls.map((c) => c.body)).toEqual([
      { default_pinned_target: 'codex' },
      { default_pinned_target: null },
    ]);

    await send('first message');
    expect(injectCalls).toHaveLength(1);
    expect(injectCalls[0][2]).toBeUndefined();
    expect(injectCalls[0][5]).toBeUndefined();
    expect(injectCalls[0][6]).toBe(false);
  });

  it('picking a worker before any session exists writes the project sticky pin', async () => {
    const onRefreshProject = vi.fn();
    await renderChat({ sessionId: undefined, agents: CODEX, project: keyless, onRefreshProject });
    await flushEffects();
    await act(async () => { pinTrigger().click(); });
    const option = Array.from(container.querySelectorAll('[role="option"]'))
      .find((el) => el.textContent?.includes('Claude Code')) as HTMLButtonElement;
    await act(async () => { option.click(); });
    await flushEffects();
    expect(pinnedHandle()).toBe('claude-code');
    expect(projectPutCalls).toEqual([
      { path: '/api/v2/projects/p1', body: { default_pinned_target: 'claude-code' } },
    ]);
    expect(onRefreshProject).toHaveBeenCalledWith('p1');
    expect(sessionsPatchCalls).toHaveLength(0);
  });

  it('marks a chat with messages open (the tour reads it as its left-off answer); an empty chat is not', async () => {
    await renderChat({ sessionId: 's1', agents: CODEX, project: keyed });
    await flushEffects();
    expect(container.querySelector('[data-chat-state="open"]')).toBeNull();

    chatInitialResponse = {
      data: [{ role: 'user', content: 'hello', source: 'user', timestamp: '2026-11-12T02:00:00Z' }],
      total: 1,
    };
    await renderChat({ sessionId: 's2', agents: CODEX, project: keyed });
    await flushEffects();
    expect(container.querySelector('[data-chat-state="open"]')).not.toBeNull();
  });

  it('a pin change on a session re-reads the project row (its sticky pin moved)', async () => {
    const onRefreshProject = vi.fn();
    await renderChat({ sessionId: 's1', agents: CODEX, project: keyless, onRefreshProject });
    await flushEffects();
    await act(async () => { pinTrigger().click(); });
    const option = Array.from(container.querySelectorAll('[role="option"]'))
      .find((el) => el.textContent?.includes('Claude Code')) as HTMLButtonElement;
    await act(async () => { option.click(); });
    await flushEffects();
    expect(sessionsPatchCalls).toHaveLength(1);
    expect(onRefreshProject).toHaveBeenCalledWith('p1');
  });

  it('keyless: the Orbital row says an API key is required and opens settings instead of unpinning', async () => {
    const opened: CustomEvent[] = [];
    const listener = (e: Event) => opened.push(e as CustomEvent);
    window.addEventListener('open-global-settings', listener);
    try {
      await renderChat({ sessionId: 's_new', agents: CODEX, project: keyless });
      await flushEffects();
      await act(async () => { pinTrigger().click(); });
      expect(container.querySelector('[data-testid="pin-orbital-key-required"]')?.textContent)
        .toBe('API key required');
      const orbital = Array.from(container.querySelectorAll('[role="option"]'))
        .find((el) => el.textContent?.includes('Orbital')) as HTMLButtonElement;
      await act(async () => { orbital.click(); });
      await flushEffects();
      expect(opened.map((e) => e.detail)).toEqual([{ section: 'llm' }]);
      expect(pinnedHandle()).toBe('codex');
      expect(sessionsPatchCalls).toHaveLength(0);
    } finally {
      window.removeEventListener('open-global-settings', listener);
    }
  });

  it('a worker unchecked for this project (disabled_sub_agents) is not in the pin menu', async () => {
    await renderChat({ sessionId: 's_new', agents: CODEX, project: { ...keyless, disabled_sub_agents: ['claude-code'] } });
    await flushEffects();
    await act(async () => { pinTrigger().click(); });
    const labels = Array.from(container.querySelectorAll('[role="option"]')).map((el) => el.textContent ?? '');
    expect(labels.some((l) => l.includes('Codex'))).toBe(true);
    expect(labels.some((l) => l.includes('Claude Code'))).toBe(false);
  });

  it('keyless + pinned + empty chat: no line of text under the composer', async () => {
    await renderChat({ sessionId: 's_new', agents: CODEX, project: keyless });
    await flushEffects();
    expect(container.querySelector('[data-testid="chat-keyless-hint"]')).toBeNull();
    expect(container.textContent ?? '').not.toContain('Add an API key and Orbital will help');
  });

  it('an older daemon (no new fields) behaves exactly as before', async () => {
    await renderChat({ sessionId: 's_new', agents: CODEX, project });
    await flushEffects();
    expect(pinnedHandle()).toBeNull();
    await act(async () => { pinTrigger().click(); });
    expect(container.querySelector('[data-testid="pin-orbital-key-required"]')).toBeNull();
    await renderChat({ sessionId: undefined, agents: CODEX, project });
    await flushEffects();
    // No session yet: the local pin steers the first send whatever the
    // daemon makes of the sticky-pin write.
    expect(pinTrigger().disabled).toBe(false);
  });
});

describe('Keyless: the import scan on the pinned worker', () => {
  const keylessImported: Project = {
    ...project,
    is_empty_workspace: false,
    manager_ready: false,
    effective_pinned_target: 'codex',
  };

  it('the worker_onboarding row renders as a daemon divider, never a user bubble', async () => {
    chatInitialResponse = {
      data: [
        {
          role: 'system', source: 'daemon', content: '[Onboarding] codex is setting up this project',
          timestamp: '2026-10-21T10:00:00Z',
          _meta: { event: 'worker_onboarding', handle: 'codex', mode: 'interview', suppress_wake: true },
        },
      ],
      total: 1,
    };
    await renderChat({ sessionId: 's_int', agents: [{ slug: 'codex', name: 'Codex' }], project: keylessImported });
    await flushEffects();
    const row = container.querySelector('[data-testid="chat-daemon-row"]');
    expect(row?.textContent).toBe('Codex is setting up this project');
    expect(container.querySelector('[data-variant="user"]')).toBeNull();
  });
});

describe('Spec 180: a moved session', () => {
  it('shows one quiet divider 「从 A 移到 B」 from the stored names, Quick Tasks by its own name, never the model note', async () => {
    chatInitialResponse = {
      data: [
        { role: 'user', source: 'user', content: 'Draft the budget', timestamp: '2026-11-14T08:00:00Z' },
        {
          role: 'system', source: 'daemon', timestamp: '2026-11-14T08:05:00Z',
          content: 'The user moved this conversation from the project "Quick Tasks" (folder: /a) to the project "Finance" (folder: /b).',
          _meta: {
            event: 'session_moved',
            from: { project_id: 'qt', name: 'Quick Tasks', workspace: '/a', is_scratch: true },
            to: { project_id: project.project_id, name: 'old name' },
          },
        },
      ],
      total: 2,
    };
    await renderChat({ sessionId: 's_moved' });
    await flushEffects();
    const row = container.querySelector('[data-testid="chat-session-moved"]');
    expect(row).not.toBeNull();
    // This project's live name, not the stored one.
    expect(row?.textContent).toBe(`Moved from No project to ${project.name}`);
    expect(row?.querySelectorAll('b')).toHaveLength(2);
    expect(container.textContent).not.toContain('The user moved this conversation');
  });
});

describe('Session import: opening an imported row', () => {
  it('shows a short importing line while the first /chat materializes it', async () => {
    let release!: () => void;
    chatResponseGate = new Promise<void>((r) => { release = r; });
    sessionsListResponse = [{
      session_id: 'imp_codex_0123456789abcdef', session_uuid: 'imp_codex_0123456789abcdef',
      status: 'idle', origin: 'imported', name: 'Fix the login bug', pinned_target: 'codex',
      imported: { agent: 'codex', native_id: '0123456789abcdef0000', materialized: false, size_bytes: 2048 },
      last_activity_at: '2026-10-20T09:00:00Z', last_user_at: null, last_reply_at: null,
      last_terminal_event: null,
    }];
    await renderChat({ sessionId: 'imp_codex_0123456789abcdef', agents: [{ slug: 'codex', name: 'Codex' }] });
    await flushEffects();
    expect(container.querySelector('[data-testid="chat-importing"]')?.textContent)
      .toBe('Importing…');
    await act(async () => { release(); });
    await flushEffects();
    expect(container.querySelector('[data-testid="chat-importing"]')).toBeNull();
  });
});

// Spec 131 A: the end-of-run memory record turn (spec 112 A6) appends rows
// tagged `_kind: "memory_record"` behind the real reply, silently (the
// backend streams nothing for them). When the run goes idle, the catch-up
// fetch lands on that closing text and used to insert it as a second reply
// that only a reload made disappear. Items after the catch-up must equal
// items before it whenever the recovered row is tagged.
describe('ChatView: the idle catch-up ignores memory record rows (spec 131 A)', () => {
  const USER = {
    role: 'user',
    content: 'what is it',
    source: 'user',
    timestamp: '2026-10-22T08:30:00.000Z',
    session_id: 's1',
  };
  const REPLY = {
    role: 'assistant',
    content: 'THE-REAL-REPLY',
    source: 'management',
    timestamp: '2026-10-22T08:31:48.000Z',
    session_id: 's1',
  };
  const RECORD_TEXT = 'THE-REAL-REPLY restated, memory updated';

  // One agent avatar per agent bubble (the copy button renders nothing in
  // jsdom, where the clipboard API is unavailable).
  function bubbles() {
    return container.querySelectorAll('[data-testid="message-avatar"][data-variant="agent"]').length;
  }

  // Drive a full turn on the viewed session: idle → running (latches the
  // catch-up) → idle (fires it), then wait out the REST fallback delay.
  async function settleTurn() {
    runStatusHolder = 's1';
    chatInitialResponse = { data: [USER, REPLY], total: 2 };
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    await act(async () => {
      await new Promise((r) => setTimeout(r, 700));
    });
  }

  it('control: an untagged assistant row the view lacks is recovered as a bubble', async () => {
    chatLatestResponse = [{ ...REPLY, content: 'A-RECOVERED-CLOSING-TEXT', timestamp: '2026-10-22T08:32:10.000Z' }];
    await settleTurn();
    expect(container.textContent ?? '').toContain('A-RECOVERED-CLOSING-TEXT');
    expect(bubbles()).toBe(2);
  });

  it('a memory_record closing text is not inserted as a second reply', async () => {
    chatLatestResponse = [{ ...REPLY, content: RECORD_TEXT, _kind: 'memory_record', timestamp: '2026-10-22T08:32:10.000Z' }];
    await settleTurn();
    expect(container.textContent ?? '').toContain('THE-REAL-REPLY');
    expect(container.textContent ?? '').not.toContain(RECORD_TEXT);
    expect(bubbles()).toBe(1);
  });

  it('a memory_record row with reasoning_content spawns no stray thinking capsule', async () => {
    chatLatestResponse = [{
      ...REPLY,
      content: RECORD_TEXT,
      reasoning_content: 'pondering what to record',
      _kind: 'memory_record',
      timestamp: '2026-10-22T08:32:10.000Z',
    }];
    await settleTurn();
    expect(container.textContent ?? '').not.toContain('thinking');
    expect(bubbles()).toBe(1);
  });

  it('control: an untagged row with reasoning_content still yields a thinking capsule', async () => {
    chatLatestResponse = [{
      ...REPLY,
      content: 'A-RECOVERED-CLOSING-TEXT',
      reasoning_content: 'pondering the answer',
      timestamp: '2026-10-22T08:32:10.000Z',
    }];
    await settleTurn();
    expect(container.textContent ?? '').toContain('thinking');
  });

  it('recovers the real reply from behind the record turn when the window holds both', async () => {
    // The optional belt from spec 131 A4: the catch-up asks for a few rows
    // and takes the last UNTAGGED one, so a stream lost mid-turn is still
    // repaired even though the record turn has already appended behind it.
    chatInitialResponse = { data: [USER], total: 1 };
    chatLatestResponse = [
      { ...REPLY, content: 'A-RECOVERED-CLOSING-TEXT' },
      { role: 'system', content: '[MEMORY] This run is ending', source: 'daemon', _kind: 'memory_record', timestamp: '2026-10-22T08:31:49.000Z', session_id: 's1' },
      { ...REPLY, content: RECORD_TEXT, _kind: 'memory_record', timestamp: '2026-10-22T08:32:10.000Z' },
    ];
    runStatusHolder = 's1';
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    await act(async () => {
      await new Promise((r) => setTimeout(r, 700));
    });
    expect(container.textContent ?? '').toContain('A-RECOVERED-CLOSING-TEXT');
    expect(container.textContent ?? '').not.toContain(RECORD_TEXT);
    expect(bubbles()).toBe(1);
  });
});


// ---------------------------------------------------------------------------
// Spec 132 — type `/` in the composer to pick an installed skill.
// ---------------------------------------------------------------------------

describe('ChatView: the / skill picker (spec 132)', () => {
  const TASK = {
    key: 'task planning',
    name: 'Task Planning',
    description: 'Match planning effort to task complexity.',
    source: 'project',
    path: '/ws/orbital/skills/task-planning/SKILL.md',
    dir_name: 'task-planning',
  };
  const MSG = {
    key: 'wecomcli-msg',
    name: 'wecomcli-msg',
    description: '企业微信消息技能',
    source: 'agents',
    path: '/home/.agents/skills/wecomcli-msg/SKILL.md',
    dir_name: 'wecomcli-msg',
  };
  const DOC = { ...MSG, key: 'wecomcli-doc', name: 'wecomcli-doc', dir_name: 'wecomcli-doc', path: '/home/.agents/skills/wecomcli-doc/SKILL.md' };

  const menu = () => container.querySelector('[data-testid="skill-menu"]');
  const optionNames = () =>
    Array.from(container.querySelectorAll('[data-testid="skill-option"]')).map(
      (el) => el.getAttribute('data-skill-name'),
    );
  const composerChip = () => container.querySelector('[data-testid="composer-skill-chip"]');
  const textarea = () => container.querySelector('textarea') as HTMLTextAreaElement;

  async function type(text: string) {
    await act(async () => { typeInComposer(text); });
    await flushEffects();
  }
  async function press(key: string): Promise<boolean> {
    const ev = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true });
    await act(async () => { textarea().dispatchEvent(ev); });
    await flushEffects();
    return ev.defaultPrevented;
  }

  beforeEach(() => {
    skillCatalogResponse = [TASK, MSG, DOC];
  });

  it('a message starting with a path sends with Enter (the old Enter-swallow bug)', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await type('/Users/me/a.txt hi');
    expect(menu()).toBeNull();
    await press('Enter');
    expect(injectCalls).toHaveLength(1);
    expect(injectCalls[0][1]).toBe('/Users/me/a.txt hi');
  });

  it('an unmatched /word sends with Enter and Tab is not swallowed', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await type('/zzz');
    expect(menu()).toBeNull();
    expect(await press('Tab')).toBe(false);
    await press('Enter');
    expect(injectCalls).toHaveLength(1);
    expect(injectCalls[0][1]).toBe('/zzz');
  });

  it('/tas lists Task Planning; Enter adds a chip, clears the text, sends nothing', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await type('/tas');
    expect(optionNames()).toEqual(['Task Planning']);
    await press('Enter');
    expect(injectCalls).toHaveLength(0);
    expect(textarea().value).toBe('');
    expect(menu()).toBeNull();
    expect(composerChip()?.textContent).toContain('Task Planning');

    await type('plan my week');
    await press('Enter');
    expect(injectCalls).toHaveLength(1);
    expect(injectCalls[0][1]).toBe('plan my week');
    // injectMessage(projectId, content, target, nonce, attachments, sessionId, pinned, skill)
    expect(injectCalls[0][7]).toEqual({ key: TASK.key, path: TASK.path });
    expect(composerChip()).toBeNull();
    // The optimistic bubble shows the chip, not the block.
    const bubble = container.querySelector('[data-testid="user-message"]');
    expect(bubble?.querySelector('[data-testid="message-skill-chip"]')?.textContent).toContain('Task Planning');
    expect(bubble?.textContent).not.toContain('use_skill');
  });

  it('Enter with only a chip sends the skill alone', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await type('/tas');
    await press('Enter');
    await press('Enter');
    expect(injectCalls).toHaveLength(1);
    expect(injectCalls[0][1]).toBe('');
    expect(injectCalls[0][7]).toEqual({ key: TASK.key, path: TASK.path });
  });

  it('segment prefix: /wec lists both wecomcli-*, /msg finds wecomcli-msg', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await type('/wec');
    expect(optionNames()).toEqual(['wecomcli-doc', 'wecomcli-msg']);
    await type('/msg');
    expect(optionNames()).toEqual(['wecomcli-msg']);
  });

  it('arrow keys pick the second row; a second pick replaces the first chip', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await type('/wec');
    await press('ArrowDown');
    await press('Tab');
    expect(composerChip()?.textContent).toContain('wecomcli-msg');
    await type('/tas');
    await press('Enter');
    const chips = container.querySelectorAll('[data-testid="composer-skill-chip"]');
    expect(chips).toHaveLength(1);
    expect(chips[0].textContent).toContain('Task Planning');
  });

  it('the chip × removes the skill', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await type('/tas');
    await press('Enter');
    const remove = container.querySelector('[data-testid="composer-skill-chip-remove"]') as HTMLButtonElement;
    await act(async () => { remove.click(); });
    expect(composerChip()).toBeNull();
  });

  // 2026-10-28: the capsule sits INSIDE the input box, at the start of the
  // first line, and the typed text flows after it (a plain textarea whose
  // first line is indented by the capsule row's measured width).
  describe('the inline capsule', () => {
    const CAPSULE_W = 112;
    let rectSpy: { mockRestore: () => void } | null = null;
    beforeEach(() => {
      const original = HTMLElement.prototype.getBoundingClientRect;
      rectSpy = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
        if (this.getAttribute('data-testid') === 'composer-capsules') {
          return { x: 0, y: 0, left: 0, top: 0, width: CAPSULE_W, height: 21, right: CAPSULE_W, bottom: 21, toJSON() {} } as DOMRect;
        }
        return original.call(this);
      });
    });
    afterEach(() => rectSpy?.mockRestore());

    it('renders inside the input box, before the textarea — not in a strip above it', async () => {
      await renderChat({ sessionId: 's1' });
      await flushEffects();
      await type('/tas');
      await press('Enter');
      const box = container.querySelector('[data-testid="composer-input"]')!;
      const row = box.querySelector('[data-testid="composer-capsules"]')!;
      expect(row).toBeTruthy();
      expect(row.contains(composerChip())).toBe(true);
      expect(row.compareDocumentPosition(textarea()) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
      expect(box.contains(textarea())).toBe(true);
      // No chip strip for a skill alone (attachments still use one).
      expect(container.querySelector('[data-testid="chip-strip"]')).toBeNull();
      // The textarea is still a plain textarea.
      expect(textarea().tagName).toBe('TEXTAREA');
    });

    it("indents the textarea's first line by exactly the capsule row's width", async () => {
      await renderChat({ sessionId: 's1' });
      await flushEffects();
      expect(textarea().style.textIndent).toBe('');
      await type('/tas');
      await press('Enter');
      expect(textarea().style.textIndent).toBe(`${CAPSULE_W}px`);
    });

    it('hides the placeholder while a capsule is present, and brings it back without one', async () => {
      await renderChat({ sessionId: 's1' });
      await flushEffects();
      const placeholder = textarea().placeholder;
      expect(placeholder).not.toBe('');
      await type('/tas');
      await press('Enter');
      expect(textarea().placeholder).toBe('');
      const remove = container.querySelector('[data-testid="composer-skill-chip-remove"]') as HTMLButtonElement;
      await act(async () => { remove.click(); });
      expect(textarea().placeholder).toBe(placeholder);
    });

    it('a tap on the capsule body (not its ×) focuses the input under it', async () => {
      await renderChat({ sessionId: 's1' });
      await flushEffects();
      await type('/tas');
      await press('Enter');
      textarea().blur();
      const name = composerChip()!.querySelector('span.truncate') as HTMLElement;
      await act(async () => {
        name.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true }));
      });
      expect(document.activeElement).toBe(textarea());
    });

    it('removing the capsule clears the indent', async () => {
      await renderChat({ sessionId: 's1' });
      await flushEffects();
      await type('/tas');
      await press('Enter');
      expect(textarea().style.textIndent).toBe(`${CAPSULE_W}px`);
      const remove = container.querySelector('[data-testid="composer-skill-chip-remove"]') as HTMLButtonElement;
      await act(async () => { remove.click(); });
      await flushEffects();
      expect(container.querySelector('[data-testid="composer-capsules"]')).toBeNull();
      expect(textarea().style.textIndent).toBe('');
    });

    it('typing more lines keeps the capsule in the input box and the indent on the first line only', async () => {
      await renderChat({ sessionId: 's1' });
      await flushEffects();
      await type('/tas');
      await press('Enter');
      await type('line one\nline two\nline three');
      expect(textarea().value).toBe('line one\nline two\nline three');
      // text-indent is a first-line property by definition; the capsule row
      // is still the single absolutely-placed row at the box's top-left.
      expect(textarea().style.textIndent).toBe(`${CAPSULE_W}px`);
      const row = container.querySelector('[data-testid="composer-capsules"]')!;
      expect(row.className).toMatch(/\babsolute\b/);
      expect(row.className).toMatch(/\btop-0\b/);
      expect(row.className).toMatch(/\bleft-0\b/);
    });
  });

  it('Esc keeps the text, stays closed while typing on, and reopens after clearing', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await type('/ta');
    expect(menu()).not.toBeNull();
    await press('Escape');
    expect(menu()).toBeNull();
    expect(textarea().value).toBe('/ta');
    await type('/tas');
    expect(menu()).toBeNull();
    await type('');
    await type('/');
    expect(menu()).not.toBeNull();
  });

  it('a space or a second / closes the menu; a / mid-text never opens it', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await type('/w');
    expect(menu()).not.toBeNull();
    await type('/w b');
    expect(menu()).toBeNull();
    await type('/w/b');
    expect(menu()).toBeNull();
    await type('see /w');
    expect(menu()).toBeNull();
  });

  // Spec 137: `/automate` is a built-in, so the list is never empty — the
  // old "no skills installed" hint can no longer show.
  it('no skills installed: / still lists the built-in /automate', async () => {
    skillCatalogResponse = [];
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await type('/');
    expect(optionNames()).toEqual(['automate']);
    expect(container.querySelector('[data-testid="skill-menu-empty"]')).toBeNull();
  });

  // Keyless (2026-11-09): no manager to run it, so `/automate` is not offered.
  it('keyless: / does not list /automate; installed skills still show', async () => {
    await renderChat({ sessionId: 's1', project: { ...project, manager_ready: false } });
    await flushEffects();
    await type('/');
    expect(optionNames()).not.toContain('automate');
    expect(optionNames()).toContain('Task Planning');
  });

  it('keyless with no skills installed: / opens no menu, and the text sends as typed', async () => {
    skillCatalogResponse = [];
    await renderChat({ sessionId: 's1', project: { ...project, manager_ready: false } });
    await flushEffects();
    await type('/automate');
    expect(menu()).toBeNull();
    await press('Enter');
    expect(injectCalls).toHaveLength(1);
    expect(injectCalls[0][1]).toBe('/automate');
  });

  // 2026-11-29: when `/` would open nothing, the placeholder does not
  // promise it.
  it('keyless with no skills installed: the placeholder drops the "/" half', async () => {
    skillCatalogResponse = [];
    await renderChat({ sessionId: 's1', project: { ...project, manager_ready: false } });
    await flushEffects();
    expect(textarea().placeholder).toBe('What can I do for you today?');
  });

  it('keyless with skills installed: the placeholder keeps the "/" half', async () => {
    await renderChat({ sessionId: 's1', project: { ...project, manager_ready: false } });
    await flushEffects();
    expect(textarea().placeholder).toBe('What can I do for you today? / for skills and commands');
  });

  it('keyed with no skills installed: / still lists /automate, so the "/" half stays', async () => {
    skillCatalogResponse = [];
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    expect(textarea().placeholder).toBe('What can I do for you today? / for skills and commands');
  });

  it('/automate sits in the same flat list as installed skills, first, with no badge', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await type('/');
    expect(optionNames()[0]).toBe('automate');
    expect(optionNames()).toContain('Task Planning');
    await type('/aut');
    expect(optionNames()).toEqual(['automate']);
  });

  it('picking /automate chips it and prefills the schedule phrasing, selected; nothing is sent', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await type('/aut');
    await press('Enter');
    await act(async () => { await new Promise((r) => requestAnimationFrame(() => r(null))); });
    expect(injectCalls).toHaveLength(0);
    expect(composerChip()?.textContent).toContain('automate');
    expect(textarea().value).toBe('Every weekday at 9am, summarize new GitHub issues');
    expect(textarea().selectionStart).toBe(0);
    expect(textarea().selectionEnd).toBe(textarea().value.length);
  });

  it('sending /automate inlines its instructions in the message, with no catalog payload', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await type('/aut');
    await press('Enter');
    await type('Every Monday at 8am, write the weekly plan');
    await press('Enter');
    expect(injectCalls).toHaveLength(1);
    // injectMessage(projectId, content, target, nonce, attachments, sessionId, pinned, skill)
    const content = injectCalls[0][1] as string;
    expect(content.startsWith('<use_skill name="automate" path="orbital:builtin/automate" inline="true">\n')).toBe(true);
    expect(content).toContain('`trigger` tool with `action="create"`');
    expect(content.endsWith('Every Monday at 8am, write the weekly plan')).toBe(true);
    expect(injectCalls[0][2]).toBeUndefined(); // the manager
    expect(injectCalls[0][7]).toBeUndefined();
    // The bubble shows the chip, not the block.
    const bubble = container.querySelector('[data-testid="user-message"]');
    expect(bubble?.querySelector('[data-testid="message-skill-chip"]')?.textContent).toContain('automate');
    expect(bubble?.textContent).not.toContain('use_skill');
    expect(bubble?.textContent).not.toContain('action="create"');
  });

  it('/automate goes to the manager even with a worker pinned (only it has the trigger tools)', async () => {
    const agents = [{ slug: 'codex', name: 'Codex' }];
    await renderChat({
      sessionId: 's_new',
      agents,
      project: { ...project, manager_ready: true, effective_pinned_target: 'codex' },
    });
    await flushEffects();
    await type('/aut');
    await press('Enter');
    await type('Every Monday at 8am, write the weekly plan');
    await press('Enter');
    expect(injectCalls).toHaveLength(1);
    expect(injectCalls[0][2]).toBeUndefined();
    expect(injectCalls[0][6]).toBe(false);
  });

  it('initialSkill + initialDraft (Tasks → New automation) arrive picked and filled', async () => {
    const onDraftConsumed = vi.fn();
    await renderChat({
      sessionId: 's1',
      initialDraft: 'When a new spreadsheet lands in this folder, write up a data analysis report',
      initialSkill: 'automate',
      onDraftConsumed,
    });
    await flushEffects();
    expect(composerChip()?.textContent).toContain('automate');
    expect(textarea().value).toBe('When a new spreadsheet lands in this folder, write up a data analysis report');
    expect(onDraftConsumed).toHaveBeenCalledTimes(1);
  });

  it('the catalog is fetched once per project, on the first /', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    const catalogCalls = () => apiCalls.filter((p) => p.includes('/skill-catalog'));
    expect(catalogCalls()).toHaveLength(0);
    await type('/');
    await type('/t');
    await type('');
    await type('/');
    expect(catalogCalls()).toEqual(['/api/v2/projects/p1/skill-catalog']);
  });

  it('/new is not a menu entry', async () => {
    skillCatalogResponse = [];
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await type('/n');
    expect(optionNames()).toEqual([]);
    expect(container.textContent ?? '').not.toContain('Start a fresh session');
  });
});


// ─── Spec 065 §5.9: a turn's changed files under its last capsule ─────────

describe('ChatView: changed-files line (spec 065)', () => {
  const turnFile = (path: string, over: Record<string, unknown> = {}) => ({
    path, kind: 'modify', added: 2, removed: 1, lines: 3,
    before_sha: `b-${path}`, turn_sha: `t-${path}`, current_sha: `t-${path}`,
    before_size: 10, turn_size: 12, clean: true, later_editor: null, ambiguous: false,
    whole_file_only: false, first_v: 2, last_v: 3,
    editor: { v: 3, ts: TS3, kind: 'tool', agents: ['orbital'], ambiguous: false, session_id: 's1', session_name: 'x', neutral: false },
    ...over,
  });

  function seedTurn() {
    chatInitialResponse = {
      data: [
        { role: 'user', content: 'edit the notes', source: 'user', timestamp: TS },
        {
          role: 'assistant', content: null, source: 'management', timestamp: TS2,
          tool_calls: [tc('c1', 'edit', '{"path":"notes.md"}'), tc('c2', 'read', '{"path":"a.txt"}'), tc('c3', 'edit', '{"path":"b.md"}')],
        },
        { role: 'tool', content: 'ok', source: 'management', timestamp: TS3, tool_call_id: 'c1' },
        { role: 'tool', content: 'ok', source: 'management', timestamp: TS3, tool_call_id: 'c2' },
        { role: 'tool', content: 'ok', source: 'management', timestamp: TS3, tool_call_id: 'c3' },
        { role: 'assistant', content: 'Done.', source: 'management', timestamp: TS4 },
      ],
      total: 6,
    };
  }

  it('an untouched project (no recorded change) keeps the capsule exactly as before and asks for no turn (D10)', async () => {
    seedTurn();
    historyStatusResponse = { status: 'watching', has_changes: false };
    historyTurnResponse = { status: 'watching', session_id: 's1', files: [turnFile('notes.md')], no_history: 0 };
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    await flushEffects();
    expect(container.querySelector('[data-testid="turn-changed-line"]')).toBeNull();
    expect(container.querySelector('[data-testid="agent_run"]')?.textContent).toContain('2 edits, read');
    expect(apiCalls.some((p) => p.includes('/files/history/turn'))).toBe(false);
  });

  it('shows 改了 N 个文件 from the turn route and drops only the file-writing counts', async () => {
    seedTurn();
    historyStatusResponse = { status: 'watching', has_changes: true };
    // Three files: the shell wrote one the tool counts never saw.
    historyTurnResponse = {
      status: 'watching', session_id: 's1',
      files: [turnFile('notes.md'), turnFile('b.md'), turnFile('out/report.txt')],
      no_history: 0,
    };
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    await flushEffects();
    const line = container.querySelector('[data-testid="turn-changed-line"]');
    expect(line?.textContent).toContain('Changed 3 files');
    expect(line?.textContent).toContain('report.txt');
    const summary = container.querySelector('[data-testid="agent_run"] button span.truncate')?.textContent ?? '';
    expect(summary).toContain('read');
    expect(summary).not.toContain('edit');
    const turnCall = apiCalls.find((p) => p.includes('/files/history/turn'))!;
    expect(turnCall).toContain('session_id=s1');
    expect(decodeURIComponent(turnCall)).toContain(`from_ts=${TS}`);
  });

  it('a turn that changed many files shows five chips and folds the rest into +N more', async () => {
    seedTurn();
    historyStatusResponse = { status: 'watching', has_changes: true };
    historyTurnResponse = {
      status: 'watching', session_id: 's1',
      files: Array.from({ length: 12 }, (_, i) => turnFile(`f${i}.md`)),
      no_history: 0,
    };
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    await flushEffects();
    const line = container.querySelector('[data-testid="turn-changed-line"]')!;
    expect(line.textContent).toContain('Changed 12 files');
    const chips = Array.from(line.querySelectorAll('button[title]')).map((b) => b.textContent);
    expect(chips).toEqual(['f0.md', 'f1.md', 'f2.md', 'f3.md', 'f4.md']);
    expect(line.querySelector('[data-testid="turn-changed-more"]')?.textContent).toBe('+7 more');
  });

  it('memory files are Orbital bookkeeping: not counted, no chip; a memory-only turn shows no line', async () => {
    seedTurn();
    historyStatusResponse = { status: 'watching', has_changes: true };
    historyTurnResponse = {
      status: 'watching', session_id: 's1',
      files: [turnFile('notes.md'), turnFile('orbital/PROJECT_STATE.md'), turnFile('orbital/INDEX.md', { kind: 'create', before_sha: null })],
      no_history: 0,
    };
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    await flushEffects();
    const line = container.querySelector('[data-testid="turn-changed-line"]');
    expect(line?.textContent).toContain('Changed 1 file');
    expect(line?.textContent).not.toContain('PROJECT_STATE');
    expect(line?.textContent).not.toContain('INDEX');
  });

  it('a turn that only touched memory keeps the capsule as it was', async () => {
    seedTurn();
    historyStatusResponse = { status: 'watching', has_changes: true };
    historyTurnResponse = { status: 'watching', session_id: 's1', files: [turnFile('orbital/PROJECT_STATE.md')], no_history: 0 };
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    await flushEffects();
    expect(container.querySelector('[data-testid="turn-changed-line"]')).toBeNull();
    expect(container.querySelector('[data-testid="agent_run"]')?.textContent).toContain('2 edits, read');
  });

  it('no line while the turn is still running (the list would still grow)', async () => {
    seedTurn();
    runStatusHolder = 's1';
    historyStatusResponse = { status: 'watching', has_changes: true };
    historyTurnResponse = { status: 'watching', session_id: 's1', files: [turnFile('notes.md')], no_history: 0 };
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    await flushEffects();
    expect(container.querySelector('[data-testid="turn-changed-line"]')).toBeNull();
  });

  it('the undo glyph hands the turn span to the parent', async () => {
    seedTurn();
    historyStatusResponse = { status: 'watching', has_changes: true };
    historyTurnResponse = { status: 'watching', session_id: 's1', files: [turnFile('notes.md')], no_history: 0 };
    const onUndoTurn = vi.fn();
    await act(async () => {
      root.render(
        <ChatView projectId="p1" project={project} agentStatus={'idle' as never} agents={[]} sessionId="s1" onUndoTurn={onUndoTurn} />,
      );
    });
    await flushEffects();
    await flushEffects();
    const undo = container.querySelector('[data-testid="turn-undo"]') as HTMLButtonElement;
    expect(undo.getAttribute('aria-label')).toBe("Undo this turn's changes");
    await act(async () => undo.click());
    expect(onUndoTurn).toHaveBeenCalledWith({ sessionId: 's1', fromTs: TS, toTs: null });
  });
});

// ─── Workbench reading pane (2026-11-04) ───────────────────────────────────
// The pane embeds this view. It must not check the session's reply just
// because it is on screen (the card has to stay, and come back to 等你 when
// a turn ends while the pane is open), and it tells the pane when the user
// sent, so the card moves to 进行中 at once.

/** Spec 228: a chat whose last row is the reply at 08:05 (REPLIED, ROW). */
function readChat(reply: string) {
  return {
    data: [
      { role: 'user', source: 'user', content: 'go', timestamp: '2026-11-04T08:00:00Z' },
      { role: 'assistant', source: 'management', content: reply, timestamp: '2026-11-04T08:05:00Z' },
    ],
    total: 2,
  };
}

/** jsdom lays nothing out: a 500px transcript whose rows stack at 100px each,
 *  or 2000px when they say LONG, and move with its scrollTop. */
async function withReadLayout(run: (scroller: () => HTMLElement) => Promise<void>) {
  const rectOf = HTMLElement.prototype.getBoundingClientRect;
  const tops = new WeakMap<Element, number>();
  const scroller = () => container.querySelector('div.overflow-y-auto') as HTMLElement;
  const height = (el: Element) => ((el.textContent ?? '').includes('LONG') ? 2000 : 100);
  const box = (top: number, h: number) => ({ top, bottom: top + h, height: h, left: 0, right: 0, width: 0 }) as DOMRect;
  HTMLElement.prototype.getBoundingClientRect = function (this: HTMLElement) {
    const sc = scroller();
    if (this === sc) return box(0, 500);
    if (!sc || !sc.contains(this)) return box(0, 0);
    let rowEl: Element = this;
    while (rowEl.parentElement !== sc) rowEl = rowEl.parentElement!;
    let y = -(tops.get(sc) ?? 0);
    for (const c of Array.from(sc.children)) {
      if (c === rowEl) break;
      y += height(c);
    }
    return box(y, height(rowEl));
  };
  const define = (k: string, d: PropertyDescriptor) => {
    const was = Object.getOwnPropertyDescriptor(HTMLElement.prototype, k);
    Object.defineProperty(HTMLElement.prototype, k, { configurable: true, ...d });
    return () => {
      if (was) Object.defineProperty(HTMLElement.prototype, k, was);
      else delete (HTMLElement.prototype as unknown as Record<string, unknown>)[k];
    };
  };
  const total = (el: Element) => Array.from(el.children).reduce((n, c) => n + height(c), 0);
  const undo = [
    define('scrollHeight', { get(this: HTMLElement) { return this === scroller() ? Math.max(500, total(this)) : 0; } }),
    define('clientHeight', { get(this: HTMLElement) { return this === scroller() ? 500 : 0; } }),
    define('scrollTop', {
      get(this: HTMLElement) { return tops.get(this) ?? 0; },
      set(this: HTMLElement, v: number) {
        tops.set(this, this === scroller() ? Math.max(0, Math.min(v, Math.max(500, total(this)) - 500)) : 0);
      },
    }),
  ];
  const focus = vi.spyOn(document, 'hasFocus').mockReturnValue(true);
  try {
    await run(scroller);
  } finally {
    HTMLElement.prototype.getBoundingClientRect = rectOf;
    undo.forEach((fn) => fn());
    focus.mockRestore();
  }
}

describe('ChatView: embedded in the Workbench pane', () => {
  const REPLIED = {
    session_id: 's1', session_uuid: 's1', status: 'idle', last_terminal_event: null,
    pinned_target: null, last_user_at: '2026-11-04T08:00:00Z', last_reply_at: '2026-11-04T08:05:00Z',
    checked_reply_at: null,
  };
  const checkedPosts = () => apiCalls.filter((p) => p === '/api/v2/workbench/checked');

  beforeEach(async () => {
    const { __resetCheckedMarks } = await import('../hooks/useSeenReplies');
    __resetCheckedMarks();
  });

  it('by default, the session\'s own page reads a reply it shows whole', async () => {
    vi.useFakeTimers({ toFake: ['Date'], now: Date.parse('2026-11-04T12:00:00Z') });
    sessionsListResponse = [REPLIED];
    chatInitialResponse = readChat('Short.');
    await withReadLayout(async () => {
      await renderChat({ sessionId: 's1' });
      await flushEffects();
    });
    vi.useRealTimers();
    expect(checkedPosts().length).toBe(1);
  });

  it('checksOnView={false}: viewing does not check the reply', async () => {
    vi.useFakeTimers({ toFake: ['Date'], now: Date.parse('2026-11-04T12:00:00Z') });
    sessionsListResponse = [REPLIED];
    chatInitialResponse = readChat('Short.');
    await withReadLayout(async () => {
      await act(async () => {
        root.render(
          <ChatView projectId="p1" project={project} agentStatus={'idle' as never} agents={[]}
            sessionId="s1" checksOnView={false} />,
        );
      });
      await flushEffects();
    });
    vi.useRealTimers();
    expect(checkedPosts().length).toBe(0);
  });

  it('onUserSend fires once the user\'s message went out', async () => {
    const onUserSend = vi.fn();
    await act(async () => {
      root.render(
        <ChatView projectId="p1" project={project} agentStatus={'idle' as never} agents={[]}
          sessionId="s1" onUserSend={onUserSend} />,
      );
    });
    await flushEffects();
    expect(onUserSend).not.toHaveBeenCalled();
    await act(async () => { typeInComposer('go on'); });
    await flushEffects();
    await act(async () => { pressKey('Enter'); });
    await flushEffects();
    expect(injectCalls).toHaveLength(1);
    expect(onUserSend).toHaveBeenCalledTimes(1);
  });

  it('spec 169 B: onUserSend carries the inject response (the Workbench pane releases on "recorded")', async () => {
    injectMessageMock = async () => ({ status: 'recorded', session_id: 's1' });
    const onUserSend = vi.fn();
    await act(async () => {
      root.render(
        <ChatView projectId="p1" project={project} agentStatus={'idle' as never} agents={[]}
          sessionId="s1" onUserSend={onUserSend} />,
      );
    });
    await flushEffects();
    await act(async () => { typeInComposer('对'); });
    await flushEffects();
    await act(async () => { pressKey('Enter'); });
    await flushEffects();
    expect(onUserSend).toHaveBeenCalledWith({ status: 'recorded', session_id: 's1' });
  });

  it('spec 180: a send the daemon delivered into another project (the session moved) follows it there', async () => {
    injectMessageMock = async () => ({ status: 'started', project_id: 'p2' });
    const onSessionMoved = vi.fn();
    await act(async () => {
      root.render(
        <ChatView projectId="p1" project={project} agentStatus={'idle' as never} agents={[]}
          sessionId="s1" onSessionMoved={onSessionMoved} />,
      );
    });
    await flushEffects();
    await act(async () => { typeInComposer('go on'); });
    await flushEffects();
    await act(async () => { pressKey('Enter'); });
    await flushEffects();
    expect(onSessionMoved).toHaveBeenCalledTimes(1);
    expect(onSessionMoved).toHaveBeenCalledWith('s1', 'p2');
  });

  it('spec 180: a send answered with its own project does not navigate', async () => {
    injectMessageMock = async () => ({ status: 'started', project_id: 'p1' });
    const onSessionMoved = vi.fn();
    await act(async () => {
      root.render(
        <ChatView projectId="p1" project={project} agentStatus={'idle' as never} agents={[]}
          sessionId="s1" onSessionMoved={onSessionMoved} />,
      );
    });
    await flushEffects();
    await act(async () => { typeInComposer('go on'); });
    await flushEffects();
    await act(async () => { pressKey('Enter'); });
    await flushEffects();
    expect(injectCalls).toHaveLength(1);
    expect(onSessionMoved).not.toHaveBeenCalled();
  });
});

// A turn that ends with mark_task_complete and no text: its summary is the
// reply. Both the session's page and the Workbench pane render ChatView, so
// both show it (2026-11-04, the verifier's 行程.md session).
describe('ChatView: the reply carried by mark_task_complete', () => {
  const SUMMARY = '在 行程.md 写好了五天云南草稿：昆明 → 大理 → 丽江。';
  const history = {
    data: [
      { role: 'user', source: 'user', content: '写行程', timestamp: '2026-11-04T13:04:00Z' },
      { role: 'assistant', source: 'management', content: null, timestamp: '2026-11-04T13:04:05Z',
        tool_calls: [{ id: 'm1', type: 'function', function: { name: 'mark_task_complete', arguments: JSON.stringify({ summary: SUMMARY }) } }] },
      { role: 'tool', source: 'management', tool_call_id: 'm1', content: `Task marked complete: ${SUMMARY}`, timestamp: '2026-11-04T13:04:05Z' },
    ],
    total: 3,
  };

  it('the session page shows it', async () => {
    chatInitialResponse = history;
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    expect(container.textContent ?? '').toContain(SUMMARY);
  });

  it('the Workbench pane (checksOnView={false}) shows it too', async () => {
    chatInitialResponse = history;
    await act(async () => {
      root.render(
        <ChatView projectId="p1" project={project} agentStatus={'idle' as never} agents={[]}
          sessionId="s1" checksOnView={false} />,
      );
    });
    await flushEffects();
    expect(container.textContent ?? '').toContain(SUMMARY);
  });
});

// ─── Spec 156 + 230 (edit in place, fork) + 164 (Retry) ─────────────────────
describe('ChatView: message actions (spec 156, 164, 230)', () => {
  const U1 = '2026-11-10T06:30:00.123456+00:00';
  const A1 = '2026-11-10T06:30:05.000000+00:00';
  const U2 = '2026-11-10T06:32:00.654321+00:00';
  const A2 = '2026-11-10T06:32:09.000000+00:00';
  const ATT = '<attached_files>\n- uploads/x.txt (text/plain, 11 B)\n</attached_files>\n\n';

  function seed(rows: unknown[]) {
    chatInitialResponse = { data: rows, total: rows.length };
  }
  const user = (content: string, timestamp: string, target?: string) => ({
    role: 'user', content, source: 'user', timestamp, ...(target && { target }),
  });
  const reply = (content: string, timestamp: string, source = 'management') => ({
    role: 'assistant', content, source, timestamp,
  });

  async function mount(over: Partial<React.ComponentProps<typeof ChatView>> = {}) {
    const props = {
      projectId: 'p1',
      project,
      agentStatus: 'idle' as never,
      agents: [],
      sessionId: 's1',
      onOpenSession: vi.fn(),
      onUndoTurn: vi.fn(),
      ...over,
    };
    await act(async () => {
      root.render(<ChatView {...props} />);
    });
    await flushEffects();
    await flushEffects();
    return props;
  }
  const q = (id: string) => Array.from(container.querySelectorAll(`[data-testid="${id}"]`)) as HTMLElement[];

  it('重试 appears once, under the latest turn’s last agent body', async () => {
    seed([user('first', U1), reply('one', A1), user('second', U2), reply('two', A2)]);
    await mount();
    const retry = q('message-retry');
    expect(retry).toHaveLength(1);
    const agents = Array.from(container.querySelectorAll('.chat-agent-name')).map((n) => n.closest('.group')!);
    expect(agents[1].contains(retry[0])).toBe(true);
    // 修改 on both user rows, never on agent rows.
    expect(q('message-edit')).toHaveLength(2);
    for (const a of agents) expect(a.querySelector('[data-testid="message-edit"]')).toBeNull();
  });

  it('a latest attempt with no body puts 重试 under the user bubble', async () => {
    seed([user('first', U1), reply('one', A1), user('second', U2)]);
    await mount();
    const retry = q('message-retry');
    expect(retry).toHaveLength(1);
    const bubbles = q('user-message');
    expect(bubbles[1].contains(retry[0])).toBe(true);
  });

  it('running: 修改, 重试 and 分叉 are hidden, copy stays', async () => {
    Object.defineProperty(navigator, 'clipboard', { value: { writeText: async () => undefined }, configurable: true, writable: true });
    seed([user('first', U1), reply('one', A1)]);
    await mount({ agentStatus: 'running' as never });
    expect(q('message-retry')).toHaveLength(0);
    expect(q('message-edit')).toHaveLength(0);
    expect(q('message-fork')).toHaveLength(0);
    expect(q('user-message-copy')).toHaveLength(1);
    expect(q('agent-message-copy')).toHaveLength(1);
  });

  it('automation runs, queue items and a chat without the restore sheet get no 修改', async () => {
    seed([user("[Triggered by schedule 'Daily' (every day at 9)]\n\nsummarise", U1), reply('ok', A1)]);
    await mount();
    expect(q('message-edit')).toHaveLength(0);
    expect(q('message-retry')).toHaveLength(0);

    seed([user('[QUEUE ITEM | id=q1 | attempt=1]\ndo x', U1), reply('ok', A1)]);
    __clearChatHistoryCacheForTests();
    await mount({ sessionId: 's2' });
    expect(q('message-edit')).toHaveLength(0);

    seed([user('hi', U1), reply('ok', A1)]);
    __clearChatHistoryCacheForTests();
    await mount({ sessionId: 's3', onUndoTurn: undefined });
    expect(q('message-edit')).toHaveLength(0);
    expect(q('message-retry')).toHaveLength(1);

    // Editing stays in the chat, so it needs nobody to open another one.
    __clearChatHistoryCacheForTests();
    await mount({ sessionId: 's4', onOpenSession: undefined });
    expect(q('message-edit')).toHaveLength(1);
    expect(q('message-fork')).toHaveLength(0);
  });

  it('重试 resends the latest input raw, to its original target, in this session, marked — no bubble, no cut, draft kept', async () => {
    seed([user('first', U1), reply('one', A1), user(`${ATT}check x`, U2, 'codex'), reply('done', A2, 'codex')]);
    await mount();
    await act(async () => { typeInComposer('my unsent draft'); });
    const retry = q('message-retry')[0];
    await act(async () => {
      retry.click();
      retry.click();
    });
    await flushEffects();
    expect(injectCalls).toHaveLength(1);
    // injectMessage(projectId, content, target, nonce, attachments, sessionId, pinned, skill, answering)
    const [pid, content, target, nonce, attachments, sid, pinned, skill] = injectCalls[0];
    expect(pid).toBe('p1');
    expect(content).toBe(`${ATT}check x`);
    expect(target).toBe('codex');
    expect(typeof nonce).toBe('string');
    expect(attachments).toBeUndefined();
    expect(sid).toBe('s1');
    expect(pinned).toBe(true);
    expect(skill).toBeUndefined();
    expect(injectCalls[0][13]).toBe(true); // retry
    expect(q('user-message')).toHaveLength(2);
    expect(forkCalls).toHaveLength(0);
    expect((container.querySelector('textarea') as HTMLTextAreaElement).value).toBe('my unsent draft');
  });

  it('a fresh send’s optimistic bubble gets no 修改 / 重试 until it is persisted', async () => {
    seed([user('first', U1), reply('one', A1)]);
    await mount();
    await act(async () => { typeInComposer('new one'); });
    const send = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    await act(async () => { send.click(); });
    await flushEffects();
    expect(injectCalls).toHaveLength(1);
    const bubbles = q('user-message');
    expect(bubbles).toHaveLength(2);
    expect(bubbles[1].querySelector('[data-testid="message-edit"]')).toBeNull();
    expect(q('message-retry')).toHaveLength(0);
    expect(injectCalls[0][13]).toBeUndefined();
  });

  const retried = (content: string, timestamp: string, target?: string) => ({
    ...user(content, timestamp, target), _meta: { retry: true },
  });

  it('a retried message is drawn once, from history and from another window; typed twice, twice', async () => {
    seed([user('continue', U1), reply('one', A1), user('continue', U2), retried('continue', A2)]);
    await mount();
    expect(q('user-message')).toHaveLength(2);
    const echo = { project_id: 'p1', session_id: 's1', nonce: 'theirs', content: 'continue' };
    await act(async () => { emitWs('chat.user_message', { ...echo, timestamp: '2026-11-10T06:40:00+00:00', retry: true }); });
    expect(q('user-message')).toHaveLength(2);
    await act(async () => { emitWs('chat.user_message', { ...echo, nonce: 'x', timestamp: '2026-11-10T06:41:00+00:00' }); });
    expect(q('user-message')).toHaveLength(3);
  });

  it('after a retry: every attempt stays, the one 重试 sits under the newest and resends the original', async () => {
    seed([
      user('go', U1, 'codex'), reply('same answer', A1, 'codex'),
      retried('go', U2, 'codex'), reply('same answer', A2, 'codex'),
    ]);
    await mount();
    expect(q('user-message')).toHaveLength(1);
    // Identical replies are two attempts, not one reply drawn twice.
    const agents = q('agent-message');
    expect(agents).toHaveLength(2);
    const retry = q('message-retry');
    expect(retry).toHaveLength(1);
    expect(agents[1].contains(retry[0])).toBe(true);
    await act(async () => { retry[0].click(); });
    await flushEffects();
    expect(injectCalls[0].slice(1, 3)).toEqual(['go', 'codex']);
    // 修改 on the bubble cuts at the original, so every attempt goes.
    await openEditorOn(0, 'go on');
    await sendEdit();
    expect(forkCalls[0].body).toEqual({ at: U1, in_place: true });
    expect(q('agent-message')).toHaveLength(0);
  });

  it('a retry with no reply yet keeps 重试 under the user bubble', async () => {
    seed([user('go', U1), retried('go', U2)]);
    await mount();
    expect(q('user-message')).toHaveLength(1);
    expect(q('user-message')[0].contains(q('message-retry')[0])).toBe(true);
  });

  describe('分叉 (spec 230 §5.3)', () => {
    const A1b = '2026-11-10T06:30:09.000000+00:00';
    const hhmm = (iso: string) => {
      const d = new Date(iso);
      return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
    };

    it('one per turn, under its last reply; cuts before the next user row, a hidden retry included', async () => {
      sessionsListResponse = [{ session_id: 's1', session_uuid: 's1', name: '合同审阅 · 改自 09:00', pinned_target: null }];
      seed([
        user('go', U1), reply('one', A1, 'codex'), reply('one more', A1b),
        retried('go', U2), reply('two', A2),
      ]);
      const props = await mount();
      const agents = q('agent-message');
      expect(agents.map((a) => a.querySelectorAll('[data-testid="message-fork"]').length)).toEqual([0, 1, 1]);
      expect(q('user-message')[0].querySelector('[data-testid="message-fork"]')).toBeNull();
      await act(async () => { typeInComposer('my unsent draft'); });
      await act(async () => { q('message-fork')[0].click(); });
      await flushEffects();
      expect(forkCalls[0]).toEqual({
        path: '/api/v2/agents/p1/sessions/s1/fork',
        body: { at: U2, name: `合同审阅 · fork ${hhmm(A1b)}` },
      });
      expect(props.onOpenSession).toHaveBeenCalledWith('fork1');
      // The newest reply: the whole chat.
      await act(async () => { q('message-fork')[1].click(); });
      await flushEffects();
      expect(forkCalls[1].body).toEqual({ name: `合同审阅 · fork ${hhmm(A2)}` });
      expect(injectCalls).toHaveLength(0);
    });

    it("another person's request has no fork until its chat may change things", async () => {
      const { peopleFixture } = await import('../people/mock');
      const { __setPeople } = await import('../people/store');
      const request = { ...peopleFixture(['p1']).requests.find((r) => r.id === 'agreed')!, session_id: 's1' };
      seed([user('go', U1), reply('one', A1, 'codex')]);
      __setPeople({ requests: [{ ...request, read_only: true }] });
      try {
        await mount();
        expect(q('message-fork')).toHaveLength(0);
        await act(async () => { __setPeople({ requests: [{ ...request, read_only: false }] }); });
        expect(q('message-fork')).toHaveLength(1);
      } finally {
        await act(async () => { __setPeople({}); });
      }
    });

    it('a bubble that is not in the log yet is no place to cut', async () => {
      injectMessageMock = async () => { throw new Error('boom'); };
      seed([user('first', U1), reply('one', A1)]);
      await mount();
      await act(async () => { typeInComposer('new one'); });
      await act(async () => { (container.querySelector('button[aria-label="Send"]') as HTMLButtonElement).click(); });
      await flushEffects();
      expect(q('user-message')).toHaveLength(2);
      await act(async () => { q('message-fork')[0].click(); });
      await flushEffects();
      expect(forkCalls[0].body).not.toHaveProperty('at');
    });

    it('409 and any other failure say so and open nothing', async () => {
      const { ApiError } = await import('../config');
      seed([user('first', U1), reply('one', A1)]);
      const props = await mount();
      for (const [code, text] of [[409, 'Running. Stop it to fork'], [503, "Couldn't fork"]] as const) {
        forkResponder = () => { throw new ApiError(code, 'x'); };
        await act(async () => { q('message-fork')[0].click(); });
        await flushEffects();
        expect(container.querySelector('[data-testid="chat-action-toast"]')?.textContent).toBe(text);
      }
      expect(props.onOpenSession).not.toHaveBeenCalled();
    });
  });

  async function openEditorOn(index: number, text?: string) {
    const edit = q('message-edit')[index];
    await act(async () => edit.click());
    const input = container.querySelector('[data-testid="message-editor-input"]') as HTMLTextAreaElement;
    if (text !== undefined) {
      const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')!.set!;
      await act(async () => {
        setter.call(input, text);
        input.dispatchEvent(new Event('input', { bubbles: true }));
      });
    }
    return input;
  }

  async function sendEdit() {
    await act(async () => {
      (container.querySelector('[data-testid="message-editor-send"]') as HTMLButtonElement).click();
    });
    await flushEffects();
  }
  const bubbles = () => q('user-message').map((b) => b.querySelector('.float-bubble')?.textContent);
  const composer = () => container.querySelector('textarea') as HTMLTextAreaElement;
  const rewound = (at: string, session_id = 's1') => ({ type: 'chat.rewound', project_id: 'p1', session_id, at });

  it('editor send: no changed files → cut this session in place, send the rebuilt content here with its target', async () => {
    seed([user('first', U1), reply('one', A1), user(`${ATT}old words`, U2, 'codex'), reply('done', A2, 'codex')]);
    forkResponder = () => ({ session_id: 's1', session_uuid: 's1', target: 'codex' });
    const props = await mount();
    await openEditorOn(1, 'new words');
    await sendEdit();
    // The 065 turn route was asked for the span from the edited row to now.
    const turnAsk = apiCalls.find((p) => p.includes('/files/history/turn'))!;
    expect(turnAsk).toContain('session_id=s1');
    expect(turnAsk).toContain(`from_ts=${encodeURIComponent(U2)}`);
    expect(props.onUndoTurn).not.toHaveBeenCalled();
    expect(forkCalls).toEqual([
      { path: '/api/v2/agents/p1/sessions/s1/fork', body: { at: U2, in_place: true } },
    ]);
    expect(props.onOpenSession).not.toHaveBeenCalled();
    expect(injectCalls).toHaveLength(1);
    const [, content, target, , attachments, sid, pinned, skill] = injectCalls[0];
    expect([content, target, sid, pinned]).toEqual([`${ATT}new words`, 'codex', 's1', true]);
    expect(attachments).toBeUndefined();
    expect(skill).toBeUndefined();
    expect(injectCalls[0][13]).toBeUndefined(); // an ordinary send
    // The old message and its answer are gone, the edited one is there once,
    // also after the event for the same cut arrives.
    await act(async () => { emitWs('chat.rewound', rewound(U2)); });
    expect(bubbles()).toHaveLength(2);
    expect(bubbles()[1]).toContain('new words');
    expect(q('agent-message')).toHaveLength(1);
    expect(q('message-editor-input')).toHaveLength(0);
  });

  it('the event before the answer: the same single cut', async () => {
    seed([user('first', U1), reply('one', A1), user('second', U2), reply('two', A2)]);
    forkResponder = async () => {
      emitWs('chat.rewound', rewound(U2));
      return { session_id: 's1', session_uuid: 's1', target: null };
    };
    await mount();
    await openEditorOn(1, 'edited');
    await sendEdit();
    expect(bubbles()).toEqual(['first', 'edited']);
  });

  it('editing the first message leaves only the edited one', async () => {
    seed([user('first', U1), reply('one', A1)]);
    forkResponder = () => ({ session_id: 's1', session_uuid: 's1', target: null });
    await mount();
    await openEditorOn(0, 'edited');
    await sendEdit();
    expect(bubbles()).toEqual(['edited']);
    expect(q('agent-message')).toHaveLength(0);
  });

  it('the user opened another session while the cut ran: it is sent, and nothing is drawn in the open one', async () => {
    seed([user('first', U1), reply('one', A1)]);
    let answer: (v: unknown) => void = () => {};
    forkResponder = () => new Promise((resolve) => { answer = resolve; });
    injectMessageMock = async () => { throw new Error('boom'); };
    const props = await mount();
    await openEditorOn(0, 'edited');
    await sendEdit();
    await mount({ ...props, sessionId: 's2' });
    expect(bubbles()).toEqual(['first']); // s2's own history (same seed)
    await act(async () => answer({ session_id: 's1', session_uuid: 's1', target: null }));
    await flushEffects();
    expect(injectCalls[0][5]).toBe('s1');
    expect(bubbles()).toEqual(['first']);
    expect(composer().value).toBe('');
    // The send failed: the words wait in s1's own composer.
    await mount({ ...props, sessionId: 's1' });
    expect(composer().value).toBe('edited');
  });

  it('409 → the busy toast, nothing is cut, the editor stays with the text, nothing is sent', async () => {
    seed([user('first', U1), reply('one', A1)]);
    const { ApiError } = await import('../config');
    forkResponder = () => { throw new ApiError(409, 'session_running'); };
    const props = await mount();
    await openEditorOn(0, 'changed');
    await act(async () => {
      (container.querySelector('[data-testid="message-editor-send"]') as HTMLButtonElement).click();
    });
    await flushEffects();
    expect(forkCalls).toHaveLength(1);
    expect(container.querySelector('[data-testid="chat-action-toast"]')?.textContent).toBe('Running. Stop it to edit');
    const input = container.querySelector('[data-testid="message-editor-input"]') as HTMLTextAreaElement;
    expect(input.value).toBe('changed');
    expect(q('agent-message')).toHaveLength(1);
    expect(props.onOpenSession).not.toHaveBeenCalled();
    expect(injectCalls).toHaveLength(0);
  });

  it('files changed after the message → 065’s sheet first; the cut waits for it (restore → cut → send)', async () => {
    seed([user('first', U1), reply('one', A1)]);
    historyTurnResponse = {
      status: 'watching', session_id: 's1',
      files: [{ path: 'notes.md', kind: 'modify', clean: true, current_sha: 't', turn_sha: 't', before_sha: 'b' }],
      no_history: 0,
    };
    const props = await mount();
    await openEditorOn(0, 'again');
    await act(async () => {
      (container.querySelector('[data-testid="message-editor-send"]') as HTMLButtonElement).click();
    });
    await flushEffects();
    expect(forkCalls).toHaveLength(0);
    const onUndoTurn = props.onUndoTurn as ReturnType<typeof vi.fn>;
    expect(onUndoTurn).toHaveBeenCalledTimes(1);
    const ref = onUndoTurn.mock.calls[0][0];
    expect(ref.sessionId).toBe('s1');
    expect(ref.fromTs).toBe(U1);
    expect(typeof ref.toTs).toBe('string');
    // The editor is still there behind the sheet (× returns to it).
    expect(container.querySelector('[data-testid="message-editor-input"]')).not.toBeNull();
    // The sheet restored everything checked: now cut, then send.
    expect(q('agent-message')).toHaveLength(1);
    await act(async () => ref.edit.onProceed());
    await flushEffects();
    expect(forkCalls).toHaveLength(1);
    expect(forkCalls[0].body).toEqual({ at: U1, in_place: true });
    expect(injectCalls).toHaveLength(1);
  });

  it('memory-only changes or unavailable history open no sheet', async () => {
    seed([user('first', U1), reply('one', A1)]);
    historyTurnResponse = {
      status: 'unavailable', session_id: 's1',
      files: [{ path: 'notes.md', kind: 'modify' }], no_history: 0,
    };
    const props = await mount();
    await openEditorOn(0);
    await act(async () => {
      (container.querySelector('[data-testid="message-editor-send"]') as HTMLButtonElement).click();
    });
    await flushEffects();
    expect(props.onUndoTurn).not.toHaveBeenCalled();
    expect(forkCalls).toHaveLength(1);
    // Unchanged text still sends.
    expect(forkCalls[0].body.at).toBe(U1);
  });

  describe('spec 196 D1: undo everything since a message', () => {
    it('the glyph sits last in the user row and opens the sheet for this message to now', async () => {
      historyStatusResponse = { status: 'watching', has_changes: true };
      seed([user('first', U1), reply('one', A1), user('second', U2), reply('two', A2)]);
      const props = await mount();
      const undo = q('message-undo-since');
      expect(undo).toHaveLength(2);
      expect(undo[0]).toHaveAttribute('aria-label', 'Undo changes since this message');
      const ids = Array.from(q('message-actions')[0].querySelectorAll('button')).map((b) => b.getAttribute('data-testid'));
      expect(ids).toEqual(['user-message-copy', 'message-edit', 'message-undo-since']);
      // never on agent rows
      for (const a of Array.from(container.querySelectorAll('.chat-agent-name')).map((n) => n.closest('.group')!)) {
        expect(a.querySelector('[data-testid="message-undo-since"]')).toBeNull();
      }
      await act(async () => undo[0].click());
      // No rewind, no fork, no second dialog: the existing sheet, open-ended.
      expect(props.onUndoTurn).toHaveBeenCalledWith({ sessionId: 's1', fromTs: U1, toTs: null, since: true });
      expect(forkCalls).toHaveLength(0);
    });

    it('hidden while the session runs, without history, or without a sheet to open', async () => {
      historyStatusResponse = { status: 'watching', has_changes: true };
      seed([user('first', U1), reply('one', A1)]);
      await mount({ agentStatus: 'running' as never });
      expect(q('message-undo-since')).toHaveLength(0);

      __clearChatHistoryCacheForTests();
      await mount({ sessionId: 's2', onUndoTurn: undefined });
      expect(q('message-undo-since')).toHaveLength(0);
    });

    it('hidden when the project has no recorded change or history is not watching', async () => {
      historyStatusResponse = { status: 'watching', has_changes: false };
      seed([user('first', U1), reply('one', A1)]);
      await mount();
      expect(q('message-undo-since')).toHaveLength(0);
    });

    it('hidden while history is still building', async () => {
      historyStatusResponse = { status: 'building', has_changes: true };
      seed([user('first', U1), reply('one', A1)]);
      await mount();
      expect(q('message-undo-since')).toHaveLength(0);
    });
  });

  it('a failed send after the cut puts the words in the composer, after a draft', async () => {
    seed([user('first', U1), reply('one', A1)]);
    injectMessageMock = async () => { throw new Error('boom'); };
    await mount();
    await act(async () => { typeInComposer('my draft'); });
    await openEditorOn(0, 'edited words');
    await sendEdit();
    expect(injectCalls).toHaveLength(1);
    expect(container.textContent).toContain('Failed to send message');
    // The editor closed; the one textarea left is the composer.
    expect(container.querySelectorAll('textarea')).toHaveLength(1);
    expect(composer().value).toMatch(/^my draft\n+edited words$/);
  });

  it('the cut happened but its answer was lost: the words go to the composer', async () => {
    seed([user('first', U1), reply('one', A1)]);
    forkResponder = async () => {
      emitWs('chat.rewound', rewound(U1));
      throw new Error('network');
    };
    await mount();
    await openEditorOn(0, 'edited words');
    await sendEdit();
    expect(injectCalls).toHaveLength(0);
    expect(composer().value).toBe('edited words');
  });

  describe('chat.rewound in a window that did not edit', () => {
    const cutTail = { data: [user('first', U1), reply('one', A1)], total: 2 };

    it('drops the rows from the cut on; another session keeps its own', async () => {
      seed([user('first', U1), reply('one', A1), user('second', U2), reply('two', A2)]);
      await mount();
      await act(async () => { emitWs('chat.rewound', rewound(U2, 'other')); });
      expect(bubbles()).toEqual(['first', 'second']);
      await act(async () => { emitWs('chat.rewound', rewound(U2)); });
      expect(bubbles()).toEqual(['first']);
      expect(q('agent-message')).toHaveLength(1);
    });

    it('a row it has not loaded: everything goes and the history is read again, also while a turn runs', async () => {
      seed([user('second', U2), reply('two', A2)]);
      await mount({ agentStatus: 'running' as never });
      let release: () => void = () => {};
      chatResponseGate = new Promise((resolve) => { release = resolve; });
      chatInitialResponse = { data: [user('edited', U2)], total: 1 };
      await act(async () => { emitWs('chat.rewound', rewound(U1)); });
      expect(bubbles()).toEqual([]);
      // The new turn's own row arrives first and must not stop the answer.
      await act(async () => {
        emitWs('chat.user_message', { project_id: 'p1', session_id: 's1', nonce: 'x', content: 'live', timestamp: A2 });
      });
      await act(async () => { release(); });
      await flushEffects();
      expect(bubbles()).toEqual(['edited']);
    });

    it('a history load that started before the cut is read again', async () => {
      seed([user('first', U1), reply('one', A1), user('second', U2), reply('two', A2)]);
      const before = chatInitialResponse;
      const waiting: Array<(v: typeof before) => void> = [];
      chatResponder = () => new Promise((resolve) => { waiting.push(resolve); }) as never;
      await mount();
      expect(waiting).toHaveLength(1);
      // A window with nothing on screen yet: the row is not loaded.
      await act(async () => { emitWs('chat.rewound', rewound(U2)); });
      await act(async () => waiting[0](before));
      await flushEffects();
      expect(bubbles()).toEqual([]);
      await act(async () => waiting.slice(1).forEach((w) => w(cutTail)));
      await flushEffects();
      expect(bubbles()).toEqual(['first']);
    });

    it('a refresh or an older page that started before the cut is dropped', async () => {
      const older = user('older', '2026-11-10T06:00:00+00:00');
      chatInitialResponse = { data: [user('first', U1), reply('one', A1), user('second', U2)], total: 200 };
      await mount();
      const before = chatInitialResponse;
      const waiting: Array<{ path: string; resolve: (v: typeof before) => void }> = [];
      chatResponder = (path: string) => new Promise((resolve) => { waiting.push({ path, resolve }); }) as never;
      // The refresh a worker's end fires, and "Load earlier".
      await act(async () => {
        emitWs('sub_agent.completed', { project_id: 'p1', session_id: 's1', handle: 'codex' });
      });
      const more = Array.from(container.querySelectorAll('button')).find((b) => /earlier/i.test(b.textContent ?? ''))!;
      await act(async () => { more.click(); });
      const started = waiting.splice(0);
      expect(started.some((w) => w.path.includes('offset='))).toBe(true);
      expect(started.some((w) => !w.path.includes('offset='))).toBe(true);
      await act(async () => { emitWs('chat.rewound', rewound(U2)); });
      expect(bubbles()).toEqual(['first']);
      await act(async () => started.forEach((w) => w.resolve(
        w.path.includes('offset=') ? { data: [older], total: 200 } : before)));
      await flushEffects();
      expect(bubbles()).toEqual(['first']);
      // The refresh asked again; its answer is from after the cut.
      expect(waiting.length).toBeGreaterThan(0);
      await act(async () => waiting.splice(0).forEach((w) => w.resolve(cutTail)));
      await flushEffects();
      expect(bubbles()).toEqual(['first']);
    });
  });
});


// --------------------------------------------------------------------------
// Spec 166: the pinned worker's own commands in the `/` picker
// --------------------------------------------------------------------------
describe("Spec 166: the / picker offers the pinned worker's own commands", () => {
  const TASK = {
    key: 'task planning', name: 'Task Planning', description: 'Plan.',
    source: 'project', path: '/ws/orbital/skills/task-planning/SKILL.md', dir_name: 'task-planning',
  };
  const REVIEW = {
    key: 'review', name: 'review', description: 'Review a PR (project)', source: 'worker',
    path: '', dir_name: '', invoke: '/review ', hint: '<pr>',
  };
  const IMAGEGEN = {
    key: 'imagegen', name: 'imagegen', description: 'Make images', source: 'worker',
    path: '', dir_name: '', invoke: '$imagegen ', hint: '',
  };
  const WORKERS = [{ slug: 'claude-code', name: 'Claude Code' }, { slug: 'codex', name: 'Codex' }];
  const pinnedTo = (slug: string | null): Project => ({ ...project, effective_pinned_target: slug });

  const optionNames = () =>
    Array.from(container.querySelectorAll('[data-testid="skill-option"]')).map(
      (el) => el.getAttribute('data-skill-name'),
    );
  const composerChip = () => container.querySelector('[data-testid="composer-skill-chip"]');
  const textarea = () => container.querySelector('textarea') as HTMLTextAreaElement;
  const catalogCalls = () => apiCalls.filter((p) => p.includes('/skill-catalog'));
  async function type(text: string) {
    await act(async () => { typeInComposer(text); });
    await flushEffects();
  }
  async function press(key: string) {
    const ev = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true });
    await act(async () => { textarea().dispatchEvent(ev); });
    await flushEffects();
  }
  async function frame() {
    await act(async () => { await new Promise((r) => requestAnimationFrame(() => r(null))); });
  }

  beforeEach(() => {
    skillCatalogResponder = (path) => {
      const worker = new URL(path, 'http://x').searchParams.get('worker');
      if (worker === 'claude-code') return [REVIEW, TASK];
      if (worker === 'codex') return [IMAGEGEN, TASK];
      return [TASK];
    };
  });

  it("a worker's /schedule carries the outside-Orbital warning (batch 1110 item 12)", async () => {
    const SCHEDULE = {
      key: 'schedule', name: 'schedule', description: 'Create, update, list, or run scheduled cloud agents',
      source: 'worker', path: '', dir_name: '', invoke: '/schedule ', hint: '',
    };
    skillCatalogResponder = (path) => {
      const worker = new URL(path, 'http://x').searchParams.get('worker');
      return worker === 'claude-code' ? [SCHEDULE, REVIEW, TASK] : [TASK];
    };
    await renderChat({ sessionId: 's1', agents: WORKERS, project: pinnedTo('claude-code') });
    await flushEffects();
    await type('/');
    const warnings = Array.from(container.querySelectorAll('[data-testid="skill-option-warning"]'));
    expect(warnings).toHaveLength(1);
    expect(warnings[0].textContent).toMatch(/outside Orbital/);
    const row = warnings[0].closest('[data-testid="skill-option"]');
    expect(row?.getAttribute('data-skill-name')).toBe('schedule');
  });

  it('a worker pin loads its list before the first /, with ?worker=', async () => {
    await renderChat({ sessionId: 's1', agents: WORKERS, project: pinnedTo('claude-code') });
    await flushEffects();
    expect(catalogCalls()).toEqual(['/api/v2/projects/p1/skill-catalog?worker=claude-code']);
    await type('/');
    expect(optionNames()).toContain('review');
    expect(optionNames()).toContain('Task Planning');
  });

  it('unpinned (Orbital): no prefetch, the plain catalog on /', async () => {
    await renderChat({ sessionId: 's1', agents: WORKERS, project: pinnedTo(null) });
    await flushEffects();
    expect(catalogCalls()).toEqual([]);
    await type('/');
    expect(catalogCalls()).toEqual(['/api/v2/projects/p1/skill-catalog']);
    expect(optionNames()).not.toContain('review');
  });

  it('the row shows the argument hint', async () => {
    await renderChat({ sessionId: 's1', agents: WORKERS, project: pinnedTo('claude-code') });
    await flushEffects();
    await type('/rev');
    const row = container.querySelector('[data-skill-name="review"]');
    expect(row?.querySelector('[data-testid="skill-option-hint"]')?.textContent).toBe('<pr>');
  });

  it('a pick prefills the invocation with the caret at the end, no chip, nothing sent', async () => {
    await renderChat({ sessionId: 's1', agents: WORKERS, project: pinnedTo('claude-code') });
    await flushEffects();
    await type('/rev');
    expect(optionNames()).toEqual(['review']);
    await press('Enter');
    await frame();
    expect(injectCalls).toHaveLength(0);
    expect(composerChip()).toBeNull();
    expect(textarea().value).toBe('/review ');
    expect(textarea().selectionStart).toBe(8);
    expect(textarea().selectionEnd).toBe(8);
    expect(container.querySelector('[data-testid="skill-menu"]')).toBeNull();
  });

  it('Enter sends the text verbatim through the pin, with no skill payload', async () => {
    await renderChat({ sessionId: 's1', agents: WORKERS, project: pinnedTo('claude-code') });
    await flushEffects();
    await type('/rev');
    await press('Enter');
    await type('/review 42');
    await press('Enter');
    expect(injectCalls).toHaveLength(1);
    // injectMessage(projectId, content, target, nonce, attachments, sessionId, pinned, skill)
    expect(injectCalls[0][1]).toBe('/review 42');
    expect(injectCalls[0][2]).toBe('claude-code');
    expect(injectCalls[0][6]).toBe(true);
    expect(injectCalls[0][7]).toBeUndefined();
  });

  it('picking a worker command clears a chip picked earlier', async () => {
    await renderChat({ sessionId: 's1', agents: WORKERS, project: pinnedTo('claude-code') });
    await flushEffects();
    await type('/tas');
    await press('Enter');
    expect(composerChip()?.textContent).toContain('Task Planning');
    await type('/rev');
    await press('Enter');
    expect(composerChip()).toBeNull();
    await type('/review x');
    await press('Enter');
    expect(injectCalls[0][7]).toBeUndefined();
  });

  it("a Codex pick prefills $name; the Codex pin shows Codex's list, not Claude's", async () => {
    await renderChat({ sessionId: 's1', agents: WORKERS, project: pinnedTo('claude-code') });
    await flushEffects();
    await type('/');
    expect(optionNames()).toContain('review');
    // The pin moves to Codex while the menu is open.
    await renderChat({ sessionId: 's1', agents: WORKERS, project: pinnedTo('codex') });
    await flushEffects();
    expect(optionNames()).toContain('imagegen');
    expect(optionNames()).not.toContain('review');
    await type('/ima');
    await press('Enter');
    await frame();
    expect(textarea().value).toBe('$imagegen ');
    expect(composerChip()).toBeNull();
  });
});

// ─── Spec 171 A7: manager stream deltas commit at most once per frame ──────
describe('ChatView: manager stream deltas coalesce per frame (spec 171 A7)', () => {
  // A hand-driven frame clock: queued callbacks run only when the test says.
  const frames = new Map<number, FrameRequestCallback>();
  let nextFrame = 1;
  let rafSpy: ReturnType<typeof vi.spyOn>;
  let cafSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    frames.clear();
    rafSpy = vi.spyOn(window, 'requestAnimationFrame').mockImplementation((cb: FrameRequestCallback) => {
      const id = nextFrame++;
      frames.set(id, cb);
      return id;
    });
    cafSpy = vi.spyOn(window, 'cancelAnimationFrame').mockImplementation((id: number) => {
      frames.delete(id);
    });
    memoRenders.stream = 0;
    memoRenders.streamTexts = [];
  });

  afterEach(() => {
    rafSpy.mockRestore();
    cafSpy.mockRestore();
  });

  async function runFrame() {
    await act(async () => {
      const due = [...frames.values()];
      frames.clear();
      due.forEach((cb) => cb(performance.now()));
    });
  }

  function delta(text: string, extra: Record<string, unknown> = {}) {
    emitWs('chat.stream_delta', {
      type: 'chat.stream_delta',
      project_id: 'p1',
      session_id: 's1',
      text,
      source: 'management',
      is_final: false,
      ...extra,
    });
  }

  async function startStreaming() {
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    await runFrame(); // settle mount-time frames (textarea sizing etc.)
    memoRenders.stream = 0;
    memoRenders.streamTexts = [];
  }

  it('N deltas within one frame render once, with the full text', async () => {
    await startStreaming();
    const parts = ['## Plan', '\n\n- one', '\n- two', '\n\n```js\nx', ' = 1;\n```'];
    // One act per delta: each WebSocket message is its own task in the app.
    for (const p of parts) await act(async () => { delta(p); });
    expect(memoRenders.stream).toBe(0);

    await runFrame();
    expect(memoRenders.stream).toBe(1);
    expect(memoRenders.streamTexts).toEqual([parts.join('')]);
    expect(container.textContent ?? '').toContain('two');
  });

  it('deltas across frames render once per frame and lose nothing', async () => {
    await startStreaming();
    // One act per delta: each WebSocket message is its own task in the app.
    const send = (t: string) => act(async () => { delta(t); });
    await send('alpha '); await send('beta ');
    await runFrame();
    await send('gamma ');
    await runFrame();
    await runFrame(); // an idle frame renders nothing
    await send('delta '); await send('epsilon');
    await runFrame();

    expect(memoRenders.streamTexts).toEqual([
      'alpha beta ',
      'alpha beta gamma ',
      'alpha beta gamma delta epsilon',
    ]);
    expect(container.textContent ?? '').toContain('alpha beta gamma delta epsilon');
  });

  it('the final delta flushes buffered text first: the message is the full concatenation', async () => {
    await startStreaming();
    await act(async () => { delta('first-part '); });
    await act(async () => { delta('second-part '); });
    await act(async () => {
      emitWs('chat.stream_delta', {
        type: 'chat.stream_delta', project_id: 'p1', session_id: 's1',
        text: 'last-part', source: 'management', is_final: true,
      });
    });
    await flushEffects();
    await runFrame();

    const text = container.textContent ?? '';
    expect(text).toContain('first-part second-part last-part');
    // The streaming bubble is gone: the text lives in the transcript now.
    expect(container.querySelector('.streaming-cursor')).toBeNull();
    expect(chatMessageRenders.has('first-part second-part last-part')).toBe(true);
  });

  it('a session switch before the frame drops the old session\'s buffered text', async () => {
    await startStreaming();
    await act(async () => { delta('S1-BUFFERED-TEXT'); });
    await renderChat({ agentStatus: 'running', sessionId: 's2' });
    await flushEffects();
    await runFrame();
    expect(container.textContent ?? '').not.toContain('S1-BUFFERED-TEXT');

    // The new session's own deltas still stream.
    await act(async () => { delta('S2-TEXT', { session_id: 's2' }); });
    await runFrame();
    expect(container.textContent ?? '').toContain('S2-TEXT');
    expect(container.textContent ?? '').not.toContain('S1-BUFFERED-TEXT');
  });

  it('switching away and back within the frame still drops the stale text', async () => {
    // The commit-time session check alone would let this through (s1 is viewed
    // again); the reset that clears the stream must clear the buffer too.
    await startStreaming();
    await act(async () => { delta('STALE-S1-TEXT'); });
    await renderChat({ agentStatus: 'running', sessionId: 's2' });
    await flushEffects();
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    await runFrame();
    expect(container.textContent ?? '').not.toContain('STALE-S1-TEXT');
  });

  it('unmount cancels the pending flush', async () => {
    await startStreaming();
    await act(async () => { delta('never-shown'); });
    expect(frames.size).toBeGreaterThan(0);
    await act(async () => { root.unmount(); });
    expect(frames.size).toBe(0);
    await runFrame();
    expect(memoRenders.stream).toBe(0);
    // A fresh root for the shared afterEach-less teardown.
    root = createRoot(container);
  });

  it('a keystroke during the stream does not re-render the streaming message', async () => {
    await startStreaming();
    await act(async () => { delta('streaming body'); });
    await runFrame();
    const after = memoRenders.stream;
    await act(async () => { typeInComposer('h'); });
    await act(async () => { typeInComposer('hi'); });
    expect((container.querySelector('textarea') as HTMLTextAreaElement).value).toBe('hi');
    expect(memoRenders.stream).toBe(after);
  });
});

// ─── Spec 171 A8: PinTargetSelect skips ChatView renders it is not part of ──
describe('ChatView: PinTargetSelect is memoised (spec 171 A8)', () => {
  const WORKERS = [{ slug: 'claude-code', name: 'Claude Code' }, { slug: 'codex', name: 'Codex' }];

  it('typing in the composer does not re-render PinTargetSelect', async () => {
    await renderChat({ sessionId: 's1', agents: WORKERS });
    await flushEffects();
    const before = memoRenders.pin;
    expect(before).toBeGreaterThan(0);

    await act(async () => { typeInComposer('h'); });
    await act(async () => { typeInComposer('he'); });
    await act(async () => { typeInComposer('hel'); });
    expect((container.querySelector('textarea') as HTMLTextAreaElement).value).toBe('hel');
    expect(memoRenders.pin).toBe(before);
  });

  it('a pin change still re-renders it with the new value', async () => {
    await renderChat({ sessionId: 's1', agents: WORKERS });
    await flushEffects();
    const before = memoRenders.pin;
    await act(async () => {
      (container.querySelector('[data-testid="pin-target-select"] > button') as HTMLButtonElement).click();
    });
    const option = Array.from(container.querySelectorAll('[role="option"], [role="menuitemradio"], li, button'))
      .find((el) => (el.textContent ?? '').includes('Codex')) as HTMLElement | undefined;
    expect(option).toBeDefined();
    await act(async () => { option!.click(); });
    await flushEffects();
    expect(memoRenders.pin).toBeGreaterThan(before);
    expect(sessionsPatchCalls.length).toBeGreaterThan(0);
  });
});

// Spec 185: a message sent while a WORKER of the viewed session is mid-turn
// pushes the optimistic bubble into rawMessages; the seed effect's turn-in-
// flight guard knew only the manager's status, so the wholesale reseed wiped
// every live worker bubble and tool row of the running turn. A worker of the
// viewed session with status `running` now counts as a turn in flight.
describe('Spec 185: a send while a worker is mid-turn keeps that turn on screen', () => {
  const CC = [{ slug: 'claude-code', name: 'Claude Code' }, { slug: 'codex', name: 'Codex' }];
  const firstTask = {
    role: 'user', content: 'first-task-185', source: 'user', timestamp: '2026-11-16T09:17:00.000Z',
  };

  function workerStatus(handle: string, status: string, sid = 's1') {
    const info = { handle, display_name: handle, status, awaiting_approval: false, background_commands: [] };
    if (!subAgentStatusBySession.has(sid)) subAgentStatusBySession.set(sid, new Map());
    subAgentStatusBySession.get(sid)!.set(handle, info);
    emitWs('sub_agent.status', {
      type: 'sub_agent.status', project_id: 'p1', session_id: sid, handle,
      display_name: handle, status, awaiting_approval: false, background_commands: [],
    });
  }
  function workerSays(handle: string, content: string, sid = 's1') {
    emitWs('chat.sub_agent_message', {
      type: 'chat.sub_agent_message', project_id: 'p1', session_id: sid,
      content, source: handle, timestamp: new Date().toISOString(),
    });
  }
  // The running turn: status `running`, two replies and a tool row between.
  async function liveWorkerTurn(handle: string, sid = 's1') {
    await act(async () => {
      workerStatus(handle, 'running', sid);
      workerSays(handle, 'live-reply-one', sid);
      emitWs('agent.activity', workerTool({
        source: handle, session_id: sid, tool_call_id: `t185-${handle}`,
        arguments: { file_path: 'C:/tmp/p1/live-185.txt' },
      }));
      workerSays(handle, 'live-reply-two', sid);
    });
    expect(container.textContent ?? '').toContain('live-reply-one');
    expect(container.textContent ?? '').toContain('live-reply-two');
  }
  async function sendText(text: string) {
    await act(async () => { typeInComposer(text); });
    const btn = (container.querySelector('button[aria-label="Send"]') as HTMLButtonElement | null)
      ?? ([...container.querySelectorAll('button')].find(
        (b) => (b.textContent ?? '').trim() === 'Queue',
      ) as HTMLButtonElement);
    await act(async () => {
      btn.click();
      await Promise.resolve();
      await Promise.resolve();
    });
    await flushEffects();
  }
  // The worker's tool row survived: its capsule is on screen and, expanded,
  // shows the row.
  async function expectToolRowKept() {
    const run = container.querySelector('[data-testid="agent_run"]') as HTMLElement | null;
    expect(run).toBeTruthy();
    if (!(container.textContent ?? '').includes('live-185.txt')) {
      await act(async () => { (run!.querySelector('button') as HTMLButtonElement).click(); });
    }
    expect(container.textContent ?? '').toContain('live-185.txt');
  }
  function expectInOrder(...texts: string[]) {
    const all = container.textContent ?? '';
    const at = texts.map((t) => all.indexOf(t));
    for (const i of at) expect(i).toBeGreaterThanOrEqual(0);
    for (let i = 1; i < at.length; i += 1) expect(at[i]).toBeGreaterThan(at[i - 1]);
  }

  it('pinned worker running, manager idle: the turn stays and the new message follows it', async () => {
    sessionsListResponse = [
      { session_id: 's1', session_uuid: 'u1', status: 'idle', last_terminal_event: null, pinned_target: 'claude-code' },
    ];
    injectMessageMock = async () => ({ status: 'queued' });
    chatInitialResponse = { data: [firstTask], total: 1 };
    await renderChat({ agentStatus: 'idle', sessionId: 's1', agents: CC });
    await flushEffects();
    await liveWorkerTurn('claude-code');

    await sendText('second-message-185');
    expect(injectCalls).toHaveLength(1);
    expect(injectCalls[0][2]).toBe('claude-code');

    expectInOrder('first-task-185', 'live-reply-one', 'live-reply-two', 'second-message-185');
    await expectToolRowKept();
  });

  it('dispatched worker running, manager idle (U1): the same', async () => {
    chatInitialResponse = { data: [firstTask], total: 1 };
    await renderChat({ agentStatus: 'idle', sessionId: 's1', agents: CC });
    await flushEffects();
    await liveWorkerTurn('codex');

    await sendText('second-message-185');
    expect(injectCalls).toHaveLength(1);
    expect(injectCalls[0][2]).toBeUndefined();

    expectInOrder('first-task-185', 'live-reply-one', 'live-reply-two', 'second-message-185');
    await expectToolRowKept();
  });

  it('a worker in background-running does not hold the screen: the send reseeds as before', async () => {
    chatInitialResponse = { data: [firstTask], total: 1 };
    await renderChat({ agentStatus: 'idle', sessionId: 's1', agents: CC });
    await flushEffects();
    await liveWorkerTurn('codex');
    await act(async () => { workerStatus('codex', 'background-running'); });

    await sendText('second-message-185');
    // Not in flight: history (which never held the live bubbles) seeds.
    expect(container.textContent ?? '').not.toContain('live-reply-one');
    expectInOrder('first-task-185', 'second-message-185');
  });

  it('R2: the turn ends (idle, then the terminal event): one refetch, and history seeds', async () => {
    chatInitialResponse = { data: [firstTask], total: 1 };
    await renderChat({ agentStatus: 'idle', sessionId: 's1', agents: CC });
    await flushEffects();
    await liveWorkerTurn('codex');
    await sendText('second-message-185');

    chatInitialResponse = {
      data: [
        firstTask,
        { role: 'assistant', content: 'persisted-turn-one', source: 'sub_agent', sub_agent_handle: 'codex',
          sub_agent_tool_rows: [], timestamp: '2026-11-16T09:20:00.000Z', session_id: 's1' },
        { role: 'user', content: 'second-message-185', source: 'user', timestamp: '2026-11-16T09:21:00.000Z' },
      ],
      total: 3,
    };
    const before = apiWithTotalCalls.length;
    await act(async () => { workerStatus('codex', 'idle'); });
    await act(async () => {
      emitWs('sub_agent.completed', {
        type: 'sub_agent.completed', project_id: 'p1', session_id: 's1', handle: 'codex', summary: 'done',
      });
    });
    await flushEffects();

    expect(apiWithTotalCalls.length - before).toBe(1);
    expect(container.textContent ?? '').toContain('persisted-turn-one');
    expect(container.textContent ?? '').not.toContain('live-reply-one');
    expectInOrder('first-task-185', 'persisted-turn-one', 'second-message-185');
  });

  it('R2: two chained turns stay complete throughout and seed after the last terminal', async () => {
    chatInitialResponse = { data: [firstTask], total: 1 };
    await renderChat({ agentStatus: 'idle', sessionId: 's1', agents: CC });
    await flushEffects();
    await liveWorkerTurn('codex');
    await sendText('second-message-185');

    // Turn one ends; its refetch is held while the queued message starts
    // turn two, so it lands with the worker running again and is skipped.
    const turnOne = { role: 'assistant', content: 'persisted-turn-one', source: 'sub_agent',
      sub_agent_handle: 'codex', sub_agent_tool_rows: [], timestamp: '2026-11-16T09:20:00.000Z', session_id: 's1' };
    const second = { role: 'user', content: 'second-message-185', source: 'user', timestamp: '2026-11-16T09:21:00.000Z' };
    chatInitialResponse = { data: [firstTask, turnOne, second], total: 3 };
    let release!: () => void;
    chatResponseGate = new Promise<void>((r) => { release = r; });
    await act(async () => { workerStatus('codex', 'idle'); });
    await act(async () => {
      emitWs('sub_agent.completed', {
        type: 'sub_agent.completed', project_id: 'p1', session_id: 's1', handle: 'codex', summary: 'one',
      });
    });
    await act(async () => { workerStatus('codex', 'running'); });
    release();
    chatResponseGate = null;
    await flushEffects();
    expectInOrder('live-reply-one', 'live-reply-two', 'second-message-185');

    await act(async () => { workerSays('codex', 'live-turn-two-reply'); });
    expectInOrder('live-reply-one', 'live-reply-two', 'second-message-185', 'live-turn-two-reply');

    // Turn two ends: this refetch lands with the worker idle and seeds.
    const turnTwo = { role: 'assistant', content: 'persisted-turn-two', source: 'sub_agent',
      sub_agent_handle: 'codex', sub_agent_tool_rows: [], timestamp: '2026-11-16T09:23:00.000Z', session_id: 's1' };
    chatInitialResponse = { data: [firstTask, turnOne, second, turnTwo], total: 4 };
    const before = apiWithTotalCalls.length;
    await act(async () => { workerStatus('codex', 'idle'); });
    await act(async () => {
      emitWs('sub_agent.completed', {
        type: 'sub_agent.completed', project_id: 'p1', session_id: 's1', handle: 'codex', summary: 'two',
      });
    });
    await flushEffects();
    expect(apiWithTotalCalls.length - before).toBe(1);
    expectInOrder('first-task-185', 'persisted-turn-one', 'second-message-185', 'persisted-turn-two');
    expect(container.textContent ?? '').not.toContain('live-turn-two-reply');
  });

  it('R1: opening a session with a cached page while its worker runs renders the fetched page', async () => {
    const roundTwo = { role: 'user', content: 'round-two-185', source: 'user', timestamp: '2026-11-16T09:30:00.000Z' };
    // Visit s1 once (caches a one-row page), then s2.
    chatInitialResponse = { data: [firstTask], total: 1 };
    await renderChat({ agentStatus: 'idle', sessionId: 's1', agents: CC });
    await flushEffects();
    chatInitialResponse = { data: [], total: 0 };
    await renderChat({ agentStatus: 'idle', sessionId: 's2', agents: CC });
    await flushEffects();

    // Back to s1, whose worker is running; the fetch is held.
    chatInitialResponse = { data: [firstTask, roundTwo], total: 2 };
    let release!: () => void;
    chatResponseGate = new Promise<void>((r) => { release = r; });
    await renderChat({ agentStatus: 'idle', sessionId: 's1', agents: CC });
    await flushEffects();
    // The cached page painted (the worker's status was not known yet).
    expect(container.textContent ?? '').toContain('first-task-185');
    // The status arrives after the paint.
    await act(async () => { workerStatus('codex', 'running'); });
    release();
    chatResponseGate = null;
    await flushEffects();

    expect(container.textContent ?? '').toContain('round-two-185');
  });

  it('R4: switching sessions mid-turn shows the other session, painted from its cache', async () => {
    // Visit s2 once so it is cached.
    chatInitialResponse = {
      data: [{ role: 'user', content: 's2-only-185', source: 'user', timestamp: '2026-11-16T08:00:00.000Z' }],
      total: 1,
    };
    await renderChat({ agentStatus: 'idle', sessionId: 's2', agents: CC });
    await flushEffects();
    // s1: its worker is mid-turn.
    chatInitialResponse = { data: [firstTask], total: 1 };
    await renderChat({ agentStatus: 'idle', sessionId: 's1', agents: CC });
    await flushEffects();
    await liveWorkerTurn('codex');

    // Switch to s2 with its fetch held: s1's running worker is not s2's, so
    // s2's cached page paints at once, and none of s1's turn is left on it.
    chatInitialResponse = {
      data: [{ role: 'user', content: 's2-only-185', source: 'user', timestamp: '2026-11-16T08:00:00.000Z' }],
      total: 1,
    };
    let release!: () => void;
    chatResponseGate = new Promise<void>((r) => { release = r; });
    await renderChat({ agentStatus: 'idle', sessionId: 's2', agents: CC });
    expect(container.textContent ?? '').toContain('s2-only-185');
    expect(container.textContent ?? '').not.toContain('live-reply-one');
    release();
    chatResponseGate = null;
    await flushEffects();
    expect(container.textContent ?? '').toContain('s2-only-185');
    expect(container.textContent ?? '').not.toContain('live-reply-one');
    expect(container.textContent ?? '').not.toContain('first-task-185');
  });
});

// ---------------------------------------------------------------------------
// Spec 195: dispatched agents as cards, their live steps out of the column.
// ---------------------------------------------------------------------------
describe('Spec 195: dispatch cards (live)', () => {
  const NOW = () => new Date().toISOString();
  function dispatched(handle: string, dispatchId: string, initiator = 'management_agent', preview?: string) {
    emitWs('sub_agent.dispatched', {
      type: 'sub_agent.dispatched', project_id: 'p1', session_id: 's1', handle, initiator,
      dispatch_id: dispatchId, ...(preview ? { preview } : {}),
    });
  }
  function tool(handle: string, dispatchId: string | undefined, id: string, file: string, initiator: string | undefined = 'management_agent') {
    emitWs('agent.activity', workerTool({
      source: handle, tool_call_id: id, arguments: { file_path: file },
      ...(dispatchId ? { dispatch_id: dispatchId } : {}), ...(initiator ? { initiator } : {}),
    }));
  }
  function said(handle: string, dispatchId: string | undefined, content: string, initiator: string | undefined = 'management_agent') {
    emitWs('chat.sub_agent_message', {
      type: 'chat.sub_agent_message', project_id: 'p1', session_id: 's1', content, source: handle,
      timestamp: NOW(), ...(dispatchId ? { dispatch_id: dispatchId } : {}), ...(initiator ? { initiator } : {}),
    });
  }
  function completed(handle: string) {
    emitWs('sub_agent.completed', { type: 'sub_agent.completed', project_id: 'p1', session_id: 's1', handle, summary: '' });
  }
  const cards = () => Array.from(container.querySelectorAll('[data-testid="dispatch-card"]'));
  /** The conversation's top-level rows, as a signature: cards by handle, bubbles by speaker. */
  function signature(): string[] {
    const out: string[] = [];
    container.querySelectorAll('[data-testid="dispatch-card"], [data-testid="user-message"], [data-testid="agent-message"], [data-testid="agent_run"]').forEach((el) => {
      if (el.closest('[data-testid="dispatch-card-inplace"]')) return;
      const id = el.getAttribute('data-testid');
      if (id === 'dispatch-card') out.push(`card:${el.getAttribute('data-handle')}:${el.getAttribute('data-status')}`);
      else out.push(id ?? '?');
    });
    return out;
  }

  it('two agents streaming at once: two cards, no worker rows in the conversation', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await act(async () => {
      dispatched('claude-code', 'd1', 'management_agent', '统计三家品牌在华东的门店数和近一年增速');
      dispatched('codex', 'd2', 'management_agent', '汇总小红书和大众点评上关于三家品牌的口碑关键词');
      tool('claude-code', 'd1', 'a1', 'stores.csv');
      tool('codex', 'd2', 'b1', 'buzz.csv');
      tool('claude-code', 'd1', 'a2', 'stores2.csv');
      tool('codex', 'd2', 'b2', 'buzz2.csv');
    });
    expect(cards()).toHaveLength(2);
    expect(cards().map((c) => c.getAttribute('data-status'))).toEqual(['running', 'running']);
    expect(container.textContent).toContain('统计三家品牌在华东的门店数和近一年增速');
    // No worker capsule, header or row anywhere in the column.
    expect(capsules()).toHaveLength(0);
    expect(container.querySelectorAll('[data-testid="tool-call-row"]')).toHaveLength(0);
    expect(container.textContent).not.toContain('stores.csv');
  });

  it('an event that beats its dispatched event opens the card; the event then names it', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await act(async () => {
      tool('codex', 'd9', 'b1', 'early.csv');
      dispatched('codex', 'd9', 'management_agent', 'brief title');
    });
    expect(cards()).toHaveLength(1);
    expect(cards()[0].getAttribute('data-card-id')).toBe('d9');
    expect(container.textContent).toContain('brief title');
  });

  it('the reply lands right under its own card, before the next card', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await act(async () => {
      dispatched('claude-code', 'd1');
      dispatched('codex', 'd2');
      tool('claude-code', 'd1', 'a1', 'a.csv');
      said('claude-code', 'd1', 'stores are counted');
      completed('claude-code');
    });
    await flushEffects();
    expect(signature()).toEqual(['card:claude-code:completed', 'agent-message', 'card:codex:running']);
    expect(container.textContent).toContain('stores are counted');
  });

  it('a worker\'s own dispatch keeps its reply folded in the card', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await act(async () => {
      dispatched('codex', 'd3', 'worker:claude-code', 'run the tests');
      said('codex', 'd3', 'all green', 'worker:claude-code');
      completed('codex');
    });
    await flushEffects();
    expect(signature()).toEqual(['card:codex:completed']);
    expect(container.textContent).not.toContain('all green');
  });

  it('the user\'s own pinned chat stays inline', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await act(async () => {
      dispatched('codex', 'd4', 'user_pinned');
      tool('codex', 'd4', 'c1', 'pinned.csv', 'user_pinned');
    });
    expect(cards()).toHaveLength(0);
    expect(capsules()).toHaveLength(1);
  });

  it('a worker\'s own turn (no dispatch on the event) after its card ended renders inline', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await act(async () => {
      dispatched('claude-code', 'd5');
      said('claude-code', 'd5', 'started the build');
      completed('claude-code');
    });
    await act(async () => {
      tool('claude-code', undefined, 'z1', 'build.log', '');
    });
    expect(cards()).toHaveLength(1);
    expect(capsules()).toHaveLength(1);
  });

  it('opening a card hands the panel its target; without a panel it opens in place', async () => {
    const opened: WorkerPanelTarget[] = [];
    await renderChat({ sessionId: 's1', onOpenWorker: (t) => opened.push(t) });
    await flushEffects();
    await act(async () => {
      dispatched('codex', 'd6');
      tool('codex', 'd6', 'c1', 'x.csv');
    });
    await act(async () => {
      (container.querySelector('[data-testid="dispatch-card-row"]') as HTMLButtonElement).click();
    });
    expect(opened).toEqual([{ kind: 'card', cardId: 'd6', dispatchId: 'd6', handle: 'codex' }]);
    expect(container.querySelector('[data-testid="dispatch-card-inplace"]')).toBeNull();

    root.unmount();
    root = createRoot(container);
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await act(async () => {
      dispatched('codex', 'd7');
      tool('codex', 'd7', 'c1', 'inplace.csv');
    });
    await act(async () => {
      (container.querySelector('[data-testid="dispatch-card-row"]') as HTMLButtonElement).click();
    });
    expect(container.querySelector('[data-testid="dispatch-card-inplace"]')).not.toBeNull();
    expect(container.textContent).toContain('inplace.csv');
  });

  it('a worker\'s tile hides while its own card is running; a working agent no card stands for keeps its tile', async () => {
    subAgentStatusBySession.set('s1', new Map([
      ['codex', { handle: 'codex', display_name: 'Codex', status: 'running', background_commands: [] }],
    ]));
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    expect(container.querySelector('[data-testid="sub-agent-chip-codex"]')).not.toBeNull();
    await act(async () => {
      dispatched('codex', 'd8');
    });
    // Codex's card carries its dot and stop: no second status for it.
    expect(container.querySelector('[data-testid="sub-agent-status-bar"]')).toBeNull();
    const claude = { handle: 'claude-code', display_name: 'Claude Code', status: 'running', background_commands: [] };
    subAgentStatusBySession.get('s1')!.set('claude-code', claude);
    await act(async () => {
      emitWs('sub_agent.status', {
        type: 'sub_agent.status', project_id: 'p1', session_id: 's1', handle: 'claude-code',
        display_name: 'Claude Code', status: 'running', awaiting_approval: false, background_commands: [],
      });
    });
    const bar = container.querySelector('[data-testid="sub-agent-status-bar"]');
    expect(bar).not.toBeNull();
    expect(bar!.querySelector('[data-testid="sub-agent-chip-claude-code"]')).not.toBeNull();
    expect(bar!.querySelector('[data-testid="sub-agent-chip-codex"]')).toBeNull();
  });

  it('after a card ended, a background agent shows its tile and stop; idle agents stay hidden', async () => {
    subAgentStatusBySession.set('s1', new Map([
      ['claude-code', { handle: 'claude-code', display_name: 'Claude Code', status: 'background-running', background_commands: ['npm run build'] }],
      ['codex', { handle: 'codex', display_name: 'Codex', status: 'idle', background_commands: [] }],
    ]));
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await act(async () => {
      dispatched('codex', 'd9');
      completed('codex');
    });
    await flushEffects();
    expect(cards()).toHaveLength(1);
    const bar = container.querySelector('[data-testid="sub-agent-status-bar"]');
    expect(bar).not.toBeNull();
    expect(bar!.querySelector('[data-testid="sub-agent-badge-claude-code"]')?.getAttribute('data-state'))
      .toBe('background-running');
    expect(bar!.querySelector('[data-testid="sub-agent-stop-claude-code"]')).not.toBeNull();
    expect(bar!.querySelector('[data-testid="sub-agent-chip-codex"]')).toBeNull();
  });

  it('stopping that background agent keeps the "stopped" note after its tile leaves', async () => {
    subAgentStatusBySession.set('s1', new Map([
      ['claude-code', { handle: 'claude-code', display_name: 'Claude Code', status: 'background-running', background_commands: ['npm run build'] }],
    ]));
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await act(async () => {
      dispatched('codex', 'd11');
      completed('codex');
    });
    await flushEffects();
    await act(async () => {
      (container.querySelector('[data-testid="sub-agent-stop-claude-code"]') as HTMLButtonElement).click();
    });
    await act(async () => {
      (document.querySelector('[data-testid="sub-agent-stop-confirm-button"]') as HTMLButtonElement).click();
    });
    await flushEffects();
    expect(subAgentStopCalls).toEqual(['/api/v2/agents/p1/sub-agents/claude-code/stop?session_id=s1']);
    // The agent is idle now: its tile left the line, the result note stays.
    expect(container.querySelector('[data-testid="sub-agent-chip-claude-code"]')).toBeNull();
    expect(container.querySelector('[data-testid="sub-agent-stop-result"]')).not.toBeNull();
  });

  it('a worker\'s approval shows that worker\'s mark, and its card turns amber', async () => {
    await renderChat({ sessionId: 's1', agents: [{ slug: 'codex', name: 'Codex' }] });
    await flushEffects();
    await act(async () => {
      dispatched('codex', 'd10');
      emitWs('approval.request', {
        type: 'approval.request', project_id: 'p1', session_id: 's1', what: 'Sub-agent codex requests approval',
        tool_name: 'shell', tool_call_id: 'perm1', tool_args: { command: 'pip install x' }, recent_activity: [],
        source: 'codex',
      });
    });
    const asker = container.querySelector('[data-testid="approval-asker"]');
    expect(asker?.getAttribute('data-agent')).toBe('codex');
    expect(container.querySelector('[data-testid="dispatch-card-mark"]')?.getAttribute('data-dot')).toBe('needs-you');
  });

  const QUESTION = {
    what: 'Sub-agent codex asks: 用哪个分支？', tool_name: 'question', tool_call_id: 'ask-1',
    tool_args: { prompt: '用哪个分支？' }, recent_activity: [], source: 'codex', kind: 'question',
  };

  it('a worker\'s question arrives live as the answer card, with its mark, and its card turns amber', async () => {
    await renderChat({ sessionId: 's1', agents: [{ slug: 'codex', name: 'Codex' }] });
    await flushEffects();
    await act(async () => {
      dispatched('codex', 'd11');
      emitWs('approval.request', { type: 'approval.request', project_id: 'p1', session_id: 's1', ...QUESTION });
    });
    expect(container.textContent).toContain('用哪个分支？');
    expect(container.querySelector('input[placeholder="Your answer"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="approval-asker"]')?.getAttribute('data-agent')).toBe('codex');
    expect(container.querySelector('[data-testid="dispatch-card-mark"]')?.getAttribute('data-dot')).toBe('needs-you');
  });

  it('a worker\'s open question comes back after a reload', async () => {
    pendingApprovalResponder = (path) =>
      path.includes('session_id=s1') ? { pending: true, ...QUESTION } : { pending: false };
    await renderChat({ sessionId: 's1', agents: [{ slug: 'codex', name: 'Codex' }] });
    await flushEffects();
    await flushEffects();
    expect(container.textContent).toContain('用哪个分支？');
    expect(container.querySelector('input[placeholder="Your answer"]')).not.toBeNull();
    pendingApprovalResponder = () => ({ pending: false });
  });

  it('a pinned message queued behind a task shows a clock until its dispatch goes out', async () => {
    injectMessageMock = async () => ({ status: 'queued_behind', handle: 'codex', dispatch_id: 'q1', position: 1 });
    await renderChat({ sessionId: 's1', project: { ...project, effective_pinned_target: 'codex' } as Project, agents: [{ slug: 'codex', name: 'Codex' }] });
    await flushEffects();
    await act(async () => { typeInComposer('footer page numbers'); });
    await act(async () => {
      (container.querySelector('button[aria-label="Send"]') as HTMLButtonElement).click();
      await Promise.resolve();
      await Promise.resolve();
    });
    await flushEffects();
    expect(container.querySelector('[data-testid="queued-clock"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="queued-clock"]')?.getAttribute('aria-label')).toContain('Codex');
    await act(async () => { dispatched('codex', 'q1', 'user_pinned'); });
    expect(container.querySelector('[data-testid="queued-clock"]')).toBeNull();
  });

  it('a queue drop clears the clock too', async () => {
    injectMessageMock = async () => ({ status: 'queued_behind', handle: 'codex', dispatch_id: 'q2', position: 1 });
    await renderChat({ sessionId: 's1', project: { ...project, effective_pinned_target: 'codex' } as Project });
    await flushEffects();
    await act(async () => { typeInComposer('second'); });
    await act(async () => {
      (container.querySelector('button[aria-label="Send"]') as HTMLButtonElement).click();
      await Promise.resolve();
      await Promise.resolve();
    });
    await flushEffects();
    expect(container.querySelector('[data-testid="queued-clock"]')).not.toBeNull();
    await act(async () => {
      emitWs('sub_agent.queue_dropped', { type: 'sub_agent.queue_dropped', project_id: 'p1', session_id: 's1', handle: 'codex', dispatch_id: 'q2' });
    });
    expect(container.querySelector('[data-testid="queued-clock"]')).toBeNull();
  });

  it('the live view and the reloaded view agree on a parallel run', async () => {
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    await act(async () => {
      dispatched('claude-code', 's1:aa', 'management_agent', 'stores');
      dispatched('codex', 's1:bb', 'management_agent', 'buzz');
      tool('claude-code', 's1:aa', 'a1', 'a.csv');
      tool('codex', 's1:bb', 'b1', 'b.csv');
      said('claude-code', 's1:aa', 'stores done');
      completed('claude-code');
    });
    await flushEffects();
    const live = signature();

    root.unmount();
    root = createRoot(container);
    __clearChatHistoryCacheForTests();
    const T = '2026-11-24T10:00:00Z';
    const marker = (h: string, id: string, preview: string) => ({
      role: 'system', source: 'daemon', timestamp: T,
      content: `[Sub-agent] Message sent to ${h}: "${preview}". Transcript: /t/${h}.jsonl`,
      _meta: { dispatch_id: id, handle: h, transcript_path: `/t/${h}.jsonl`, initiator: 'management_agent' },
    });
    const runRow = (h: string, reply: string, inFlight: boolean) => ({
      role: 'assistant', source: 'sub_agent', sub_agent_handle: h, timestamp: T, content: inFlight ? '' : reply,
      sub_agent_tool_rows: [], sub_agent_stream: [
        { kind: 'tool', name: 'Read', timestamp: T, duration_seconds: 1, tool_call_id: `${h}-1` },
        ...(inFlight ? [] : [{ kind: 'message', content: reply, timestamp: T }]),
      ], ...(inFlight ? { sub_agent_in_flight: true } : {}),
    });
    chatInitialResponse = {
      data: [
        marker('claude-code', 's1:aa', 'stores'), runRow('claude-code', 'stores done', false),
        marker('codex', 's1:bb', 'buzz'), runRow('codex', '', true),
        { role: 'system', source: 'daemon', timestamp: T,
          content: '[Sub-agent] claude-code completed. Summary: stores done. Transcript: /t.jsonl.',
          _meta: { event: 'sub_agent_terminal', kind: 'completed', reply: 'stores done' } },
      ],
      total: 5,
    };
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    expect(signature()).toEqual(live);
    expect(live).toEqual(['card:claude-code:completed', 'agent-message', 'card:codex:running']);
  });
});

// Batch 1124 (specs 195 × 197): while the session is pinned to a limited
// agent, a later limit row of ANOTHER agent (an Orbital dispatch that was
// already running when the user pinned) must not take the switch button off
// the pinned agent's own row.
describe('Batch 1124: the usage-limit switch button with dispatch cards', () => {
  const soon = () => new Date(Date.now() + 3 * 3600_000).toISOString();
  const limitedQuota = (agent: string) => ({
    agent, observed_at: new Date().toISOString(), plan: null, limited: true, windows: [], resets_at: soon(),
  });
  const limitRow = (handle: string, ts: string) => {
    const content = `[Sub-agent] ${handle} stopped with error: Usage limit reached; reset time unknown. Error: You've hit your usage limit. Transcript: /t/${handle}.jsonl`;
    return {
      role: 'system', source: 'management', content, timestamp: ts,
      _meta: { event: 'sub_agent_terminal', kind: 'error', reason: 'usage_limit', resets_at: soon(), display_content: content },
    };
  };
  const AGENTS = [
    { slug: 'claude-code', name: 'Claude Code' },
    { slug: 'codex', name: 'Codex' },
    { slug: 'pi', name: 'Pi' },
  ];

  afterEach(() => { setAgentAvailability([]); });

  it('the pinned agent keeps its button; the dispatched agent\'s limit row has none', async () => {
    setAgentAvailability([
      { slug: 'claude-code', name: 'Claude Code', installed: true, ready: true, quota: limitedQuota('claude-code') },
      { slug: 'codex', name: 'Codex', installed: true, ready: true, quota: limitedQuota('codex') },
      { slug: 'pi', name: 'Pi', installed: true, ready: true },
    ]);
    sessionsListResponse = [
      { session_id: 's1', session_uuid: 's1', status: 'idle', last_terminal_event: null, pinned_target: 'claude-code' },
    ];
    const marker = {
      role: 'system', source: 'management', timestamp: '2026-11-24T10:00:01Z',
      content: '[Sub-agent] Message sent to codex: "汇总口碑关键词". Transcript: /t/codex.jsonl',
      _meta: { dispatch_id: 's1:d1', handle: 'codex', transcript_path: '/t/codex.jsonl', initiator: 'management_agent' },
    };
    const rows = [
      { role: 'user', content: 'split the work', source: 'user', timestamp: '2026-11-24T10:00:00Z' },
      marker,
      { role: 'user', content: 'hi claude', source: 'user', target: 'claude-code', timestamp: '2026-11-24T10:00:02Z' },
      limitRow('claude-code', '2026-11-24T10:00:03Z'),
      limitRow('codex', '2026-11-24T10:00:04Z'),
    ];
    chatInitialResponse = { data: rows, total: rows.length };
    await renderChat({ sessionId: 's1', agents: AGENTS });
    await flushEffects();

    const limitRows = Array.from(container.querySelectorAll('[data-testid="usage-limit-row"]'));
    expect(limitRows).toHaveLength(2);
    // The codex card is there and shows the failure; its row carries no button.
    const card = container.querySelector('[data-testid="dispatch-card"][data-handle="codex"]');
    expect(card?.getAttribute('data-status')).toBe('error');
    const switches = Array.from(container.querySelectorAll('[data-testid="usage-limit-switch"]'));
    expect(switches).toHaveLength(1);
    expect(limitRows[0].contains(switches[0])).toBe(true);
    expect(switches[0].getAttribute('data-slug')).toBe('pi');
  });
});

describe('Continue with another agent under a reply that failed', () => {
  const TWO = [{ slug: 'claude-code', name: 'Claude Code' }, { slug: 'codex', name: 'Codex' }];
  const failed = (ts: string) => {
    const content = '[Sub-agent] claude-code stopped with error: process exited. Transcript: /t/c.jsonl';
    return { role: 'system', source: 'management', content, timestamp: ts,
      _meta: { event: 'sub_agent_terminal', kind: 'error', display_content: content } };
  };
  const user = (content: string, ts: string) => ({ role: 'user', content, source: 'user', target: 'claude-code', timestamp: ts });
  const show = async (rows: object[], pinned: string | null) => {
    setAgentAvailability(TWO.map((a) => ({ ...a, installed: true, ready: true })));
    sessionsListResponse = [
      { session_id: 's1', session_uuid: 's1', status: 'idle', last_terminal_event: null, pinned_target: pinned },
    ];
    chatInitialResponse = { data: rows as never, total: rows.length };
    await renderChat({ sessionId: 's1', agents: TWO });
    await flushEffects();
    return container.querySelector<HTMLButtonElement>('[data-testid="continue-with"]');
  };
  afterEach(() => { setAgentAvailability([]); });

  it('offers the next ready agent, and a click pins it and sends nothing', async () => {
    const btn = await show([user('go', '2026-12-24T10:00:00Z'), failed('2026-12-24T10:00:03Z')], 'claude-code');
    expect(btn?.textContent).toBe('Continue with Codex');
    await act(async () => { btn!.click(); });
    await flushEffects();
    expect(container.querySelector('[data-testid="pin-mark"]')?.getAttribute('data-agent-handle')).toBe('codex');
    expect(document.activeElement).toBe(container.querySelector('textarea'));
    expect(container.querySelector('[data-testid="continue-with"]')).toBeNull();
  });

  it('is gone once the conversation went on, or when it talks to someone else', async () => {
    expect(await show([user('go', '2026-12-24T10:00:00Z'), failed('2026-12-24T10:00:03Z'), user('again', '2026-12-24T10:01:00Z')], 'claude-code')).toBeNull();
    expect(await show([user('go', '2026-12-24T10:00:00Z'), failed('2026-12-24T10:00:03Z')], null)).toBeNull();
  });
});

describe('Conversation searches in a capsule', () => {
  const run = (stream: object[]) => ([
    { role: 'user', content: 'find it', source: 'user', target: 'codex', timestamp: '2026-12-24T10:00:00Z' },
    { role: 'assistant', source: 'sub_agent', sub_agent_handle: 'codex', content: 'Here.', timestamp: '2026-12-24T10:00:01Z', sub_agent_stream: stream },
  ]);
  const tool = (name: string, id: string, args: object, result?: string) => ({
    kind: 'tool', name, tool_call_id: id, arguments: args, timestamp: '2026-12-24T10:00:01Z', duration_seconds: 1,
    ...(result === undefined ? {} : { result_preview: result }),
  });
  const show = async (stream: object[]) => {
    const rows = run(stream);
    chatInitialResponse = { data: rows as never, total: rows.length };
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    return container.querySelector('[data-testid="agent_run"]')!;
  };

  it('a capsule of searches is their lines alone', async () => {
    const cap = await show([tool('orbital.list_sessions', 'a', { grep: 'gift' }, '{"sessions":[],"matched":0}'), tool('orbital.read_session', 'b', { session_uuid: 'x' }, '{}')]);
    expect(cap.textContent).toBe('Searched conversationsgift0 foundRead a conversation');
    expect(cap.textContent).not.toContain('list_sessions');
  });

  it('beside other work, the breakdown leaves them out and their lines stay on show', async () => {
    const cap = await show([tool('Bash', 'c', { command: 'ls' }, 'x'), tool('orbital.list_sessions', 'a', {}, '{"sessions":[],"total_available":0}')]);
    expect(cap.querySelector('button')!.textContent).toContain('Bash');
    expect(cap.querySelector('button')!.textContent).not.toContain('sessions');
    expect(cap.querySelectorAll('[data-testid="session-tool-list"]')).toHaveLength(1);
  });
});

describe('ChatView: [STATUS: …] fold, live (variant B)', () => {
  const delta = (text: string, isFinal = false) =>
    emitWs('chat.stream_delta', {
      type: 'chat.stream_delta', project_id: 'p1', session_id: 's1', text, source: 'management', is_final: isFinal,
    });
  const tool = (id: string, name = 'browser') =>
    emitWs('agent.activity', {
      type: 'agent.activity', project_id: 'p1', session_id: 's1', category: 'browser_automation',
      tool_name: name, tool_call_id: id, description: 'navigate', id: `act-${id}`, timestamp: new Date().toISOString(),
    });

  it('never shows the tag while it streams, folds status-only steps into one live line, strips it from a text reply', async () => {
    runStatusHolder = 's1';
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();

    // A tag arriving token by token: nothing of it renders.
    for (const part of ['[', 'STA', 'TUS: 读', '猹评']) {
      await act(async () => { delta(part); });
      await nextAnimationFrame();
      expect(container.textContent ?? '').not.toContain('[');
      expect(container.textContent ?? '').not.toContain('STATUS');
    }
    await act(async () => { delta(']', true); });
    await nextAnimationFrame();
    await act(async () => { tool('c1'); });

    let fold = container.querySelector('[data-status-fold]');
    expect(fold).not.toBeNull();
    expect(fold!.textContent).toContain('读猹评');
    expect(container.querySelectorAll('[data-testid="agent-message"]')).toHaveLength(0);

    // A second status-only step: still one line, now the latest status.
    await act(async () => { delta('[STATUS: 写日报文件]'); });
    await nextAnimationFrame();
    await act(async () => { delta('', true); });
    await nextAnimationFrame();
    await act(async () => { tool('c2', 'write'); });
    const folds = container.querySelectorAll('[data-status-fold]');
    expect(folds).toHaveLength(1);
    fold = folds[0];
    expect(fold.querySelector('[data-testid="status-line-text"]')!.textContent).toBe('写日报文件');
    expect(fold.querySelector('[data-testid="status-fold-meta"]')!.textContent).toMatch(/^2 steps · /);
    // Live: one closed line with the spinner, not a forced-open capsule.
    expect(fold.querySelector('.animate-spin')).not.toBeNull();
    expect(fold.querySelectorAll('[data-testid="status-step"]')).toHaveLength(0);

    // Open it: one line per step, labelled by its status.
    await act(async () => { (fold.querySelector('button') as HTMLButtonElement).click(); });
    const steps = [...container.querySelectorAll('[data-testid="status-step"]')];
    expect(steps.map((s) => s.querySelector('[data-testid="status-line-text"]')!.textContent)).toEqual(['读猹评', '写日报文件']);

    // A reply with real text: its own bubble, without the tag.
    await act(async () => { delta('日报已写入。\n\n[STATUS: 完成]'); });
    await nextAnimationFrame();
    await act(async () => { delta('', true); });
    await nextAnimationFrame();
    const bubbles = container.querySelectorAll('[data-testid="agent-message"]');
    expect(bubbles).toHaveLength(1);
    expect(bubbles[0].textContent).toContain('日报已写入。');
    expect(container.textContent ?? '').not.toContain('STATUS');
    // Its status waits for a tool: no empty step line under the reply.
    expect(container.querySelectorAll('[data-status-fold]')).toHaveLength(1);
  });

  it('the running step counts on the clock: its time moves with no event arriving', async () => {
    runStatusHolder = 's1';
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    await act(async () => { delta('[STATUS: 读猹评]'); });
    await nextAnimationFrame();
    await act(async () => { delta('', true); });
    await nextAnimationFrame();
    await act(async () => { tool('c1'); });
    const time = () => container.querySelector('[data-testid="status-step"]')!.textContent ?? '';
    expect(time()).toContain('<1s');
    // Silence from the agent: the step's own end stays where the last event
    // left it, and the timer used to stand still until the next one.
    await act(async () => { await new Promise((r) => setTimeout(r, 1700)); });
    expect(time()).toMatch(/· [12]s$/);
  });

  it('the run ends with no closing event: the step and fold times freeze, never back to the last event', async () => {
    runStatusHolder = 's1';
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    await act(async () => { delta('[STATUS: step one]'); });
    await nextAnimationFrame();
    await act(async () => { delta('', true); });
    await nextAnimationFrame();
    await act(async () => { tool('c1'); });
    await act(async () => { delta('[STATUS: step two]'); });
    await nextAnimationFrame();
    await act(async () => { delta('', true); });
    await nextAnimationFrame();
    await act(async () => { tool('c2', 'write'); });
    const fold = () => container.querySelector('[data-status-fold]')!;
    await act(async () => { (fold().querySelector('button') as HTMLButtonElement).click(); });
    const secs = (text: string) => {
      const m = /· (?:(\d+)s|<1s)$/.exec(text.trim());
      return m ? Number(m[1] ?? 0) : -1;
    };
    const header = () => secs(fold().querySelector('[data-testid="status-fold-meta"]')!.textContent ?? '');
    const lastStep = () => {
      const steps = container.querySelectorAll('[data-testid="status-step"]');
      return secs(steps[steps.length - 1].textContent ?? '');
    };
    await act(async () => { await new Promise((r) => setTimeout(r, 2700)); });
    const headerBefore = header();
    const stepBefore = lastStep();
    expect(headerBefore).toBeGreaterThanOrEqual(2);
    expect(stepBefore).toBeGreaterThanOrEqual(2);
    // Stop / crash / the status flips to idle: no tool result, no final reply.
    runStatusHolder = null;
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    expect(fold().querySelector('.animate-spin')).toBeNull();
    expect(header()).toBeGreaterThanOrEqual(headerBefore);
    expect(lastStep()).toBeGreaterThanOrEqual(stepBefore);
    // And it stays there: nothing counts on after the end.
    const headerAfter = header();
    const stepAfter = lastStep();
    await act(async () => { await new Promise((r) => setTimeout(r, 1300)); });
    expect(header()).toBe(headerAfter);
    expect(lastStep()).toBe(stepAfter);
  }, 15000);
});

describe('appendLiveStatus', () => {
  it('opens an anchored running capsule, and is idempotent for the same reply', () => {
    const ts = '2026-11-25T10:32:00Z';
    const once = appendLiveStatus([], '读猹评', 'management', ts);
    expect(once.map((i) => i.type)).toEqual(['agent_message', 'agent_run']);
    // StrictMode runs the stream updater twice: the second call is a no-op.
    expect(appendLiveStatus(once, '读猹评', 'management', ts)).toBe(once);
    const run = once[1] as Extract<DisplayItem, { type: 'agent_run' }>;
    expect(run.status).toBe('running');
    expect(run.items).toEqual([{ type: 'agent_message', content: '', source: 'management', timestamp: ts, status: '读猹评' }]);
    // A new status opens the next step in the same capsule.
    const twice = appendLiveStatus(once, '写日报', 'management', ts);
    expect((twice[1] as typeof run).items).toHaveLength(2);
  });
});


// --------------------------------------------------------------------------
// Layout 2b (2026-11-29): the composer is one box, text on top, one control
// row inside it: + / agent / access on the left, ring / model / send on the
// right. Every control lives inside the box.
// --------------------------------------------------------------------------
describe('Layout 2b composer', () => {
  const WORKERS = [
    { slug: 'claude-code', name: 'Claude Code' },
    { slug: 'dsh', name: 'DSH' },
  ];
  const CARDS = [
    { id: 'c1', name: 'DeepSeek v4.1 · OpenCode Go', provider: 'opencode-go', is_default: true },
    { id: 'c2', name: 'Kimi K2.5', provider: 'moonshot', is_default: false },
  ];
  const box = () => container.querySelector('[data-testid="composer-box"]') as HTMLElement;
  const bar = () => container.querySelector('[data-testid="composer-bar"]') as HTMLElement;
  const textarea = () => container.querySelector('textarea') as HTMLTextAreaElement;
  /** The bar's controls, left to right, by a stable name. */
  function barOrder(): string[] {
    const names: string[] = [];
    for (const el of Array.from(bar().querySelectorAll<HTMLElement>('[data-testid], button[aria-label="Attach files"]'))) {
      const id = el.getAttribute('data-testid');
      if (el.getAttribute('aria-label') === 'Attach files') names.push('attach');
      else if (id === 'pin-target-select') names.push('agent');
      else if (id === 'composer-access') names.push('access');
      else if (id === 'context-ring') names.push('ring');
      else if (id === 'composer-model') names.push('model');
      else if (id === 'composer-send' || id === 'composer-stop') names.push('send');
    }
    return names;
  }
  function seedModels() {
    settingsResponse = { credential_cards: CARDS, default_card_id: 'c1' };
    subAgentSettingsResponse = [
      {
        slug: 'claude-code',
        config: { model: 'sonnet' },
        param_schema: {
          model: { allowed: ['sonnet', 'opus'], labels: { sonnet: 'Sonnet 5.5', opus: 'Opus 5.5' } },
          effort: { allowed: ['low', 'high'] },
        },
      },
      // DSH has no model choice in Orbital.
      { slug: 'dsh', config: {}, param_schema: {} },
    ];
  }
  async function pick(label: string) {
    await act(async () => { (container.querySelector('[data-testid="pin-target-select"] > button') as HTMLButtonElement).click(); });
    const option = Array.from(container.querySelectorAll('[role="option"]')).find((el) => el.textContent?.includes(label)) as HTMLButtonElement;
    await act(async () => { option.click(); });
    await flushEffects();
  }

  it('Orbital is the target at rest: + / Orbital / access … model / send, all inside the box', async () => {
    seedModels();
    await renderChat({ sessionId: 's1', agents: WORKERS });
    await flushEffects();
    expect(barOrder()).toEqual(['attach', 'agent', 'access', 'model', 'send']);
    expect(box().contains(bar())).toBe(true);
    expect(box().contains(textarea())).toBe(true);
    // Text on top, the control row under it.
    expect(textarea().compareDocumentPosition(bar()) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(container.querySelector('[data-testid="pin-name"]')?.textContent).toBe('Orbital');
    expect(container.querySelector('[data-testid="composer-model"]')?.textContent).toContain('DeepSeek v4.1 · OpenCode Go');
    expect(textarea().placeholder).toBe('What can I do for you today? / for skills and commands');
    // Two lines tall at rest, by min-height (the auto-fit measures the text).
    expect(textarea().className).toContain('min-h-[3.25em]');
  });

  it('the model label is read on mount, without opening anything', async () => {
    seedModels();
    await renderChat({ sessionId: 's1', agents: WORKERS });
    await flushEffects();
    expect(apiCalls).toContain('/api/v2/settings/sub-agents');
    expect(apiCalls).toContain('/api/v2/settings');
  });

  it('picking Orbital\'s model is for this session, not a project save', async () => {
    seedModels();
    await renderChat({ sessionId: 's1', agents: WORKERS });
    await flushEffects();
    const model = () => container.querySelector('[data-testid="composer-model"]') as HTMLButtonElement;
    await act(async () => { model().click(); });
    const kimi = Array.from(container.querySelectorAll('[role="radio"]')).find((el) => el.textContent?.includes('Kimi K2.5')) as HTMLButtonElement;
    await act(async () => { kimi.click(); });
    await flushEffects();
    expect(apiCalls).toContain('/api/v2/agents/p1/sessions/s1/card');
    expect(projectPutCalls).toEqual([]);
    expect(model().textContent).toContain('Kimi K2.5');
  });

  it('a pinned worker: no access level, no ring; the model is the worker\'s', async () => {
    seedModels();
    contextResponse = { used: 150_000, window: 200_000, threshold: 160_000, provider: null, model: null };
    await renderChat({ sessionId: 's1', agents: WORKERS });
    await flushEffects();
    expect(barOrder()).toEqual(['attach', 'agent', 'access', 'ring', 'model', 'send']);
    await pick('Claude Code');
    expect(barOrder()).toEqual(['attach', 'agent', 'model', 'send']);
    expect(container.querySelector('[data-testid="pin-name"]')?.textContent).toBe('Claude Code');
    expect(container.querySelector('[data-testid="composer-model"]')?.textContent).toContain('Sonnet 5.5');
    expect(textarea().placeholder).toBe('Message Claude Code, / for skills and commands');
  });

  it('a worker with no model choice in Orbital (DSH) shows no model picker', async () => {
    seedModels();
    await renderChat({ sessionId: 's1', agents: WORKERS });
    await flushEffects();
    await pick('DSH');
    expect(barOrder()).toEqual(['attach', 'agent', 'send']);
  });

  it('the access level writes the project\'s Safe mode', async () => {
    const onRefreshProject = vi.fn();
    await renderChat({ sessionId: 's1', agents: WORKERS, project: { ...project, safe_mode: true }, onRefreshProject });
    await flushEffects();
    const access = () => container.querySelector('[data-testid="composer-access"]') as HTMLButtonElement;
    expect(access().getAttribute('data-level')).toBe('safe');
    await act(async () => { access().click(); });
    const full = Array.from(container.querySelectorAll('[role="menuitemradio"]')).find((el) => el.textContent === 'Full access') as HTMLButtonElement;
    await act(async () => { full.click(); });
    await flushEffects();
    expect(projectPutCalls).toEqual([{ path: '/api/v2/projects/p1', body: { safe_mode: false } }]);
    expect(onRefreshProject).toHaveBeenCalledWith('p1');
    // Shown at once, before the project row catches up.
    expect(access().getAttribute('data-level')).toBe('full');
  });

  it('a project from before Safe mode reads as safe', async () => {
    await renderChat({ sessionId: 's1', agents: [] });
    await flushEffects();
    expect((container.querySelector('[data-testid="composer-access"]') as HTMLElement).getAttribute('data-level')).toBe('safe');
  });

  it('no workers installed: no agent picker, the rest of the row stays', async () => {
    seedModels();
    await renderChat({ sessionId: 's1', agents: [] });
    await flushEffects();
    expect(barOrder()).toEqual(['attach', 'access', 'model', 'send']);
  });

  it('under an open ask the row is the send button alone', async () => {
    seedModels();
    sessionAsksResponse = { asks: [{ id: 'a1', text: 'Which headline?', due: null, options: ['A', 'B'], detail: '' }] };
    await renderChat({ sessionId: 's1', agents: WORKERS });
    await flushEffects();
    expect(barOrder()).toEqual(['send']);
    expect(box().contains(container.querySelector('[data-testid="ask-card"]'))).toBe(true);
  });

  it('the context ring sits in the row, not above the box', async () => {
    contextResponse = { used: 150_000, window: 200_000, threshold: 160_000, provider: null, model: null };
    await renderChat({ sessionId: 's1', agents: [] });
    await flushEffects();
    const ring = container.querySelector('[data-testid="context-ring"]');
    expect(ring).not.toBeNull();
    expect(bar().contains(ring)).toBe(true);
    expect(container.querySelector('[data-testid="context-strip"]')).toBeNull();
  });

  // Phone (2026-12-15): the row is +, the agent and send; model, access and
  // folder move into the `+` menu. jsdom applies no CSS, so these read the
  // breakpoint classes that split phone (max-md) from desktop.
  describe('phone row', () => {
    const phonePlus = () => bar().querySelector('[data-testid="composer-phone-plus"]') as HTMLButtonElement;
    const desktopPlus = () => bar().querySelector('button[aria-label="Attach files"]') as HTMLButtonElement;
    const phoneMenu = () => bar().querySelector('[data-testid="composer-phone-menu"]');
    const phoneRows = () => Array.from(phoneMenu()!.querySelectorAll('[role="menuitem"]'))
      .map((el) => el.getAttribute('data-testid')!.replace('composer-phone-', ''));
    /** The pill's nearest wrapper that a phone hides. */
    const phoneHidden = (el: Element | null) => Boolean(el?.closest('.max-md\\:hidden'));

    it('desktop keeps its + (the file chooser) and every pill; a phone gets the menu + instead', async () => {
      seedModels();
      await renderChat({ sessionId: 's1', agents: WORKERS });
      await flushEffects();
      // Desktop: the + is the attach button, hidden on a phone only.
      expect(desktopPlus().className).toContain('max-md:hidden');
      expect(desktopPlus().className).not.toMatch(/(^|\s)hidden/);
      const fileInput = container.querySelector('[data-testid="attachment-file-input"]') as HTMLInputElement;
      const chooser = vi.spyOn(fileInput, 'click').mockImplementation(() => {});
      await act(async () => { desktopPlus().click(); await Promise.resolve(); });
      expect(chooser).toHaveBeenCalledTimes(1);
      expect(phoneMenu()).toBeNull();
      // Phone: the menu +, shown below md only.
      const phoneRoot = bar().querySelector('[data-testid="composer-phone-more"]') as HTMLElement;
      expect(phoneRoot.className).toContain('md:hidden');
      // The model and access pills step out of the phone row; the agent stays.
      expect(phoneHidden(bar().querySelector('[data-testid="composer-model"]'))).toBe(true);
      expect(phoneHidden(bar().querySelector('[data-testid="composer-access"]'))).toBe(true);
      expect(phoneHidden(bar().querySelector('[data-testid="pin-target-select"]'))).toBe(false);
      expect(phoneHidden(bar().querySelector('[data-testid="composer-send"]'))).toBe(false);
      // The phone + opens the menu, not the chooser.
      await act(async () => { phonePlus().click(); });
      expect(chooser).toHaveBeenCalledTimes(1);
      expect(phoneRows()).toEqual(['attach', 'model', 'access']);
      expect(phoneMenu()!.querySelector('[data-testid="composer-phone-model-value"]')?.textContent)
        .toBe('DeepSeek v4.1 · OpenCode Go');
      // Attach from the menu opens the same chooser.
      await act(async () => { (phoneMenu()!.querySelector('[data-testid="composer-phone-attach"]') as HTMLButtonElement).click(); await Promise.resolve(); });
      expect(chooser).toHaveBeenCalledTimes(2);
      expect(phoneMenu()).toBeNull();
    });

    it('a pinned worker: no Access row; DSH: no Model row', async () => {
      seedModels();
      await renderChat({ sessionId: 's1', agents: WORKERS });
      await flushEffects();
      await pick('Claude Code');
      await act(async () => { phonePlus().click(); });
      expect(phoneRows()).toEqual(['attach', 'model']);
      expect(phoneMenu()!.querySelector('[data-testid="composer-phone-model-value"]')?.textContent).toBe('Sonnet 5.5');
      await act(async () => { phonePlus().click(); });
      await pick('DSH');
      await act(async () => { phonePlus().click(); });
      expect(phoneRows()).toEqual(['attach']);
    });

    it('the Access row writes the project\'s Safe mode', async () => {
      const onRefreshProject = vi.fn();
      await renderChat({ sessionId: 's1', agents: WORKERS, project: { ...project, safe_mode: true }, onRefreshProject });
      await flushEffects();
      await act(async () => { phonePlus().click(); });
      await act(async () => { (phoneMenu()!.querySelector('[data-testid="composer-phone-access"]') as HTMLButtonElement).click(); });
      const full = Array.from(phoneMenu()!.querySelectorAll('[role="menuitemradio"]')).find((el) => el.textContent === 'Full access') as HTMLButtonElement;
      await act(async () => { full.click(); });
      await flushEffects();
      expect(projectPutCalls).toEqual([{ path: '/api/v2/projects/p1', body: { safe_mode: false } }]);
      await act(async () => { phonePlus().click(); });
      expect(phoneMenu()!.querySelector('[data-testid="composer-phone-access-value"]')?.textContent).toBe('Full access');
    });

    it('under an open ask there is no phone + either', async () => {
      seedModels();
      sessionAsksResponse = { asks: [{ id: 'a1', text: 'Which headline?', due: null, options: ['A', 'B'], detail: '' }] };
      await renderChat({ sessionId: 's1', agents: WORKERS });
      await flushEffects();
      expect(bar().querySelector('[data-testid="composer-phone-plus"]')).toBeNull();
    });
  });

  it('running with an empty box: the send slot is Stop; typing turns it back to Send', async () => {
    await renderChat({ sessionId: 's1', agents: [], agentStatus: 'running' });
    await flushEffects();
    expect(barOrder()).toEqual(['attach', 'access', 'send']);
    expect(bar().querySelector('[data-testid="composer-stop"]')).not.toBeNull();
    await act(async () => { typeInComposer('also this'); });
    expect(bar().querySelector('[data-testid="composer-send"]')).not.toBeNull();
  });

  it('Enter while an IME composes does not send (the guard survives the re-layout)', async () => {
    await renderChat({ sessionId: 's1', agents: [] });
    await flushEffects();
    await act(async () => { typeInComposer('你好'); });
    await act(async () => {
      textarea().dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true, isComposing: true }));
    });
    await flushEffects();
    expect(injectCalls).toHaveLength(0);
    await act(async () => {
      textarea().dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    });
    await flushEffects();
    expect(injectCalls).toHaveLength(1);
  });

  it('zh placeholders', async () => {
    localStorage.setItem('orbital.locale', 'zh');
    try {
      await act(async () => {
        root.render(
          <LocaleProvider>
            <ChatView projectId="p1" project={project} agentStatus={'idle' as never} agents={[]} sessionId="s1" />
          </LocaleProvider>,
        );
      });
      await flushEffects();
      expect(textarea().placeholder).toBe('今天帮你做些什么？/ 调用技能与指令');
    } finally {
      localStorage.removeItem('orbital.locale');
    }
  });
});

describe('a lead turn a worker report triggered renders as ordinary conversation', () => {
  // 2026-12-01: the report box (0f4e267c) is gone. The lead's reply to a
  // worker's report is a plain message again, as in v0.25.0.
  const at = (s: number) => new Date(Date.UTC(2026, 10, 29, 10, 0, s)).toISOString();
  const rows = (withLastUser: boolean) => [
    { role: 'user', content: 'Fix Safari, please.', source: 'user', timestamp: at(0) },
    {
      role: 'assistant', content: 'Codex takes it.', source: 'management', timestamp: at(1),
      tool_calls: [{ id: 'd1', type: 'function', function: { name: 'agent_message', arguments: '{"action":"send","agent":"codex","message":"Fix the pricing page in Safari"}' } }],
    },
    { role: 'tool', content: 'Dispatched to codex.', tool_call_id: 'd1', source: 'management', timestamp: at(1), _meta: { yield_turn: true } },
    {
      role: 'system', content: '[Sub-agent] Message sent to codex: "Fix the pricing page in Safari". Transcript: /t/c.jsonl',
      source: 'daemon', timestamp: at(1), _meta: { dispatch_id: 's1:codex1', handle: 'codex', initiator: 'management_agent' },
    },
    { role: 'user', content: 'Is the free plan in the table?', source: 'user', timestamp: at(10) },
    { role: 'assistant', content: 'Yes, keep it in.', source: 'management', timestamp: at(11) },
    {
      role: 'system', content: '[Sub-agent] codex completed. Summary: ok. Transcript: /t/c.jsonl.', source: 'daemon', timestamp: at(20),
      _meta: { event: 'sub_agent_terminal', kind: 'completed', display_content: '[Sub-agent] codex completed. Summary: ok. Transcript: /t/c.jsonl.', reply: 'ok' },
    },
    { role: 'assistant', content: 'Codex fixed the Safari layout. Mobile is untested.', source: 'management', timestamp: at(21) },
    ...(withLastUser ? [{ role: 'user', content: 'Thanks.', source: 'user', timestamp: at(30) }] : []),
  ];

  for (const withLastUser of [false, true]) {
    it(`${withLastUser ? 'seen' : 'unread'}: no box, the lead's reply is a full ordinary message`, async () => {
      chatInitialResponse = { data: rows(withLastUser), total: withLastUser ? 10 : 9 };
      await renderChat({ sessionId: 's1' });
      await flushEffects();
      expect(container.querySelector('[data-testid^="report-box"]')).toBeNull();
      const lead = Array.from(container.querySelectorAll('[data-testid="agent-message"]'))
        .find((el) => el.textContent?.includes('Codex fixed the Safari layout.')) as HTMLElement | undefined;
      expect(lead).toBeDefined();
      // Its whole text shows (never folded to one sentence), with its own
      // name line and action row like any other lead message.
      expect(lead!.textContent).toContain('Mobile is untested.');
      expect(lead!.querySelector('.chat-agent-name')).not.toBeNull();
      expect(lead!.querySelector('[data-testid="message-actions"]')).not.toBeNull();
      // The worker's dispatch card is still drawn.
      expect(container.querySelector('[data-testid="dispatch-card"]')).not.toBeNull();
    });
  }
});

// 2026-11-30: the composer's weekly usage ring follows the agent picker.
describe('composer weekly usage ring', () => {
  const inH = (h: number) => new Date(Date.now() + h * 3600_000).toISOString();
  const weekly = (agent: string, used: number) => ({
    agent, observed_at: new Date().toISOString(), plan: null, limited: false,
    windows: [
      { kind: 'five_hour' as const, used_pct: 5, resets_at: inH(3) },
      { kind: 'weekly' as const, used_pct: used, resets_at: inH(72) },
    ],
  });
  const AGENTS = [{ slug: 'claude-code', name: 'Claude Code' }, { slug: 'codex', name: 'Codex' }];

  afterEach(() => { setAgentAvailability([]); });

  it('shows the pinned worker\'s week and goes the moment Orbital is picked', async () => {
    // Opening the menu re-fetches the feed, which this harness answers with
    // nothing; the feed is seeded again before each pick.
    const seed = () => setAgentAvailability([
      { slug: 'claude-code', name: 'Claude Code', installed: true, ready: true, quota: weekly('claude-code', 83) },
      { slug: 'codex', name: 'Codex', installed: true, ready: true, quota: weekly('codex', 25) },
    ]);
    seed();
    sessionsListResponse = [
      { session_id: 's1', session_uuid: 's1', status: 'idle', last_terminal_event: null, pinned_target: 'claude-code' },
    ];
    await renderChat({ sessionId: 's1', agents: AGENTS });
    await flushEffects();
    const fill = () => container.querySelector('[data-testid="usage-ring-fill"]') as SVGElement | null;
    expect(fill()?.getAttribute('data-pct')).toBe('83');
    // The ring sits in the control row, right after the agent picker.
    const picker = container.querySelector('[data-testid="pin-target-select"]');
    expect(picker?.nextElementSibling?.getAttribute('data-testid')).toBe('usage-ring');

    const pick = async (label: string) => {
      await act(async () => { (container.querySelector('[data-testid="pin-target-select"] > button') as HTMLButtonElement).click(); });
      await flushEffects();
      await act(async () => { seed(); });
      const option = Array.from(container.querySelectorAll('[role="option"]')).find((el) => el.textContent?.includes(label)) as HTMLButtonElement;
      await act(async () => { option.click(); });
    };
    await pick('Codex');
    expect(fill()?.getAttribute('data-pct')).toBe('25');
    await pick('Orbital');
    expect(container.querySelector('[data-testid="usage-ring"]')).toBeNull();
  }, 20000);  // opens the pin menu twice over the full ChatView: past the 5 s default on a slow CI runner
});

// ─── 2026-12-01: the context page's first send is one switch ───────────────
// Sending from the project page used to open the new session only after the
// inject answered: the bubble showed under the page's layout first, then the
// session's heading over a loading skeleton (its /chat fetch), then the chat.
// Now the session opens in the same render as the bubble and its history is
// not fetched: the bubble already is its history.
describe('ChatView: the context page send opens its session with the bubble', () => {
  async function sendFromLanding(opts: { agentStatus?: string } = {}) {
    let releaseInject: (v: unknown) => void = () => {};
    injectMessageMock = () => new Promise((r) => { releaseInject = r; });
    const order: string[] = [];
    let setSid: (s: string | undefined) => void = () => {};
    const landingSent: Array<[string, string]> = [];
    function Host() {
      const [sid, setSidState] = useState<string | undefined>(undefined);
      setSid = setSidState;
      return (
        <ChatView
          projectId="p1"
          project={project}
          agentStatus={(opts.agentStatus ?? 'idle') as never}
          agents={[]}
          sessionId={sid}
          {...(sid === undefined ? {
            landing: <div data-testid="landing-page">page</div>,
            onStartSession: async () => { order.push('mint'); return 'sess_new'; },
            onLandingSent: (s: string, text: string) => {
              order.push(`open:${injectCalls.length}`);
              landingSent.push([s, text]);
              setSid(s);
            },
          } : {})}
        />
      );
    }
    await act(async () => { root.render(<Host />); });
    await flushEffects();
    expect(container.querySelector('[data-testid="landing-page"]')).toBeTruthy();
    const fetchesBefore = apiWithTotalCalls.length;
    const composerClassOnPage = container.querySelector('[data-tour="composer"]')!.className;
    await act(async () => { typeInComposer('Fix the hero copy'); });
    await act(async () => { pressKey('Enter'); });
    await flushEffects();
    return { order, landingSent, fetchesBefore, releaseInject, composerClassOnPage };
  }

  it('the input under the page is in the reading column, and keeps its width when the session opens', async () => {
    const { composerClassOnPage } = await sendFromLanding();
    expect(composerClassOnPage).toContain('px-[max(1rem,calc((100%_-_var(--chat-read-w))/2))]');
    expect(composerClassOnPage).not.toMatch(/(^|\s)px-4(\s|$)/);
    expect(container.querySelector('[data-testid="landing-page"]')).toBeNull();
    expect(container.querySelector('[data-tour="composer"]')!.className).toBe(composerClassOnPage);
  });

  it('opens the session before the inject answers, with the bubble and no history fetch', async () => {
    const { order, landingSent, fetchesBefore, releaseInject } = await sendFromLanding();
    // Opened after the mint and before the post (same tick: one render
    // carries the route change and the bubble); the inject is unanswered.
    expect(order).toEqual(['mint', 'open:0']);
    expect(landingSent).toEqual([['sess_new', 'Fix the hero copy']]);
    expect(injectCalls).toHaveLength(1);
    expect(injectCalls[0][5]).toBe('sess_new');
    // The new session's chat: the page is gone, the bubble is there, and no
    // skeleton or /chat fetch stands between them.
    expect(container.querySelector('[data-testid="landing-page"]')).toBeNull();
    expect(container.querySelector('[data-testid="user-message"]')?.textContent).toContain('Fix the hero copy');
    expect(container.querySelector('.animate-pulse')).toBeNull();
    expect(apiWithTotalCalls.slice(fetchesBefore).filter((p) => p.includes('/chat?'))).toEqual([]);
    // Still there once the daemon answers.
    await act(async () => { releaseInject({ status: 'started' }); });
    await flushEffects();
    expect(container.querySelector('[data-testid="user-message"]')?.textContent).toContain('Fix the hero copy');
  });

  it('another session running in the project does not hold the bubble back', async () => {
    // agentStatus on the page is the project's; the new session cannot queue.
    await sendFromLanding({ agentStatus: 'running' });
    expect(container.querySelector('[data-testid="user-message"]')?.textContent).toContain('Fix the hero copy');
  });
});

// 2026-12-04: one long manager turn (≈296 stored rows) used to push the
// session's earlier chat off screen behind "Load earlier", because the
// running→idle refresh fetched only `max(loadedOffset, 100)` rows. These tests
// serve a real limit/offset window over a stored-row list, like the daemon.
describe('Chat history window: a refresh never shrinks the view', () => {
  /** Stored rows of the viewed session, oldest first. */
  let stored: Array<Record<string, unknown>>;

  function tsAt(i: number) {
    return new Date(Date.UTC(2026, 11, 4, 9, 0, 0) + i * 1000).toISOString();
  }
  function userRow(i: number, content: string) {
    return { role: 'user', content, source: 'user', timestamp: tsAt(i) };
  }
  function replyRow(i: number, content: string) {
    return { role: 'assistant', content, source: 'management', timestamp: tsAt(i) };
  }
  /** A manager turn's tool steps: call + result pairs, which fold into a capsule. */
  function toolSteps(start: number, pairs: number) {
    const rows: Array<Record<string, unknown>> = [];
    for (let p = 0; p < pairs; p++) {
      const id = `step${start + p}`;
      rows.push({
        role: 'assistant', content: null, source: 'management', timestamp: tsAt(start + 2 * p),
        tool_calls: [tc(id, 'read', `{"path":"f${p}.txt"}`)],
      });
      rows.push({
        role: 'tool', content: `result ${p}`, source: 'management', timestamp: tsAt(start + 2 * p + 1),
        tool_call_id: id,
      });
    }
    return rows;
  }

  /** The daemon's `/chat?limit&offset` window: newest `limit` rows ending `offset` from the end. */
  function serve(path: string) {
    const q = new URLSearchParams(path.split('?')[1] ?? '');
    const limit = Number(q.get('limit') ?? 0);
    const offset = Number(q.get('offset') ?? 0);
    const total = stored.length;
    const end = total - offset;
    const start = Math.max(0, end - limit);
    return { data: end > 0 ? stored.slice(start, end) : [], total };
  }

  function loadEarlierButton() {
    return Array.from(container.querySelectorAll('button')).find((b) =>
      (b.textContent ?? '').toLowerCase().includes('load earlier'),
    ) as HTMLButtonElement | undefined;
  }

  function historyCalls() {
    return apiWithTotalCalls.filter((p) => p.includes('/chat?limit='));
  }

  beforeEach(() => {
    stored = [];
    chatResponder = serve;
  });

  it('keeps the first message on screen after a turn writes ~296 rows', async () => {
    // A worker task in a new session: 12 rows, all on screen.
    stored.push(userRow(0, 'FIRST-TASK for the worker'));
    for (let i = 1; i < 12; i++) stored.push(replyRow(i, `worker-msg-${i}`));
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    expect(container.textContent ?? '').toContain('FIRST-TASK');
    expect(loadEarlierButton()).toBeUndefined();

    // One manager turn: a user row, 148 tool steps (296 rows), a reply.
    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    stored.push(userRow(12, 'MANAGER-ASK'));
    stored.push(...toolSteps(13, 148));
    stored.push(replyRow(400, 'MANAGER-REPLY'));
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    const text = container.textContent ?? '';
    expect(text).toContain('MANAGER-REPLY');
    expect(text).toContain('FIRST-TASK');
    expect(text).toContain('worker-msg-11');
    expect(loadEarlierButton()).toBeUndefined();
  });

  it('keeps the earliest loaded row after a long turn when older history remains', async () => {
    // 150 stored rows: the first page shows rows 50..149, 50 more behind the button.
    for (let i = 0; i < 150; i++) stored.push(userRow(i, `hist-${i}-end`));
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    expect(container.textContent ?? '').toContain('hist-50-end');
    expect(container.textContent ?? '').not.toContain('hist-49-end');
    expect(loadEarlierButton()?.textContent).toContain('50 more');

    await renderChat({ agentStatus: 'running', sessionId: 's1' });
    await flushEffects();
    stored.push(...toolSteps(150, 100)); // 200 rows
    stored.push(replyRow(400, 'LONG-TURN-REPLY'));
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();

    const text = container.textContent ?? '';
    expect(text).toContain('LONG-TURN-REPLY');
    expect(text).toContain('hist-50-end');
    expect(text).not.toContain('hist-49-end');
    // Still exactly the 50 older rows behind the button.
    expect(loadEarlierButton()?.textContent).toContain('50 more');

    // And the next page joins the seam with no gap and no duplicate.
    await act(async () => {
      loadEarlierButton()!.click();
      await Promise.resolve();
    });
    await flushEffects();
    const after = container.textContent ?? '';
    for (const i of [0, 25, 49, 50, 51]) {
      expect(after.split(`hist-${i}-end`).length - 1).toBe(1);
    }
    expect(loadEarlierButton()).toBeUndefined();
  });

  it('"Load earlier" after live rows arrived joins the seam without duplicates', async () => {
    for (let i = 0; i < 150; i++) stored.push(userRow(i, `seam-${i}-end`));
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    // Ten rows land on disk (streamed live, no refresh yet).
    for (let i = 150; i < 160; i++) stored.push(replyRow(i, `live-${i}-end`));

    await act(async () => {
      loadEarlierButton()!.click();
      await Promise.resolve();
    });
    await flushEffects();

    const text = container.textContent ?? '';
    for (const i of [0, 49, 50, 55, 59, 60, 149]) {
      expect(text.split(`seam-${i}-end`).length - 1).toBe(1);
    }
    expect(loadEarlierButton()).toBeUndefined();
  });

  it('a switch back to a cached session that grew keeps its loaded range', async () => {
    for (let i = 0; i < 12; i++) stored.push(userRow(i, `cache-${i}-end`));
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    expect(container.textContent ?? '').toContain('cache-0-end');

    // Away to another session; s1 grows by a long turn meanwhile.
    chatResponder = (path) => (path.includes('session_id=s1') ? serve(path) : { data: [], total: 0 });
    await renderChat({ agentStatus: 'idle', sessionId: 's2' });
    await flushEffects();
    stored.push(...toolSteps(12, 148));
    stored.push(replyRow(400, 'AWAY-REPLY'));

    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    const text = container.textContent ?? '';
    expect(text).toContain('AWAY-REPLY');
    expect(text).toContain('cache-0-end');
    expect(loadEarlierButton()).toBeUndefined();
    // The window was asked for in full, not as the newest 100 rows only.
    expect(historyCalls().some((p) => p.includes('session_id=s1') && p.includes('limit=309'))).toBe(true);
  });
});

describe('Chat history window: scrolling to the top loads older messages', () => {
  let stored: Array<Record<string, unknown>>;
  let rafSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    stored = [];
    for (let i = 0; i < 250; i++) {
      stored.push({ role: 'user', content: `top-${i}-end`, source: 'user', timestamp: new Date(Date.UTC(2026, 11, 4) + i * 1000).toISOString() });
    }
    chatResponder = (path) => {
      const q = new URLSearchParams(path.split('?')[1] ?? '');
      const limit = Number(q.get('limit') ?? 0);
      const offset = Number(q.get('offset') ?? 0);
      const end = stored.length - offset;
      return { data: end > 0 ? stored.slice(Math.max(0, end - limit), end) : [], total: stored.length };
    };
    rafSpy = vi.spyOn(window, 'requestAnimationFrame').mockImplementation((cb: FrameRequestCallback) => {
      cb(0);
      return 0;
    });
  });

  afterEach(() => {
    rafSpy.mockRestore();
  });

  /** Writable geometry for the chat scroller (jsdom has no layout). */
  function stubGeometry(el: HTMLElement, geo: { height: number; client: number; top: number }) {
    Object.defineProperty(el, 'scrollHeight', { configurable: true, get: () => geo.height });
    Object.defineProperty(el, 'clientHeight', { configurable: true, get: () => geo.client });
    Object.defineProperty(el, 'scrollTop', {
      configurable: true,
      get: () => geo.top,
      set: (v: number) => { geo.top = v; },
    });
  }

  function scroller(): HTMLElement {
    return container.querySelector('div.overflow-y-auto') as HTMLElement;
  }

  async function scrollTo(el: HTMLElement, geo: { top: number }, top: number) {
    geo.top = top;
    await act(async () => {
      el.dispatchEvent(new Event('scroll', { bubbles: true }));
    });
    await flushEffects();
  }

  function olderCalls() {
    return apiWithTotalCalls.filter((p) => p.includes('/chat?limit=') && p.includes('offset='));
  }

  it('reaching the top by scrolling up loads one older page', async () => {
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    expect(container.textContent ?? '').not.toContain('top-149-end');
    const el = scroller();
    const geo = { height: 5000, client: 500, top: 4500 };
    stubGeometry(el, geo);
    // Past the mount pin's settle window, like a real reader.
    await act(async () => { await new Promise((r) => setTimeout(r, 160)); });

    await scrollTo(el, geo, 2000);
    expect(olderCalls()).toHaveLength(0);
    await scrollTo(el, geo, 40);
    expect(olderCalls()).toHaveLength(1);
    expect(container.textContent ?? '').toContain('top-149-end');
    expect(container.textContent ?? '').toContain('top-50-end');
    expect(container.textContent ?? '').not.toContain('top-49-end');

    // Still at the top: another scroll event there does not chain-load.
    await scrollTo(el, geo, 10);
    expect(olderCalls()).toHaveLength(1);

    // Leave the top and come back: one more page.
    await scrollTo(el, geo, 1500);
    await scrollTo(el, geo, 0);
    expect(olderCalls()).toHaveLength(2);
    expect(container.textContent ?? '').toContain('top-0-end');
  });

  it('a scroll that lands at the top without the reader moving up does not load', async () => {
    await renderChat({ agentStatus: 'idle', sessionId: 's1' });
    await flushEffects();
    const el = scroller();
    const geo = { height: 5000, client: 500, top: 0 };
    stubGeometry(el, geo);
    await act(async () => { await new Promise((r) => setTimeout(r, 160)); });
    // First event at the top (e.g. the first paint before the pin): no move up.
    await scrollTo(el, geo, 0);
    expect(olderCalls()).toHaveLength(0);
    // Content swapped under the view (height changed) clamps scrollTop up: not the reader.
    await scrollTo(el, geo, 3000);
    geo.height = 600;
    await scrollTo(el, geo, 100);
    expect(olderCalls()).toHaveLength(0);
  });
});

// Spec 228 step 1 — a session opens at its unread reply, and only seeing the
// end of that reply (or sending) clears its mark. The rules are tested in
// useReadState.test.ts; here, that this view feeds them the right facts.
describe('ChatView: reading an unread reply', () => {
  const ROW = {
    session_id: 's1', session_uuid: 's1', status: 'idle', last_terminal_event: null,
    pinned_target: null, last_user_at: '2026-11-04T08:00:00Z', last_reply_at: '2026-11-04T08:05:00Z',
    first_reply_at: '2026-11-04T08:05:00Z', checked_reply_at: null as string | null,
  };
  const checkedPosts = () => apiCalls.filter((p) => p === '/api/v2/workbench/checked');
  const readingPosts = () => apiCalls.filter((p) => p === '/api/v2/workbench/reading');
  // Its own project per test: the list and history caches are module-wide.
  const view = (pid: string, sessionId: string, agentStatus = 'idle') => act(async () => {
    root.render(
      <ChatView projectId={pid} project={project} agentStatus={agentStatus as never} agents={[]} sessionId={sessionId} />,
    );
  });
  const settle = async () => { await flushEffects(); await flushEffects(); };

  beforeEach(async () => {
    vi.useFakeTimers({ toFake: ['Date'], now: Date.parse('2026-11-04T12:00:00Z') });
    const { __resetCheckedMarks } = await import('../hooks/useSeenReplies');
    __resetCheckedMarks();
  });
  afterEach(() => { vi.useRealTimers(); chatResponder = null; });

  it('a long reply opens at its start and stays unread; leaving keeps the place; its end reads it', async () => {
    sessionsListResponse = [ROW, { ...ROW, session_id: 's2', session_uuid: 's2', checked_reply_at: ROW.last_reply_at }];
    chatResponder = () => readChat('LONG');
    await withReadLayout(async (scroller) => {
      await view('p-long', 's1');
      await settle();
      expect(scroller().scrollTop).toBe(100 - 72);
      expect(checkedPosts()).toEqual([]);
      await view('p-long', 's2');
      await settle();
      expect(readingPosts()).toHaveLength(1);
      expect(checkedPosts()).toEqual([]);
      await view('p-long', 's1');
      await settle();
      vi.setSystemTime(Date.now() + 1000);
      scroller().scrollTop = 1e6;
      await act(async () => { scroller().dispatchEvent(new Event('scroll', { bubbles: true })); });
      expect(checkedPosts()).toHaveLength(1);
    });
  });

  it('a short reply is read once it is on screen, not by the click', async () => {
    sessionsListResponse = [ROW];
    chatResponder = () => readChat('Short.');
    let release = () => {};
    chatResponseGate = new Promise<void>((r) => { release = r; });
    await withReadLayout(async () => {
      await view('p-short', 's1');
      await settle();
      expect(checkedPosts()).toEqual([]);
      await act(async () => { release(); });
      await settle();
      expect(checkedPosts()).toHaveLength(1);
    });
    chatResponseGate = null;
  });

  it('a session that is working opens at the bottom and reads nothing', async () => {
    sessionsListResponse = [{ ...ROW, status: 'running' }];
    chatResponder = () => readChat('LONG');
    await withReadLayout(async (scroller) => {
      await view('p-live', 's1', 'running');
      await settle();
      await act(async () => { await new Promise((r) => setTimeout(r, 40)); });
      const sc = scroller();
      expect(sc.scrollTop).toBe(sc.scrollHeight - 500);
      expect(sc.scrollTop).toBeGreaterThan(1500);
      expect(checkedPosts()).toEqual([]);
    });
  });

  it('marked unread by hand: opening one with a whole reply clears it; marked while open, it holds', async () => {
    const READ = { ...ROW, checked_reply_at: ROW.last_reply_at };
    sessionsListResponse = [{ ...READ, marked_unread: true }, { ...READ, session_id: 's2', session_uuid: 's2' }];
    chatResponder = () => readChat('Short.');
    const { markUnread, effectiveMarkedUnread } = await import('../hooks/useSeenReplies');
    await withReadLayout(async () => {
      await view('p-mark', 's1');
      await settle();
      expect(checkedPosts()).toHaveLength(1);
      expect(effectiveMarkedUnread('p-mark', 's1', true)).toBe(false);
      await act(async () => { await markUnread('p-mark', 's1'); });
      await settle();
      expect(checkedPosts()).toHaveLength(1);
      await view('p-mark', 's2');
      await settle();
      expect(checkedPosts()).toHaveLength(1);
      await view('p-mark', 's1');
      await settle();
      expect(checkedPosts()).toHaveLength(2);
      expect(effectiveMarkedUnread('p-mark', 's1', false)).toBe(false);
    });
  });

  it('a reply that is not a message says which one it is too', async () => {
    chatInitialResponse = {
      data: [
        { role: 'user', source: 'user', content: 'go', timestamp: '2026-11-04T08:00:00Z' },
        { role: 'system', source: 'management', content: '[cancelled by user]', timestamp: '2026-11-04T08:01:00Z' },
      ],
      total: 2,
    };
    await view('p-line', 's1');
    await settle();
    const line = container.querySelector('[data-testid="sub-agent-activity"]')!;
    expect(line.closest('[data-reply-at]')!.getAttribute('data-reply-at')).toBe('2026-11-04T08:01:00Z');
  });
});

// ─── 1214 A: the phone composer's measured height pads the transcript ──────

describe('1214 A: the transcript pads by the phone composer\'s measured height', () => {
  class RO {
    static all: RO[] = [];
    targets = new Set<Element>();
    constructor(private cb: ResizeObserverCallback) { RO.all.push(this); }
    observe(t: Element) { this.targets.add(t); }
    unobserve(t: Element) { this.targets.delete(t); }
    disconnect() { this.targets.clear(); }
    fire() { this.cb([], this as unknown as ResizeObserver); }
  }
  let rafSpy: ReturnType<typeof vi.spyOn>;
  beforeEach(() => {
    RO.all = [];
    vi.stubGlobal('ResizeObserver', RO);
    rafSpy = vi.spyOn(globalThis, 'requestAnimationFrame')
      .mockImplementation((cb: FrameRequestCallback) => { cb(0); return 0; });
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    rafSpy.mockRestore();
  });

  function composer() {
    return container.querySelector('[data-tour="composer"]') as HTMLElement;
  }
  function chatRoot() {
    return container.querySelector('[data-testid="chat-root"]') as HTMLElement;
  }
  function scroller() {
    return container.querySelector('[data-chat-state], .overflow-y-auto.flex-col.gap-4') as HTMLElement;
  }
  function composerObserver() {
    return RO.all.find((o) => o.targets.has(composer()))!;
  }
  /** The scroller's metrics: content of `content` px plus the bottom padding
   *  the composer height sets (+16), in a `client` px view; scrollTop clamps. */
  function layoutScroller(el: HTMLElement, content: number, client: number, pad: () => number) {
    let top = 0;
    const max = () => Math.max(0, content + pad() - client);
    Object.defineProperty(el, 'scrollHeight', { configurable: true, get: () => content + pad() });
    Object.defineProperty(el, 'clientHeight', { configurable: true, get: () => client });
    Object.defineProperty(el, 'scrollTop', {
      configurable: true,
      // A browser clamps scrollTop whenever the content shrinks under it.
      get: () => Math.min(top, max()),
      set: (v: number) => { top = Math.max(0, Math.min(v, max())); },
    });
    return { max, set: (v: number) => { top = v; } };
  }

  it('publishes the composer height as --composer-h and pads the scroller by it on a phone', async () => {
    chatInitialResponse = { data: [{ role: 'user', content: 'hello-a', source: 'user', timestamp: '2026-12-14T10:00:00Z' }], total: 1 };
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    const el = scroller();
    // The old fixed 80px reserve is gone; the padding is the measured height + 16px.
    expect(el.className).not.toContain('max-md:pb-20');
    expect(el.className).toContain('max-md:pb-[calc(var(--composer-h,160px)_+_16px)]');
    // The jump pill and the action toast sit above the composer too.
    expect(chatRoot().innerHTML).not.toContain('max-md:bottom-[112px]');

    let height = 151.4;
    composer().getBoundingClientRect = () => ({ height } as DOMRect);
    act(() => composerObserver().fire());
    expect(chatRoot().style.getPropertyValue('--composer-h')).toBe('152px');
    height = 214;
    act(() => composerObserver().fire());
    expect(chatRoot().style.getPropertyValue('--composer-h')).toBe('214px');
  });

  it('the conversation and the composer share one reading column, the messages giving back their scrollbar', async () => {
    chatInitialResponse = { data: [{ role: 'user', content: 'hello-col', source: 'user', timestamp: '2026-12-14T10:00:00Z' }], total: 1 };
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    // One width, set once on the root; both sides cap against it and never
    // go below the pane's old edges (px-7 for messages, px-4 for the composer).
    expect(chatRoot().style.getPropertyValue('--chat-read-w')).toBe('820px');
    const el = scroller();
    // The left side gives back the avatar gutter, so the text meets the composer's left edge.
    expect(el.className).toContain('pl-[max(1.75rem,calc((100%_-_var(--chat-read-w))/2_-_2.25rem))]');
    expect(el.className).toContain('pr-[max(1.75rem,calc((100%_-_var(--chat-read-w))/2_-_var(--chat-sb,0px)))]');
    expect(el.className).not.toMatch(/(^|\s)px-7(\s|$)/);
    expect(composer().className).toContain('px-[max(1rem,calc((100%_-_var(--chat-read-w))/2))]');
    // A classic scrollbar (Windows) narrows the scroller; its width is published.
    Object.defineProperty(el, 'offsetWidth', { configurable: true, get: () => 1000 });
    Object.defineProperty(el, 'clientWidth', { configurable: true, get: () => 985 });
    act(() => RO.all.filter((o) => o.targets.has(el)).forEach((o) => o.fire()));
    expect(chatRoot().style.getPropertyValue('--chat-sb')).toBe('15px');
  });

  it('a view at the bottom stays at the bottom when the composer grows; a reader scrolled up is left alone', async () => {
    chatInitialResponse = { data: [{ role: 'user', content: 'hello-b', source: 'user', timestamp: '2026-12-14T10:00:00Z' }], total: 1 };
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    let height = 150;
    composer().getBoundingClientRect = () => ({ height } as DOMRect);
    const pad = () => Number.parseInt(chatRoot().style.getPropertyValue('--composer-h') || '160', 10) + 16;
    const el = scroller();
    const metrics = layoutScroller(el, 2000, 600, pad);
    act(() => composerObserver().fire());
    el.scrollTop = metrics.max(); // at the bottom
    // The draft grows to three lines: the composer is taller.
    height = 230;
    act(() => composerObserver().fire());
    expect(el.scrollTop).toBe(metrics.max());
    expect(el.scrollTop).toBe(2000 + 230 + 16 - 600);
    // Shrinks back after send: still pinned (clamped to the new bottom).
    height = 150;
    act(() => composerObserver().fire());
    expect(el.scrollTop).toBe(metrics.max());

    // The reader scrolls up (past the session-open pin's settle window);
    // the composer grows; their place is kept.
    await act(async () => { await new Promise((r) => setTimeout(r, 200)); });
    metrics.set(300);
    act(() => { el.dispatchEvent(new Event('scroll')); });
    height = 260;
    act(() => composerObserver().fire());
    expect(el.scrollTop).toBe(300);
  });
});

// ─── 1214 B2/B3: a worker turn that ended while the page was not listening ─

describe('1214 B2/B3: a worker turn whose events were lost settles on screen', () => {
  const CC = [{ slug: 'claude-code', name: 'Claude Code' }];
  const H = 'claude-code';
  const ask = { role: 'user', content: 'ask-1214', source: 'user', timestamp: '2026-12-14T09:00:00.000Z' };
  const reply = {
    role: 'assistant', content: 'persisted-reply-1214', source: 'sub_agent', sub_agent_handle: H,
    sub_agent_tool_rows: [], timestamp: '2026-12-14T09:01:00.000Z', session_id: 's1',
  };
  function setStatus(status: string, { push }: { push: boolean }) {
    const info = { handle: H, display_name: H, status, awaiting_approval: false, background_commands: [] };
    if (!subAgentStatusBySession.has('s1')) subAgentStatusBySession.set('s1', new Map());
    subAgentStatusBySession.get('s1')!.set(H, info);
    if (push) emitWs('sub_agent.status', { type: 'sub_agent.status', project_id: 'p1', session_id: 's1', ...info });
  }
  async function liveTurn() {
    await act(async () => {
      setStatus('running', { push: true });
      emitWs('chat.sub_agent_message', {
        type: 'chat.sub_agent_message', project_id: 'p1', session_id: 's1',
        content: 'live-reply-1214', source: H, timestamp: new Date().toISOString(),
      });
      emitWs('agent.activity', workerTool({ source: H, tool_call_id: 't1214', arguments: { file_path: 'C:/tmp/p1/x.txt' } }));
    });
    expect(container.textContent ?? '').toContain('live-reply-1214');
    expect(runningCapsules()).toHaveLength(1);
  }
  function runningCapsules() {
    return Array.from(container.querySelectorAll('[data-testid="agent_run"][data-capsule-status="running"]'));
  }
  function chatFetches() {
    return apiWithTotalCalls.filter((p) => p.includes('/chat?limit=')).length;
  }
  async function reconnect() {
    wsConnectionState = 'disconnected';
    await renderChat({ agentStatus: 'idle', sessionId: 's1', agents: CC });
    wsConnectionState = 'connected';
    await renderChat({ agentStatus: 'idle', sessionId: 's1', agents: CC });
    await flushEffects();
  }
  async function waitSettle() {
    await act(async () => { await new Promise((r) => setTimeout(r, WORKER_SETTLE_MS + 150)); });
    await flushEffects();
  }
  async function mount() {
    sessionsListResponse = [{ session_id: 's1', session_uuid: 'u1', status: 'idle', last_terminal_event: null, pinned_target: H }];
    chatInitialResponse = { data: [ask], total: 1 };
    await renderChat({ agentStatus: 'idle', sessionId: 's1', agents: CC });
    await flushEffects();
  }

  it('the first connect does not refetch; a reconnect reloads the open chat', async () => {
    await mount();
    const before = chatFetches();
    await renderChat({ agentStatus: 'idle', sessionId: 's1', agents: CC });
    await flushEffects();
    expect(chatFetches()).toBe(before);
    chatInitialResponse = { data: [ask, reply], total: 2 };
    await reconnect();
    expect(chatFetches()).toBe(before + 1);
    expect(container.textContent ?? '').toContain('persisted-reply-1214');
  });

  it('Case B: the turn ended while the socket was down — after the reconnect the spinner ends and the reply shows', async () => {
    await mount();
    await liveTurn();
    // Offline: the worker finished, its idle + terminal were never received.
    setStatus('idle', { push: false });
    chatInitialResponse = { data: [ask, reply], total: 2 };
    await reconnect();
    await waitSettle();
    expect(runningCapsules()).toHaveLength(0);
    expect(container.textContent ?? '').toContain('persisted-reply-1214');
    expect(container.textContent ?? '').not.toContain('live-reply-1214');
  });

  it('a pushed idle whose terminal event was lost: the block ends and the history reloads', async () => {
    await mount();
    await liveTurn();
    chatInitialResponse = { data: [ask, reply], total: 2 };
    const before = chatFetches();
    await act(async () => { setStatus('idle', { push: true }); });
    expect(runningCapsules()).toHaveLength(1); // the terminal still has its moment
    await waitSettle();
    expect(chatFetches()).toBe(before + 1);
    expect(runningCapsules()).toHaveLength(0);
    expect(container.textContent ?? '').toContain('persisted-reply-1214');
  });

  it('a terminal on a live socket settles it once: the fallback adds no second refetch', async () => {
    await mount();
    await liveTurn();
    chatInitialResponse = { data: [ask, reply], total: 2 };
    const before = chatFetches();
    await act(async () => { setStatus('idle', { push: true }); });
    await act(async () => {
      emitWs('sub_agent.completed', { type: 'sub_agent.completed', project_id: 'p1', session_id: 's1', handle: H, summary: 'ok' });
    });
    await flushEffects();
    await waitSettle();
    expect(chatFetches()).toBe(before + 1);
    expect(container.textContent ?? '').toContain('persisted-reply-1214');
  });

  it('a healthy reconnect mid-turn keeps the live turn on screen', async () => {
    await mount();
    await liveTurn();
    // The worker is still running on the server; history has not caught up.
    chatInitialResponse = { data: [ask], total: 1 };
    const before = chatFetches();
    await reconnect();
    await waitSettle();
    expect(chatFetches()).toBe(before + 1);
    expect(container.textContent ?? '').toContain('live-reply-1214');
    expect(runningCapsules()).toHaveLength(1);
    // Nothing was duplicated by the reconnect.
    const text = container.textContent ?? '';
    expect(text.indexOf('live-reply-1214')).toBe(text.lastIndexOf('live-reply-1214'));
    expect(text.indexOf('ask-1214')).toBe(text.lastIndexOf('ask-1214'));
  });

  it('B3: while the worker reads running its status is re-read every 5 s, and a missed idle heals', async () => {
    await mount();
    await liveTurn();
    const statusReads = () => apiCalls.filter((p) => p.includes('/sub-agents/status')).length;
    chatInitialResponse = { data: [ask, reply], total: 2 };
    // The idle is lost: no event, no reconnect. Only the poll can see it.
    setStatus('idle', { push: false });
    const before = statusReads();
    await act(async () => { await new Promise((r) => setTimeout(r, WORKER_STATUS_POLL_MS + 100)); });
    await flushEffects();
    expect(statusReads()).toBeGreaterThan(before);
    await waitSettle();
    expect(runningCapsules()).toHaveLength(0);
    expect(container.textContent ?? '').toContain('persisted-reply-1214');
    // Idle now: the poll has stopped.
    const after = statusReads();
    await act(async () => { await new Promise((r) => setTimeout(r, WORKER_STATUS_POLL_MS + 100)); });
    expect(statusReads()).toBe(after);
  }, 20_000);

  it('endWorkerBlocks closes the worker\'s running capsule and leaves others alone', () => {
    const items = [
      { type: 'agent_run', capsule_id: 'a', status: 'running', source: H, items: [{ type: 'tool_call_row', tool_name: 'Read' }] },
      { type: 'agent_run', capsule_id: 'b', status: 'running', source: 'codex', items: [{ type: 'tool_call_row', tool_name: 'Read' }] },
    ] as unknown as DisplayItem[];
    const out = endWorkerBlocks(items, H) as Array<{ capsule_id: string; status: string }>;
    expect(out.find((i) => i.capsule_id === 'a')!.status).toBe('completed');
    expect(out.find((i) => i.capsule_id === 'b')!.status).toBe('running');
  });
});

// --------------------------------------------------------------------------
// Dictation: the mic sits in the control row only where this page can record
// (a secure page with getUserMedia) and the daemon has voice.
// --------------------------------------------------------------------------
describe('Composer mic (dictation)', () => {
  const READY_VOICE: VoiceSnapshot = {
    available: true, max_seconds: 120, active: 'whisper',
    models: [
      { id: 'whisper', size: 1, state: 'ready', progress: 100, error: null },
      { id: 'sensevoice', size: 1, state: 'absent', progress: 0, error: null },
    ],
  };
  const mic = () => container.querySelector('[data-testid="composer-bar"] [data-testid="composer-mic"]');
  function canRecordHere(on: boolean) {
    Object.defineProperty(window, 'isSecureContext', { value: on, configurable: true });
    Object.defineProperty(navigator, 'mediaDevices', {
      value: on ? { getUserMedia: () => Promise.reject(new Error('not in tests')) } : undefined,
      configurable: true,
    });
  }
  afterEach(() => {
    __resetVoiceStore();
    canRecordHere(false);
  });

  it('shows the mic just before send on a page that can record', async () => {
    __resetVoiceStore(READY_VOICE);
    canRecordHere(true);
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    expect(mic()).not.toBeNull();
    const send = container.querySelector('[data-testid="composer-send"]')!;
    expect(mic()!.compareDocumentPosition(send) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it('no mic where the browser cannot record (plain-http Wi-Fi, a web view without getUserMedia)', async () => {
    __resetVoiceStore(READY_VOICE);
    canRecordHere(false);
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    expect(mic()).toBeNull();
  });

  it('no mic on a daemon without voice', async () => {
    __resetVoiceStore(false);
    canRecordHere(true);
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    expect(mic()).toBeNull();
  });

  it('a page that can record shows the mic with no model yet (the click offers one)', async () => {
    __resetVoiceStore({ ...READY_VOICE, active: null });
    canRecordHere(true);
    await renderChat({ sessionId: 's1' });
    await flushEffects();
    expect(mic()).not.toBeNull();
  });
});

describe('Session worktree toggle (2026-12-16)', () => {
  const GIT = { available: true, can_create: true, worktrees: [{ path: '/other', branch: 'x', main: false }] };
  const toggle = () => container.querySelector('[data-testid="composer-folder"]') as HTMLButtonElement | null;
  const viewProject = (projectId: string) => act(async () => {
    root.render(
      <ChatView projectId={projectId} project={{ ...project, project_id: projectId }}
        agentStatus={'idle' as never} agents={[]} sessionId={`${projectId}-new`} />,
    );
  });
  async function send(text: string) {
    await act(async () => { typeInComposer(text); });
    const btn = container.querySelector('button[aria-label="Send"]') as HTMLButtonElement;
    await act(async () => { btn.click(); });
    await flushEffects();
  }

  it('starts off in a git project, lists no checkouts, and sends no worktree', async () => {
    worktreesResponder = () => GIT;
    await viewProject('wt-a');
    await flushEffects();
    expect(toggle()).not.toBeNull();
    expect(toggle()!.getAttribute('aria-pressed')).toBe('false');
    expect(toggle()!.getAttribute('data-on')).toBe('false');
    expect(container.textContent).not.toContain('/other');
    await send('hello');
    expect(injectCalls.length).toBe(1);
    // injectMessage(..., answering, routedBy, worktree)
    expect(injectCalls[0][10]).toBeUndefined();
  });

  it('on: the first message asks for a new worktree, and the position is remembered', async () => {
    worktreesResponder = () => GIT;
    await viewProject('wt-b');
    await flushEffects();
    await act(async () => { toggle()!.click(); });
    expect(toggle()!.getAttribute('aria-pressed')).toBe('true');
    expect(localStorage.getItem('orbital.newWorktree.wt-b')).toBe('1');
    await send('hello');
    expect(injectCalls[0][10]).toEqual({ new: true });
  });

  it('remembers its position per project', async () => {
    worktreesResponder = () => GIT;
    localStorage.setItem('orbital.newWorktree.wt-c', '1');
    await viewProject('wt-c');
    await flushEffects();
    expect(toggle()!.getAttribute('aria-pressed')).toBe('true');
    await viewProject('wt-d');
    await flushEffects();
    expect(toggle()!.getAttribute('aria-pressed')).toBe('false');
    await viewProject('wt-c');
    await flushEffects();
    expect(toggle()!.getAttribute('aria-pressed')).toBe('true');
  });

  it('hidden when no new worktree can be made; a remembered "on" then sends the project folder', async () => {
    worktreesResponder = () => ({ ...GIT, can_create: false });
    localStorage.setItem('orbital.newWorktree.wt-e', '1');
    await viewProject('wt-e');
    await flushEffects();
    expect(toggle()).toBeNull();
    await send('hello');
    expect(injectCalls[0][10]).toBeUndefined();
  });

  it('hidden outside git and when the options never arrive', async () => {
    worktreesResponder = () => ({ available: false });
    await viewProject('wt-f');
    await flushEffects();
    expect(toggle()).toBeNull();
    worktreesResponder = () => { throw new Error('404'); };
    await viewProject('wt-g');
    await flushEffects();
    expect(toggle()).toBeNull();
  });
});

describe('Supervisor mode toggle', () => {
  const AGENTS = [{ slug: 'claude-code', name: 'Claude Code' }, { slug: 'codex', name: 'Codex' }];
  const ready = (slug: string, ok = true) => ({ slug, name: slug, installed: true, ready: ok });
  const row = (over: object = {}) => ({
    session_id: 's1', session_uuid: 's1', status: 'idle', last_terminal_event: null, pinned_target: null, ...over,
  });
  const toggle = () => container.querySelector('[data-testid="composer-supervisor"]') as HTMLButtonElement | null;
  const pressed = () => toggle()!.getAttribute('aria-pressed');
  async function show(agents = AGENTS, list = [ready('claude-code'), ready('codex')], over: object = {}) {
    setAgentAvailability(list);
    sessionsListResponse = [row(over)];
    await renderChat({ sessionId: 's1', agents });
    await flushEffects();
  }
  async function send(text: string) {
    await act(async () => { typeInComposer(text); });
    await act(async () => { (container.querySelector('button[aria-label="Send"]') as HTMLButtonElement).click(); });
    await flushEffects();
  }
  // injectMessage(..., routedBy, worktree, todoId, supervisor)
  const sent = (i: number) => injectCalls[i][12];

  it('is there in a started session (where the worktree toggle is gone), off, with the same look', async () => {
    worktreesResponder = () => ({ available: true, can_create: true });
    await show();
    expect(container.querySelector('[data-testid="composer-folder"]')).toBeNull();
    expect(pressed()).toBe('false');
    await send('hello');
    expect(sent(0)).toBeUndefined();
    expect(toggle()).not.toBeNull();
  });

  it('a move goes out with the next send, and stays on', async () => {
    await show();
    await act(async () => { toggle()!.click(); });
    expect(pressed()).toBe('true');
    await send('one');
    expect(sent(0)).toBe(true);
    expect(pressed()).toBe('true');
  });

  it('shows what the session has stored, and turning it off is sent', async () => {
    await show(AGENTS, undefined, { supervisor: true });
    expect(pressed()).toBe('true');
    await send('one');
    expect(sent(0)).toBeUndefined();
    await act(async () => { toggle()!.click(); });
    expect(pressed()).toBe('false');
    await send('two');
    expect(sent(1)).toBe(false);
  });

  it('a move made while the list still lags the last send is kept', async () => {
    await show();
    await act(async () => { toggle()!.click(); });
    await send('one');
    await act(async () => { toggle()!.click(); });
    await flushEffects();
    expect(pressed()).toBe('false');
    sessionsListResponse = [row({ supervisor: true })];
    await act(async () => { emitWs('agent.status', { type: 'agent.status', project_id: 'p1', session_id: 's1', status: 'idle' }); });
    await flushEffects();
    expect(pressed()).toBe('false');
    await send('two');
    expect(sent(1)).toBe(false);
  });

  it('is there with no other agent: the agent has its own sub-agents', async () => {
    await show([], []);
    expect(toggle()).not.toBeNull();
  });

  it('sits right after the worktree toggle, with its look and a sentence on hover', async () => {
    worktreesResponder = () => ({ available: true, can_create: true });
    setAgentAvailability([ready('claude-code')]);
    sessionsListResponse = [];
    await renderChat({ agents: AGENTS });
    await flushEffects();
    const worktree = container.querySelector('[data-testid="composer-folder"]') as HTMLElement;
    expect(worktree).not.toBeNull();
    expect(worktree.nextElementSibling).toBe(toggle());
    expect(toggle()!.className).toBe(worktree.className);
  });
});
