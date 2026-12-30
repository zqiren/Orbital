// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * App-level wiring: what App does with the event stream's state and with the
 * `open-global-settings` window event. Every page and the sidebar are stubbed;
 * only App's own effects run.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, render } from '@testing-library/react';
import type { ConnectionState } from './hooks/useWebSocket';

const h = vi.hoisted(() => ({
  connectionState: 'connecting' as 'connected' | 'connecting' | 'disconnected',
  listProjects: vi.fn(async () => [] as unknown[]),
  on: vi.fn(),
  off: vi.fn(),
  subscribe: vi.fn(),
  unsubscribe: vi.fn(),
  send: vi.fn(),
  settingsProps: [] as Array<Record<string, unknown>>,
}));

vi.mock('./hooks/useWebSocket', async (orig) => ({
  ...(await orig<typeof import('./hooks/useWebSocket')>()),
  useWebSocket: () => ({
    connectionState: h.connectionState,
    on: h.on,
    off: h.off,
    subscribe: h.subscribe,
    unsubscribe: h.unsubscribe,
    send: h.send,
  }),
}));
vi.mock('./hooks/useProjects', async (orig) => ({
  ...(await orig<typeof import('./hooks/useProjects')>()),
  useProjects: () => ({
    projects: [],
    listProjects: h.listProjects,
    createProject: vi.fn(),
    refreshProject: vi.fn(),
    updateProject: vi.fn(),
    reorderProjects: vi.fn(),
    deleteProject: vi.fn(),
  }),
}));
// Every request fails: App's own fetches all tolerate that, and the platform
// check then answers "set up" below.
vi.mock('./config', async (orig) => ({
  ...(await orig<typeof import('./config')>()),
  api: vi.fn(async (path: string) => {
    if (path === '/api/v2/platform/status') return { platform: 'null', setup_complete: true, setup_issues: [] };
    throw new Error('offline');
  }),
}));
vi.mock('./utils/firstRun', async (orig) => ({
  ...(await orig<typeof import('./utils/firstRun')>()),
  needsSetupWizard: () => false,
}));

vi.mock('./components/UpdatePill', () => ({ default: () => null }));
vi.mock('./components/AgentUpdateCard', () => ({ default: () => null }));
vi.mock('./components/SetupGate', () => ({ default: () => null }));
vi.mock('./components/welcome/WelcomePage', () => ({ default: () => null }));
vi.mock('./components/Sidebar', () => ({ default: () => null }));
vi.mock('./components/DesktopSidebar', () => ({ default: () => null, SidebarRail: () => null }));
vi.mock('./components/ProjectSearch', () => ({ default: () => null }));
vi.mock('./components/CreateProject', () => ({ default: () => null }));
vi.mock('./components/ImportProjectsDialog', () => ({ default: () => null }));
vi.mock('./tour/FirstJourneyTour', () => ({ default: () => null }));
vi.mock('./components/ProjectDetail', () => ({ default: () => null }));
vi.mock('./components/AppPhoneHeader', () => ({ default: () => null }));
vi.mock('./components/QueueTab', () => ({ default: () => null }));
vi.mock('./components/SettingsModalPage', () => ({ default: () => null }));
vi.mock('./components/PricingEditorPage', () => ({ default: () => null }));
vi.mock('./components/ChatTab', () => ({ default: () => null }));
vi.mock('./components/NewSessionPage', () => ({ default: () => null }));
vi.mock('./components/WorkbenchPage', () => ({ default: () => null }));
vi.mock('./components/TodoPage', () => ({ default: () => null }));
vi.mock('./components/ArtifactsPage', () => ({ default: () => null }));
vi.mock('./components/PhoneOffer', () => ({ default: () => null }));
vi.mock('./components/ComputerAway', () => ({ default: () => null }));
// The page is stubbed (it records its props); the event reader stays real.
vi.mock('./components/GlobalSettings', async (orig) => ({
  ...(await orig<typeof import('./components/GlobalSettings')>()),
  default: (props: Record<string, unknown>) => {
    h.settingsProps.push(props);
    return null;
  },
}));

import App from './App';

async function settle() {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

async function renderApp(state: ConnectionState) {
  h.connectionState = state;
  const view = render(<App />);
  await settle();
  return {
    async setConnection(next: ConnectionState) {
      h.connectionState = next;
      view.rerender(<App />);
      await settle();
    },
  };
}

beforeEach(() => {
  h.listProjects.mockClear();
  h.settingsProps.length = 0;
  vi.stubGlobal('matchMedia', (query: string) => ({
    matches: false,
    media: query,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }));
  vi.stubGlobal('fetch', vi.fn(async () => { throw new Error('offline'); }));
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('App — the project list when the event stream comes up', () => {
  // A phone whose first handshake hangs: the connect timeout tries again, so
  // the state goes connecting → connected and never reads 'disconnected'.
  it('fetches the project list again on connecting → connected', async () => {
    const app = await renderApp('connecting');
    h.listProjects.mockClear();

    await app.setConnection('connected');

    expect(h.listProjects).toHaveBeenCalledTimes(1);
  });

  it('fetches it again after a drop (connected → disconnected → connected)', async () => {
    const app = await renderApp('connected');
    await app.setConnection('disconnected');
    h.listProjects.mockClear();

    await app.setConnection('connected');

    expect(h.listProjects).toHaveBeenCalledTimes(1);
  });

  it('does not fetch while the stream stays connected', async () => {
    const app = await renderApp('connecting');
    await app.setConnection('connected');
    h.listProjects.mockClear();

    await app.setConnection('connected');

    expect(h.listProjects).not.toHaveBeenCalled();
  });
});

describe('App — the open-global-settings event', () => {
  function lastSettingsProps() {
    return h.settingsProps[h.settingsProps.length - 1];
  }
  async function openSettings(detail?: unknown) {
    await act(async () => {
      window.dispatchEvent(new CustomEvent('open-global-settings', { detail }));
    });
  }

  it('asks for a new scroll each time, also when the section is the same', async () => {
    await renderApp('connected');

    await openSettings({ section: 'phone-pairing' });
    const first = lastSettingsProps();
    await openSettings({ section: 'phone-pairing' });
    const second = lastSettingsProps();

    expect(first.scrollToSection).toBe('phone-pairing');
    expect(second.scrollToSection).toBe('phone-pairing');
    expect(second.scrollRequest).not.toBe(first.scrollRequest);
  });

  it('a bare event still opens the page with no section', async () => {
    await renderApp('connected');

    await openSettings();

    expect(lastSettingsProps().scrollToSection).toBeUndefined();
  });

  // Spec 240: only the sidebar's phone button asks to connect a phone.
  it('carries a connect request only for an event that asks for one', async () => {
    await renderApp('connected');

    await openSettings({ section: 'phone-pairing' });
    expect(lastSettingsProps().phoneConnectRequest).toBe(0);
    await openSettings();
    expect(lastSettingsProps().phoneConnectRequest).toBe(0);

    await openSettings({ section: 'phone-pairing', connectPhone: true });
    const first = lastSettingsProps().phoneConnectRequest as number;
    expect(first).toBeGreaterThan(0);

    // A second click on the button is a new request.
    await openSettings({ section: 'phone-pairing', connectPhone: true });
    expect(lastSettingsProps().phoneConnectRequest).toBeGreaterThan(first);
  });

  it('a connect request does not wait for a later visit to Settings', async () => {
    await renderApp('connected');
    await openSettings({ section: 'phone-pairing', connectPhone: true });
    expect(lastSettingsProps().phoneConnectRequest).toBeGreaterThan(0);

    await act(async () => {
      (lastSettingsProps().onBack as () => void)();
    });
    await openSettings({ section: 'llm' });

    expect(lastSettingsProps().phoneConnectRequest).toBe(0);
  });
});
