// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * The desktop app chooses a folder in the system's own window, in every place
 * that asks for one: a pick fills it in, a cancel changes nothing, and a
 * window that could not open leaves the in-app browser. Without the bridge
 * (browser, phone) the in-app browser opens as before: the screens' own tests.
 */

import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const { apiFn } = vi.hoisted(() => ({ apiFn: vi.fn() }));
vi.mock('../config', () => ({
  api: (...args: unknown[]) => apiFn(...args),
  ApiError: class extends Error {},
  isRemotePhone: false,
  BASE_URL: '',
}));
vi.mock('./FolderBrowserPanel', () => ({ default: () => <div data-testid="in-app-browser" /> }));

import CreateProject from './CreateProject';
import ImportProjectsStep from './ImportProjectsStep';
import NewProjectSheet from './sessionSelect/NewProjectSheet';
import AddFolderLine from './welcome/AddFolderLine';
import { LocaleProvider } from '../i18n/LocaleContext';
import type { OnboardingScan } from '../hooks/useOnboardingScan';

const PICKED = '/Users/x/Contracts';
const bridge = vi.fn<(start?: string) => Promise<string | null>>();

const scan = {
  history: null, error: false, settled: true, retry: () => {},
  importable: {
    status: 'ready', candidates: [],
    groups: [{
      id: 'g', session_count: 2, last_activity: null, by_agent: { codex: 2 }, reasons: [],
      suggested_folder: '/Users/x/Reports', members: [],
    }],
  },
} as unknown as OnboardingScan;

const onAdded = vi.fn();
const added = `/api/v2/onboarding/folder-candidates?path=${encodeURIComponent(PICKED)}`;
const asked = () => apiFn.mock.calls.some((c) => c[0] === added);

const places = {
  create: {
    ui: () => <CreateProject onSubmit={async () => {}} onCancel={() => {}} />,
    button: () => screen.getByText('Choose a folder'),
    filled: () => screen.queryByText(PICKED) !== null,
  },
  sheet: {
    ui: () => <NewProjectSheet anchor={document.body} fileCount={0} onCreate={async () => {}} onClose={() => {}} />,
    button: () => screen.getByTestId('new-project-choose'),
    filled: () => (screen.getByTestId('new-project-name') as HTMLInputElement).value === 'Contracts',
  },
  welcome: {
    ui: () => <AddFolderLine onAdded={onAdded} />,
    button: () => screen.getByTestId('welcome-add-folder'),
    filled: () => onAdded.mock.calls.length === 1 && asked(),
  },
  import: {
    ui: () => <ImportProjectsStep scan={scan} onImported={() => {}} />,
    button: () => screen.getByTestId('import-add-folder'),
    filled: () => screen.queryByTestId(`import-check-${PICKED}`) !== null && asked(),
  },
  group: {
    ui: () => <ImportProjectsStep scan={scan} onImported={() => {}} />,
    button: () => screen.getByTestId('import-group-choose-g'),
    filled: () => screen.getByTestId('import-group-title-g').textContent === 'Contracts',
  },
};

const click = (el: HTMLElement) => act(async () => { fireEvent.click(el); });

beforeEach(() => {
  bridge.mockReset();
  onAdded.mockReset();
  apiFn.mockReset();
  apiFn.mockImplementation(async (path: string) => {
    if (path === '/api/v2/settings') return { llm: { api_key_set: true } };
    if (path === added) {
      return { path: PICKED, key: PICKED, single: true, candidates: [
        { source: 'folder', name: 'Contracts', path: PICKED, session_count: 0, last_activity: null }] };
    }
    if (path.startsWith('/api/v2/onboarding/folder-candidates')) throw new Error('403');
    return {};
  });
  window.pywebview = { api: { pick_folder: bridge } };
});
afterEach(() => { cleanup(); delete window.pywebview; });

describe.each(Object.entries(places))('%s', (_name, place) => {
  it('a pick fills the folder in, with no in-app browser', async () => {
    bridge.mockResolvedValue(PICKED);
    render(<LocaleProvider>{place.ui()}</LocaleProvider>);
    await click(place.button());
    expect(bridge).toHaveBeenCalledTimes(1);
    expect(place.filled()).toBe(true);
    expect(screen.queryByTestId('in-app-browser')).toBeNull();
  });

  it('a cancel changes nothing, and the button works again', async () => {
    bridge.mockResolvedValue(null);
    render(<LocaleProvider>{place.ui()}</LocaleProvider>);
    await click(place.button());
    expect(place.filled()).toBe(false);
    expect(screen.queryByTestId('in-app-browser')).toBeNull();
    await click(place.button());
    expect(bridge).toHaveBeenCalledTimes(2);
  });

  it('a window that could not open leaves the in-app browser', async () => {
    bridge.mockRejectedValue(new Error('no window'));
    render(<LocaleProvider>{place.ui()}</LocaleProvider>);
    await click(place.button());
    expect(screen.getByTestId('in-app-browser')).toBeInTheDocument();
  });
});

it('Change opens at the folder already chosen', async () => {
  bridge.mockResolvedValue(PICKED);
  render(<LocaleProvider>{places.create.ui()}</LocaleProvider>);
  await click(places.create.button());
  expect(bridge).toHaveBeenLastCalledWith();
  await click(screen.getByText('Change'));
  expect(bridge).toHaveBeenLastCalledWith(PICKED);
});

it.each(['welcome', 'import'] as const)('%s: a folder that cannot be read says so', async (name) => {
  bridge.mockResolvedValue('/Users/x/Locked');
  render(<LocaleProvider>{places[name].ui()}</LocaleProvider>);
  await click(places[name].button());
  expect(screen.getByRole('alert').textContent).toBe("Can't open this folder");
});

it('a second click while the window is up does not open another', async () => {
  bridge.mockReturnValue(new Promise(() => {}));
  // Last in the file: this pick never ends.
  render(<LocaleProvider>{places.welcome.ui()}</LocaleProvider>);
  await click(places.welcome.button());
  await click(places.welcome.button());
  expect(bridge).toHaveBeenCalledTimes(1);
});
