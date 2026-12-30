// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * Global settings saves as you go, like project settings. It used to end in a
 * single Save button below thirteen sections — every one of which, except the
 * five fields this page owns, had been saving itself all along.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';

const api = vi.hoisted(() => vi.fn());
vi.mock('../config', async (orig) => ({ ...(await orig<typeof import('../config')>()), api }));
vi.mock('../hooks/useCredentialCards', () => ({
  useCredentialCards: () => ({ cards: [], defaultCardId: null }),
}));
// The self-saving sections are not under test; stub them out.
vi.mock('./CredentialCards', () => ({ default: () => null }));
vi.mock('./CredentialStore', () => ({ default: () => null }));
vi.mock('./BrowserSignInCard', () => ({ default: () => null }));
vi.mock('./PairPhone', () => ({
  default: ({ connectRequest }: { connectRequest?: number }) => (
    <div data-testid="pair-phone-stub" data-connect-request={String(connectRequest ?? '')} />
  ),
}));
vi.mock('./SubAgentSettings', () => ({ default: () => null }));
vi.mock('./ConnectorSettings', () => ({ default: () => null }));
vi.mock('./TelemetrySettings', () => ({ default: () => null }));
vi.mock('./AboutSection', () => ({ default: () => null }));
// The rail is stubbed; its section-scroll helper stays real (the deep link uses it).
vi.mock('./SettingsRail', async (orig) => ({
  ...(await orig<typeof import('./SettingsRail')>()),
  default: () => null,
}));

import GlobalSettings, { requestedPhoneConnect, requestedSettingsSection } from './GlobalSettings';
import { translate } from '../i18n/useT';

const SETTINGS = {
  user_preferences_content: 'I like short answers',
  user_memory_content: '',
  user_memory_enabled: true,
  scratch_workspace: '/tmp/scratch',
  llm: { fallback_models: [] },
};

async function renderLoaded() {
  render(<GlobalSettings onBack={vi.fn()} />);
  await act(async () => { await vi.advanceTimersByTimeAsync(0); });
}

function puts() {
  return api.mock.calls
    .filter(([, opts]) => opts?.method === 'PUT')
    .map(([path, opts]) => [path, JSON.parse(opts.body)]);
}

beforeEach(() => {
  vi.useFakeTimers();
  api.mockReset();
  api.mockResolvedValue({});
  vi.stubGlobal('fetch', vi.fn(async (url: string) => ({
    ok: String(url).endsWith('/settings'),
    json: async () => (String(url).endsWith('/settings') ? SETTINGS : {}),
  })));
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe('GlobalSettings — autosave', () => {
  it('has no Save button', async () => {
    await renderLoaded();
    expect(screen.queryByTestId('global-settings-save')).not.toBeInTheDocument();
    expect(screen.getByTestId('global-settings-autosave-hint')).toBeInTheDocument();
  });

  it('saves a typed field after a pause, as a patch of that field only', async () => {
    await renderLoaded();
    const aboutYou = screen.getByDisplayValue('I like short answers');
    fireEvent.change(aboutYou, { target: { value: 'I like long answers' } });
    expect(puts()).toEqual([]);
    await act(async () => { await vi.advanceTimersByTimeAsync(900); });
    expect(puts()).toEqual([
      ['/api/v2/settings', { user_preferences_content: 'I like long answers' }],
    ]);
  });

  it('saves on leaving the field without waiting out the pause', async () => {
    await renderLoaded();
    const aboutYou = screen.getByDisplayValue('I like short answers');
    fireEvent.change(aboutYou, { target: { value: 'x' } });
    fireEvent.blur(aboutYou);
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(puts()).toEqual([['/api/v2/settings', { user_preferences_content: 'x' }]]);
  });

  it('saves the user-memory switch at once', async () => {
    await renderLoaded();
    fireEvent.click(screen.getByTestId('user-memory-toggle'));
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(puts()).toEqual([['/api/v2/settings', { user_memory_enabled: false }]]);
  });

  it('never sends an emptied Quick Tasks workspace', async () => {
    await renderLoaded();
    fireEvent.change(screen.getByDisplayValue('/tmp/scratch'), { target: { value: '' } });
    await act(async () => { await vi.advanceTimersByTimeAsync(900); });
    expect(puts()).toEqual([]);
  });
});

// Every field starts empty and a save replaces the stored value, so a field the
// user can edit before their settings arrived is a field that overwrites them.
describe('GlobalSettings — settings not loaded', () => {
  const NOT_LOADED: [string, () => Promise<unknown>][] = [
    ['a network error', async () => { throw new TypeError('Failed to fetch'); }],
    ['a non-OK response', async () => ({
      ok: false, status: 500, json: async () => ({ detail: 'boom' }),
    })],
    ['a load still running', () => new Promise(() => {})],
  ];

  async function renderWith(settings: () => Promise<unknown>) {
    vi.stubGlobal('fetch', vi.fn(async (url: string) => (
      String(url).endsWith('/settings') ? settings() : { ok: false, json: async () => ({}) }
    )));
    await renderLoaded();
  }

  /** Type like a user: a disabled box takes no input (fireEvent would force it). */
  async function type(box: HTMLElement) {
    if (!(box as HTMLTextAreaElement).disabled) {
      fireEvent.change(box, { target: { value: 'typed blind' } });
    }
    await act(async () => { await vi.advanceTimersByTimeAsync(900); });
  }

  it.each(NOT_LOADED)('About You cannot overwrite the stored text after %s', async (_, settings) => {
    await renderWith(settings);
    const box = screen.getByPlaceholderText(translate('en', 'global.aboutYou.placeholder'));
    await type(box);
    expect(puts()).toEqual([]);
    expect(box).toBeDisabled();
  });

  it.each(NOT_LOADED)('user memory cannot overwrite the stored text after %s', async (_, settings) => {
    await renderWith(settings);
    const box = screen.getByTestId('user-memory-textarea');
    await type(box);
    expect(puts()).toEqual([]);
    expect(box).toBeDisabled();
  });

  // The daemon answers null for a file that exists but cannot be read.
  it('a field answered as null is not editable; the rest of the page is', async () => {
    await renderWith(async () => ({
      ok: true,
      json: async () => ({
        ...SETTINGS, user_preferences_content: null, user_memory_content: null,
        rules_files: [{ agent: 'codex', name: 'Codex', path: '/c', tokens: 1 }],
      }),
    }));
    const aboutYou = screen.getByPlaceholderText(translate('en', 'global.aboutYou.placeholder'));
    const memory = screen.getByTestId('user-memory-textarea');
    await type(aboutYou);
    await type(memory);
    expect(puts()).toEqual([]);
    expect(aboutYou).toBeDisabled();
    expect(memory).toBeDisabled();
    expect(screen.queryByRole('button', { name: /^Copy from / })).not.toBeInTheDocument();
    expect(screen.queryByTestId('user-memory-routing-hint')).not.toBeInTheDocument();
    expect(screen.getByDisplayValue('/tmp/scratch')).toBeEnabled();
    expect(screen.getByTestId('user-memory-toggle')).toBeEnabled();
  });

  // .click(), not fireEvent: like a browser, it does nothing on a disabled button.
  async function addFallback() {
    const heading = screen.getByRole('button', { name: translate('en', 'fallback.heading') });
    await act(async () => { heading.click(); });
    await act(async () => { screen.queryByTestId('fallback-add')?.click(); });
  }

  it.each(NOT_LOADED)('the fallback chain cannot be replaced after %s', async (_, settings) => {
    await renderWith(settings);
    await addFallback();
    expect(puts()).toEqual([]);
  });

  it('a loaded fallback chain is extended, not replaced', async () => {
    await renderWith(async () => ({
      ok: true,
      json: async () => ({ ...SETTINGS, llm: { fallback_models: [{ card_id: 'stored' }] } }),
    }));
    const heading = screen.getByRole('button', { name: /^Fallback/ });
    await act(async () => { heading.click(); });
    await act(async () => { screen.getByTestId('fallback-add').click(); });
    expect(puts()).toEqual([
      ['/api/v2/settings', { llm_fallback_models: [{ card_id: 'stored' }, { card_id: null }] }],
    ]);
  });
});

// Spec 237: while About You is empty, one click fills it with the user's own
// rules file for Claude Code or Codex. The server reads the file and answers
// what now belongs in the box.
describe('GlobalSettings — copy an agent\'s rules into About You', () => {
  const RULES_FILES = [
    { agent: 'claude-code', name: 'Claude Code', path: '/home/u/.claude/CLAUDE.md', tokens: 1576 },
    { agent: 'codex', name: 'Codex', path: '/home/u/.codex/AGENTS.md', tokens: 40 },
  ];

  async function renderWith(settings: object) {
    vi.stubGlobal('fetch', vi.fn(async (url: string) => ({
      ok: String(url).endsWith('/settings'),
      json: async () => (String(url).endsWith('/settings') ? { ...SETTINGS, ...settings } : {}),
    })));
    await renderLoaded();
  }
  const box = () => screen.getByPlaceholderText<HTMLTextAreaElement>(
    translate('en', 'global.aboutYou.placeholder'));
  const buttons = () => screen.queryAllByRole('button', { name: /^Copy from / });
  const settle = () => act(async () => { await vi.advanceTimersByTimeAsync(0); });
  const click = (name: string) => act(async () => { screen.getByRole('button', { name }).click(); });

  it('one click asks for the copy alone and shows the answered text', async () => {
    await renderWith({ user_preferences_content: '', rules_files: RULES_FILES });
    expect(buttons().map((b) => b.textContent)).toEqual(['Copy from Claude Code', 'Copy from Codex']);
    let answer: (settings: unknown) => void = () => {};
    api.mockReturnValue(new Promise((resolve) => { answer = resolve; }));

    await click('Copy from Codex');
    expect(puts()).toEqual([['/api/v2/settings', { copy_rules_from: 'codex' }]]);
    expect(box()).toBeDisabled();
    for (const button of buttons()) expect(button).toBeDisabled();

    await act(async () => { answer({ user_preferences_content: 'Run the tests.\n' }); });
    expect(box()).toHaveValue('Run the tests.\n');
    expect(box()).toBeEnabled();
    expect(buttons()).toEqual([]);
    // Showing the text is not an edit: it is not sent back.
    await act(async () => { await vi.advanceTimersByTimeAsync(900); });
    expect(puts()).toHaveLength(1);
  });

  it('the hint names the file, its size and what the click means', async () => {
    await renderWith({ user_preferences_content: '', rules_files: RULES_FILES });
    await click('About copying from Claude Code');
    expect(screen.getByRole('tooltip')).toHaveTextContent(
      'Every agent in every project gets all of /home/u/.claude/CLAUDE.md as instructions, and it may reach other model providers. Check the file first for private details and for anything meant only for Claude Code. About 1,576 tokens, estimated. The file stays unchanged.',
    );
  });

  it('text in the box hides the buttons; clearing it brings them back, and the clearing is saved before the copy', async () => {
    await renderWith({ rules_files: RULES_FILES });
    expect(buttons()).toEqual([]);

    fireEvent.change(box(), { target: { value: '' } });
    expect(buttons()).toHaveLength(2);
    let cleared: (settings: unknown) => void = () => {};
    api.mockReturnValueOnce(new Promise((resolve) => { cleared = resolve; }));
    api.mockResolvedValueOnce({ user_preferences_content: 'Use metric units.' });
    await click('Copy from Claude Code');
    expect(puts()).toEqual([['/api/v2/settings', { user_preferences_content: '' }]]);

    await act(async () => { cleared({}); });
    expect(puts()).toEqual([
      ['/api/v2/settings', { user_preferences_content: '' }],
      ['/api/v2/settings', { copy_rules_from: 'claude-code' }],
    ]);
    expect(box()).toHaveValue('Use metric units.');
  });

  it('a failed request leaves the box empty and the buttons usable', async () => {
    await renderWith({ user_preferences_content: '', rules_files: RULES_FILES });
    api.mockRejectedValue(new Error('offline'));
    await click('Copy from Claude Code');
    await settle();
    expect(puts()).toHaveLength(1);
    expect(box()).toHaveValue('');
    expect(box()).toBeEnabled();
    expect(buttons()).toHaveLength(2);
    for (const button of buttons()) expect(button).toBeEnabled();
  });

  // Retry may only resend what the box shows.
  it('after a failed clearing no copy is asked for, and Retry sends the empty box', async () => {
    await renderWith({ rules_files: RULES_FILES });
    fireEvent.change(box(), { target: { value: '' } });
    api.mockRejectedValueOnce(new Error('offline'));
    // The server still holds the old text, so a copy would answer with it.
    api.mockResolvedValue({ user_preferences_content: 'I like short answers' });
    await click('Copy from Codex');
    await settle();
    const retry = screen.getByTestId('settings-autosave-retry');
    await act(async () => { retry.click(); });
    expect(puts()).toEqual([
      ['/api/v2/settings', { user_preferences_content: '' }],
      ['/api/v2/settings', { user_preferences_content: '' }],
    ]);
    expect(box()).toHaveValue('');

    // Saved now: the same button works.
    api.mockResolvedValue({ user_preferences_content: 'Run the tests.' });
    await click('Copy from Codex');
    expect(puts().at(-1)).toEqual(['/api/v2/settings', { copy_rules_from: 'codex' }]);
    expect(box()).toHaveValue('Run the tests.');
  });

  it('text that failed to save before the box was cleared cannot come back over the copy', async () => {
    await renderWith({ rules_files: RULES_FILES });
    api.mockRejectedValueOnce(new Error('offline'));
    fireEvent.change(box(), { target: { value: 'half a tho' } });
    await act(async () => { await vi.advanceTimersByTimeAsync(900); });
    expect(screen.getByTestId('settings-autosave-retry')).toBeInTheDocument();

    api.mockResolvedValueOnce({});
    api.mockResolvedValueOnce({ user_preferences_content: 'Run the tests.' });
    fireEvent.change(box(), { target: { value: '' } });
    await click('Copy from Codex');
    await settle();
    expect(box()).toHaveValue('Run the tests.');
    expect(screen.queryByTestId('settings-autosave-retry')).not.toBeInTheDocument();
  });

  it('no rules file, no button', async () => {
    await renderWith({ user_preferences_content: '', rules_files: [] });
    expect(buttons()).toEqual([]);
  });

  it('settings that did not load offer no button', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => ({
      ok: false, status: 500, json: async () => ({ user_preferences_content: '', rules_files: RULES_FILES }),
    })));
    await renderLoaded();
    expect(box()).toBeDisabled();
    expect(buttons()).toEqual([]);
  });
});

// Keyless onboarding (contract §4): the composer's "API key required" row
// opens Global Settings at the LLM cards block via detail.section → App →
// this prop.
describe('GlobalSettings — section deep link', () => {
  it('scrolls the named data-settings-section into view once loaded', async () => {
    const scrolled: string[] = [];
    const original = Element.prototype.scrollIntoView;
    Element.prototype.scrollIntoView = function (this: Element) {
      scrolled.push(this.getAttribute('data-settings-section') ?? '');
    } as typeof Element.prototype.scrollIntoView;
    try {
      render(<GlobalSettings onBack={vi.fn()} scrollToSection="llm" />);
      await act(async () => { await vi.advanceTimersByTimeAsync(0); });
      expect(scrolled).toContain('llm');
      expect(scrolled.every((id) => id === 'llm')).toBe(true);
    } finally {
      Element.prototype.scrollIntoView = original;
    }
  });

  // The sidebar's phone button stays on screen while Settings is open: a
  // second click names the same section and must scroll back to it.
  it('scrolls again when the same section is asked for a second time', async () => {
    const scrolled: string[] = [];
    const original = Element.prototype.scrollIntoView;
    Element.prototype.scrollIntoView = function (this: Element) {
      scrolled.push(this.getAttribute('data-settings-section') ?? '');
    } as typeof Element.prototype.scrollIntoView;
    try {
      const view = render(
        <GlobalSettings onBack={vi.fn()} scrollToSection="phone-pairing" scrollRequest={1} />,
      );
      await act(async () => { await vi.advanceTimersByTimeAsync(0); });
      expect(scrolled).toEqual(['phone-pairing']);

      view.rerender(
        <GlobalSettings onBack={vi.fn()} scrollToSection="phone-pairing" scrollRequest={2} />,
      );
      await act(async () => { await vi.advanceTimersByTimeAsync(0); });
      expect(scrolled).toEqual(['phone-pairing', 'phone-pairing']);

      // A re-render with nothing new asked for leaves the page where it is.
      view.rerender(
        <GlobalSettings onBack={vi.fn()} scrollToSection="phone-pairing" scrollRequest={2} />,
      );
      await act(async () => { await vi.advanceTimersByTimeAsync(0); });
      expect(scrolled).toEqual(['phone-pairing', 'phone-pairing']);
    } finally {
      Element.prototype.scrollIntoView = original;
    }
  });

  it('scrolls nowhere without a section', async () => {
    const spy = vi.fn();
    const original = Element.prototype.scrollIntoView;
    Element.prototype.scrollIntoView = spy;
    try {
      await renderLoaded();
      expect(spy).not.toHaveBeenCalled();
    } finally {
      Element.prototype.scrollIntoView = original;
    }
  });
});

// Brief 1105-route: who does what lives in user memory (the managers read it);
// an empty memory says, once, what such a line looks like.
describe('GlobalSettings — user memory routing hint', () => {
  it('shows the example under the textarea while the memory is empty', async () => {
    await renderLoaded();
    expect(screen.getByTestId('user-memory-routing-hint')).toHaveTextContent(
      'e.g. Claude Code for code investigation and edits, Codex for lighter tasks, research and images',
    );
  });

  it('hides it once there is text', async () => {
    await renderLoaded();
    fireEvent.change(screen.getByTestId('user-memory-textarea'), { target: { value: '- Codex for research' } });
    expect(screen.queryByTestId('user-memory-routing-hint')).not.toBeInTheDocument();
  });

  it('is absent when the memory already has text on load', async () => {
    vi.stubGlobal('fetch', vi.fn(async (url: string) => ({
      ok: String(url).endsWith('/settings'),
      json: async () => (String(url).endsWith('/settings')
        ? { ...SETTINGS, user_memory_content: '- Works at Tencent' } : {}),
    })));
    await renderLoaded();
    expect(screen.queryByTestId('user-memory-routing-hint')).not.toBeInTheDocument();
  });
});

describe('requestedPhoneConnect — the open-global-settings event (spec 240)', () => {
  it('is true only for detail.connectPhone === true', () => {
    const ev = (detail?: unknown) => new CustomEvent('open-global-settings', { detail });
    expect(requestedPhoneConnect(ev({ section: 'phone-pairing', connectPhone: true }))).toBe(true);
    for (const detail of [undefined, null, 'x', {}, { section: 'phone-pairing' }, { connectPhone: 1 }, { connectPhone: 'true' }]) {
      expect(requestedPhoneConnect(ev(detail))).toBe(false);
    }
    expect(requestedPhoneConnect(new Event('open-global-settings'))).toBe(false);
  });
});

describe('GlobalSettings — the phone connect request (spec 240)', () => {
  it('hands the request to Phone Pairing, and none when there is none', async () => {
    const view = render(<GlobalSettings onBack={vi.fn()} />);
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(screen.getByTestId('pair-phone-stub').getAttribute('data-connect-request')).toBe('');

    view.rerender(<GlobalSettings onBack={vi.fn()} scrollToSection="phone-pairing" scrollRequest={1} phoneConnectRequest={1} />);
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(screen.getByTestId('pair-phone-stub').getAttribute('data-connect-request')).toBe('1');
  });
});

describe('requestedSettingsSection — the open-global-settings event', () => {
  it('reads detail.section', () => {
    const e = new CustomEvent('open-global-settings', { detail: { section: 'llm' } });
    expect(requestedSettingsSection(e)).toBe('llm');
  });

  it('a bare event (AgentErrorNotice) asks for no section', () => {
    expect(requestedSettingsSection(new CustomEvent('open-global-settings'))).toBeUndefined();
    expect(requestedSettingsSection(new Event('open-global-settings'))).toBeUndefined();
  });

  it('ignores a malformed section', () => {
    for (const detail of [{ section: '' }, { section: 3 }, 'llm', null]) {
      expect(requestedSettingsSection(new CustomEvent('x', { detail }))).toBeUndefined();
    }
  });
});
