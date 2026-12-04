// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * The composer's model picker (layout 2b, 2026-11-29): the right side of the
 * composer's control row. It is the spec 149 model + thinking choice moved
 * out of the pin menu onto its own control:
 *
 *  - Orbital is the target: the project's credential card (the same project
 *    PUT Project Settings makes), Default following the global card;
 *  - a worker is the target: that worker's model and thinking for this
 *    conversation, from the existing worker model data;
 *  - a worker with no model choice in Orbital (DSH) shows no picker at all.
 */

import { render, screen, cleanup, fireEvent, act, within } from '@testing-library/react';
import { describe, it, expect, vi, afterEach } from 'vitest';

import ComposerModelPicker, { MODEL_SEARCH_THRESHOLD, type ComposerModels } from './ComposerModelPicker';
import {
  modelLineText,
  workerModelInfo,
  type WorkerModelInfo,
} from '../hooks/useConversationModels';
import { LocaleProvider } from '../i18n/LocaleContext';

afterEach(() => {
  cleanup();
  localStorage.removeItem('orbital.locale');
});

const CLAUDE: WorkerModelInfo = {
  slug: 'claude-code',
  models: [
    { value: 'sonnet', label: 'Sonnet 5.5' },
    { value: 'opus', label: 'Opus 5.5' },
  ],
  levels: ['low', 'medium', 'high', 'xhigh', 'max'],
  settingsModel: 'sonnet',
  settingsEffort: null,
  model: null,
  effort: null,
};
const CODEX: WorkerModelInfo = {
  slug: 'codex', models: [{ value: 'gpt-5.6', label: 'gpt-5.6' }],
  levels: ['low', 'medium', 'high'], settingsModel: null, settingsEffort: null,
  model: 'gpt-5.6', effort: 'low',
};
const MINIMAX: WorkerModelInfo = {
  slug: 'minimax-code', models: null, levels: null,
  settingsModel: 'm:minimax:MiniMax-M3:v:thinking', settingsEffort: null,
  model: null, effort: null,
};

function models(over: Partial<ComposerModels> = {}): ComposerModels {
  return {
    workers: { 'claude-code': CLAUDE, codex: CODEX, 'minimax-code': MINIMAX },
    onWorkerChange: vi.fn().mockResolvedValue(true),
    manager: {
      cards: [
        { id: 'c1', name: 'DeepSeek v4.1 · OpenCode Go', provider: 'opencode-go' },
        { id: 'c2', name: 'Kimi K2.5', provider: 'moonshot' },
      ],
      cardId: null,
      defaultName: 'DeepSeek v4.1 · OpenCode Go',
      defaultProvider: 'opencode-go',
      onChange: vi.fn().mockResolvedValue(true),
    },
    onMenuOpen: vi.fn(),
    ...over,
  };
}

const trigger = () => screen.getByTestId('composer-model');
const menu = () => screen.getByTestId('composer-model-menu');

function renderPicker(target: string | null, m: ComposerModels = models(), name?: string) {
  return render(<ComposerModelPicker target={target} targetName={name} models={m} />);
}

describe('model line helpers', () => {
  it('reads override, else Settings, else Default', () => {
    expect(modelLineText(CLAUDE, 'Default')).toBe('Sonnet 5.5');
    expect(modelLineText({ ...CLAUDE, model: 'opus', effort: 'high' }, 'Default')).toBe('Opus 5.5 · high');
    expect(modelLineText({ ...CLAUDE, settingsModel: null }, 'Default')).toBe('Default');
    expect(modelLineText(MINIMAX, 'Default')).toBe('m:minimax:MiniMax-M3:v:thinking');
  });

  it('folds a Settings entry: labels, levels, free text', () => {
    const info = workerModelInfo({
      slug: 'claude-code',
      config: { model: 'opus' },
      param_schema: {
        model: { allowed: ['opus'], labels: { opus: 'Opus 5.5' } },
        effort: { allowed: ['low', 'high'] },
        'permission-mode': { allowed: ['plan'] },
      },
    }, { effort: 'high' });
    expect(info).toMatchObject({
      models: [{ value: 'opus', label: 'Opus 5.5' }], levels: ['low', 'high'],
      settingsModel: 'opus', model: null, effort: 'high',
    });
    expect(workerModelInfo({ slug: 'x', param_schema: { model: { allowed: null } } }, undefined)?.models).toBeNull();
    // DSH: no model and no thinking in Orbital → no picker data at all.
    expect(workerModelInfo({ slug: 'dsh', param_schema: {} }, undefined)).toBeNull();
  });
});

describe('ComposerModelPicker — Orbital is the target', () => {
  it('shows the project card with its provider mark', () => {
    renderPicker(null);
    expect(trigger().textContent).toContain('DeepSeek v4.1 · OpenCode Go');
    expect(trigger().querySelector('[data-testid="composer-model-logo"]')).not.toBeNull();
    // A popup trigger: Esc-to-stop yields to it while it is open.
    expect(trigger().getAttribute('aria-haspopup')).toBe('dialog');
    expect(trigger().getAttribute('aria-expanded')).toBe('false');
  });

  it('a project on a named card shows that card', () => {
    renderPicker(null, models({ manager: { ...models().manager!, cardId: 'c2' } }));
    expect(trigger().textContent).toContain('Kimi K2.5');
  });

  it('opening asks for fresh choices and lists Default plus every card', () => {
    const m = models();
    renderPicker(null, m);
    fireEvent.click(trigger());
    expect(m.onMenuOpen).toHaveBeenCalledTimes(1);
    expect(trigger().getAttribute('aria-expanded')).toBe('true');
    expect(within(menu()).getAllByRole('radio').map((r) => r.textContent)).toEqual([
      'Default(DeepSeek v4.1 · OpenCode Go)', 'DeepSeek v4.1 · OpenCode Go', 'Kimi K2.5',
    ]);
    // The scope sentence is not on screen (no explanation text by default).
    expect(within(menu()).queryByText('Applies to this project.')).toBeNull();
  });

  it('picking a card saves it through the project and closes', async () => {
    const m = models();
    renderPicker(null, m);
    fireEvent.click(trigger());
    await act(async () => { fireEvent.click(within(menu()).getByTestId('pin-model-card-c2')); });
    expect(m.manager!.onChange).toHaveBeenCalledWith('c2');
    expect(screen.queryByTestId('composer-model-menu')).toBeNull();
  });

  it('Default clears the project card', async () => {
    const m = models({ manager: { ...models().manager!, cardId: 'c2' } });
    renderPicker(null, m);
    fireEvent.click(trigger());
    await act(async () => { fireEvent.click(within(menu()).getByTestId('pin-model-card-default')); });
    expect(m.manager!.onChange).toHaveBeenCalledWith(null);
  });

  it('renders nothing while there is no card (keyless)', () => {
    const { container } = renderPicker(null, models({ manager: undefined }));
    expect(container.innerHTML).toBe('');
  });
});

describe('ComposerModelPicker — a worker is the target', () => {
  it('shows that worker\'s model and thinking', () => {
    const { unmount } = renderPicker('claude-code');
    expect(trigger().textContent).toContain('Sonnet 5.5');
    unmount();
    renderPicker('codex');
    expect(trigger().textContent).toContain('gpt-5.6 · low');
  });

  it('a worker with no model choice in Orbital shows no picker', () => {
    const { container } = renderPicker('dsh');
    expect(container.innerHTML).toBe('');
  });

  it('lists the models and the thinking levels', () => {
    renderPicker('claude-code');
    fireEvent.click(trigger());
    expect(within(menu()).getAllByRole('radio').map((r) => r.textContent)).toEqual([
      'Default(Sonnet 5.5)', 'Sonnet 5.5', 'Opus 5.5',
      'low', 'medium', 'high', 'xhigh', 'max',
    ]);
  });

  it('a model pick applies and closes; a thinking pick applies and stays open', async () => {
    const m = models();
    renderPicker('claude-code', m);
    fireEvent.click(trigger());
    await act(async () => { fireEvent.click(within(menu()).getByTestId('pin-model-level-high')); });
    expect(m.onWorkerChange).toHaveBeenLastCalledWith('claude-code', { effort: 'high' });
    expect(menu()).toBeTruthy();
    await act(async () => { fireEvent.click(within(menu()).getByTestId('pin-model-opt-opus')); });
    expect(m.onWorkerChange).toHaveBeenLastCalledWith('claude-code', { model: 'opus' });
    expect(screen.queryByTestId('composer-model-menu')).toBeNull();
  });

  it('Default clears the model override; the current thinking pick again goes back to Settings', async () => {
    const m = models();
    renderPicker('codex', m);
    fireEvent.click(trigger());
    await act(async () => { fireEvent.click(within(menu()).getByTestId('pin-model-level-low')); });
    expect(m.onWorkerChange).toHaveBeenLastCalledWith('codex', { effort: null });
    await act(async () => { fireEvent.click(within(menu()).getByTestId('pin-model-opt-default')); });
    expect(m.onWorkerChange).toHaveBeenLastCalledWith('codex', { model: null });
  });

  it('a free-text agent offers Default + Other model id and no thinking', async () => {
    const m = models();
    renderPicker('minimax-code', m);
    fireEvent.click(trigger());
    expect(within(menu()).queryByText('Thinking')).toBeNull();
    const input = within(menu()).getByTestId('pin-model-other-input');
    fireEvent.change(input, { target: { value: 'm:minimax:MiniMax-M3:v:fast' } });
    await act(async () => { fireEvent.keyDown(input, { key: 'Enter' }); });
    expect(m.onWorkerChange).toHaveBeenLastCalledWith('minimax-code', { model: 'm:minimax:MiniMax-M3:v:fast' });
  });

  it('a failed save says so and keeps the menu open', async () => {
    const m = models({ onWorkerChange: vi.fn().mockResolvedValue(false) });
    renderPicker('claude-code', m);
    fireEvent.click(trigger());
    await act(async () => { fireEvent.click(within(menu()).getByTestId('pin-model-opt-opus')); });
    expect(within(menu()).getByTestId('pin-model-error')).toBeTruthy();
  });

  it('a list that lands after mount brings the picker in', () => {
    const m = models({ workers: {} });
    const { rerender, container } = renderPicker('claude-code', m);
    expect(container.innerHTML).toBe('');
    rerender(<ComposerModelPicker target="claude-code" models={{ ...m, workers: { 'claude-code': CLAUDE } }} />);
    expect(trigger().textContent).toContain('Sonnet 5.5');
  });
});

describe('ComposerModelPicker — closing', () => {
  it('Esc and a press outside close it', () => {
    renderPicker('codex');
    fireEvent.click(trigger());
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByTestId('composer-model-menu')).toBeNull();
    fireEvent.click(trigger());
    fireEvent.mouseDown(document.body);
    expect(screen.queryByTestId('composer-model-menu')).toBeNull();
  });

  it('a second press on the trigger closes it', () => {
    renderPicker('codex');
    fireEvent.click(trigger());
    fireEvent.click(trigger());
    expect(screen.queryByTestId('composer-model-menu')).toBeNull();
  });
});

describe('ComposerModelPicker in Chinese', () => {
  it('renders the section labels in zh', () => {
    localStorage.setItem('orbital.locale', 'zh');
    render(
      <LocaleProvider>
        <ComposerModelPicker target="claude-code" models={models()} />
      </LocaleProvider>,
    );
    fireEvent.click(trigger());
    expect(within(menu()).getByText('思考强度')).toBeTruthy();
    expect(within(menu()).getByText('模型')).toBeTruthy();
  });

  it('thinking levels read 低 / 中 / 高 / 极高 / 最高 in zh, in the menu and on the pill', () => {
    localStorage.setItem('orbital.locale', 'zh');
    render(
      <LocaleProvider>
        <ComposerModelPicker target="claude-code" models={models({ workers: { 'claude-code': { ...CLAUDE, effort: 'xhigh' } } })} />
      </LocaleProvider>,
    );
    expect(trigger()).toHaveTextContent('Sonnet 5.5 · 极高');
    fireEvent.click(trigger());
    const levels = ['low', 'medium', 'high', 'xhigh', 'max'].map(
      (l) => within(menu()).getByTestId(`pin-model-level-${l}`).textContent,
    );
    expect(levels).toEqual(['低', '中', '高', '极高', '最高']);
  });

  it('a level with no translation shows its own word', () => {
    localStorage.setItem('orbital.locale', 'zh');
    render(
      <LocaleProvider>
        <ComposerModelPicker target="codex" models={models({ workers: { codex: { ...CODEX, levels: ['minimal', 'low'], effort: 'minimal' } } })} />
      </LocaleProvider>,
    );
    expect(trigger()).toHaveTextContent('gpt-5.6 · minimal');
    fireEvent.click(trigger());
    expect(within(menu()).getByTestId('pin-model-level-minimal').textContent).toBe('minimal');
    expect(within(menu()).getByTestId('pin-model-level-low').textContent).toBe('低');
  });
});

describe('thinking levels in English keep the raw words', () => {
  it('low / medium / high / xhigh / max', () => {
    renderPicker('claude-code', models({ workers: { 'claude-code': { ...CLAUDE, effort: 'xhigh' } } }));
    expect(trigger()).toHaveTextContent('Sonnet 5.5 · xhigh');
  });
});

describe('ComposerModelPicker — a long model list', () => {
  const many = (n: number) => Array.from({ length: n }, (_, i) => ({
    value: `openrouter/vendor-${i}/model-${i}`, label: `Vendor ${i}: Model ${i}`,
  }));
  const pi = (over: Partial<WorkerModelInfo> = {}): WorkerModelInfo => ({
    slug: 'pi',
    models: [
      ...many(20),
      { value: 'openrouter/qwen/qwen-4-coder', label: 'Qwen: Qwen 4 Coder' },
      { value: 'openrouter/inclusionai/ling-3.2-flash:free', label: 'inclusionAI: Ling 3.2 Flash (free)' },
    ],
    levels: null,
    settingsModel: 'openrouter/inclusionai/ling-3.2-flash:free',
    settingsEffort: null,
    model: null,
    effort: null,
    ...over,
  });
  const openPi = (info: WorkerModelInfo) => {
    const m = models({ workers: { pi: info } });
    renderPicker('pi', m, 'Pi');
    fireEvent.click(trigger());
    return { card: menu(), m };
  };
  const rows = (card: HTMLElement) => within(card).getAllByRole('radio').map((r) => r.textContent);

  it(`shows a search field only above ${MODEL_SEARCH_THRESHOLD} models`, () => {
    renderPicker('claude-code');
    fireEvent.click(trigger());
    expect(within(menu()).queryByTestId('pin-model-search')).toBeNull();
    cleanup();
    const { card } = openPi(pi({ models: many(MODEL_SEARCH_THRESHOLD) }));
    expect(within(card).queryByTestId('pin-model-search')).toBeNull();
    cleanup();
    const again = openPi(pi({ models: many(MODEL_SEARCH_THRESHOLD + 1) }));
    expect(within(again.card).getByTestId('pin-model-search')).toBeTruthy();
    expect(within(again.card).getByPlaceholderText('Search models')).toBeTruthy();
  });

  it('filters by label and by value, case-insensitive; Default stays', () => {
    const { card } = openPi(pi());
    const search = within(card).getByTestId('pin-model-search');
    fireEvent.change(search, { target: { value: 'QWEN 4' } });
    expect(rows(card)).toEqual([expect.stringMatching(/^Default/), 'Qwen: Qwen 4 Coder']);
    fireEvent.change(search, { target: { value: 'vendor-7/' } });
    expect(rows(card)).toEqual([expect.stringMatching(/^Default/), 'Vendor 7: Model 7']);
    fireEvent.change(search, { target: { value: 'no such model' } });
    expect(rows(card)).toEqual([expect.stringMatching(/^Default/)]);
    fireEvent.change(search, { target: { value: '' } });
    expect(rows(card)).toHaveLength(1 + 22);
  });

  it('keeps the selected model first while a query filters it out', () => {
    const { card, m } = openPi(pi({ model: 'openrouter/vendor-3/model-3' }));
    fireEvent.change(within(card).getByTestId('pin-model-search'), { target: { value: 'qwen' } });
    expect(rows(card)).toEqual([
      expect.stringMatching(/^Default/), 'Vendor 3: Model 3', 'Qwen: Qwen 4 Coder']);
    const selected = within(card).getByTestId('pin-model-opt-openrouter/vendor-3/model-3');
    expect(selected.getAttribute('aria-checked')).toBe('true');
    fireEvent.click(within(card).getByTestId('pin-model-opt-openrouter/qwen/qwen-4-coder'));
    expect(m.onWorkerChange).toHaveBeenCalledWith('pi', { model: 'openrouter/qwen/qwen-4-coder' });
  });

  it('does not filter mid-composition (IME), only when it ends', () => {
    const { card } = openPi(pi());
    const search = within(card).getByTestId('pin-model-search') as HTMLInputElement;
    fireEvent.compositionStart(search);
    fireEvent.change(search, { target: { value: 'qw' } });
    expect(search.value).toBe('qw');
    expect(rows(card)).toHaveLength(1 + 22);
    fireEvent.change(search, { target: { value: 'qwen' } });
    expect(rows(card)).toHaveLength(1 + 22);
    fireEvent.compositionEnd(search, { data: 'qwen' });
    expect(rows(card)).toEqual([expect.stringMatching(/^Default/), 'Qwen: Qwen 4 Coder']);
  });

  it('Esc clears the query first, then closes the menu', () => {
    const { card } = openPi(pi());
    const search = within(card).getByTestId('pin-model-search') as HTMLInputElement;
    fireEvent.change(search, { target: { value: 'qwen' } });
    fireEvent.keyDown(search, { key: 'Escape' });
    expect(search.value).toBe('');
    expect(rows(card)).toHaveLength(1 + 22);
    expect(screen.getByTestId('composer-model-menu')).toBeTruthy();
    fireEvent.keyDown(search, { key: 'Escape' });
    expect(screen.queryByTestId('composer-model-menu')).toBeNull();
  });

  it('the Default row keeps a long default name on one line, full name on hover', () => {
    const { card } = openPi(pi());
    const value = within(card).getByTestId('pin-model-default-value');
    expect(value.className).toContain('truncate');
    expect(value.getAttribute('title')).toBe('(inclusionAI: Ling 3.2 Flash (free))');
    expect(value.querySelector('wbr')).toBeNull();
  });
});
