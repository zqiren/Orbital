// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { describe, it, expect, afterEach, beforeEach, vi } from 'vitest';
import { render, screen, cleanup, fireEvent, waitFor } from '@testing-library/react';
import { LocaleProvider } from '../i18n/LocaleContext';

import ConnectPanel from './ConnectPanel';

// The daemon seam: the three locate routes, keyed by method + path suffix.
const apiMock = vi.hoisted(() => vi.fn());
vi.mock('../config', () => ({ api: apiMock }));

const CODEX_ANSWER = `agent: Codex
command: /opt/homebrew/bin/codex
target: /opt/homebrew/lib/node_modules/@openai/codex/bin/codex.js
version: 0.157.1
env: {}
path:
  - /opt/homebrew/opt/node@24/bin`;

function routeApi(overrides: {
  test?: (body: { answer: string }) => unknown;
  put?: (body: { answer: string }) => unknown;
} = {}) {
  apiMock.mockImplementation(async (path: string, options?: RequestInit) => {
    const body = options?.body ? JSON.parse(String(options.body)) : undefined;
    if (path.endsWith('/locate-prompt')) {
      return { slug: 'codex', prompt: 'Orbital (a desktop app) could not find Codex on this machine.' };
    }
    if (path.endsWith('/locate/test')) {
      return overrides.test
        ? overrides.test(body)
        : { ok: true, binary: '/opt/homebrew/bin/codex', path_prepend: ['/opt/homebrew/opt/node@24/bin'],
            env_names: [], version_output: 'codex-cli 0.157.1' };
    }
    if (path.endsWith('/locate') && options?.method === 'PUT') {
      return overrides.put ? overrides.put(body) : { slug: 'codex', installed: true };
    }
    throw new Error(`unexpected api call ${options?.method ?? 'GET'} ${path}`);
  });
}

beforeEach(() => {
  apiMock.mockReset();
  routeApi();
});

afterEach(() => {
  cleanup();
  localStorage.clear();
});

const row = () => screen.getByTestId('sub-agent-not-detected-codex');
const answerBox = () => screen.getByTestId('sub-agent-locate-answer-codex') as HTMLTextAreaElement;
const testBtn = () => screen.getByTestId('sub-agent-locate-test-codex') as HTMLButtonElement;
const saveBtn = () => screen.getByTestId('sub-agent-locate-save-codex') as HTMLButtonElement;

describe('ConnectPanel (Settings → Sub-agents: Connect / Fix / Change location)', () => {
  it('two numbered steps: copy the prompt into the agent, paste its answer back', () => {
    render(<ConnectPanel slug="codex" name="Codex" />);
    expect(screen.getByTestId('sub-agent-locate-copy-codex')).toHaveTextContent('Copy prompt');
    expect(row()).toHaveTextContent('Paste into Codex');
    expect(row()).not.toHaveTextContent('zprofile');
    expect(row()).not.toHaveTextContent('Refresh');
    expect(answerBox().placeholder).toBe('Paste its answer');
    // What the prompt asks sits behind the ⓘ, not on screen.
    expect(row()).not.toHaveTextContent('find itself in a shell');
    fireEvent.click(screen.getByTestId('sub-agent-locate-prompt-hint-codex'));
    expect(row()).toHaveTextContent('The prompt asks Codex to find itself in a shell');
  });

  it('an agent that cannot answer gets only the path box, its hint behind the ⓘ (spec 127 D3)', () => {
    render(
      <ConnectPanel
        slug="codex"
        name="Codex"
        fallbackHint="Or point Orbital at a Codex you installed yourself."
      />,
    );
    expect(screen.queryByTestId('sub-agent-locate-copy-codex')).toBeNull();
    expect(answerBox().placeholder).toBe('Paste the path here');
    expect(row()).not.toHaveTextContent('Or point Orbital at a Codex you installed yourself.');
    fireEvent.click(screen.getByTestId('sub-agent-locate-hint-codex'));
    expect(row()).toHaveTextContent('Or point Orbital at a Codex you installed yourself.');
  });

  it('`ask` keeps the prompt step for Change location / Fix, which carry a hint too', () => {
    render(<ConnectPanel slug="codex" name="Codex" ask mode="change" fallbackHint="Point Orbital at a different copy." onCancel={() => {}} />);
    expect(screen.getByTestId('sub-agent-locate-copy-codex')).toBeInTheDocument();
    expect(screen.getByTestId('sub-agent-locate-cancel-codex')).toHaveTextContent('Cancel');
  });

  it('ends with "Not installed yet?" and the install command, or the app link — only when adding', () => {
    const { unmount } = render(<ConnectPanel slug="codex" name="Codex" installCommand="npm install -g @openai/codex" />);
    expect(row()).toHaveTextContent('Not installed yet?');
    expect(screen.getByTestId('sub-agent-install-command-codex')).toHaveTextContent('npm install -g @openai/codex');
    unmount();
    const second = render(
      <ConnectPanel slug="codex" name="Codex" desktopApp={{ label: 'ChatGPT', download_url: 'https://example.test/chatgpt.dmg' }} />,
    );
    expect(screen.getByRole('link', { name: 'Install ChatGPT' })).toHaveAttribute('href', 'https://example.test/chatgpt.dmg');
    second.unmount();
    render(<ConnectPanel slug="codex" name="Codex" mode="fix" installCommand="npm install -g @openai/codex" />);
    expect(row()).not.toHaveTextContent('Not installed yet?');
  });

  it('a found companion app leads with its CLI install command instead', () => {
    render(<ConnectPanel slug="codex" name="Codex" companionApp={{ label: 'Codex' }} installCommand="npm install -g @openai/codex" />);
    expect(screen.getByTestId('sub-agent-companion-command-codex')).toHaveTextContent('npm install -g @openai/codex');
    expect(row()).not.toHaveTextContent('Not installed yet?');
  });

  it('a passing Test with no version output says so instead of a blank (spec 127 D2)', async () => {
    routeApi({
      test: () => ({ ok: true, binary: '/opt/dsh/node_modules/.bin/dsh-acp-demo', path_prepend: [],
        env_names: [], version_output: '' }),
    });
    render(<ConnectPanel slug="codex" name="Codex" />);
    fireEvent.change(answerBox(), { target: { value: '/opt/dsh/node_modules/.bin/dsh-acp-demo' } });
    fireEvent.click(testBtn());
    await waitFor(() => expect(screen.getByTestId('sub-agent-locate-result-codex')).toBeInTheDocument());
    expect(screen.getByTestId('sub-agent-locate-result-codex')).toHaveTextContent(
      'Found Codex at /opt/dsh/node_modules/.bin/dsh-acp-demo (no version check for this agent)',
    );
    expect(saveBtn().disabled).toBe(false);
  });

  it('Copy fetches the prompt once, writes it to the clipboard, and says Copied', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.assign(navigator, { clipboard: { writeText } });
    render(<ConnectPanel slug="codex" name="Codex" />);
    fireEvent.click(screen.getByTestId('sub-agent-locate-copy-codex'));
    await waitFor(() => expect(writeText).toHaveBeenCalledWith(
      'Orbital (a desktop app) could not find Codex on this machine.'));
    expect(screen.getByTestId('sub-agent-locate-copy-codex')).toHaveTextContent('Copied');
    fireEvent.click(screen.getByTestId('sub-agent-locate-copy-codex'));
    await waitFor(() => expect(writeText).toHaveBeenCalledTimes(2));
    const promptCalls = apiMock.mock.calls.filter(c => String(c[0]).endsWith('/locate-prompt'));
    expect(promptCalls).toHaveLength(1);
  });

  it('shows the prompt text when the clipboard is unavailable', async () => {
    Object.assign(navigator, { clipboard: { writeText: vi.fn().mockRejectedValue(new Error('denied')) } });
    render(<ConnectPanel slug="codex" name="Codex" />);
    fireEvent.click(screen.getByTestId('sub-agent-locate-copy-codex'));
    await waitFor(() => expect(screen.getByTestId('sub-agent-locate-prompt-codex'))
      .toHaveTextContent('could not find Codex'));
  });

  it('Test is disabled until there is text; Save until a Test passed on that text', async () => {
    render(<ConnectPanel slug="codex" name="Codex" />);
    expect(testBtn().disabled).toBe(true);
    expect(saveBtn().disabled).toBe(true);
    fireEvent.change(answerBox(), { target: { value: CODEX_ANSWER } });
    expect(testBtn().disabled).toBe(false);
    expect(saveBtn().disabled).toBe(true);
    fireEvent.click(testBtn());
    await waitFor(() => expect(screen.getByTestId('sub-agent-locate-result-codex'))
      .toHaveTextContent('Found Codex 0.157.1 at /opt/homebrew/bin/codex'));
    expect(saveBtn().disabled).toBe(false);
    const [path, options] = apiMock.mock.calls.find(c => String(c[0]).endsWith('/locate/test'))!;
    expect(path).toBe('/api/v2/settings/sub-agents/codex/locate/test');
    expect(JSON.parse(String((options as RequestInit).body))).toEqual({ answer: CODEX_ANSWER });
  });

  it('editing the box after a Test disables Save again and hides the stale result', async () => {
    render(<ConnectPanel slug="codex" name="Codex" />);
    fireEvent.change(answerBox(), { target: { value: CODEX_ANSWER } });
    fireEvent.click(testBtn());
    await waitFor(() => expect(saveBtn().disabled).toBe(false));
    fireEvent.change(answerBox(), { target: { value: CODEX_ANSWER + '\nextra: x' } });
    expect(saveBtn().disabled).toBe(true);
    expect(screen.queryByTestId('sub-agent-locate-result-codex')).toBeNull();
  });

  it('shows the daemon error verbatim and keeps Save disabled', async () => {
    routeApi({ test: () => ({ ok: false, error: 'env: node: No such file or directory' }) });
    render(<ConnectPanel slug="codex" name="Codex" />);
    fireEvent.change(answerBox(), { target: { value: '/opt/homebrew/bin/codex' } });
    fireEvent.click(testBtn());
    await waitFor(() => expect(screen.getByTestId('sub-agent-locate-result-codex'))
      .toHaveTextContent('env: node: No such file or directory'));
    expect(saveBtn().disabled).toBe(true);
  });

  it('Save PUTs the tested text and refetches the list', async () => {
    const onChanged = vi.fn();
    render(<ConnectPanel slug="codex" name="Codex" onChanged={onChanged} />);
    fireEvent.change(answerBox(), { target: { value: '/opt/homebrew/bin/codex' } });
    fireEvent.click(testBtn());
    await waitFor(() => expect(saveBtn().disabled).toBe(false));
    fireEvent.click(saveBtn());
    await waitFor(() => expect(onChanged).toHaveBeenCalledTimes(1));
    const put = apiMock.mock.calls.find(c => (c[1] as RequestInit | undefined)?.method === 'PUT')!;
    expect(put[0]).toBe('/api/v2/settings/sub-agents/codex/locate');
    expect(JSON.parse(String((put[1] as RequestInit).body))).toEqual({ answer: '/opt/homebrew/bin/codex' });
  });

  it('a refused Save shows the daemon detail', async () => {
    routeApi({ put: () => { throw new Error("'/opt/homebrew/bin/codex' is not a file on this machine."); } });
    render(<ConnectPanel slug="codex" name="Codex" />);
    fireEvent.change(answerBox(), { target: { value: '/opt/homebrew/bin/codex' } });
    fireEvent.click(testBtn());
    await waitFor(() => expect(saveBtn().disabled).toBe(false));
    fireEvent.click(saveBtn());
    await waitFor(() => expect(row()).toHaveTextContent('is not a file on this machine'));
  });

  it('the gone state names the missing file and still offers the paste', () => {
    render(
      <ConnectPanel
        slug="codex"
        name="Codex"
        overridePath="/opt/homebrew/bin/codex"
        overrideMissing
      />,
    );
    expect(screen.getByTestId('sub-agent-locate-gone-codex'))
      .toHaveTextContent('The file you chose is gone: /opt/homebrew/bin/codex');
    expect(answerBox()).toBeInTheDocument();
  });

  it('renders in Simplified Chinese', () => {
    localStorage.setItem('orbital.locale', 'zh');
    render(
      <LocaleProvider>
        <ConnectPanel slug="codex" name="Codex" overridePath="/x/codex" overrideMissing />
      </LocaleProvider>,
    );
    expect(screen.getByTestId('sub-agent-locate-copy-codex')).toHaveTextContent('复制提示词');
    expect(row()).toHaveTextContent('粘贴给 Codex');
    expect(row()).toHaveTextContent('你选择的文件已不存在：/x/codex');
    expect(answerBox().placeholder).toBe('把它的回答粘贴到这里');
    expect(testBtn()).toHaveTextContent('测试');
    expect(saveBtn()).toHaveTextContent('保存');
  });
});
