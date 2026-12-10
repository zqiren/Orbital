// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom
import { describe, it, expect, vi, afterEach } from 'vitest';
import { act, render, screen, fireEvent, waitFor } from '@testing-library/react';
const wsHandlers = vi.hoisted(() => new Map<string, Set<(event: unknown) => void>>());
vi.mock('../hooks/useWebSocket', () => ({
  useWebSocket: () => ({
    on: (type: string, fn: (event: unknown) => void) => {
      if (!wsHandlers.has(type)) wsHandlers.set(type, new Set());
      wsHandlers.get(type)!.add(fn);
    },
    off: (type: string, fn: (event: unknown) => void) => { wsHandlers.get(type)?.delete(fn); },
    connectionState: 'connected',
    subscribe: vi.fn(),
  }),
}));
const apiMock = vi.hoisted(() => vi.fn());
vi.mock('../config', async (orig) => ({ ...(await orig<object>()), api: apiMock }));
import AgentErrorNotice from './AgentErrorNotice';
import { __resetAgentAvailability, setAgentAvailability } from '../hooks/useAgentAvailability';

describe('AgentErrorNotice', () => {
  it('renders the classified headline for missing_api_key plus the raw detail', () => {
    render(
      <AgentErrorNotice
        code="missing_api_key"
        message="No LLM API key configured"
        onOpenSettings={vi.fn()}
        onDismiss={vi.fn()}
      />,
    );
    const notice = screen.getByTestId('agent-error-notice');
    expect(notice.textContent).toMatch(/API key/i);
    // Raw backend detail is shown untranslated as secondary text.
    expect(screen.getByText('No LLM API key configured')).toBeTruthy();
  });

  it('shows the provider sentence, not the raw SDK payload (1111 pass 2, D24)', () => {
    const { unmount } = render(
      <AgentErrorNotice
        code="provider_error"
        message="Error code: 400 - {'error': {'type': 'server_error', 'message': 'Upstream request failed: Model is unavailable.'}}"
        onOpenSettings={vi.fn()}
        onDismiss={vi.fn()}
      />,
    );
    expect(screen.getByTestId('agent-error-notice').textContent).toBe(
      'The agent stopped due to a provider error.Upstream request failed: Model is unavailable.Open SettingsDismiss',
    );
    unmount();
    render(
      <AgentErrorNotice
        code="invalid_api_key"
        message="Error code: 401 - {'error': {...}}"
        onOpenSettings={vi.fn()}
        onDismiss={vi.fn()}
      />,
    );
    const text = screen.getByTestId('agent-error-notice').textContent ?? '';
    expect(text).not.toMatch(/Error code|\{/);
    expect(text).toMatch(/^The provider rejected the API key\./);
  });

  it('falls back to the generic provider-error headline for unknown codes', () => {
    render(
      <AgentErrorNotice
        code="something_new"
        message="boom"
        onOpenSettings={vi.fn()}
        onDismiss={vi.fn()}
      />,
    );
    expect(screen.getByTestId('agent-error-notice').textContent).toMatch(/provider error/i);
  });

  it('fires onOpenSettings and onDismiss', () => {
    const onOpenSettings = vi.fn();
    const onDismiss = vi.fn();
    render(
      <AgentErrorNotice
        code="missing_api_key"
        message="x"
        onOpenSettings={onOpenSettings}
        onDismiss={onDismiss}
      />,
    );
    fireEvent.click(screen.getByTestId('agent-error-notice-settings'));
    expect(onOpenSettings).toHaveBeenCalledOnce();
    fireEvent.click(screen.getByTestId('agent-error-notice-dismiss'));
    expect(onDismiss).toHaveBeenCalledOnce();
  });

  describe('internal_error (spec 141)', () => {
    afterEach(() => {
      vi.unstubAllGlobals();
    });

    const detail = "UnicodeDecodeError: 'utf-8' codec can't decode byte 0xb4 in position 1649: invalid start byte";

    it('renders the internal copy with no Open settings button', () => {
      render(
        <AgentErrorNotice
          code="internal_error"
          message={detail}
          onOpenSettings={vi.fn()}
          onDismiss={vi.fn()}
        />,
      );
      const notice = screen.getByTestId('agent-error-notice');
      expect(notice.textContent).toMatch(/Something went wrong inside Orbital/);
      expect(notice.textContent).not.toMatch(/provider error/i);
      expect(screen.getByText(detail)).toBeTruthy();
      expect(screen.queryByTestId('agent-error-notice-settings')).toBeNull();
      expect(screen.getByTestId('agent-error-notice-dismiss')).toBeTruthy();
    });

    it('Send feedback opens the dialog with the agent_error context prefilled', async () => {
      const fetchMock = vi.fn().mockResolvedValue({
        json: () => Promise.resolve({ text: 'bundle', bytes: 6, telemetry_enabled: true }),
      });
      vi.stubGlobal('fetch', fetchMock);
      render(
        <AgentErrorNotice
          code="internal_error"
          message={detail}
          onOpenSettings={vi.fn()}
          onDismiss={vi.fn()}
        />,
      );
      expect(screen.queryByTestId('feedback-dialog')).toBeNull();
      fireEvent.click(screen.getByTestId('agent-error-notice-feedback'));
      expect(screen.getByTestId('feedback-dialog')).toBeTruthy();
      expect(screen.getByTestId('feedback-context').textContent).toMatch(/internal error/i);
      await waitFor(() => expect(fetchMock).toHaveBeenCalled());
      const url = new URL(String(fetchMock.mock.calls[0][0]), 'http://x');
      expect(url.pathname).toBe('/api/v2/feedback/preview');
      expect(url.searchParams.get('kind')).toBe('agent_error');
      expect(url.searchParams.get('detail')).toBe(detail);
    });

    it('provider codes keep Open settings and show no Send feedback', () => {
      render(
        <AgentErrorNotice
          code="provider_error"
          message="x"
          onOpenSettings={vi.fn()}
          onDismiss={vi.fn()}
        />,
      );
      expect(screen.getByTestId('agent-error-notice-settings')).toBeTruthy();
      expect(screen.queryByTestId('agent-error-notice-feedback')).toBeNull();
    });
  });
});

describe('AgentErrorNotice — a signed-out agent (batch 1123)', () => {
  it('names the agent and offers Sign in instead of Open settings', async () => {
    render(
      <AgentErrorNotice
        code="agent_signed_out"
        message="Claude Code is signed out"
        agent="claude-code"
        agentName="Claude Code"
        onOpenSettings={vi.fn()}
        onDismiss={vi.fn()}
      />,
    );
    expect(screen.getByTestId('agent-error-notice').textContent).toContain('Claude Code is signed out');
    expect(screen.getByTestId('agent-error-notice-signin')).toHaveTextContent('Sign in');
    expect(screen.queryByTestId('agent-error-notice-settings')).toBeNull();
  });
});

describe('AgentErrorNotice — the sign-in link can be copied (spec 204)', () => {
  it('once the CLI prints its URL, the link and a copy button for it sit after Sign in', async () => {
    // jsdom has no clipboard; without one the copy button renders nothing.
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText: vi.fn(async () => undefined) }, configurable: true, writable: true,
    });
    apiMock.mockReset();
    apiMock.mockResolvedValue({});
    render(
      <AgentErrorNotice
        code="agent_signed_out"
        message="Claude Code is signed out"
        agent="claude-code"
        agentName="Claude Code"
        onOpenSettings={vi.fn()}
        onDismiss={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByTestId('agent-error-notice-signin'));
    await waitFor(() => expect(apiMock).toHaveBeenCalledWith(
      '/api/v2/settings/sub-agents/claude-code/login', expect.objectContaining({ method: 'POST' })));
    expect(screen.queryByTestId('agent-error-notice-login-url')).toBeNull();
    const url = 'https://claude.ai/oauth/authorize?code=true&state=s1';
    act(() => {
      wsHandlers.get('login.progress')?.forEach((fn) =>
        fn({ type: 'login.progress', slug: 'claude-code', job_id: 'j1', kind: 'login', line: `If the browser didn't open, visit: ${url}` }));
    });
    expect(screen.getByTestId('agent-error-notice-login-url')).toHaveAttribute('href', url);
    expect(screen.getByTestId('agent-error-notice-login-url-copy')).toHaveAttribute('aria-label', 'Copy sign-in link');
  });
});

describe('AgentErrorNotice — a signed-out agent whose login asks for a code (Antigravity)', () => {
  it('Sign in shows the paste-the-code field once the CLI asks, under the buttons, and posts the code to the job', async () => {
    apiMock.mockReset();
    apiMock.mockResolvedValue({});
    render(
      <AgentErrorNotice
        code="agent_signed_out"
        message="Antigravity is signed out"
        agent="antigravity"
        agentName="Antigravity"
        onOpenSettings={vi.fn()}
        onDismiss={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByTestId('agent-error-notice-signin'));
    await waitFor(() => expect(apiMock).toHaveBeenCalledWith(
      '/api/v2/settings/sub-agents/antigravity/login', expect.objectContaining({ method: 'POST' })));
    expect(screen.queryByTestId('login-code-antigravity')).toBeNull();
    act(() => {
      wsHandlers.get('login.input_needed')?.forEach((fn) =>
        fn({ type: 'login.input_needed', slug: 'antigravity', job_id: 'j1', kind: 'login' }));
    });
    const input = screen.getByTestId('login-code-input-antigravity');
    fireEvent.change(input, { target: { value: 'abc' } });
    fireEvent.click(screen.getByTestId('login-code-submit-antigravity'));
    await waitFor(() => expect(apiMock).toHaveBeenCalledWith(
      '/api/v2/settings/sub-agents/antigravity/login-jobs/j1/input',
      expect.objectContaining({ method: 'POST', body: JSON.stringify({ value: 'abc' }) })));
  });
});

describe('AgentErrorNotice — a signed-in agent that is not ready (2026-11-25)', () => {
  afterEach(() => act(() => __resetAgentAvailability()));
  const REFUSAL = 'You do not have a valid license of this product. (#3501)';

  it('names the agent and the issue from the agent list; the vendor words sit behind the sign', () => {
    act(() => setAgentAvailability([{
      slug: 'antigravity', name: 'Antigravity', installed: true, ready: false,
      not_ready: { reason: 'region_unavailable', detail: REFUSAL },
    }]));
    render(
      <AgentErrorNotice
        code="agent_not_ready"
        message="Orbital's agent has no API key, and Antigravity is not ready (region_unavailable): x"
        agent="antigravity"
        agentName="Antigravity"
        onOpenSettings={vi.fn()}
        onDismiss={vi.fn()}
      />,
    );
    const notice = screen.getByTestId('agent-error-notice');
    expect(notice.textContent).toContain('Antigravity: Not available in your region');
    // Not "no agent is enabled", and not the daemon's sentence on screen.
    expect(notice.textContent).not.toContain('no agent is enabled');
    expect(notice.textContent).not.toContain('(region_unavailable)');
    expect(screen.queryByText(REFUSAL)).toBeNull();
    fireEvent.click(screen.getByTestId('agent-error-notice-issue-detail'));
    expect(screen.getByText(REFUSAL)).toBeTruthy();
    expect(screen.queryByTestId('agent-error-notice-signin')).toBeNull();
  });

  it('a reason the caller passes wins; with none at all it still names the agent', () => {
    const { rerender } = render(
      <AgentErrorNotice code="agent_not_ready" agent="antigravity" agentName="Antigravity"
        reason="handshake_failed" onOpenSettings={vi.fn()} onDismiss={vi.fn()} />,
    );
    expect(screen.getByTestId('agent-error-notice').textContent).toContain("Antigravity: Can't connect");
    rerender(
      <AgentErrorNotice code="agent_not_ready" agent="antigravity" agentName="Antigravity"
        onOpenSettings={vi.fn()} onDismiss={vi.fn()} />,
    );
    expect(screen.getByTestId('agent-error-notice').textContent).toContain('Antigravity: Unavailable');
  });
});
