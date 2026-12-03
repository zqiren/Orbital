// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect } from 'vitest';
import { getAgentIcon, MAIN_AGENT_HANDLE } from './agentIcons';

describe('getAgentIcon', () => {
  it('gives every known slug a distinct mark and monogram', () => {
    const known = [MAIN_AGENT_HANDLE, 'claude-code', 'cline', 'codebuddy', 'codex', 'copilot', 'cursor', 'devin', 'dsh', 'gemini', 'goose', 'grok', 'kimi', 'kiro', 'minimax', 'opencode', 'pi', 'qwen'];
    const icons = known.map((slug) => getAgentIcon(slug));

    for (const icon of icons) {
      expect(icon.src).toBeTruthy();
      expect(icon.monogram).toHaveLength(2);
    }
    // The whole point of the fix: no two agents look alike.
    expect(new Set(icons.map((i) => i.src)).size).toBe(known.length);
    expect(new Set(icons.map((i) => i.monogram)).size).toBe(known.length);
  });

  it('resolves claude-code → CC / Anthropic coral', () => {
    const i = getAgentIcon('claude-code');
    expect(i.monogram).toBe('CC');
    expect(i.color).toBe('#D97757');
    expect(i.src).toBe('/agents/claude-code.svg');
  });

  it('resolves codex → CX / OpenAI green', () => {
    const i = getAgentIcon('codex');
    expect(i.monogram).toBe('CX');
    expect(i.color).toBe('#10A37F');
    expect(i.src).toBe('/agents/codex.svg');
  });

  it('resolves the new cursor and grok slugs', () => {
    expect(getAgentIcon('cursor').src).toBe('/agents/cursor.svg');
    expect(getAgentIcon('grok').src).toBe('/agents/grok.svg');
  });

  it('resolves dsh → DS / DeepSeek blue', () => {
    const i = getAgentIcon('dsh');
    expect(i.monogram).toBe('DS');
    expect(i.color).toBe('#4D6BFE');
    expect(i.src).toBe('/agents/dsh.svg');
  });

  it('resolves the management agent to the Orbital app icon', () => {
    expect(getAgentIcon(MAIN_AGENT_HANDLE).src).toBe('/icon-192.png');
  });

  it('matches suffixed variants on their base slug', () => {
    // "gemini-cli" is not a key; it falls back to the "gemini" prefix.
    const i = getAgentIcon('gemini-cli');
    expect(i.monogram).toBe('GM');
    expect(i.color).toBe('#4285F4');
    expect(getAgentIcon('codex-cli').monogram).toBe('CX');
  });

  it('matches exactly, not by substring', () => {
    // The old implementation used handle.includes('claude') and would have
    // wrongly branded both of these as Claude.
    expect(getAgentIcon('notclaude').monogram).toBe('NO');
    expect(getAgentIcon('notclaude').src).toBeUndefined();
    expect(getAgentIcon('my-claude-helper').monogram).toBe('MY');
  });

  it('falls back to a grey 2-char monogram with no image for unknown handles', () => {
    const i = getAgentIcon('unknown-agent');
    expect(i.monogram).toBe('UN');
    expect(i.color).toBe('#6B7280');
    expect(i.src).toBeUndefined();
    expect(getAgentIcon('').monogram).toBe('?');
  });

  it('normalizes case and surrounding whitespace', () => {
    expect(getAgentIcon('Claude-Code').monogram).toBe('CC');
    expect(getAgentIcon('  CODEX  ').src).toBe('/agents/codex.svg');
  });
  it('resolves pi → PI / pi.dev black, without branding lookalike handles', () => {
    const i = getAgentIcon('pi');
    expect(i.monogram).toBe('PI');
    expect(i.color).toBe('#111111');
    expect(i.src).toBe('/agents/pi.svg');
    // A handle that merely starts with the letters is not Pi.
    expect(getAgentIcon('pilot').src).toBeUndefined();
  });

  it('resolves codebuddy → CB / Tencent blue', () => {
    const i = getAgentIcon('codebuddy');
    expect(i.monogram).toBe('CB');
    expect(i.color).toBe('#0052D9');
    expect(i.src).toBe('/agents/codebuddy.svg');
  });

  it('gives antigravity the Gemini mark under its own monogram', () => {
    const i = getAgentIcon('antigravity');
    expect(i.src).toBe('/agents/gemini.svg');
    expect(i.monogram).toBe('AG');
  });

  it('resolves the kimi-code and minimax-code slugs to their vendor marks', () => {
    // The manifest slugs carry a `-code` suffix; prefix matching lands them
    // on the vendor entry the same way `gemini-cli` lands on `gemini`.
    const kimi = getAgentIcon('kimi-code');
    expect(kimi.monogram).toBe('KM');
    expect(kimi.src).toBe('/agents/kimi.svg');
    const minimax = getAgentIcon('minimax-code');
    expect(minimax.monogram).toBe('MM');
    expect(minimax.color).toBe('#E2167E');
    expect(minimax.src).toBe('/agents/minimax.svg');
  });

  it('resolves the opencode and copilot-cli slugs to their vendor marks', () => {
    const opencode = getAgentIcon('opencode');
    expect(opencode.monogram).toBe('OC');
    expect(opencode.src).toBe('/agents/opencode.svg');
    // `copilot-cli` lands on the `copilot` entry by prefix, like `gemini-cli`.
    const copilot = getAgentIcon('copilot-cli');
    expect(copilot.monogram).toBe('GC');
    expect(copilot.src).toBe('/agents/copilot.svg');
  });

  it('resolves the batch-1203 beta agents to a mark or pinned letters', () => {
    expect(getAgentIcon('qwen-code').src).toBe('/agents/qwen.svg');
    expect(getAgentIcon('kiro').src).toBe('/agents/kiro.svg');
    expect(getAgentIcon('cline').src).toBe('/agents/cline.svg');
    expect(getAgentIcon('goose').src).toBe('/agents/goose.svg');
    expect(getAgentIcon('devin').src).toBe('/agents/devin.svg');
    // Grok Build's slug is `grok`: the existing xAI mark.
    expect(getAgentIcon('grok').src).toBe('/agents/grok.svg');
    // No vendor mark ships for these three: grey letters only.
    for (const [slug, letters] of [['auggie', 'AU'], ['droid', 'DR'], ['omp', 'OM']]) {
      const icon = getAgentIcon(slug);
      expect(icon.src).toBeUndefined();
      expect(icon.monogram).toBe(letters);
    }
  });
});
