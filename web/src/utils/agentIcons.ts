// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { agentOfHandle } from './subAgentHandle';

/**
 * Resolve a recognizable icon for an agent handle.
 *
 * Known agents render their vendor mark from `web/public/agents/<slug>.svg`
 * (see that directory's README for sources and licensing). Every entry also
 * carries a brand-coloured 2-letter monogram, which is what unknown handles get
 * and what `MessageAvatar` falls back to if an image fails to load — so a
 * deleted or broken asset degrades instead of leaving a blank row.
 *
 * Matching is exact on the normalized handle, then on successively shorter
 * `-`-delimited prefixes. `codex` and `claude-code` hit directly; `gemini-cli`
 * misses, then matches on `gemini`. This deliberately replaces the older
 * `handle.includes('claude')` substring test, which would false-positive an
 * unrelated handle that merely contained a known name.
 */
export interface AgentIcon {
  src?: string;
  monogram: string;
  color: string;
}

/**
 * The handle used for Orbital's own management agent. It has no sub-agent
 * handle of its own on the wire, so `MessageAvatar` substitutes this to route
 * the main agent through the same lookup as its peers.
 */
export const MAIN_AGENT_HANDLE = 'orbital';

const ICONS: Record<string, AgentIcon> = {
  // Orbital's own mark — the app icon, already shipped for the PWA manifest.
  [MAIN_AGENT_HANDLE]: { src: '/icon-192.png', monogram: 'OR', color: '#D9694A' },
  // Google's successor to Gemini CLI (spec 193). No Antigravity mark ships
  // yet, so it wears the Gemini one.
  antigravity: { src: '/agents/gemini.svg', monogram: 'AG', color: '#4285F4' },
  'claude-code': { src: '/agents/claude-code.svg', monogram: 'CC', color: '#D97757' },
  claude: { src: '/agents/claude-code.svg', monogram: 'CC', color: '#D97757' },
  cline: { src: '/agents/cline.svg', monogram: 'CL', color: '#000000' },
  codex: { src: '/agents/codex.svg', monogram: 'CX', color: '#10A37F' },
  codebuddy: { src: '/agents/codebuddy.svg', monogram: 'CB', color: '#0052D9' },
  // GitHub Copilot CLI's slug is `copilot-cli`; the prefix match lands here.
  copilot: { src: '/agents/copilot.svg', monogram: 'GC', color: '#000000' },
  cursor: { src: '/agents/cursor.svg', monogram: 'CU', color: '#1A1A1A' },
  devin: { src: '/agents/devin.svg', monogram: 'DV', color: '#000000' },
  dsh: { src: '/agents/dsh.svg', monogram: 'DS', color: '#4D6BFE' },
  gemini: { src: '/agents/gemini.svg', monogram: 'GM', color: '#4285F4' },
  goose: { src: '/agents/goose.svg', monogram: 'GO', color: '#000000' },
  grok: { src: '/agents/grok.svg', monogram: 'GK', color: '#000000' },
  kimi: { src: '/agents/kimi.svg', monogram: 'KM', color: '#000000' },
  kiro: { src: '/agents/kiro.svg', monogram: 'KR', color: '#9046FF' },
  minimax: { src: '/agents/minimax.svg', monogram: 'MM', color: '#E2167E' },
  opencode: { src: '/agents/opencode.svg', monogram: 'OC', color: '#000000' },
  pi: { src: '/agents/pi.svg', monogram: 'PI', color: '#111111' },
  // Qwen Code's slug is `qwen-code`; the prefix match lands here.
  qwen: { src: '/agents/qwen.svg', monogram: 'QW', color: '#082DFF' },
  // Factory Droid, Augment Auggie and oh-my-pi have no lobe-icons mark: grey
  // letters only, pinned here so a slug change never reshuffles them.
  auggie: { monogram: 'AU', color: '#6B7280' },
  droid: { monogram: 'DR', color: '#6B7280' },
  omp: { monogram: 'OM', color: '#6B7280' },
};

export function getAgentIcon(handle: string): AgentIcon {
  const h = agentOfHandle((handle || '').trim().toLowerCase());
  // A native worker (`worker:<id>-<n>`) is Orbital's own agent (batch 1214).
  if (h.startsWith('worker:')) return ICONS[MAIN_AGENT_HANDLE];

  // Exact slug first, then drop trailing `-`-delimited segments so suffixed
  // variants ("gemini-cli", "codex-cli") land on their base agent.
  const parts = h.split('-');
  for (let end = parts.length; end > 0; end--) {
    const hit = ICONS[parts.slice(0, end).join('-')];
    if (hit) return hit;
  }

  return { monogram: (h || '?').slice(0, 2).toUpperCase(), color: '#6B7280' };
}

/**
 * The colour to tint an agent's chrome with in dark mode (chips in the
 * sub-agent bar, the author line on a message). Its brand colour, except
 * near-black brands (Cline, Copilot, Cursor, Devin, Goose, Grok, Kimi,
 * OpenCode, Pi), which vanish as a tint on a dark
 * surface and fall back to a neutral grey.
 */
export function agentTint(handle: string): string {
  const { color } = getAgentIcon(handle);
  const n = parseInt(color.slice(1), 16);
  const brightness = ((n >> 16) & 0xff) + ((n >> 8) & 0xff) + (n & 0xff);
  return brightness < 120 ? '#A3A7AF' : color;
}
