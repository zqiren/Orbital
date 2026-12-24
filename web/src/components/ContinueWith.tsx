// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * "[logo] Continue with Codex", under a reply that stopped: the one click that
 * hands this conversation to another ready agent. It makes the agent picker's
 * own change and sends nothing; the user goes on typing.
 */

import { useT } from '../i18n/useT';
import AgentGlyph from './welcome/AgentGlyph';

export default function ContinueWith({ slug, name, onClick, testId = 'continue-with' }: {
  slug: string;
  /** The agent's name, or the account's when it is the same agent. */
  name: string;
  onClick: () => void;
  testId?: string;
}) {
  const t = useT();
  const label = t('chat.limit.continueWith', { name });
  return (
    <button
      type="button"
      data-testid={testId}
      data-slug={slug}
      title={label}
      onClick={onClick}
      className="inline-flex min-h-8 max-w-full items-center gap-2 rounded-lg bg-card px-3 py-1 font-sans
                 text-body font-medium text-primary dark:bg-elevated
                 shadow-[0_0_0_1px_var(--color-border),0_1px_3px_rgb(16_24_40/0.06)] transition-shadow duration-150
                 hover:shadow-[0_0_0_2px_color-mix(in_srgb,var(--color-accent)_30%,transparent)]
                 focus-visible:outline-2 focus-visible:outline-accent/45 max-md:min-h-11
                 [-webkit-tap-highlight-color:transparent]"
    >
      <AgentGlyph slug={slug} size={16} />
      <span className="min-w-0 truncate">{label}</span>
    </button>
  );
}
