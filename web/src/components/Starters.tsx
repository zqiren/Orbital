// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * Starters — three plain sentences the user could ask, in their own words,
 * next to the composer until their first message (hooks/useFirstSend). A click
 * fills the composer and never sends.
 */

import { ArrowUp, Clock, Eye, FileText, Layers, ListChecks, MessageSquarePlus, type LucideIcon } from './icons';
import { useT } from '../i18n/useT';
import { starterText, type Starter, type StarterKey } from '../utils/starters';

const ICON: Record<StarterKey, LucideIcon> = {
  'starter.hi': MessageSquarePlus,
  'starter.lastWeek': Clock,
  'starter.here': Clock,
  'starter.review': Eye,
  'starter.goals': ListChecks,
  'starter.files': FileText,
  'starter.notes': Layers,
};

export default function Starters({ starters, onPick, hidden = false, className = '' }: {
  starters: readonly Starter[];
  onPick: (text: string) => void;
  /** The user has words of their own in the box: out of reach (a click would
   *  replace them), with the room kept so nothing jumps while typing. */
  hidden?: boolean;
  className?: string;
}) {
  const t = useT();
  if (starters.length === 0) return null;
  return (
    <div
      role="group"
      aria-label={t('starter.group')}
      data-testid="starters"
      className={`flex min-w-0 flex-col ${hidden ? 'invisible' : ''} ${className}`}
    >
      {starters.map((s) => {
        const Icon = ICON[s.key];
        const text = starterText(s, t);
        return (
          <button
            key={s.key}
            type="button"
            data-testid={s.key}
            onClick={() => onPick(text)}
            className="group flex min-h-[38px] w-full min-w-0 items-center gap-3 rounded-lg px-3 py-1.5 text-left text-body text-primary transition-colors duration-150 hover:bg-card-hover/60 focus-visible:bg-card-hover/60 focus-visible:outline-none max-md:min-h-11"
          >
            <Icon size={15} aria-hidden="true" className="shrink-0 text-secondary" />
            <span className="min-w-0 flex-1 [overflow-wrap:anywhere]">{text}</span>
            <ArrowUp size={14} aria-hidden="true" className="shrink-0 text-secondary opacity-0 group-hover:opacity-100 group-focus-visible:opacity-100" />
          </button>
        );
      })}
    </div>
  );
}
