// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * Starters — a few plain sentences the user could ask, in their own words. A
 * click fills the composer and never sends. Two shapes: `rows` under the New
 * session composer, `chips` in one quiet line above a project's composer.
 */

import { ArrowUp, Clock, MessageSquarePlus, type LucideIcon } from './icons';
import { useT } from '../i18n/useT';
import type { StarterKey } from '../utils/starters';

const ICON: Record<StarterKey, LucideIcon> = {
  'starter.hi': MessageSquarePlus,
  'starter.lastWeek': Clock,
  'starter.here': Clock,
};

export default function Starters({ keys, variant, onPick, hidden = false, className = '' }: {
  keys: readonly StarterKey[];
  variant: 'rows' | 'chips';
  onPick: (text: string) => void;
  /** The user has words of their own in the box: out of reach (a click would
   *  replace them), with the room kept so nothing jumps while typing. */
  hidden?: boolean;
  className?: string;
}) {
  const t = useT();
  if (keys.length === 0) return null;
  const rows = variant === 'rows';
  return (
    <div
      role="group"
      aria-label={t('starter.group')}
      data-testid="starters"
      data-variant={variant}
      className={`flex min-w-0 ${rows ? 'flex-col' : 'gap-1.5 max-md:flex-wrap'} ${hidden ? 'invisible' : ''} ${className}`}
    >
      {keys.map((key) => {
        const Icon = ICON[key];
        const text = t(key);
        return rows ? (
          <button
            key={key}
            type="button"
            data-testid={key}
            onClick={() => onPick(text)}
            className="group flex min-h-[38px] w-full min-w-0 items-center gap-3 rounded-lg px-3 py-1.5 text-left text-body text-secondary transition-colors duration-150 hover:bg-card-hover/60 hover:text-primary focus-visible:bg-card-hover/60 focus-visible:text-primary focus-visible:outline-none max-md:min-h-11"
          >
            <Icon size={15} aria-hidden="true" className="shrink-0 text-muted" />
            <span className="min-w-0 flex-1 truncate">{text}</span>
            <ArrowUp size={14} aria-hidden="true" className="shrink-0 opacity-0 group-hover:opacity-100 group-focus-visible:opacity-100" />
          </button>
        ) : (
          <button
            key={key}
            type="button"
            data-testid={key}
            title={text}
            onClick={() => onPick(text)}
            className="h-7 min-w-0 truncate rounded-full bg-card px-3 text-caption text-secondary shadow-[0_0_0_1px_var(--color-border)] transition-colors duration-150 hover:bg-card-hover/60 hover:text-primary focus-visible:bg-card-hover/60 focus-visible:text-primary focus-visible:outline-none max-md:h-9"
          >
            {text}
          </button>
        );
      })}
    </div>
  );
}
