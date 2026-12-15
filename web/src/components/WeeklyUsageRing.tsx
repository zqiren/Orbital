// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { memo, useEffect, useRef, useState } from 'react';
import { useT } from '../i18n/useT';
import { useLocale } from '../i18n/LocaleContext';
import { useAgentAvailability } from '../hooks/useAgentAvailability';
import {
  leftTone,
  summarizeQuota,
  windowLeft,
  type QuotaTone,
} from '../utils/quotaDisplay';
import type { AgentAvailability } from '../types';
import { QuotaCard, useNow } from './PinTargetSelect';
import { accountTitle, accountView, accountsOf, shownAccount } from '../utils/accounts';

/**
 * The composer's weekly usage ring (2026-11-30), the small circle other
 * agent apps put in their input box: how much of the WEEK the agent the
 * message goes to has used. It sits right after the agent picker, as part of
 * it; the context ring (ContextStrip) sits at the other end of the row by the
 * model picker, carries a compaction tick and shows only for Orbital, while
 * this one shows only for a worker with a reading, so the two never share a
 * row in the chat composer.
 *
 * Same data and rules as the pin menu (spec 099, utils/quotaDisplay), from
 * the same availability store: no snapshot, a not-ready agent, a weekly
 * window that has reset since the reading, or no weekly window at all
 * renders NOTHING, never an empty ring. A limit (the 5-hour window's too,
 * decided by summarizeQuota) turns the ring red over the week's share.
 * Hover, focus or a tap shows the pin menu's usage card.
 */

const SIZE = 18;
const R = 7;
const C = 2 * Math.PI * R;

const TONE_STROKE: Record<QuotaTone, string> = {
  ok: 'stroke-secondary',
  low: 'stroke-warning-dot',
  out: 'stroke-error-text',
};

export interface WeeklyRing {
  /** Share of the week used, 0–100. */
  usedPct: number;
  tone: QuotaTone;
  /** A limit is in force (either window), per summarizeQuota. */
  limited: boolean;
}

/** The ring for one agent, or null when there is no current weekly reading. */
export function weeklyRing(info: AgentAvailability | undefined, now: number): WeeklyRing | null {
  if (!info || info.ready === false || info.update_needed) return null;
  const quota = info.quota;
  const week = quota?.windows?.find((w) => w.kind === 'weekly');
  if (!quota || !week) return null;
  const left = windowLeft(week, now);
  if (left === null) return null;
  const summary = summarizeQuota(quota, now);
  if (summary.kind === 'none' || summary.kind === 'stale') return null;
  const limited = summary.kind === 'limited';
  return { usedPct: 100 - left, tone: limited ? 'out' : leftTone(left), limited };
}

/** The next moment the reading changes meaning (a window or the limit
 *  resets), so the ring re-reads then: one timeout, not polling. */
function nextBoundary(info: AgentAvailability | undefined, now: number): number | null {
  const q = info?.quota;
  if (!q) return null;
  const times = [...(q.windows ?? []).map((w) => w.resets_at), q.resets_at ?? null]
    .map((iso) => (iso ? Date.parse(iso) : NaN))
    .filter((ms) => Number.isFinite(ms) && ms > now);
  return times.length ? Math.min(...times) : null;
}

interface WeeklyUsageRingProps {
  /** The agent the message goes to; null = Orbital (no ring). */
  slug: string | null;
  /** Where the card opens: above a composer at the bottom of the window
   *  (default), below one at the top of a page (the Workbench). */
  cardSide?: 'above' | 'below';
  /** The Workbench's 26px chip row, rather than the composer's 32px one. */
  compact?: boolean;
  /** Spec 212: the conversation's accounts (params GET). For an agent with
   *  two or more, the ring is the week of the account the message goes to. */
  sessionAccounts?: Record<string, string>;
  /** The chat composer on a phone (max-md) keeps its row short: the ring
   *  shows there only once the week runs low or a limit is in force. */
  phoneOnlyWhenLow?: boolean;
}

function Ring({ slug, cardSide = 'above', compact = false, sessionAccounts, phoneOnlyWhenLow = false }: WeeklyUsageRingProps) {
  const t = useT();
  const { locale } = useLocale();
  const availability = useAgentAvailability();
  const [hover, setHover] = useState(false);
  const [focused, setFocused] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [, setTick] = useState(0);
  const rootRef = useRef<HTMLDivElement>(null);
  const open = hover || focused || pinned;
  const now = useNow(open);
  const agentInfo = slug ? availability[slug] : undefined;
  const account = shownAccount(agentInfo, sessionAccounts);
  const info = agentInfo && account ? accountView(agentInfo, account) : agentInfo;
  const accountLine = account && agentInfo
    ? accountTitle(account, accountsOf(agentInfo), (n) => t('account.unnamed', { n }))
    : null;
  const boundary = nextBoundary(info, now);

  useEffect(() => {
    if (boundary === null) return;
    // setTimeout's ceiling is ~24.8 days; a week fits.
    const delay = Math.min(2 ** 31 - 1, Math.max(0, boundary - Date.now()) + 500);
    const id = setTimeout(() => setTick((n) => n + 1), delay);
    return () => clearTimeout(id);
  }, [boundary]);

  useEffect(() => {
    if (!open) return;
    const close = () => { setHover(false); setFocused(false); setPinned(false); };
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') close(); };
    const onDown = (e: MouseEvent) => {
      if (rootRef.current && !e.composedPath().includes(rootRef.current)) close();
    };
    document.addEventListener('keydown', onKey);
    document.addEventListener('mousedown', onDown);
    return () => {
      document.removeEventListener('keydown', onKey);
      document.removeEventListener('mousedown', onDown);
    };
  }, [open]);

  const ring = slug ? weeklyRing(info, now) : null;
  if (!slug || !info || !ring) return null;

  const name = info.name || slug;
  const label = ring.limited
    ? t('chat.usage.ariaLimited', { name })
    : t('chat.usage.aria', { name, n: ring.usedPct });

  return (
    <div
      ref={rootRef}
      data-testid="usage-ring"
      // Tucked against the picker's pill: it reads as part of the agent.
      className={`relative flex shrink-0 items-center ${compact ? '-ml-0.5' : '-ml-1.5 max-md:ml-0'}${
        phoneOnlyWhenLow && ring.tone === 'ok' ? ' max-md:hidden' : ''}`}
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(false)}
    >
      <button
        type="button"
        data-testid="usage-ring-button"
        aria-label={label}
        aria-expanded={open}
        onFocus={() => setFocused(true)}
        onBlur={() => { setFocused(false); setPinned(false); }}
        onClick={() => {
          // A tap on a phone also fires mouseenter; a second tap closes.
          if (open) { setHover(false); setFocused(false); setPinned(false); } else setPinned(true);
        }}
        className={`grid place-items-center rounded-full hover:bg-card-hover/60 focus-visible:outline-none focus-visible:bg-card-hover/60 ${
          compact ? 'h-[26px] w-[26px]' : 'h-8 w-7 max-md:h-11 max-md:w-11'}`}
      >
        <svg width={SIZE} height={SIZE} viewBox={`0 0 ${SIZE} ${SIZE}`} aria-hidden="true">
          <circle
            cx={SIZE / 2} cy={SIZE / 2} r={R} fill="none" strokeWidth={2}
            // The whole track shows, so a short arc reads as a gauge, not a
            // spinner (the border token alone vanishes on a dark composer).
            className={ring.limited ? 'stroke-error-text/25' : 'stroke-border dark:stroke-muted/45'}
          />
          <circle
            data-testid="usage-ring-fill"
            data-pct={String(ring.usedPct)}
            data-tone={ring.tone}
            cx={SIZE / 2}
            cy={SIZE / 2}
            r={R}
            fill="none"
            strokeWidth={2}
            strokeLinecap="round"
            strokeDasharray={`${(C * ring.usedPct) / 100} ${C}`}
            transform={`rotate(-90 ${SIZE / 2} ${SIZE / 2})`}
            className={`transition-[stroke-dasharray] duration-300 motion-reduce:transition-none ${TONE_STROKE[ring.tone]}`}
          />
        </svg>
      </button>
      {open && (
        <div
          className={`absolute left-0 z-50 ${cardSide === 'below' ? 'top-full mt-2' : 'bottom-full mb-2'}`}
          data-testid="usage-ring-card"
        >
          <QuotaCard slug={slug} name={name} info={info} now={now} t={t} locale={locale} account={accountLine} />
        </div>
      )}
    </div>
  );
}

/** Keyed by agent so an open card never carries over to the next pick. */
function WeeklyUsageRing(props: WeeklyUsageRingProps) {
  return <Ring key={props.slug ?? ''} {...props} />;
}

export default memo(WeeklyUsageRing);
