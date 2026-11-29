// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useEffect, useRef, useState } from 'react';
import { useT } from '../i18n/useT';
import { useLocale } from '../i18n/LocaleContext';
import { formatTokens } from '../budget/format';
import type { ContextUsage } from '../hooks/useContextUsage';

/**
 * Ambient context meter: a small ring in the composer's control row (layout
 * 2b, 2026-11-29; it was a strip above the composer).
 *
 * Not a dashboard. The only thing a user can do about a filling context is
 * start a new session, so this stays invisible until that decision is close
 * and disappears again once it has passed. Below ~72% of the way to the
 * compaction point it renders nothing at all.
 *
 * The numbers and the sentence about summarizing are behind hover (a tap
 * pins them open on a phone), never visible text. Two geometry choices kept
 * from the strip:
 *
 *  - The arc spans the model's FULL window, because "200k" is the number
 *    users recognise. Scaling it to the usable budget would make the label
 *    and the geometry disagree.
 *  - The tick marks where the agent will actually summarize, and comes from
 *    the server — which computes it with the same function the agent loop
 *    triggers on. It is a flat 80% for every model above 100k; the two 32k
 *    models in providers.json keep the older budget-derived trigger, and the
 *    tick follows them there rather than lying about a flat 80%.
 *
 * The "New session" offer lives HERE rather than on the compaction marker in
 * the transcript: by the time that marker exists the summarization has
 * already run, and offering the choice afterwards advertises something the
 * user no longer has. It shows beside the ring where the composer has room,
 * and always inside the card.
 */

/** Fraction of the way to the threshold at which the ring starts fading in. */
const VISIBLE_FROM = 0.72;
/** …and reaches full opacity. */
const VISIBLE_FULL = 0.92;
/** Where the new-session offer appears — the last stretch before compaction. */
const OFFER_FROM = 0.92;

type Tone = 'calm' | 'near' | 'over';

function toneFor(ratio: number): Tone {
  if (ratio >= 1) return 'over';
  if (ratio >= 0.85) return 'near';
  return 'calm';
}

const TONE_STROKE: Record<Tone, string> = {
  calm: 'stroke-muted',
  near: 'stroke-warning/70',
  over: 'stroke-warning',
};

const TONE_TEXT: Record<Tone, string> = {
  calm: 'text-secondary',
  near: 'text-warning-text',
  over: 'text-warning-text',
};

/** Ring geometry (an 18px mark, 2px stroke). */
const SIZE = 18;
const R = 7;
const C = 2 * Math.PI * R;

/** Round to one decimal, as a string without a trailing ".0". */
function pctText(p: number): string {
  return String(Math.round(p * 10) / 10);
}

interface ContextStripProps {
  usage: ContextUsage | null;
  /** Start a fresh session — the one action that resets the context. */
  onNewSession: () => void;
}

export default function ContextStrip({ usage, onNewSession }: ContextStripProps) {
  const t = useT();
  const { locale } = useLocale();
  const [hover, setHover] = useState(false);
  const [pinned, setPinned] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const open = hover || pinned;

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      setPinned(false);
      setHover(false);
    };
    const onDown = (e: MouseEvent) => {
      if (rootRef.current && !e.composedPath().includes(rootRef.current)) {
        setPinned(false);
        setHover(false);
      }
    };
    document.addEventListener('keydown', onKey);
    document.addEventListener('mousedown', onDown);
    return () => {
      document.removeEventListener('keydown', onKey);
      document.removeEventListener('mousedown', onDown);
    };
  }, [open]);

  const used = usage?.used ?? null;
  const window = usage?.window ?? null;
  const threshold = usage?.threshold ?? null;

  // Unmeasured session, or a window we cannot draw against. Rendering nothing
  // is the honest answer — an empty meter would claim a measurement we lack.
  if (used === null || !window || !threshold) return null;

  const ratio = used / threshold;
  if (ratio < VISIBLE_FROM) return null;

  const opacity = Math.min(1, (ratio - VISIBLE_FROM) / (VISIBLE_FULL - VISIBLE_FROM));
  const tone = toneFor(ratio);
  const fillPct = Math.min(100, (used / window) * 100);
  const tickPct = Math.min(100, (threshold / window) * 100);
  const offering = ratio >= OFFER_FROM && ratio < 1;

  const usedLabel = formatTokens(used, locale);
  const windowLabel = formatTokens(window, locale);

  // The tick: a short radial notch across the stroke at the compaction point.
  const angle = (tickPct / 100) * 2 * Math.PI - Math.PI / 2;
  const at = (r: number) => [SIZE / 2 + r * Math.cos(angle), SIZE / 2 + r * Math.sin(angle)];
  const [x1, y1] = at(R - 2.5);
  const [x2, y2] = at(R + 2.5);

  const takeOffer = () => {
    setPinned(false);
    setHover(false);
    onNewSession();
  };

  return (
    <div
      ref={rootRef}
      data-testid="context-ring"
      className="relative flex shrink-0 items-center gap-1"
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(false)}
    >
      {offering && (
        <button
          type="button"
          data-testid="context-new-session"
          onClick={takeOffer}
          className="whitespace-nowrap px-1 text-caption text-accent hover:underline cursor-pointer @max-[520px]/composer:hidden"
        >
          {t('chat.context.newSession')}
        </button>
      )}
      <button
        type="button"
        data-testid="context-ring-button"
        aria-label={t('chat.context.aria', { used: usedLabel, window: windowLabel })}
        aria-haspopup="dialog"
        aria-expanded={open}
        onClick={() => {
          // A tap on a phone also fires mouseenter; a second tap closes.
          if (open) { setPinned(false); setHover(false); } else setPinned(true);
        }}
        className="grid h-8 w-8 place-items-center rounded-full hover:bg-card-hover/60 focus-visible:outline-none focus-visible:bg-card-hover/60 max-md:h-11 max-md:w-11"
      >
        <svg
          width={SIZE}
          height={SIZE}
          viewBox={`0 0 ${SIZE} ${SIZE}`}
          aria-hidden="true"
          className="transition-opacity duration-300 motion-reduce:transition-none"
          style={{ opacity }}
        >
          <circle cx={SIZE / 2} cy={SIZE / 2} r={R} fill="none" strokeWidth={2} className="stroke-border" />
          <circle
            data-testid="context-fill"
            data-tone={tone}
            data-pct={pctText(fillPct)}
            cx={SIZE / 2}
            cy={SIZE / 2}
            r={R}
            fill="none"
            strokeWidth={2}
            strokeLinecap="round"
            strokeDasharray={`${(C * fillPct) / 100} ${C}`}
            transform={`rotate(-90 ${SIZE / 2} ${SIZE / 2})`}
            className={`transition-[stroke-dasharray] duration-300 motion-reduce:transition-none ${TONE_STROKE[tone]}`}
          />
          {/* The compaction mark. */}
          <line
            data-testid="context-tick"
            data-pct={pctText(tickPct)}
            x1={x1}
            y1={y1}
            x2={x2}
            y2={y2}
            strokeWidth={1.5}
            strokeLinecap="round"
            className={tone === 'over' ? 'stroke-warning' : 'stroke-secondary'}
          />
        </svg>
      </button>
      {open && (
        <div
          role="dialog"
          aria-label={t('chat.context.aria', { used: usedLabel, window: windowLabel })}
          data-testid="context-ring-card"
          className="surface-float-pop absolute bottom-full right-0 z-50 mb-2 flex w-[260px] flex-col gap-1.5 px-3 py-2.5 text-left max-md:w-[min(260px,calc(100vw-2rem))]"
        >
          <span
            data-testid="context-label"
            className={`font-mono text-micro tabular-nums ${TONE_TEXT[tone]}`}
          >
            {t('chat.context.label', { used: usedLabel, window: windowLabel })}
          </span>
          <p className="m-0 text-caption text-secondary">
            {t('chat.context.tooltip', {
              used: usedLabel,
              window: windowLabel,
              threshold: formatTokens(threshold, locale),
            })}
          </p>
          {offering && (
            <button
              type="button"
              data-testid="context-new-session-card"
              onClick={takeOffer}
              className="self-start text-caption text-accent hover:underline cursor-pointer max-md:min-h-[44px]"
            >
              {t('chat.context.newSession')}
            </button>
          )}
        </div>
      )}
    </div>
  );
}
