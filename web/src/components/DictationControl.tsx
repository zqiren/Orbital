// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The composer's mic. Idle: a mic. Starting (the mic does not hear yet): a
 * spinner. Recording: the mic in the recording tone
 * with a ring that follows the voice. Transcribing: a spinner. With no model
 * yet, the click opens a small card above it with the two models to
 * download; the card closes by itself once one is in place.
 */

import { useEffect, useLayoutEffect, useRef } from 'react';
import { Loader2, Mic } from './icons';
import { COMPOSER_ICON_BTN } from './composerControls';
import HintSign from './HintSign';
import VoiceModelList from './VoiceModelList';
import { useT } from '../i18n/useT';
import { shortcutLabel } from '../voice/capability';
import type { Dictation } from '../voice/useDictation';
import type { VoiceSnapshot } from '../voice/voiceStore';

interface Props {
  dictation: Dictation;
  snapshot: VoiceSnapshot;
}

export default function DictationControl({ dictation, snapshot }: Props) {
  const t = useT();
  const { phase, level, offerOpen, setOfferOpen, error, toggle } = dictation;
  const rootRef = useRef<HTMLDivElement>(null);
  const cardRef = useRef<HTMLDivElement>(null);
  const showOffer = offerOpen && !snapshot.active;

  // The card hangs above the mic, from its right edge. Kept on screen: below
  // the mic when there is no room above, nudged sideways on a narrow screen.
  useLayoutEffect(() => {
    const el = cardRef.current;
    if (!showOffer || !el) return;
    el.style.transform = '';
    el.style.top = '';
    el.style.bottom = '';
    // No room above (the phone Workbench's composer sits at the top): below.
    if (el.getBoundingClientRect().top < 8) {
      el.style.top = 'calc(100% + 8px)';
      el.style.bottom = 'auto';
    }
    const r = el.getBoundingClientRect();
    const dx = r.left < 8 ? 8 - r.left : r.right > window.innerWidth - 8 ? window.innerWidth - 8 - r.right : 0;
    if (dx) el.style.transform = `translateX(${Math.round(dx)}px)`;
  }, [showOffer]);

  // A model in place closes the card (the mic just works from now on).
  useEffect(() => {
    if (offerOpen && snapshot.active) setOfferOpen(false);
  }, [offerOpen, snapshot.active, setOfferOpen]);

  // Outside press or Esc closes the card; a download keeps running.
  useEffect(() => {
    if (!showOffer) return;
    const onDown = (e: PointerEvent) => {
      if (rootRef.current && !e.composedPath().includes(rootRef.current)) setOfferOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        setOfferOpen(false);
      }
    };
    document.addEventListener('pointerdown', onDown);
    document.addEventListener('keydown', onKey, true);
    return () => {
      document.removeEventListener('pointerdown', onDown);
      document.removeEventListener('keydown', onKey, true);
    };
  }, [showOffer, setOfferOpen]);

  const recording = phase === 'recording';
  const busy = phase === 'transcribing';
  const shortcut = shortcutLabel();
  const label = recording
    ? t('voice.done')
    : busy ? t('voice.transcribing')
    : shortcut ? t('voice.dictate', { shortcut }) : t('voice.title');

  return (
    <div ref={rootRef} className="relative flex shrink-0 items-center">
      <button
        type="button"
        onClick={toggle}
        disabled={busy || phase === 'starting'}
        aria-label={label}
        // Hover label: the name, then the key in the labels' own format.
        data-tip={recording || busy ? label : t('voice.title')}
        data-tip-keys={recording || busy || !shortcut ? undefined : 'mod+shift+space'}
        data-tip-side="top"
        aria-pressed={recording}
        aria-expanded={showOffer || undefined}
        data-testid="composer-mic"
        data-phase={phase}
        className={`${COMPOSER_ICON_BTN} relative ${recording ? '!text-error-text' : ''} disabled:cursor-default`}
      >
        {recording && (
          <span
            aria-hidden="true"
            data-testid="composer-mic-level"
            className="absolute inset-1 rounded-full bg-error-text/15 transition-transform duration-75 motion-reduce:transition-none max-md:inset-2"
            style={{ transform: `scale(${(1 + level * 0.45).toFixed(3)})` }}
          />
        )}
        {busy || phase === 'starting'
          ? <Loader2 size={18} className="animate-spin" aria-hidden="true" />
          : <Mic size={18} className="relative" aria-hidden="true" />}
      </button>
      {error && !showOffer && (
        <span
          role="status"
          data-testid="composer-mic-error"
          className="absolute bottom-full right-0 mb-2 whitespace-nowrap surface-float-pop z-50 px-3 py-1.5 text-caption text-error-text"
        >
          {t(error === 'micBlocked' ? 'voice.error.micBlocked' : 'voice.error.failed')}
        </span>
      )}
      {showOffer && (
        <div
          ref={cardRef}
          data-testid="voice-offer"
          className="absolute bottom-full right-0 mb-2 w-[min(20rem,calc(100vw-2rem))] surface-float-pop z-50 px-3 pt-2.5 pb-1"
        >
          <div className="flex items-center gap-1.5">
            <span className="text-caption font-medium text-secondary">{t('voice.offer.title')}</span>
            <HintSign label={t('voice.privacyLabel')} align="right">{t('voice.privacy')}</HintSign>
          </div>
          <VoiceModelList snapshot={snapshot} variant="offer" />
        </div>
      )}
    </div>
  );
}
