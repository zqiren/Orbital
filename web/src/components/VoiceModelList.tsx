// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The two dictation models as rows: name and size, then what can be done
 * with each (download, a percentage and cancel while downloading, choose and
 * delete once downloaded). The composer's first-use card shows them with
 * Download only; Settings → Voice input shows the full set.
 */

import { Check, Trash2, X, ICON_STROKE_STRONG } from './icons';
import { regionForLocale } from '../i18n/locales';
import { useLocale } from '../i18n/LocaleContext';
import { useT } from '../i18n/useT';
import type { StringKey } from '../i18n/strings';
import {
  MODEL_NAMES, formatModelSize, suggestedOrder, voiceActions, type VoiceModelState, type VoiceSnapshot,
} from '../voice/voiceStore';

const ERROR_KEYS: Record<string, StringKey> = {
  space: 'voice.error.space',
  hash: 'voice.error.hash',
};

// What each model is best at, said after its name.
const LANGUAGE_KEYS: Record<VoiceModelState['id'], StringKey> = {
  whisper: 'voice.lang.english',
  sensevoice: 'voice.lang.chinese',
};

const PRIMARY_BTN =
  'inline-flex shrink-0 items-center justify-center rounded-lg bg-accent px-3 py-1.5 text-caption font-medium text-white ' +
  'transition-colors duration-150 hover:bg-accent/90 max-md:min-h-[44px]';
const QUIET_BTN =
  'inline-flex shrink-0 items-center justify-center rounded-lg border border-border px-3 py-1.5 text-caption font-medium text-primary ' +
  'transition-colors duration-150 hover:bg-card-hover/60 max-md:min-h-[44px]';
const ICON_BTN =
  'grid h-7 w-7 shrink-0 place-items-center rounded-full text-secondary transition-colors duration-150 ' +
  'hover:bg-card-hover/60 hover:text-primary max-md:h-11 max-md:w-11';

interface Props {
  snapshot: VoiceSnapshot;
  variant: 'offer' | 'settings';
}

export default function VoiceModelList({ snapshot, variant }: Props) {
  const t = useT();
  const { locale } = useLocale();
  const order = suggestedOrder(locale);
  const rows = order
    .map((id) => snapshot.models.find((m) => m.id === id))
    .filter((m): m is VoiceModelState => !!m);
  const region = regionForLocale(locale);

  return (
    <ul className="flex flex-col" role={variant === 'settings' ? 'radiogroup' : undefined}
      aria-label={variant === 'settings' ? t('voice.title') : undefined}>
      {rows.map((m, i) => {
        const name = MODEL_NAMES[m.id];
        const busy = m.state === 'downloading' || m.state === 'verifying';
        const ready = m.state === 'ready';
        const active = snapshot.active === m.id;
        const selectable = variant === 'settings' && ready;
        return (
          <li key={m.id} data-testid={`voice-model-${m.id}`} data-state={m.state}
            className="relative flex min-h-[44px] items-center gap-3 py-2">
            {variant === 'settings' && (
              <button
                type="button"
                role="radio"
                aria-checked={active}
                aria-label={t('voice.use', { name })}
                disabled={!selectable}
                onClick={() => { if (selectable && !active) void voiceActions.choose(m.id); }}
                data-testid={`voice-use-${m.id}`}
                className={`grid h-5 w-5 shrink-0 place-items-center rounded-full border transition-colors duration-150 ${
                  active ? 'border-accent bg-accent text-white' : 'border-border'
                } ${selectable && !active ? 'hover:border-accent' : ''} disabled:opacity-40`}
              >
                {active && <Check strokeWidth={ICON_STROKE_STRONG} size={12} aria-hidden="true" />}
              </button>
            )}
            <span className="flex min-w-0 flex-1 items-baseline gap-2">
              <span className="truncate text-body font-medium text-primary">{name}</span>
              <span className="shrink-0 text-caption text-secondary" data-testid={`voice-lang-${m.id}`}>
                {t(LANGUAGE_KEYS[m.id])}
              </span>
              <span className="shrink-0 text-caption text-secondary tabular-nums">{formatModelSize(m.size)}</span>
            </span>
            {busy && (
              <>
                <span className="shrink-0 text-caption text-secondary tabular-nums" data-testid={`voice-progress-${m.id}`}>
                  {m.progress}%
                </span>
                <button type="button" className={ICON_BTN} aria-label={t('voice.cancelDownload')}
                  title={t('voice.cancelDownload')} data-testid={`voice-cancel-${m.id}`}
                  onClick={() => void voiceActions.cancel(m.id)}>
                  <X size={14} />
                </button>
                <span aria-hidden="true" className="absolute bottom-0 left-0 h-0.5 rounded-full bg-accent transition-[width] duration-500"
                  style={{ width: `${m.progress}%` }} />
              </>
            )}
            {m.state === 'failed' && (
              <>
                <span className="shrink-0 truncate text-caption text-error-text" data-testid={`voice-error-${m.id}`}>
                  {t(ERROR_KEYS[m.error ?? ''] ?? 'voice.error.download')}
                </span>
                <button type="button" className={QUIET_BTN} data-testid={`voice-download-${m.id}`}
                  onClick={() => void voiceActions.download(m.id, region)}>
                  {t('voice.retry')}
                </button>
              </>
            )}
            {m.state === 'absent' && (
              <button type="button" className={variant === 'offer' && i === 0 ? PRIMARY_BTN : QUIET_BTN}
                data-testid={`voice-download-${m.id}`}
                onClick={() => void voiceActions.download(m.id, region)}>
                {t('voice.download')}
              </button>
            )}
            {ready && variant === 'settings' && (
              <button type="button" className={ICON_BTN} aria-label={t('voice.delete', { name })}
                title={t('voice.delete', { name })} data-testid={`voice-delete-${m.id}`}
                onClick={() => void voiceActions.remove(m.id)}>
                <Trash2 size={14} />
              </button>
            )}
          </li>
        );
      })}
    </ul>
  );
}
