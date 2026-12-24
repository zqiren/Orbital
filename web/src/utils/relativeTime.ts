// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import type { useT } from '../i18n/useT';

/**
 * Format an ISO timestamp as a short relative time string.
 * Falls back to "—" when the value is null/undefined.
 */
export function formatRelativeTime(
  isoString: string | null | undefined,
  t: ReturnType<typeof useT>,
): string {
  if (!isoString) return '—';
  const date = new Date(isoString);
  if (isNaN(date.getTime())) return '—';
  const now = Date.now();
  const diffMs = now - date.getTime();
  const diffSec = Math.floor(diffMs / 1000);
  if (diffSec < 60) return t('sessionItem.relTime.seconds', { n: diffSec });
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return t('sessionItem.relTime.minutes', { n: diffMin });
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return t('sessionItem.relTime.hours', { n: diffHr });
  const diffDay = Math.floor(diffHr / 24);
  return t('sessionItem.relTime.days', { n: diffDay });
}

/** The same, as short as it goes ("6m", "3h", "2w"), for the desktop
 *  sidebar's rows: the title needs the room. */
export function formatShortTime(
  isoString: string | null | undefined,
  t: ReturnType<typeof useT>,
  now: number = Date.now(),
): string {
  const at = isoString ? Date.parse(isoString) : NaN;
  if (Number.isNaN(at)) return '—';
  const min = Math.floor(Math.max(0, now - at) / 60_000);
  if (min < 1) return t('sessionItem.short.now');
  if (min < 60) return t('sessionItem.short.minutes', { n: min });
  if (min < 1440) return t('sessionItem.short.hours', { n: Math.floor(min / 60) });
  const days = Math.floor(min / 1440);
  return days < 7 ? t('sessionItem.short.days', { n: days }) : t('sessionItem.short.weeks', { n: Math.floor(days / 7) });
}
