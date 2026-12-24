// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/** Spec 226 — the small marks shared by every people surface. */

import { Check } from '../components/icons';
import { NeedMark } from '../components/SessionStatusGlyph';
import { useT } from '../i18n/useT';
import { useLocale } from '../i18n/LocaleContext';
import { useMinute } from './useMinute';
import { dueInfo, initialOf, lightOf, momentWords, stateWord } from './model';
import type { PersonRequest } from './types';
import './people.css';

/** A person's round mark: the first letter of the name, one quiet tint. */
export function PersonMark({ name, size = 16 }: { name: string; size?: number }) {
  return (
    <span
      className="pp-av"
      title={name}
      aria-hidden="true"
      data-testid="person-mark"
      style={{ width: size, height: size, fontSize: Math.max(8, Math.round(size * 0.5)) }}
    >
      {initialOf(name)}
    </span>
  );
}

/** The request's one light, in the session list's colours. */
export function RequestLight({ request }: { request: PersonRequest }) {
  const t = useT();
  const light = lightOf(request);
  return (
    <span className={`pp-light is-${light}`} role="img" aria-label={stateWord(request, t)} data-testid="request-light" data-light={light}>
      {light === 'need' ? <NeedMark size={13} /> : light === 'done' ? <Check size={12} aria-hidden="true" /> : <i />}
    </span>
  );
}

export function DueText({ request }: { request: PersonRequest }) {
  const t = useT();
  const { locale } = useLocale();
  const now = useMinute();
  const due = dueInfo(request, now, locale, t);
  if (!due) return null;
  return <span className={`pp-due is-${due.tone}`} data-testid="request-due" data-tone={due.tone}>{due.text}</span>;
}

/** The date a message carries: what was said, never marked late. */
export function DueLine({ due, className = 'pp-by' }: { due: string; className?: string }) {
  const t = useT();
  const { locale } = useLocale();
  const now = useMinute();
  const at = new Date(due);
  if (Number.isNaN(at.getTime())) return null;
  return <div className={className}>{t('people.due.by', { when: momentWords(at, new Date(now), locale, t) })}</div>;
}
