// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 156 §5.2 — editing a sent message, and the name of a fork (spec 230).
 *
 * A user row's `content` is the raw wire string: the machine blocks the
 * composer (and the daemon) put around the words the user typed. The bubble
 * strips them with the parsers below, in this order; the editor edits only
 * what is left, and the rebuild puts every block back byte-for-byte. The
 * result is sent as `content` alone (no `attachments` / `skill` fields), so the
 * daemon neither re-validates nor re-inlines them: the blocks already are the
 * text the agent saw.
 *
 *   [turn note]        <orbital_turn_note>…  daemon-folded, one turn only: dropped
 *   trigger header     [Triggered by …]      kept (edit is never offered there)
 *   attachments block  <attached_files>…     kept
 *   skill block        <use_skill …>…        kept
 *   ask-answer prefix  [Answer to ask …]     kept (several answers in one
 *                                            message: they are the body, each
 *                                            header with its words, and the
 *                                            editor gives each its own field)
 *   body                                     replaced
 *   quotes block       annotation quotes     kept, after the body
 *   pasted blocks      <pasted_text …>…      kept, last (split off first, so
 *                                            no parser above reads inside them)
 */

import { parseAskAnswer, parseAskAnswers, stripTurnNote } from './askAnswer';
import { splitQuotesBlock } from './annotations';
import { parseAttachmentsBlock } from '../lib/attachment-parsing';
import { parseSkillBlock } from '../lib/skill-parsing';
import { appendPastedBlocks, dropPasteSeparator, splitPastedBlocks } from '../lib/pasted-text';
import { parseTriggerHeader } from '../lib/trigger-parsing';
import { translate, type TVars } from '../i18n/useT';
import type { StringKey } from '../i18n/strings';

export interface UserWireParts {
  /** Trigger header + attachments block + skill block + ask-answer prefix. */
  prefix: string;
  /** What the bubble shows as text, and what the editor holds. */
  body: string;
  /** The newlines between the body and the quotes block ('' without one). */
  quotesSep: string;
  /** The annotation quotes block, verbatim; null when there is none. */
  quotes: string | null;
  /** The pasted texts (`<pasted_text>` blocks), in order. */
  pasted: string[];
}

/** Split a user row's wire content with the same parsers the bubble uses. */
export function splitUserWire(content: string): UserWireParts {
  // The pasted blocks first: their text may hold anything, so no parser
  // below may see it. Their separator stays on for the prefix parsers (an
  // attachments or skill block ends with it) and comes off the body.
  const { head, sep, pasted } = splitPastedBlocks(content);
  const s0 = stripTurnNote(head + sep);
  const s1 = parseTriggerHeader(s0).strippedContent;
  const s2 = parseAttachmentsBlock(s1).strippedContent;
  const s3 = parseSkillBlock(s2).strippedContent;
  const { question, rest } = parseAskAnswer(s3);
  // The ask prefix always leads the text (formatAskAnswer); only then is it
  // a prefix that can be cut off and put back.
  const combined = parseAskAnswers(s3).length > 1;
  const afterPrefix = !combined && question !== null && s3.endsWith(rest) ? rest : s3;
  const prefix = s0.slice(0, s0.length - afterPrefix.length);
  const region = dropPasteSeparator(afterPrefix, sep);
  const { text, quotes } = splitQuotesBlock(region);
  if (quotes === null) return { prefix, body: text, quotesSep: '', quotes: null, pasted };
  const start = region.length - quotes.length;
  return { prefix, body: text, quotesSep: region.slice(text.length, start), quotes, pasted };
}

/**
 * The original wire string with only its body replaced. Pure; unchanged text
 * gives back the original (less a daemon turn note).
 */
export function rebuildEditedContent(original: string, newBody: string): string {
  const parts = splitUserWire(original);
  let out = parts.prefix + newBody;
  if (parts.quotes !== null) {
    // As the composer joins them: `${text}\n\n${quotes}`, or the quotes alone.
    out += newBody ? (parts.quotesSep || '\n\n') + parts.quotes : parts.quotes;
  }
  if (parts.pasted.length > 0) {
    // As the composer adds them: after the words, or alone after a prefix
    // block (which already ends with its own blank line).
    const words = out.slice(parts.prefix.length);
    out = parts.prefix + appendPastedBlocks(words, parts.pasted);
  }
  return out;
}

type Translator = (key: StringKey, vars?: TVars) => string;
const EN: Translator = (k, v) => translate('en', k, v);

function escapeRe(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/** A trailing `· 分叉 14:32` / `· fork 14:32`, in either locale, or the
 *  `· 改自` / `· edited` an edit used to leave when it forked (before spec
 *  230; existing chats carry them). */
const FORK_SUFFIX_RE = (() => {
  const tails = (['zh', 'en'] as const).map((loc) => {
    const tpl = translate(loc, 'chat.fork.name', { name: '\u0000', time: '\u0001' });
    return tpl.slice(tpl.indexOf('\u0000') + 1);
  });
  const alts = [...tails, ' · 改自 \u0001', ' · edited \u0001'].map((tail) =>
    escapeRe(tail).replace('\u0001', '\\d{1,2}:\\d{2}'));
  return new RegExp(`(?:${alts.join('|')})$`);
})();

/** 24-hour HH:MM in local time, as the bubble shows it. */
function clock(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

/**
 * `{原名} · 分叉 HH:MM`, HH:MM being the time of the reply it was forked at. A
 * fork of a fork keeps one suffix: any trailing fork suffix, in either
 * language, is cut first.
 */
export function forkSessionName(parentName: string, replyAt: string, t: Translator = EN): string {
  let name = parentName.trim();
  while (FORK_SUFFIX_RE.test(name)) name = name.replace(FORK_SUFFIX_RE, '').trimEnd();
  return t('chat.fork.name', { name, time: clock(replyAt) });
}
