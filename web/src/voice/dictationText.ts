// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Where dictated words go: at the caret (replacing a selection), exactly as
 * if typed. Between two Latin words a single space is added where the user
 * would have typed one; Chinese never gets spaces.
 */

const WORDISH = /[\p{L}\p{N}]/u;
const CJK = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u;

function latinWordChar(ch: string | undefined): boolean {
  return !!ch && WORDISH.test(ch) && !CJK.test(ch);
}

export function insertDictation(
  value: string, selStart: number, selEnd: number, raw: string,
): { value: string; caret: number } {
  const start = Math.max(0, Math.min(selStart, value.length));
  const end = Math.max(start, Math.min(selEnd, value.length));
  const text = raw.trim();
  if (!text) return { value, caret: start };
  const before = value.slice(0, start);
  const after = value.slice(end);
  const prev = before.slice(-1);
  const next = after.slice(0, 1);
  // A space where the user would type one: after a Latin word or after
  // ASCII sentence punctuation (not after "(" or a quote, not after 。).
  const lead = (latinWordChar(prev) || /[.,!?;:)]/.test(prev)) && latinWordChar(text[0]) ? ' ' : '';
  const lastOfText = text.slice(-1);
  const trail = latinWordChar(next) && (latinWordChar(lastOfText) || /[.,!?;:]/.test(lastOfText)) ? ' ' : '';
  const inserted = lead + text + trail;
  return { value: before + inserted + after, caret: start + lead.length + text.length };
}
