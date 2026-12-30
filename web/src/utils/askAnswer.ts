// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { pastedAwareName, splitPastedBlocks } from '../lib/pasted-text';

/** The wire form of a message that answers an ask (spec 146). The model reads
 *  the prefix, so it knows what was answered and that it needn't close it; the
 *  chat shows the question above the user's words instead. */
const ANSWER_RE = /\[Answer to ask [0-9a-f]{6}, already closed: "([\s\S]*?)"\]\n/;

export function formatAskAnswer(askId: string, question: string, words: string): string {
  return `[Answer to ask ${askId}, already closed: "${question}"]\n${words}`;
}

export function parseAskAnswer(content: string): { question: string | null; rest: string } {
  const match = ANSWER_RE.exec(content);
  if (!match) return { question: null, rest: content };
  return { question: match[1], rest: content.replace(ANSWER_RE, '') };
}

/** One answered ask. */
export interface AskAnswer {
  id: string;
  question: string;
  words: string;
}

/** Several answers in one message: the single form repeated, a blank line
 *  between, so an older client (and a model) already knows how to read it. */
export function formatAskAnswers(answers: readonly AskAnswer[]): string {
  return answers.map((a) => formatAskAnswer(a.id, a.question, a.words)).join('\n\n');
}

const PAIR_RE = /(^|\n\n)\[Answer to ask ([0-9a-f]{6}), already closed: "([^\n]*)"\]\n/g;

/** The question/answer pairs of a message that answers asks; [] for any other
 *  message (the wire form always leads the text). */
export function parseAskAnswers(content: string): AskAnswer[] {
  const heads = [...content.matchAll(PAIR_RE)];
  if (heads.length === 0 || heads[0].index !== 0) return [];
  return heads.map((m, i) => ({
    id: m[2],
    question: m[3],
    words: content.slice(m.index + m[0].length, heads[i + 1]?.index ?? content.length),
  }));
}

/** Several answers as plain text a person can read and copy: each question
 *  over its answer. Any other text comes back as it is. */
export function plainAnswers(content: string): string {
  const pairs = parseAskAnswers(content);
  if (pairs.length < 2) return content;
  return pairs.map((p) => `${p.question}\n${p.words.trim()}`).join('\n\n');
}

/** The words of several answers on one line (a queue row, a quote). */
export const ANSWER_JOINER = ' · ';

/** Spec 160 round 4: the one-turn daemon note the inject route folds into an
 *  answer to the import scan's confirm card. The model reads it on that turn;
 *  the chat never shows it. Round 5: the same for the approval a 对，做第 1 步
 *  tap carries (`<orbital_picked_step>`): the bubble shows the tap. And
 *  supervisor mode's line (`<orbital_supervisor>`). */
const TURN_NOTE_RE = /\s*<(orbital_turn_note|orbital_picked_step|orbital_supervisor)>[\s\S]*?<\/\1>/g;

/** What a user row says, for a one-line quote (the left-off cards): the
 *  answer's wire prefix and any daemon turn note stripped, so an ask answered
 *  with a pill reads as the word tapped, not as
 *  `[Answer to ask d0425a, already closed: "…"] red` (batch 1110, dsh pass). */
export function displayAnswerText(content: string): string {
  // A long text paste rides last as a `<pasted_text>` block: the quote is the
  // typed words, or the pasted text when there are none.
  // A cut-short quote cannot hold a whole block: cut at its tag.
  const { head, pasted } = splitPastedBlocks(content);
  const wire = stripTurnNote(head);
  const pairs = parseAskAnswers(wire);
  const rest = pairs.length > 1
    ? pairs.map((p) => p.words.trim()).join(ANSWER_JOINER)
    : parseAskAnswer(wire).rest.trim();
  const words = pasted.length > 0 || !rest ? rest : (pastedAwareName(rest) ?? '');
  return words || pasted[0]?.trim() || content;
}

export function stripTurnNote(content: string): string {
  return content.includes('<orbital_') ? content.replace(TURN_NOTE_RE, '') : content;
}
