// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from 'vitest';
import { answersFrom, formOf, initialDraft, isComplete, type QuestionForm } from './questionForm';

const form: QuestionForm = {
  title: 'The agent has 3 questions.',
  fields: [
    { id: 'db', label: 'Which database?', type: 'choice', required: true,
      options: [{ id: 'pg', label: 'Postgres' }, { id: 'sqlite', label: 'SQLite' }] },
    { id: 'targets', label: 'Which platforms?', type: 'multi', required: true, other: true,
      options: [{ id: 'ios', label: 'iOS' }, { id: 'web', label: 'Web' }] },
    { id: 'notes', label: 'Anything else?', type: 'text', default: 'none' },
    { id: 'count', label: 'How many?', type: 'number', integer: true },
    { id: 'ok', label: 'Go ahead?', type: 'boolean', default: true },
  ],
};

describe('questionForm', () => {
  it('reads the form off the card, and nothing else', () => {
    expect(formOf({ form })).toBe(form);
    expect(formOf({ prompt: 'x' })).toBeNull();
    expect(formOf({ form: { title: 'x' } })).toBeNull();
  });

  it('starts from the agent’s defaults', () => {
    const draft = initialDraft(form);
    expect(draft.notes.value).toBe('none');
    expect(draft.ok.bool).toBe(true);
    expect(answersFrom(form, draft)).toEqual({ notes: 'none', ok: true });
  });

  it('is complete only when every required field has an answer', () => {
    const draft = initialDraft(form);
    expect(isComplete(form, draft)).toBe(false);
    draft.db.picked = ['pg'];
    expect(isComplete(form, draft)).toBe(false);
    draft.targets.other = 'Desktop';
    expect(isComplete(form, draft)).toBe(true);
  });

  it('builds answers keyed by field id in each field’s type', () => {
    const draft = initialDraft(form);
    draft.db.picked = ['sqlite'];
    draft.targets.picked = ['ios', 'web'];
    draft.targets.other = ' Desktop ';
    draft.notes.value = '离线优先';
    draft.count.value = '3';
    draft.ok.bool = false;
    expect(answersFrom(form, draft)).toEqual({
      db: 'sqlite', targets: ['ios', 'web', 'Desktop'], notes: '离线优先', count: 3, ok: false,
    });
  });

  it('typed other text replaces a single choice', () => {
    const f: QuestionForm = { title: '', fields: [
      { id: 'q', label: 'Q', type: 'choice', other: true, required: true,
        options: [{ id: 'a', label: 'A' }] }] };
    const draft = initialDraft(f);
    draft.q.picked = ['a'];
    draft.q.other = 'my own';
    expect(answersFrom(f, draft)).toEqual({ q: 'my own' });
  });

  it('a number that is not one blocks Send', () => {
    const f: QuestionForm = { title: '', fields: [{ id: 'n', label: 'N', type: 'number', integer: true }] };
    const draft = initialDraft(f);
    draft.n.value = '2.5';
    expect(isComplete(f, draft)).toBe(false);
    draft.n.value = 'abc';
    expect(isComplete(f, draft)).toBe(false);
    draft.n.value = '';
    expect(isComplete(f, draft)).toBe(true);
    expect(answersFrom(f, draft)).toEqual({});
  });
});
