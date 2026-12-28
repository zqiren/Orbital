// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The one form shape a worker's question arrives in (`tool_args.form` on a
 * `kind: "question"` card). Every transport translates its agent's native ask
 * into it and the answers back (agent_os/agent/transports/user_form.py), so
 * nothing here knows which agent asked.
 */

export interface FormOption {
  id: string;
  label: string;
  description?: string;
}

export type FieldType = 'text' | 'secret' | 'number' | 'boolean' | 'choice' | 'multi';

export interface FormField {
  id: string;
  label: string;
  header?: string;
  description?: string;
  type: FieldType;
  integer?: boolean;
  format?: string;
  minimum?: number;
  maximum?: number;
  options?: FormOption[];
  /** Free text allowed beside the options. */
  other?: boolean;
  required?: boolean;
  default?: unknown;
}

export interface QuestionForm {
  title: string;
  fields: FormField[];
  /** URL mode: the user opens this, then says Done. */
  url?: string;
}

export type AnswerValue = string | number | boolean | string[];

/** What the user has entered for one field so far. */
export interface FieldDraft {
  picked: string[];
  other: string;
  value: string;
  bool?: boolean;
}

export type FormDraft = Record<string, FieldDraft>;

export function formOf(toolArgs: Record<string, unknown> | undefined): QuestionForm | null {
  const raw = toolArgs?.form;
  if (!raw || typeof raw !== 'object') return null;
  const form = raw as QuestionForm;
  return Array.isArray(form.fields) ? form : null;
}

export function initialDraft(form: QuestionForm): FormDraft {
  const draft: FormDraft = {};
  for (const f of form.fields) {
    const d: FieldDraft = { picked: [], other: '', value: '' };
    const def = f.default;
    if (f.type === 'boolean' && typeof def === 'boolean') d.bool = def;
    else if (f.type === 'multi' && Array.isArray(def)) d.picked = def.filter((v): v is string => typeof v === 'string');
    else if (f.type === 'choice' && typeof def === 'string') d.picked = [def];
    else if ((f.type === 'number' && typeof def === 'number') || typeof def === 'string') d.value = String(def);
    draft[f.id] = d;
  }
  return draft;
}

function numberOf(field: FormField, text: string): number | null | undefined {
  // undefined: nothing entered; null: entered but not a valid number.
  if (!text.trim()) return undefined;
  const n = Number(text.trim());
  if (!Number.isFinite(n)) return null;
  if (field.integer && !Number.isInteger(n)) return null;
  return n;
}

function answerOf(field: FormField, d: FieldDraft | undefined): AnswerValue | undefined {
  if (!d) return undefined;
  switch (field.type) {
    case 'text':
    case 'secret':
      return d.value.trim() ? d.value : undefined;
    case 'number': {
      const n = numberOf(field, d.value);
      return typeof n === 'number' ? n : undefined;
    }
    case 'boolean':
      return d.bool;
    case 'choice':
      if (field.other && d.other.trim()) return d.other.trim();
      return d.picked[0];
    case 'multi': {
      const all = [...d.picked, ...(field.other && d.other.trim() ? [d.other.trim()] : [])];
      return all.length ? all : undefined;
    }
  }
}

export function answersFrom(form: QuestionForm, draft: FormDraft): Record<string, AnswerValue> {
  const out: Record<string, AnswerValue> = {};
  for (const f of form.fields) {
    const v = answerOf(f, draft[f.id]);
    if (v !== undefined) out[f.id] = v;
  }
  return out;
}

/** The field holds an answer the form can send (the mark on its page tab). */
export function isAnswered(field: FormField, draft: FormDraft): boolean {
  return answerOf(field, draft[field.id]) !== undefined;
}

export function isComplete(form: QuestionForm, draft: FormDraft): boolean {
  return form.fields.every((f) => {
    if (f.type === 'number' && numberOf(f, draft[f.id]?.value ?? '') === null) return false;
    return !f.required || isAnswered(f, draft);
  });
}
