// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useId, useState } from 'react';
import { X } from 'lucide-react';
import { useAgent } from '../hooks/useAgent';
import { useT } from '../i18n/useT';
import AgentGlyph from './welcome/AgentGlyph';
import PlanSteps, { planEntriesOf } from './PlanSteps';
import { MAIN_AGENT_HANDLE } from '../utils/agentIcons';
import {
  answersFrom,
  formOf,
  initialDraft,
  isAnswered,
  isComplete,
  type FieldDraft,
  type FormDraft,
  type FormField,
} from '../utils/questionForm';

interface QuestionFormCardProps {
  approval: {
    tool_call_id: string;
    tool_args: Record<string, unknown>;
  };
  projectId: string;
  sessionId?: string;
  resolution: 'approved' | 'denied' | null | undefined;
  onResolved: (r: 'approved' | 'denied') => void;
  asker?: string;
  askerName?: string;
}

// One row per option: a radio or check mark, the label, its description under
// it. The picked row is tinted; the mark carries the choice.
const row =
  'w-full flex items-start gap-2.5 px-2.5 py-1.5 max-md:py-2.5 rounded-lg text-left transition-colors duration-150 disabled:opacity-50';
const rowOff = 'hover:bg-card-hover cursor-pointer';
const rowOn = 'bg-sheet-selected cursor-pointer';
const chip =
  'border rounded-lg text-body px-3 py-1 transition-colors duration-150 disabled:opacity-50 cursor-pointer max-md:min-h-[44px]';
const chipOff = 'border-border text-primary hover:bg-card-hover';
const chipOn = 'border-accent bg-sheet-selected text-primary';
const primaryCls =
  'bg-primary text-card rounded-lg text-body font-medium px-3.5 py-1 hover:opacity-90 transition-opacity duration-150 disabled:opacity-40 cursor-pointer max-md:min-h-[44px] max-md:px-5';
const inputCls =
  'w-full text-body px-3 py-1.5 rounded-lg border border-border bg-background focus:outline-none focus:border-accent max-md:min-h-[44px]';

/** A radio (one answer) or a check box (several), drawn: it sits in a button. */
function Mark({ multi, on }: { multi: boolean; on: boolean }) {
  return (
    <span
      aria-hidden="true"
      className={`mt-[2px] w-4 h-4 shrink-0 flex items-center justify-center border transition-colors duration-150 ${
        multi ? 'rounded-xs' : 'rounded-full'
      } ${on ? 'border-accent bg-accent' : 'border-muted'}`}
    >
      {on && (multi ? (
        <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
          <path d="M2 5.2 4.2 7.4 8 3" stroke="white" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      ) : (
        <span className="w-1.5 h-1.5 rounded-full bg-white" />
      ))}
    </span>
  );
}

function inputType(field: FormField): string {
  if (field.type === 'secret') return 'password';
  if (field.type === 'number') return 'number';
  if (field.format === 'email') return 'email';
  if (field.format === 'uri') return 'url';
  if (field.format === 'date') return 'date';
  return 'text';
}

/**
 * A worker's question, in the one form shape every transport translates into
 * (`tool_args.form`, see utils/questionForm.ts). Every question is listed
 * with its own label; choices are chips (several for a multi choice), free
 * text where the agent allows it, secrets masked. Send is on once the
 * required questions are answered; a single one-tap choice sends at once.
 * The agent's own words are shown as they are, never translated.
 */
export default function QuestionFormCard({
  approval,
  projectId,
  sessionId,
  resolution,
  onResolved,
  asker,
  askerName,
}: QuestionFormCardProps) {
  const t = useT();
  const uid = useId();
  const { approveToolCall, denyToolCall } = useAgent();
  const args = approval.tool_args ?? {};
  const form = formOf(args);
  const prompt = typeof args.prompt === 'string' ? args.prompt : '';
  const planEntries = planEntriesOf(args.plan);
  const plan = args.plan && typeof args.plan === 'object' ? (args.plan as Record<string, unknown>) : null;
  const [draft, setDraft] = useState<FormDraft>(() => (form ? initialDraft(form) : {}));
  const [page, setPage] = useState(0);
  const [legacyAnswer, setLegacyAnswer] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // The form's own intro only: a prompt the transport composed from the
  // questions would repeat them above themselves.
  const title = form ? form.title : prompt;
  const summary = title || prompt || form?.fields[0]?.label || '';

  if (resolution) {
    const answered = resolution === 'approved';
    return (
      <div className="mb-3 shrink-0 px-4 py-2 rounded-lg bg-sidebar text-body">
        <span className={answered ? 'text-success' : 'text-error'}>
          {answered ? t('approval.question.answered') : t('approval.denied')}:
        </span>{' '}
        <span className="text-secondary">{summary}</span>
      </div>
    );
  }

  async function submit(answers?: Record<string, unknown>, text?: string) {
    setSubmitting(true);
    setError(null);
    try {
      if (answers !== undefined) {
        await approveToolCall(projectId, approval.tool_call_id, undefined, undefined, sessionId, undefined, answers);
      } else {
        await approveToolCall(projectId, approval.tool_call_id, text, undefined, sessionId, undefined);
      }
      onResolved('approved');
    } catch {
      setSubmitting(false);
      setError(t('approval.submitError'));
    }
  }

  async function decline() {
    setSubmitting(true);
    setError(null);
    try {
      await denyToolCall(projectId, approval.tool_call_id, t('approval.deniedByUser'), sessionId);
      onResolved('denied');
    } catch {
      setSubmitting(false);
      setError(t('approval.submitError'));
    }
  }

  const update = (id: string, patch: Partial<FieldDraft>) =>
    setDraft((d) => ({ ...d, [id]: { ...d[id], ...patch } }));

  const complete = form ? isComplete(form, draft) : !!legacyAnswer.trim();
  const sendForm = () => {
    if (!form) {
      if (legacyAnswer.trim()) void submit(undefined, legacyAnswer.trim());
      return;
    }
    if (complete && !submitting) void submit(answersFrom(form, draft));
  };
  // Several questions: one at a time, as the agents' own terminals show
  // them, with a tab per question to move between them.
  const fields = form?.fields ?? [];
  const paged = fields.length > 1;
  const last = fields.length - 1;
  const current = Math.min(page, Math.max(last, 0));
  const onLast = !paged || current === last;
  const onEnter = (e: React.KeyboardEvent<HTMLInputElement>) => {
    // IME guard: Enter that commits a composition is not a send.
    if (e.key === 'Enter' && !e.nativeEvent.isComposing) {
      e.preventDefault();
      if (onLast) sendForm();
      else setPage(current + 1);
    }
  };
  // One question with one answer: a tap on an option is the answer. Its
  // free text, where allowed, still goes with Send.
  const oneTap = fields.length === 1 && fields[0].type === 'choice';

  function renderField(field: FormField) {
    const d = draft[field.id] ?? { picked: [], other: '', value: '' };
    const labelId = `${uid}-${field.id}`;
    const options = field.options ?? [];
    let control: React.ReactNode = null;
    if (field.type === 'choice' || field.type === 'multi') {
      const toggle = (id: string) => {
        if (oneTap) {
          void submit({ [field.id]: id });
          return;
        }
        if (field.type === 'multi') {
          update(field.id, { picked: d.picked.includes(id) ? d.picked.filter((x) => x !== id) : [...d.picked, id] });
        } else {
          const picking = d.picked[0] !== id;
          update(field.id, { picked: picking ? [id] : [], other: '' });
          // A picked answer moves on to the next question.
          if (picking && !onLast) setPage(current + 1);
        }
      };
      const multi = field.type === 'multi';
      const typed = !!d.other.trim();
      control = (
        <div role="group" aria-labelledby={labelId} className="flex flex-col gap-0.5 -mx-2.5">
          {options.map((o) => {
            const on = d.picked.includes(o.id) && !(field.type === 'choice' && typed);
            return (
              <button
                key={o.id}
                type="button"
                aria-pressed={on}
                onClick={() => toggle(o.id)}
                disabled={submitting}
                className={`${row} ${on ? rowOn : rowOff}`}
              >
                <Mark multi={multi} on={on} />
                <span className="min-w-0 flex-1">
                  <span className="block text-body text-primary break-words">{o.label}</span>
                  {o.description && (
                    <span className="block text-caption text-secondary break-words">{o.description}</span>
                  )}
                </span>
              </button>
            );
          })}
          {field.other && (
            <label className={`${row} ${typed ? 'bg-sheet-selected' : 'hover:bg-card-hover focus-within:bg-card-hover'} cursor-text`}>
              <Mark multi={multi} on={typed} />
              <input
                type="text"
                aria-label={field.label}
                placeholder={t('approval.question.other')}
                value={d.other}
                onChange={(e) => update(field.id, { other: e.target.value })}
                onKeyDown={onEnter}
                disabled={submitting}
                className="min-w-0 flex-1 bg-transparent text-body text-primary placeholder:text-muted focus:outline-none"
              />
            </label>
          )}
        </div>
      );
    } else if (field.type === 'boolean') {
      control = (
        <div role="group" aria-labelledby={labelId} className="flex gap-2">
          {([true, false] as const).map((v) => (
            <button
              key={String(v)}
              type="button"
              aria-pressed={d.bool === v}
              onClick={() => update(field.id, { bool: d.bool === v ? undefined : v })}
              disabled={submitting}
              className={`${chip} ${d.bool === v ? chipOn : chipOff}`}
            >
              {v ? t('approval.question.yes') : t('approval.question.no')}
            </button>
          ))}
        </div>
      );
    } else {
      control = (
        <input
          id={`${labelId}-input`}
          type={inputType(field)}
          inputMode={field.type === 'number' ? (field.integer ? 'numeric' : 'decimal') : undefined}
          min={field.minimum}
          max={field.maximum}
          autoComplete={field.type === 'secret' ? 'off' : undefined}
          placeholder={t('approval.question.placeholder')}
          value={d.value}
          onChange={(e) => update(field.id, { value: e.target.value })}
          onKeyDown={onEnter}
          disabled={submitting}
          className={inputCls}
        />
      );
    }
    const isInput = !(field.type === 'choice' || field.type === 'multi' || field.type === 'boolean');
    const Label = isInput ? 'label' : 'p';
    return (
      <div key={field.id} data-testid="question-field" data-field={field.id} className="space-y-1.5">
        {/* The agent's short tag only stands in for a missing question. */}
        {field.header && !field.label && (
          <div className="text-body font-medium text-primary">{field.header}</div>
        )}
        {field.label && (
          <Label
            id={labelId}
            {...(isInput ? { htmlFor: `${labelId}-input` } : {})}
            className="block text-body font-medium text-primary whitespace-pre-wrap break-words"
          >
            {field.label}
          </Label>
        )}
        {field.description && (
          <p className="text-caption text-secondary whitespace-pre-wrap break-words">{field.description}</p>
        )}
        {control}
      </div>
    );
  }

  const primaryLabel = form?.url
    ? t('approval.question.done')
    : form && form.fields.length === 0 && plan
      ? t('approval.approve')
      : t('chat.send');
  const showPrimary = !oneTap || !!fields[0].other;

  return (
    <div
      data-testid="question-card"
      className="mb-3 shrink-0 rounded-xl border border-border bg-card overflow-hidden"
    >
      <div className="px-4 pt-3 flex items-center gap-2">
        <span data-testid="approval-asker" data-agent={asker ?? MAIN_AGENT_HANDLE} className="inline-flex">
          <AgentGlyph slug={asker ?? MAIN_AGENT_HANDLE} size={16} title={askerName ?? asker ?? 'Orbital'} />
        </span>
        <span className="text-caption text-secondary">{t('approval.question.header')}</span>
        <span className="w-1.5 h-1.5 rounded-full bg-warning" aria-hidden="true" />
        {/* Declines the whole ask: the agent goes on without an answer. */}
        <button
          type="button"
          onClick={decline}
          disabled={submitting}
          aria-label={t('approval.question.dismiss')}
          data-tip={t('approval.question.dismiss')}
          className="ml-auto -mr-1.5 -my-1 w-7 h-7 max-md:w-11 max-md:h-11 max-md:-mr-3.5 max-md:-my-3 flex items-center justify-center rounded-md text-secondary hover:text-primary hover:bg-card-hover transition-colors duration-150 disabled:opacity-50 cursor-pointer"
        >
          <X aria-hidden="true" size={16} />
        </button>
      </div>
      <div className="px-4 pt-2.5 pb-3 space-y-4">
        {title && (
          <p className="text-body font-medium text-primary whitespace-pre-wrap break-words">{title}</p>
        )}
        {plan && (
          <div className="space-y-2">
            {typeof plan.overview === 'string' && plan.overview && (
              <p className="text-caption text-secondary whitespace-pre-wrap break-words">{plan.overview}</p>
            )}
            {planEntries.length > 0 && <PlanSteps entries={planEntries} />}
            {typeof plan.markdown === 'string' && plan.markdown && (
              <pre className="max-h-60 overflow-y-auto px-3 py-2 rounded bg-background border border-border/40 text-caption text-secondary whitespace-pre-wrap break-words font-mono">
                {plan.markdown}
              </pre>
            )}
          </div>
        )}
        {paged && (
          <div role="tablist" className="flex flex-wrap gap-1 -mx-1.5" data-testid="question-tabs">
            {fields.map((f, i) => {
              const done = isAnswered(f, draft);
              return (
                <button
                  key={f.id}
                  type="button"
                  role="tab"
                  aria-selected={i === current}
                  data-answered={done}
                  onClick={() => setPage(i)}
                  className={`inline-flex items-center gap-1 px-1.5 py-0.5 max-md:py-1.5 rounded-md text-caption cursor-pointer transition-colors duration-150 ${
                    i === current ? 'bg-card-hover text-primary font-medium' : 'text-secondary hover:text-primary'
                  }`}
                >
                  {done && (
                    <svg width="10" height="10" viewBox="0 0 10 10" fill="none" className="text-accent" aria-hidden="true">
                      <path d="M2 5.2 4.2 7.4 8 3" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                  )}
                  {f.header || i + 1}
                </button>
              );
            })}
          </div>
        )}
        {form?.url && (
          <a
            href={form.url}
            target="_blank"
            rel="noopener noreferrer"
            className="block text-body text-accent hover:underline break-all"
          >
            {form.url}
          </a>
        )}
        {form ? (
          paged ? renderField(fields[current]) : fields.map(renderField)
        ) : (
          <input
            type="text"
            placeholder={t('approval.question.placeholder')}
            value={legacyAnswer}
            onChange={(e) => setLegacyAnswer(e.target.value)}
            onKeyDown={onEnter}
            className={inputCls}
          />
        )}
        {showPrimary && (
        <div className="flex items-center justify-end">
          {(onLast ? (
            <button type="button" onClick={sendForm} disabled={submitting || !complete} className={primaryCls}>
              {primaryLabel}
            </button>
          ) : (
            <button type="button" onClick={() => setPage(current + 1)} disabled={submitting} className={primaryCls}>
              {t('approval.question.next')}
            </button>
          ))}
        </div>
        )}
        {error && <p className="text-caption text-error mt-1">{error}</p>}
      </div>
    </div>
  );
}
