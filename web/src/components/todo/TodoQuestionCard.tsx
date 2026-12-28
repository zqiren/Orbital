// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The To-do page's question card: the asks agents wait on (and asks with
 * choices), one at a time, in the form a worker's question takes. Each step
 * names the conversation that asked (a click opens it), then the question,
 * its context, its choices and one line for words.
 *
 *  - A tap on a choice selects it and goes to the next question; a second
 *    tap clears it. Enter in the field goes to the next question without an
 *    answer, and sends only once none is left.
 *  - Back and Next move without answering: a question left blank stays open.
 *  - Nothing goes out until Send, which delivers every answer together (the
 *    page sends each to the conversation that asked).
 */

import { useState } from 'react';
import type { ReactNode } from 'react';
import { useT } from '../../i18n/useT';
import { getAgentIcon, MAIN_AGENT_HANDLE } from '../../utils/agentIcons';
import { EMPTY_DRAFT, draftWords, type AskDraft } from '../../hooks/useAskDrafts';
import MarkdownContent from '../MarkdownContent';
import { ChevronLeft, ChevronRight } from '../icons';
import type { TodoItem } from './todoModel';

export interface TodoQuestionCardProps {
  /** The questions, in the page's order. */
  items: readonly TodoItem[];
  drafts: Readonly<Record<string, AskDraft>>;
  onDraft: (item: TodoItem, draft: AskDraft) => void;
  onSend: () => void;
  sending: boolean;
  agentName: (slug: string) => string;
  onOpen: (item: TodoItem) => void;
}

/** `code` spans in the text (asks are written in markdown). */
function inline(text: string): ReactNode[] {
  return text.split('`').map((part, i) => (i % 2 === 1 ? <code key={i}>{part}</code> : part));
}

export default function TodoQuestionCard({
  items, drafts, onDraft, onSend, sending, agentName, onOpen,
}: TodoQuestionCardProps) {
  const t = useT();
  // The question on show, by key: the list changes under it (an answer sent,
  // an ask closed elsewhere) and the step stays on its question; when that
  // question is gone, the first one shows.
  const [at, setAt] = useState<string | null>(null);
  const found = items.findIndex((i) => i.key === at);
  const index = found >= 0 ? found : 0;
  const item = items[index];
  if (!item) return null;

  const draft = drafts[item.key] ?? EMPTY_DRAFT;
  const last = index === items.length - 1;
  const filled = items.filter((i) => draftWords(drafts[i.key])).length;
  const slug = item.agent ?? MAIN_AGENT_HANDLE;
  const icon = getAgentIcon(slug);
  const agentLabel = slug === MAIN_AGENT_HANDLE ? 'Orbital' : agentName(slug);
  const go = (to: number) => setAt(items[Math.min(Math.max(to, 0), items.length - 1)].key);

  return (
    <section className="td-q" data-testid="todo-question" data-key={item.key}>
      {item.sessionId && (
        <button type="button" className="td-qfrom" data-testid="todo-question-session" onClick={() => onOpen(item)}>
          <span className={`td-lg${slug === MAIN_AGENT_HANDLE ? ' is-orb' : ''}`} title={agentLabel}>
            {icon.src ? <img src={icon.src} alt={agentLabel} /> : null}
          </span>
          <span className="td-sname">{item.sessionName || t('workbench.card.untitled')}</span>
        </button>
      )}
      <div className="td-qtext">{inline(item.text)}</div>
      {item.detail && (
        <div className="td-qdetail [&_.markdown-content]:!text-primary/75 [&_.markdown-content_strong]:!text-primary">
          <MarkdownContent content={item.detail} />
        </div>
      )}
      {item.options.length > 0 && (
        <div className="td-opts" role="group" aria-label={item.text}>
          {item.options.map((option) => {
            const on = draft.picked === option;
            return (
              <button
                key={option}
                type="button"
                className={`td-opt${on ? ' is-on' : ''}`}
                aria-pressed={on}
                data-testid="todo-option"
                onClick={() => {
                  onDraft(item, { ...draft, picked: on ? null : option });
                  if (!on && !last) go(index + 1);
                }}
              >
                {option}
              </button>
            );
          })}
        </div>
      )}
      {/* The field grows with its words: the hidden copy sets the height. */}
      <div className="td-field">
        <div aria-hidden="true" className="td-fieldin is-copy">{`${draft.text}\u200b`}</div>
        <textarea
          rows={1}
          className="td-fieldin"
          value={draft.text}
          aria-label={item.text}
          placeholder={t(item.options.length > 0 ? 'chat.ask.placeholderOptions' : 'chat.ask.placeholder')}
          data-testid="todo-field"
          onChange={(e) => onDraft(item, { ...draft, text: e.target.value })}
          onKeyDown={(e) => {
            // Enter that commits an IME candidate is neither next nor send.
            if (e.nativeEvent.isComposing || e.keyCode === 229) return;
            if (e.key !== 'Enter' || e.shiftKey) return;
            e.preventDefault();
            // From here on, then around: the next question still without an
            // answer. Only when none is left does Enter send.
            const blank = [...items.slice(index + 1), ...items.slice(0, index + 1)]
              .find((i) => !draftWords(i.key === item.key ? draft : drafts[i.key]));
            if (blank) setAt(blank.key);
            else onSend();
          }}
        />
      </div>
      <div className="td-qfoot">
        {/* Where you are, with the way back and on beside the number. */}
        <span className="td-qstep">
          {items.length > 1 && (
            <button
              type="button"
              className="td-qnav"
              data-testid="todo-question-back"
              aria-label={t('artifacts.prev')}
              title={t('artifacts.prev')}
              disabled={index === 0}
              onClick={() => go(index - 1)}
            >
              <ChevronLeft size={14} aria-hidden="true" />
            </button>
          )}
          <span className="td-qcount" data-testid="todo-question-count">
            {items.length > 1 ? `${index + 1} / ${items.length}` : ''}
          </span>
          {items.length > 1 && (
            <button
              type="button"
              className="td-qnav"
              data-testid="todo-question-next"
              aria-label={t('artifacts.next')}
              title={t('artifacts.next')}
              disabled={last}
              onClick={() => go(index + 1)}
            >
              <ChevronRight size={14} aria-hidden="true" />
            </button>
          )}
        </span>
        {filled > 0 && (
          <button type="button" className="td-send" data-testid="todo-send" disabled={sending} onClick={onSend}>
            {filled === 1 ? t('todo.send.one') : t('todo.send.other', { n: filled })}
          </button>
        )}
      </div>
    </section>
  );
}
