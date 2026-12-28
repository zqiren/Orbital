// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 225 §5.2.2 — one to-do, as one raised card (design A): the Workbench
 * Float card's anatomy (TaskCard / `.wb-card`), not the component — a ring in
 * the dot column, the text (up to two lines), a meta line only when the to-do
 * has a session (13px logo · session name · its state mark), the age on the
 * right. No drop button.
 *
 *  - Click anywhere but the ring, the arrow and the answer: open the session.
 *    A to-do with no session does nothing on click.
 *  - An ask an agent waits on, or one with choices, is answered here: its
 *    choices (a tap selects, a second tap clears) and one line for words.
 *    Nothing goes out from the card: the page's one Send delivers every
 *    filled answer together, and Enter in a field presses it.
 *  - The ring ticks it (the page writes `done by:user`). In the Done fold the
 *    ring is filled and a click unticks it.
 *  - A to-do with no session shows, on hover, an arrow in place of the age:
 *    it hands the to-do to an agent as a new session.
 *  - A session waiting on a permission or a question has no ring: the "?"
 *    sits in the ring's column, and it leaves the list when the session
 *    stops needing the user.
 */

import type { KeyboardEvent, ReactNode } from 'react';
import { ArrowRight, Check, ICON_STROKE_STRONG } from '../icons';
import { useT } from '../../i18n/useT';
import { formatRelativeTime } from '../../utils/relativeTime';
import { getAgentIcon, MAIN_AGENT_HANDLE } from '../../utils/agentIcons';
import { NeedMark } from '../SessionStatusGlyph';
import { EMPTY_DRAFT, type AskDraft } from '../../hooks/useAskDrafts';
import { answerable, type TodoItem } from './todoModel';

export interface TodoCardProps {
  item: TodoItem;
  /** In the Done fold: a filled ring that unticks, muted text. */
  done?: boolean;
  /** Just added here: a brief highlight. */
  fresh?: boolean;
  /** Ticked here: fading out. */
  leaving?: boolean;
  /** The hand-off for this to-do is on its way. */
  starting?: boolean;
  agentName: (slug: string) => string;
  onOpen: (item: TodoItem) => void;
  onTick: (item: TodoItem) => void;
  onUntick: (item: TodoItem) => void;
  onHandOff: (item: TodoItem) => void;
  /** The answer being filled here; with `onDraft`, the card shows its field. */
  draft?: AskDraft;
  onDraft?: (item: TodoItem, draft: AskDraft) => void;
  /** Enter in the field: send every filled answer. */
  onSend?: () => void;
}

/** `code` spans in the text (asks are written in markdown). */
function inline(text: string): ReactNode[] {
  return text.split('`').map((part, i) => (i % 2 === 1 ? <code key={i}>{part}</code> : part));
}

/** Days between a YYYY-MM-DD date and today, in local time. */
function daysAgo(day: string, now: Date = new Date()): number | null {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(day);
  if (!m) return null;
  const then = new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  return Math.max(0, Math.round((today.getTime() - then.getTime()) / 86_400_000));
}

export function todoAge(item: Pick<TodoItem, 'time' | 'dateOnly'>, t: ReturnType<typeof useT>): string {
  if (!item.time) return '';
  if (!item.dateOnly) return formatRelativeTime(item.time, t);
  const n = daysAgo(item.time);
  if (n === null) return '';
  return n === 0 ? t('todo.age.today') : t('sessionItem.relTime.days', { n });
}

export default function TodoCard({
  item, done = false, fresh = false, leaving = false, starting = false,
  agentName, onOpen, onTick, onUntick, onHandOff, draft = EMPTY_DRAFT, onDraft, onSend,
}: TodoCardProps) {
  const t = useT();
  const hasSession = !!item.sessionId;
  const slug = item.agent ?? MAIN_AGENT_HANDLE;
  const icon = getAgentIcon(slug);
  const agentLabel = slug === MAIN_AGENT_HANDLE ? 'Orbital' : agentName(slug);
  const ringless = item.kind === 'session';
  const answering = !done && !leaving && !!onDraft && answerable(item);
  const cls = [
    'td-card',
    hasSession ? 'has-session' : '',
    done ? 'is-done' : '',
    answering ? 'has-answer' : '',
    fresh ? 'is-fresh' : '',
    leaving ? 'is-leaving is-ticked' : '',
  ].filter(Boolean).join(' ');

  function open() {
    if (hasSession) onOpen(item);
  }

  function onKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    if (e.target !== e.currentTarget) return;
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      open();
    }
  }

  const mark = ringless ? (
    <span className="td-mark need" role="img" aria-label={t('sidebar.session.state.need')}>
      <NeedMark size={13} />
    </span>
  ) : (
    <span className="td-mark">
      <button
        type="button"
        className={`td-check${done ? ' is-on' : ''}`}
        aria-label={done ? t('todo.markUndone') : t('todo.markDone')}
        title={done ? t('todo.markUndone') : t('todo.markDone')}
        data-testid="todo-check"
        disabled={leaving}
        onClick={(e) => {
          e.stopPropagation();
          if (done) onUntick(item);
          else onTick(item);
        }}
      >
        <span className="td-box"><Check strokeWidth={ICON_STROKE_STRONG} size={10} aria-hidden="true" /></span>
      </button>
    </span>
  );

  const stateMark = !ringless && !done && item.state === 'need' ? (
    <span className="td-state need" role="img" aria-label={t('sidebar.session.state.need')}><NeedMark size={13} /></span>
  ) : !done && item.state === 'run' ? (
    <span className="td-state" role="img" aria-label={t('sidebar.session.state.running')}><span className="session-spin" /></span>
  ) : null;

  return (
    <div
      className={cls}
      data-testid="todo-card"
      data-key={item.key}
      tabIndex={hasSession ? 0 : -1}
      role={hasSession ? 'link' : undefined}
      onClick={open}
      onKeyDown={onKeyDown}
    >
      {mark}
      <div className="td-main">
        <div className="td-title">{inline(item.text)}</div>
        {hasSession && (
          <div className="td-sess" data-testid="todo-card-session">
            <span className={`td-lg${slug === MAIN_AGENT_HANDLE ? ' is-orb' : ''}`} title={agentLabel}>
              {icon.src ? <img src={icon.src} alt={agentLabel} /> : null}
            </span>
            <span className="td-sname" title={item.sessionName ?? undefined}>
              {item.sessionName || t('workbench.card.untitled')}
            </span>
            {stateMark}
          </div>
        )}
        {answering && (
          // Nothing in here opens the session.
          <div className="td-answer" data-testid="todo-answer" onClick={(e) => e.stopPropagation()}>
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
                      onClick={() => onDraft?.(item, { ...draft, picked: on ? null : option })}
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
                onChange={(e) => onDraft?.(item, { ...draft, text: e.target.value })}
                onKeyDown={(e) => {
                  // Enter that commits an IME candidate is not a send.
                  if (e.nativeEvent.isComposing || e.keyCode === 229) return;
                  if (e.key !== 'Enter' || e.shiftKey) return;
                  e.preventDefault();
                  onSend?.();
                }}
              />
            </div>
          </div>
        )}
      </div>
      <span className="td-side">
        <span className="td-time">{todoAge(item, t)}</span>
        {!hasSession && !done && item.kind === 'ask' && (
          <button
            type="button"
            className="td-start"
            aria-label={t('todo.handOff')}
            title={t('todo.handOff')}
            data-testid="todo-handoff"
            disabled={starting}
            onClick={(e) => {
              e.stopPropagation();
              onHandOff(item);
            }}
          >
            <ArrowRight size={14} aria-hidden="true" />
          </button>
        )}
      </span>
    </div>
  );
}
