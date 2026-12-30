// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useRef, useState } from 'react';
import type { SessionAsk } from '../hooks/useSessionAsks';
import { EMPTY_DRAFT, draftWords, type AskDraft } from '../hooks/useAskDrafts';
import { changeOptionPrefill, isChangeOption } from '../utils/changeOptionPrefill';
import { useT } from '../i18n/useT';
import { AskHead } from './AskCard';
import { ChevronLeft, ChevronRight } from './icons';
import MarkdownContent from './MarkdownContent';

interface AskListCardProps {
  asks: readonly SessionAsk[];
  drafts: Readonly<Record<string, AskDraft>>;
  onDraft: (askId: string, draft: AskDraft) => void;
  onDone: (askId: string) => void;
  onNotNeeded: (askId: string) => void;
  /** Enter in the last empty-handed field: every ask has an answer. */
  onSend: () => void;
  workspace?: string;
  onOpenPath?: (path: string) => void;
}

const FIELD = 'col-start-1 row-start-1 w-full min-w-0 px-3 py-1.5 max-md:py-2.5 text-body max-md:text-base leading-relaxed whitespace-pre-wrap break-words';

/** Several open asks at once: the composer's card shows them one at a time,
 *  in the form a worker's question takes, each with its own options and its
 *  own words, and the composer's one Send delivers the filled ones together.
 *  A tap on an option selects it and goes to the next ask; a second tap
 *  clears it. Previous and Next move without answering: an ask left blank
 *  stays open. Enter goes to the next ask without an answer, and sends once
 *  none is left. Every ask stays mounted (the others hidden), so the words
 *  typed in one are still there on the way back. The card scrolls inside
 *  itself, so Send never leaves the screen. */
export default function AskListCard({
  asks, drafts, onDraft, onDone, onNotNeeded, onSend, workspace, onOpenPath,
}: AskListCardProps) {
  const t = useT();
  const fields = useRef(new Map<string, HTMLTextAreaElement>());
  // The ask on show, by id: the list changes under it (an answer sent, an
  // ask closed elsewhere); when that ask is gone, the first one shows.
  const [at, setAt] = useState<string | null>(null);
  const found = asks.findIndex((a) => a.id === at);
  const index = found >= 0 ? found : 0;
  const go = (to: number) => setAt(asks[Math.min(Math.max(to, 0), asks.length - 1)]?.id ?? null);

  const focusField = (id: string, caret?: number) => {
    setAt(id);
    requestAnimationFrame(() => {
      const el = fields.current.get(id);
      if (!el) return;
      el.focus();
      if (caret !== undefined) el.setSelectionRange(caret, caret);
    });
  };

  const onEnter = (from: number) => {
    // From here on, then around: the next ask still without an answer.
    const next = [...asks.slice(from + 1), ...asks.slice(0, from + 1)]
      .find((a) => !draftWords(drafts[a.id]));
    if (next) focusField(next.id);
    else onSend();
  };

  return (
    <div
      className="-mx-1 flex max-h-[min(50dvh,30rem)] flex-col overflow-y-auto overscroll-contain px-1"
      data-testid="ask-list"
      // A caret that lands in another ask's field (the composer hands its
      // words and caret over when a second ask arrives) shows that ask.
      onFocus={(e) => {
        const id = (e.target as HTMLElement).closest<HTMLElement>('[data-ask]')?.dataset.ask;
        if (id && id !== asks[index]?.id) setAt(id);
      }}
    >
      {asks.map((ask, i) => {
        const draft = drafts[ask.id] ?? EMPTY_DRAFT;
        const options = ask.options ?? [];
        return (
          <section
            key={ask.id}
            className={i === index ? 'flex flex-col gap-2.5 px-1 pt-1 pb-2' : 'hidden'}
            data-testid="ask-list-item"
            data-ask={ask.id}
            data-current={i === index ? 'true' : undefined}
          >
            <AskHead ask={ask} onDone={onDone} onNotNeeded={onNotNeeded} />
            {ask.detail && (
              <div className="pl-3.5 pr-1 -mt-1 break-words [&_.markdown-content]:!text-primary/75 [&_.markdown-content_strong]:!text-primary">
                <MarkdownContent content={ask.detail} workspace={workspace} onOpenPath={onOpenPath} />
              </div>
            )}
            {options.length > 0 && (
              <div className="flex flex-wrap gap-1.5 pl-3.5" role="group" aria-label={ask.text}>
                {options.map((option) => {
                  const on = draft.picked === option;
                  return (
                    <button
                      key={option}
                      type="button"
                      aria-pressed={on}
                      data-testid="ask-list-option"
                      onClick={() => {
                        // The goals card's "needs changes" asks for the words.
                        if (isChangeOption(option, ask.change_option)) {
                          const prefill = changeOptionPrefill(option);
                          const text = draft.text.startsWith(prefill) ? draft.text : prefill + draft.text;
                          onDraft(ask.id, { picked: null, text });
                          focusField(ask.id, text.length);
                          return;
                        }
                        onDraft(ask.id, { ...draft, picked: on ? null : option });
                        // Picked: on to the next ask, as a question form does.
                        if (!on && i < asks.length - 1) go(i + 1);
                      }}
                      className={`max-w-full break-words rounded-[16px] border px-3 py-1 max-md:min-h-[44px] text-left text-body transition-colors duration-150 ${on
                        ? 'border-primary bg-primary text-card'
                        : 'border-border text-primary hover:bg-card-hover hover:border-secondary/40'}`}
                    >
                      {option}
                    </button>
                  );
                })}
              </div>
            )}
            {/* The field grows with its words: the hidden copy sets the height. */}
            <div className="ml-3.5 grid">
              <div aria-hidden="true" className={`${FIELD} invisible border border-transparent`}>{`${draft.text}\u200b`}</div>
              <textarea
                ref={(el) => {
                  if (el) fields.current.set(ask.id, el);
                  else fields.current.delete(ask.id);
                }}
                rows={1}
                value={draft.text}
                aria-label={ask.text}
                placeholder={t(options.length > 0 ? 'chat.ask.placeholderOptions' : 'chat.ask.placeholder')}
                data-testid="ask-list-field"
                onChange={(e) => onDraft(ask.id, { ...draft, text: e.target.value })}
                onKeyDown={(e) => {
                  // Enter that commits an IME candidate is not a send.
                  if (e.nativeEvent.isComposing || e.keyCode === 229) return;
                  if (e.key !== 'Enter' || e.shiftKey) return;
                  e.preventDefault();
                  onEnter(i);
                }}
                className={`${FIELD} resize-none overflow-hidden rounded-lg border border-border bg-sidebar text-primary focus:border-accent focus:outline-none`}
              />
            </div>
          </section>
        );
      })}
      {/* Where you are, with the way back and on beside the number. */}
      <div className="flex items-center gap-0.5 pl-2.5 pr-1 pb-1 text-secondary">
        <button
          type="button"
          className="grid h-6 w-6 max-md:h-11 max-md:w-9 place-items-center rounded-md hover:bg-card-hover hover:text-primary disabled:opacity-35 disabled:hover:bg-transparent disabled:hover:text-secondary"
          data-testid="ask-list-back"
          aria-label={t('artifacts.prev')}
          title={t('artifacts.prev')}
          disabled={index === 0}
          onClick={() => go(index - 1)}
        >
          <ChevronLeft size={14} aria-hidden="true" />
        </button>
        <span className="px-0.5 text-caption tabular-nums" data-testid="ask-list-count">
          {index + 1} / {asks.length}
        </span>
        <button
          type="button"
          className="grid h-6 w-6 max-md:h-11 max-md:w-9 place-items-center rounded-md hover:bg-card-hover hover:text-primary disabled:opacity-35 disabled:hover:bg-transparent disabled:hover:text-secondary"
          data-testid="ask-list-next"
          aria-label={t('artifacts.next')}
          title={t('artifacts.next')}
          disabled={index >= asks.length - 1}
          onClick={() => go(index + 1)}
        >
          <ChevronRight size={14} aria-hidden="true" />
        </button>
      </div>
    </div>
  );
}
