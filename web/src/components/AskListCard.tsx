// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useRef } from 'react';
import type { SessionAsk } from '../hooks/useSessionAsks';
import { EMPTY_DRAFT, draftWords, type AskDraft } from '../hooks/useAskDrafts';
import { changeOptionPrefill, isChangeOption } from '../utils/changeOptionPrefill';
import { useT } from '../i18n/useT';
import { AskHead } from './AskCard';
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

/** Several open asks at once: the composer's card lists them all, each with
 *  its own options and its own words, and the composer's one Send delivers
 *  the filled ones together. A tap selects, a second tap clears. Enter goes
 *  to the next ask without an answer, and sends once none is left. The list
 *  scrolls inside itself, so Send never leaves the screen. */
export default function AskListCard({
  asks, drafts, onDraft, onDone, onNotNeeded, onSend, workspace, onOpenPath,
}: AskListCardProps) {
  const t = useT();
  const fields = useRef(new Map<string, HTMLTextAreaElement>());

  const focusField = (id: string, caret?: number) => {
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
      className="-mx-1 flex max-h-[min(50dvh,30rem)] flex-col divide-y divide-border overflow-y-auto overscroll-contain px-1"
      data-testid="ask-list"
    >
      {asks.map((ask, i) => {
        const draft = drafts[ask.id] ?? EMPTY_DRAFT;
        const options = ask.options ?? [];
        return (
          <section
            key={ask.id}
            className="flex flex-col gap-2.5 px-1 py-3 first:pt-1 last:pb-1"
            data-testid="ask-list-item"
            data-ask={ask.id}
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
    </div>
  );
}
