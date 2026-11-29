// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * 2026-11-29 "fold": the lead's reaction to one worker's report (the turn a
 * worker's report triggered, not the user). It is drawn in the dispatch
 * card's language, so a dispatch and the report that answers it rhyme: the
 * same hairline rail in the message column, a one-line header, marks at the
 * dispatch row's size.
 *
 * The words in it are the LEAD talking to the user about a worker's report,
 * so they always carry the lead's own mark (Orbital's, or the pinned worker's
 * holding the lead seat); the worker's mark only ever sits on the task it was
 * given. Open: header = worker mark + task (secondary) · time · unread dot;
 * the body sits in the header's text column with the lead's mark in the
 * gutter beside its first words (the mark column the header uses), its
 * messages rendered exactly as anywhere else (copy and every other action keep
 * working) but without their avatar and label line. Folded: one line, the
 * lead's mark and its first sentence at body strength, then "· worker mark +
 * task" in secondary text, which is what gets cut first and, on a phone,
 * dropped. No frame: the rail and the space around it set it apart. Which
 * state it is in is decided by `reportBoxState`.
 */
import { useContext, useEffect, useRef, type ReactNode } from 'react';
import { ChevronDown } from 'lucide-react';
import { AgentMarkWithDot } from './DispatchCard';
import { MAIN_AGENT_HANDLE } from '../utils/agentIcons';
import { ReportLeadContext, ReportLeadMarkContext } from './reportLeadContext';
import type { CardDot } from '../utils/dispatchCards';
import type { ReportBox as ReportBoxModel, ReportWorker } from '../utils/reportBoxes';
import { useT } from '../i18n/useT';

function dotOf(outcome: ReportWorker['outcome']): CardDot {
  if (outcome === 'error') return 'error';
  if (outcome === 'stopped') return 'stopped';
  if (outcome === 'question') return 'needs-you';
  return 'none';
}

interface ReportBoxProps {
  box: ReportBoxModel;
  open: boolean;
  unread: boolean;
  nameOf: (handle: string) => string;
  /** The lead's display name (its mark's accessible name). */
  leadName: string;
  onToggle: (id: string) => void;
  children?: ReactNode;
}

export default function ReportBox({ box, open, unread, nameOf, leadName, onToggle, children }: ReportBoxProps) {
  const t = useT();
  const task = box.workers.map((w) => w.label || nameOf(w.handle)).join(' · ');
  const from = box.workers.map((w) => nameOf(w.handle)).join(', ');
  const sentence = !open ? box.firstSentence : '';
  // A box the user opens is brought into view (one at the foot of the
  // conversation would otherwise open below the fold).
  const ref = useRef<HTMLElement>(null);
  const clicked = useRef(false);
  useEffect(() => {
    if (!open || !clicked.current) return;
    clicked.current = false;
    ref.current?.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' });
  }, [open]);
  const time = open ? formatTime(box.replyAt) : '';
  const leadMark = (
    <span data-testid="report-box-lead-mark" data-handle={box.lead} className="flex shrink-0">
      <AgentMarkWithDot
        handle={box.lead === 'management' ? MAIN_AGENT_HANDLE : box.lead}
        dot="none"
        name={leadName}
      />
    </span>
  );
  const workerMarks = (
    <span className="flex shrink-0 items-center gap-1">
      {box.workers.map((w) => (
        <AgentMarkWithDot key={w.handle} handle={w.handle} dot={dotOf(w.outcome)} name={nameOf(w.handle)} />
      ))}
    </span>
  );
  return (
    <section
      ref={ref}
      data-testid="report-box"
      data-box-id={box.id}
      data-open={open ? 'true' : 'false'}
      data-unread={unread ? 'true' : 'false'}
      aria-label={t('chat.report.from', { agent: from })}
      className="my-4 ml-9 flex min-w-0 gap-[10px]"
    >
      <div data-testid="report-box-rail" className="w-0.5 shrink-0 rounded-sm bg-border" aria-hidden />
      <div className="min-w-0 flex-1">
        <button
          type="button"
          data-testid="report-box-head"
          aria-expanded={open}
          onClick={() => { clicked.current = true; onToggle(box.id); }}
          title={sentence ? `${sentence} · ${task}` : task}
          className="-ml-1 flex w-full max-w-[640px] min-h-[30px] min-w-0 items-center gap-2 rounded-lg py-1 pl-1 pr-2 text-left transition-colors duration-150 cursor-pointer hover:bg-card-hover/55 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
        >
          {open || !sentence ? (
            <>
              {!open && leadMark}
              {workerMarks}
              <span data-testid="report-box-task" className="min-w-0 flex-1 truncate text-caption text-secondary">
                {task}
              </span>
            </>
          ) : (
            <>
              {leadMark}
              {/* One wrapping line clipped to its height: the lead's sentence
                  first; "· worker task" fills what is left and, once less than
                  its minimum is left, wraps onto the hidden second line. So the
                  task is cut first, then gone; the sentence truncates last. */}
              <span className="flex h-[22px] min-w-0 flex-1 flex-wrap items-center gap-x-2 overflow-hidden">
                <span data-testid="report-box-sentence" className="max-w-full truncate text-body text-primary">
                  {sentence}
                </span>
                <span className="flex h-[22px] min-w-[7.5rem] flex-[1_1_0] items-center gap-2">
                  <span aria-hidden className="shrink-0 text-caption text-muted">·</span>
                  {workerMarks}
                  <span data-testid="report-box-task" className="min-w-0 flex-1 truncate text-caption text-secondary">
                    {task}
                  </span>
                </span>
              </span>
            </>
          )}
          {time && (
            <span data-testid="report-box-time" className="shrink-0 font-mono text-micro text-secondary tabular-nums">
              {time}
            </span>
          )}
          {unread && (
            <span
              data-testid="report-box-unread"
              title={t('chat.report.unread')}
              className="h-1.5 w-1.5 shrink-0 rounded-full bg-accent"
            />
          )}
          <ChevronDown
            size={13}
            aria-hidden
            className={`ml-auto shrink-0 text-muted transition-transform duration-150 ${open ? 'rotate-180' : ''}`}
          />
        </button>
        {open && (
          <ReportLeadContext.Provider value={box.lead}>
            <ReportLeadMarkContext.Provider value={leadMark}>
              {/* The body sits in the header's text column; its left gutter is
                  the mark column, where the lead's mark stands beside its first
                  words (the caller wraps them in ReportLeadAnchor). */}
              <div data-testid="report-box-body" className="flex min-w-0 flex-col gap-4 pb-1 pl-7 pt-2">
                {children}
              </div>
            </ReportLeadMarkContext.Provider>
          </ReportLeadContext.Provider>
        )}
      </div>
    </section>
  );
}

/** Puts the lead's mark in an open item's mark column beside `children`
 *  (the lead's first words in the item), level with their first line. */
export function ReportLeadAnchor({ children }: { children: ReactNode }) {
  const mark = useContext(ReportLeadMarkContext);
  return (
    <div className="relative min-w-0" data-testid="report-box-lead-anchor">
      <span className="absolute -left-7 top-0">{mark}</span>
      {children}
    </div>
  );
}

/** 24-hour HH:MM; empty when there is no parseable time. */
function formatTime(timestamp: string | null): string {
  if (!timestamp) return '';
  const d = new Date(timestamp);
  if (Number.isNaN(d.getTime())) return '';
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}
