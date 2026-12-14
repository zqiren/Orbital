// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { ChevronRight, Clock, Play } from 'lucide-react';
import type { Trigger } from '../types';
import { useT } from '../i18n/useT';

export type TasksPane = 'queue' | 'automations';

interface TasksStatusLineProps {
  /** Queue items running now. */
  running: number;
  /** Queue items waiting their turn. */
  queued: number;
  triggers: Trigger[];
  /** Open the Tasks page on this pane. */
  onOpen: (pane: TasksPane) => void;
  /**
   * Where it sits (spec 137, the folder shell):
   * - `row` (default): one rounded row in the project column, between the
   *   state row and the sessions. No lines; it fills like a chosen row while
   *   the Tasks page is open (`selected`).
   * - `sheet`: the phone (2026-12-14). It had a full-width band under the
   *   header (the 1027-C line); queue and automations are not a first
   *   concept on a phone, so the chat has no line at all and the one way in is a
   *   navigation row at the top of the session sheet — "Tasks", the counts
   *   in secondary, a chevron. Nothing scheduled: just "Tasks" and the
   *   chevron (no teaching line). Not a tour anchor: the sheet is closed
   *   while the tour runs, so the tour's Tasks stop is skipped on a phone.
   */
  variant?: 'row' | 'sheet';
  /** The Tasks page is open (row variant): the line shows as the chosen row. */
  selected?: boolean;
  /** Show the `/automate` hint when nothing is scheduled. False on a
   *  keyless project (2026-11-09): `/automate` needs Orbital's own agent, so
   *  the empty state keeps only its title. */
  teach?: boolean;
}

/** Stand-in for the `/automate` chip inside the translated teaching line. */
const COMMAND_SLOT = '\u0001';

/**
 * The project's status line — spec 137: the ONLY way into the
 * Tasks page now that the tab bar is gone (the user rejected a Tasks row in
 * the session column and a header icon). It always renders:
 *
 * - something running or queued, or any automation: `▶ N running · M queued ·
 *   ⏱ K automations · J off · Tasks ›`. The off-count stays glanceable (a
 *   paused automation is a silent failure mode).
 * - nothing at all: a quiet teaching line pointing at `/automate` (decision 6),
 *   so the queue stays reachable and the tour has something to anchor on.
 *
 * Click → the Tasks page: the Queue pane when something is running or
 * queued, otherwise Automations. Without the queue half of this gate a
 * project with queued work and no automations had no way to reach its queue.
 */
export default function TasksStatusLine({
  running,
  queued,
  triggers,
  onOpen,
  variant = 'row',
  selected = false,
  teach = true,
}: TasksStatusLineProps) {
  const t = useT();
  const offCount = triggers.filter((tr) => !tr.enabled).length;
  const busy = running + queued > 0;
  const empty = !busy && triggers.length === 0;
  const pane: TasksPane = busy ? 'queue' : 'automations';
  const state = empty ? 'empty' : busy ? 'busy' : 'automations';

  const dot = (
    <span className="text-muted" aria-hidden="true">
      ·
    </span>
  );

  // The facts, in order, as translated text — rendered as spans below and
  // joined for the column row's `title` (the row truncates; the tooltip
  // carries everything).
  const facts: { key: string; text: string; icon?: 'play' | 'clock'; off?: string }[] = [];
  if (running > 0) facts.push({ key: 'running', text: t('statusLine.running', { n: running }), icon: 'play' });
  if (queued > 0) facts.push({ key: 'queued', text: t('statusLine.queued', { n: queued }) });
  if (triggers.length > 0) {
    facts.push({
      key: 'automations',
      text: t(triggers.length === 1 ? 'statusLine.automations.one' : 'statusLine.automations.other', {
        n: triggers.length,
      }),
      icon: 'clock',
      off: offCount > 0 ? t('trigger.summary.off', { n: offCount }) : undefined,
    });
  }

  // Only the LAST fact may shrink, so a line that does not fit ends in an
  // ellipsis (its "N off" part first) instead of being clipped mid-word —
  // zh "2 个已关闭" was cut to "2 个已" in the 260px column.
  const factNodes = facts.flatMap((f, i) => {
    const last = i === facts.length - 1;
    const node = (
      <span key={f.key} className={`flex items-center gap-1.5 ${last ? 'min-w-0' : 'shrink-0'}`}>
        {f.icon === 'play' && <Play size={11} aria-hidden="true" className="shrink-0 text-success" fill="currentColor" />}
        {f.icon === 'clock' && <Clock size={13} aria-hidden="true" className="shrink-0 text-muted" />}
        <span className={`${variant === 'sheet' ? 'text-secondary' : 'text-primary'} ${f.off ? 'shrink-0' : 'min-w-0 truncate'}`}>{f.text}</span>
        {f.off && <span className="min-w-0 truncate text-secondary">{f.off}</span>}
      </span>
    );
    return i === 0 ? [node] : [<span key={`dot-${i}`}>{dot}</span>, node];
  });

  // The teaching text splits around the `/automate` token so the token can be
  // styled as a key. The column (260px, 220 narrow) says it as a two-line
  // item — a title and a hint, like a session row — so nothing wraps or ends
  // in an ellipsis. (The phone's sheet row has no teaching text.)
  const [before, after = ''] = t('statusLine.teach.hint', {
    command: COMMAND_SLOT,
  }).split(COMMAND_SLOT);
  const keyToken = (extra: string) => (
    <kbd className={`mx-0.5 rounded border border-border px-1 text-secondary ${extra}`}>/automate</kbd>
  );

  if (variant === 'sheet') {
    // A navigation row, iOS-style: the label at the sheet's 16px inset, the
    // counts beside the chevron at the far right. 48px tall, full width; a
    // hairline under it sets it apart from the session list below.
    return (
      <button
        type="button"
        onClick={() => onOpen(pane)}
        data-testid="trigger-summary"
        data-state={state}
        className="flex w-full min-w-0 min-h-[48px] shrink-0 items-center gap-3 px-4 text-left whitespace-nowrap transition-colors duration-100 hover:bg-card-hover active:bg-card-hover focus:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-accent/50"
      >
        <span className="shrink-0 text-body font-medium text-primary">{t('projectDetail.tab.queue')}</span>
        <span
          className="ml-auto flex min-w-0 items-center justify-end gap-2 overflow-hidden text-caption text-secondary"
          data-testid="tasks-row-facts"
        >
          {factNodes}
        </span>
        <ChevronRight size={16} aria-hidden="true" className="-mr-1 shrink-0 text-muted" />
      </button>
    );
  }

  // The column row (default).
  // The facts: ONE line, then the chevron; anything that does not fit ends
  // in an ellipsis and the facts are the tooltip. Nothing scheduled: two
  // deliberate lines (title, then the /automate hint under it). A chip on
  // the chrome (design pass D, index.css .chrome-chip): a translucent white
  // fill and a .5px ring, so the automations read as their own group on
  // the tinted column without a line; while Tasks is open an accent ring
  // marks it chosen.
  const title = empty
    ? (teach ? `${t('statusLine.teach.title')} · ${before}/automate${after}` : t('statusLine.teach.title'))
    : facts.map((f) => (f.off ? `${f.text} ${f.off}` : f.text)).join(' · ');
  return (
    <button
      type="button"
      onClick={() => onOpen(pane)}
      aria-current={selected ? 'page' : undefined}
      title={title}
      data-testid="trigger-summary"
      data-tour="status-line"
      data-state={state}
      className={`mx-2 mt-1.5 mb-1 flex min-w-0 gap-2 chrome-chip px-2 py-[7px] text-left text-caption text-secondary whitespace-nowrap focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50 ${
        empty ? 'items-start' : 'items-center'
      } ${selected ? 'ring-1 ring-accent/45' : ''}`}
    >
      {empty ? (
        <>
          <Clock size={13} aria-hidden="true" className="mt-px shrink-0 text-muted" />
          <span className="flex min-w-0 flex-1 flex-col gap-0.5" data-testid="status-line-teach">
            <span className="flex items-center gap-2">
              <span className="min-w-0 flex-1 text-secondary" data-testid="status-line-teach-title">
                {t('statusLine.teach.title')}
              </span>
              <ChevronRight size={13} aria-hidden="true" className="shrink-0 text-muted" />
            </span>
            {teach && (
              <span className="text-micro text-secondary" data-testid="status-line-teach-hint">
                {before}
                {keyToken('font-sans text-micro leading-none')}
                {after}
              </span>
            )}
          </span>
        </>
      ) : (
        <>
          <span className="flex min-w-0 flex-1 items-center gap-2 overflow-hidden">{factNodes}</span>
          <ChevronRight size={13} aria-hidden="true" className="shrink-0 text-muted" />
        </>
      )}
    </button>
  );
}
