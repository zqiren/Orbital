// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { ChevronRight, Clock, Play } from './icons';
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
}

/**
 * The Tasks row at the top of the phone's session sheet: the one way into a
 * project's queue and automations there. "Tasks", the counts in secondary, a
 * chevron; nothing scheduled: just "Tasks" and the chevron. The off-count
 * stays glanceable (a paused automation is a silent failure mode).
 *
 * Click → the Tasks page: the Queue pane when something is running or
 * queued, otherwise Automations. The desktop has the same two on the
 * project's page (ProjectDetail) and in the sidebar's project menu.
 */
export default function TasksStatusLine({
  running,
  queued,
  triggers,
  onOpen,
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
        <span className={`text-secondary ${f.off ? 'shrink-0' : 'min-w-0 truncate'}`}>{f.text}</span>
        {f.off && <span className="min-w-0 truncate text-secondary">{f.off}</span>}
      </span>
    );
    return i === 0 ? [node] : [<span key={`dot-${i}`}>{dot}</span>, node];
  });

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
