// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * One quiet card for newer versions of the agents the user works with (spec
 * 232): the offer, the run, its end. It floats at the bottom right of the
 * window (the owner's choice, 2026-12-28), mounted once, by App. Closed during
 * a run, it leaves `AgentUpdateCount` in the sidebar's connection line, which
 * brings it back. State: `useAgentUpdates`.
 */
import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { AlertCircle, ArrowRight, Check, ChevronDown, X } from './icons';
import { runProgress, type AgentUpdateRow, type AgentUpdates } from '../hooks/useAgentUpdates';
import { getAgentIcon } from '../utils/agentIcons';
import { useT } from '../i18n/useT';
import './agent-update.css';

/** A finished run leaves by itself after this long. */
const DONE_LEAVES_MS = 4000;
const LEAVING_MS = 320;

type T = ReturnType<typeof useT>;

function title({ view, rows }: AgentUpdates, t: T): string {
  const n = (state: AgentUpdateRow['state']) => rows.filter((r) => r.state === state).length;
  switch (view) {
    case 'updating':
      return t('agentUpdate.updating', runProgress(rows));
    case 'failed':
      return t(n('failed') === 1 ? 'agentUpdate.failed.one' : 'agentUpdate.failed.other', { n: n('failed') });
    case 'done':
      return t(n('done') === 1 ? 'agentUpdate.done.one' : 'agentUpdate.done.other', { n: n('done') });
    default: {
      const k = view === 'waiting' ? n('waiting') : n('idle');
      return t(k === 1 ? 'agentUpdate.offer.one' : 'agentUpdate.offer.other', { n: k });
    }
  }
}

function ManualRow({ row }: { row: AgentUpdateRow }) {
  const t = useT();
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) return;
    const timer = setTimeout(() => setCopied(false), 1200);
    return () => clearTimeout(timer);
  }, [copied]);
  return (
    <div className="auc-row" data-testid={`agent-update-row-${row.slug}`} data-state="manual">
      <span className="auc-mark"><img className="auc-logo" src={getAgentIcon(row.slug).src} alt={row.name} /></span>
      <span className="auc-cmd">{row.command}</span>
      <button
        type="button" className="auc-link auc-copy" data-testid={`agent-update-copy-${row.slug}`}
        onClick={() => {
          navigator.clipboard?.writeText(row.command ?? '').then(() => setCopied(true), () => {});
        }}
      >
        {t(copied ? 'agentUpdate.copied' : 'agentUpdate.copy')}
      </button>
    </div>
  );
}

function Row({ row, errorOpen, onError }: {
  row: AgentUpdateRow; errorOpen: boolean; onError: () => void;
}) {
  const t = useT();
  return (
    <div className="auc-row" data-testid={`agent-update-row-${row.slug}`} data-state={row.state}>
      {row.state === 'failed' ? (
        <button
          type="button" className="auc-mark auc-bad" onClick={onError} aria-expanded={errorOpen}
          aria-label={t('agentUpdate.showError')} data-tip={t('agentUpdate.showError')} data-tip-side="top"
          data-testid={`agent-update-error-${row.slug}`}
        >
          <AlertCircle size={14} aria-hidden="true" />
        </button>
      ) : (
        <span className={`auc-mark${row.state === 'done' ? ' auc-ok' : ''}`}>
          {row.state === 'running' ? <i className="session-spin" />
            : row.state === 'done' ? <Check size={14} aria-hidden="true" />
              : <img className="auc-logo" src={getAgentIcon(row.slug).src} alt="" />}
        </span>
      )}
      <span className="auc-name truncate">{row.name}</span>
      {row.state === 'waiting' ? <span className="auc-wait">{t('agentUpdate.wait')}</span> : (
        <>
          <span className="auc-ver truncate" title={row.from ?? undefined}>{row.from}</span>
          <ArrowRight size={12} className="auc-arrow" aria-hidden="true" />
          <span className="auc-ver auc-to truncate" title={row.to}>{row.to}</span>
        </>
      )}
    </div>
  );
}

function errorText(row: AgentUpdateRow, t: T): string {
  const words = row.reason === 'could_not_stop'
    ? t('agentUpdate.couldNotStop', { name: row.name }) : row.error ?? '';
  return row.command ? `${words}\n\n${row.command}` : words;
}

/** `corner`: the open chat's place for it, on top of its composer (ChatView).
 *  A page without one has it at its own bottom right. */
export default function AgentUpdateCard({ updates, corner }: {
  updates: AgentUpdates; corner: HTMLElement | null;
}) {
  const card = <Card updates={updates} />;
  return corner ? createPortal(card, corner) : card;
}

function Card({ updates }: { updates: AgentUpdates }) {
  const t = useT();
  const { view, rows, open, close } = updates;
  const [errorOf, setErrorOf] = useState<string | null>(null);
  const [leaving, setLeaving] = useState(false);
  const card = useRef<HTMLElement>(null);

  const done = view === 'done';
  useEffect(() => {
    if (!done) return;
    const leave = setTimeout(() => setLeaving(true), DONE_LEAVES_MS);
    const gone = setTimeout(close, DONE_LEAVES_MS + LEAVING_MS);
    return () => {
      clearTimeout(leave);
      clearTimeout(gone);
      setLeaving(false);
    };
    // `close` is new on every read; the four seconds run from the end of the run.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [done]);

  useEffect(() => {
    if (errorOf === null) return;
    const away = (e: Event) => {
      if (e instanceof KeyboardEvent ? e.key === 'Escape' : !card.current?.contains(e.target as Node)) {
        setErrorOf(null);
      }
    };
    document.addEventListener('mousedown', away);
    document.addEventListener('keydown', away);
    return () => {
      document.removeEventListener('mousedown', away);
      document.removeEventListener('keydown', away);
    };
  }, [errorOf]);

  if (view === null || updates.hidden) return null;

  const failed = rows.find((r) => r.slug === errorOf && r.state === 'failed');
  const manual = rows.filter((r) => r.kind === 'manual');
  const auto = rows.filter((r) => r.kind === 'auto');
  const listed = open && !done;
  const heading = title(updates, t);
  const listLabel = t(open ? 'agentUpdate.hide' : 'agentUpdate.show');

  return (
    <section
      ref={card} data-testid="agent-update-card" data-view={view}
      className={`auc${leaving ? ' is-leaving' : ''}`}
    >
      {failed && listed && (
        <div className="auc-pop" role="status" data-testid="agent-update-error">{errorText(failed, t)}</div>
      )}
      <div className="auc-head">
        {done ? (
          <span className="auc-title" role="status"><span className="truncate">{heading}</span></span>
        ) : (
          <button
            type="button" className="auc-title" onClick={() => { setErrorOf(null); updates.toggle(); }}
            aria-expanded={open} aria-label={`${heading}, ${listLabel}`} data-testid="agent-update-title"
          >
            <span className="truncate">{heading}</span>
            <ChevronDown size={12} className="auc-chevron" aria-hidden="true" />
          </button>
        )}
        {view === 'offer' && auto.length > 0 && (
          <button type="button" className="auc-link" onClick={updates.start} data-testid="agent-update-start">
            {t('agentUpdate.update')}
          </button>
        )}
        {view === 'failed' && (
          <button
            type="button" className="auc-link" data-testid="agent-update-retry"
            onClick={() => { setErrorOf(null); updates.start(); }}
          >
            {t('agentUpdate.retry')}
          </button>
        )}
        {view === 'waiting' && !open && <span className="auc-wait">{t('agentUpdate.wait')}</span>}
        {view === 'updating' && !open && <span className="auc-mark"><i className="session-spin" /></span>}
        {done && <span className="auc-mark auc-ok"><Check size={14} aria-hidden="true" /></span>}
        <button
          type="button" className="auc-x" onClick={close} aria-label={t('agentUpdate.close')}
          data-testid="agent-update-close"
        >
          <X size={12} aria-hidden="true" />
        </button>
      </div>
      {listed && (
        <div className="auc-rows">
          {auto.map((row) => (
            <Row
              key={row.slug} row={row} errorOpen={errorOf === row.slug}
              onError={() => setErrorOf(errorOf === row.slug ? null : row.slug)}
            />
          ))}
          {manual.length > 0 && <div className="auc-group type-label">{t('agentUpdate.manual')}</div>}
          {manual.map((row) => <ManualRow key={row.slug} row={row} />)}
        </div>
      )}
    </section>
  );
}

/** The run of a closed card, in words in the sidebar's footer line: "Updating
 *  agents 1/2", or "1 agent update waiting" (the agents that wait, not the
 *  run's total). A click brings the card back. `tip`: it shares the line with
 *  a warning or the app's update pill and may be cut short, so the words are
 *  its tip too. */
export function AgentUpdateCount({ updates, tip }: { updates: AgentUpdates; tip?: boolean }) {
  const t = useT();
  const { view, rows, hidden, reopen } = updates;
  if (!hidden || (view !== 'updating' && view !== 'waiting')) return null;
  const waiting = rows.filter((r) => r.state === 'waiting').length;
  const said = view === 'updating' ? t('agentUpdate.count.updating', runProgress(rows))
    : t(waiting === 1 ? 'agentUpdate.count.waiting.one' : 'agentUpdate.count.waiting.other', { n: waiting });
  return (
    <button
      type="button" className="auc-count" onClick={reopen} data-testid="agent-update-count"
      aria-label={said} data-tip={tip ? said : undefined} data-tip-side="top"
    >
      <span className="truncate">{said}</span>
    </button>
  );
}
