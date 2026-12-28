// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * AgentNotesCard — the notes other agents keep about this project on this
 * computer: above the composer of the project page, and on a phone (which has
 * no project page) on the empty chat, in place of the imported-notes card. The
 * button is the only thing that merges them into the project's memory; finding
 * them starts no agent. While a merge runs, a quiet line in place of the card
 * counts what is being done: the project's own old notes, which are sorted
 * first, then the merge. A merge that stopped is a card again, and after a
 * merge it asks once which of the notes are the user's rules. It also names the files a merge left out for holding a
 * password or key, and keeps the way to sort a large project's old notes after
 * the user said "not now" to that question. When the user's own rules have
 * grown long it offers to clean them up, on a click, and says what moved. Each
 * of the three offers says at its button what is kept (spec 231).
 *
 * A project whose memory is not in topic files yet, or with no such notes,
 * shows `fallback`. Nothing renders while the first answer loads.
 */

import { useCallback, useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { api } from '../config';
import { useT } from '../i18n/useT';
import { useLocale } from '../i18n/LocaleContext';
import { mergeProgress, parseAgentNotes, type AgentNotes } from '../utils/agentNotes';
import HintBubble from './HintBubble';
import HintSign from './HintSign';
import { Loader2, X } from './icons';

const POLL_MS = 4000;             // only while a merge, the sorting or a clean-up is not finished and the card is on screen

interface AgentNotesCardProps {
  projectId: string;
  agents?: ReadonlyArray<{ slug: string; name: string }>;
  /** The agent this chat is pinned to; null is Orbital. */
  pinned: string | null;
  className?: string;
  fallback?: ReactNode;
}

const CARD = 'w-full rounded-[var(--r-card)] border border-border bg-card px-3.5 py-3 text-left text-body text-primary shadow-[0_1px_2px_rgb(0_0_0/0.04)]';
const LINE = 'flex items-center gap-3 max-md:flex-col max-md:items-start';
const BUTTON = 'shrink-0 px-3 py-1 max-md:py-1.5 rounded-full border border-border text-body text-primary hover:bg-card-hover hover:border-secondary/40 transition-colors duration-150 disabled:opacity-50';

/** The button of an offer, with what is kept: a bubble above it on hover and
 *  keyboard focus, and on a phone, which has no hover, a caption under it. The
 *  caption is in the page at every width so that the button is always described
 *  by it. */
function OfferButton({ label, keep, disabled, onClick }: { label: string; keep: string; disabled: boolean; onClick: () => void }) {
  const [open, setOpen] = useState(false);
  const close = useCallback(() => setOpen(false), []);
  const keepId = useId();
  const closeTimer = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(closeTimer.current), []);
  const show = () => { window.clearTimeout(closeTimer.current); setOpen(true); };
  const closeSoon = () => { closeTimer.current = window.setTimeout(close, 200); };  // time to reach the bubble
  return (
    <span className="relative inline-flex shrink-0 max-md:flex-col max-md:items-start max-md:gap-1.5">
      <button type="button" className={BUTTON} disabled={disabled} aria-describedby={keepId}
        onPointerEnter={(e) => { if (e.pointerType !== 'touch') show(); }}
        onPointerLeave={(e) => { if (e.pointerType !== 'touch') closeSoon(); }}
        onFocus={(e) => { if (e.currentTarget.matches(':focus-visible')) show(); }}
        onBlur={close}
        // The click disables the button, and a disabled button reports no leave.
        onClick={() => { close(); onClick(); }}>
        {label}
      </button>
      {open && (
        <HintBubble onClose={close} className="bottom-full right-0 mb-1.5 max-md:hidden"
          onPointerEnter={show} onPointerLeave={closeSoon}>
          {keep}
        </HintBubble>
      )}
      <span id={keepId} data-testid="keep-caption" className="text-caption text-secondary md:hidden">{keep}</span>
    </span>
  );
}

export default function AgentNotesCard({ projectId, agents, pinned, className = '', fallback = null }: AgentNotesCardProps) {
  const t = useT();
  const { locale } = useLocale();
  const at = `${projectId}|${pinned ?? ''}`;
  const base = `/api/v2/projects/${encodeURIComponent(projectId)}/agent-notes`;
  const [state, setState] = useState<{ at: string; notes: AgentNotes | null } | null>(null);
  const [ticked, setTicked] = useState<ReadonlySet<string>>(new Set());
  const [busy, setBusy] = useState(false);
  const notes = state?.at === at ? state.notes : undefined;

  const load = useCallback(
    () => api<unknown>(`${base}?agent=${encodeURIComponent(pinned ?? '')}`).then(parseAgentNotes),
    [base, pinned],
  );

  useEffect(() => {
    let cancelled = false;
    load()
      .then((next) => { if (!cancelled) setState({ at, notes: next }); })
      .catch(() => { if (!cancelled) setState({ at, notes: null }); });
    return () => { cancelled = true; };
  }, [at, load]);

  const progress = notes ? mergeProgress(notes) : null;
  const running = progress !== null || !!notes?.sorting || notes?.ownRules?.state === 'cleaning';
  useEffect(() => {
    if (!running) return;
    let cancelled = false;
    const timer = window.setInterval(() => {
      load()
        .then((next) => { if (!cancelled && next) setState({ at, notes: next }); })
        .catch(() => { /* the next look tries again */ });
    }, POLL_MS);
    return () => { cancelled = true; window.clearInterval(timer); };
  }, [running, at, load]);

  async function send(path: string, body: object, after: (raw: unknown) => void) {
    setBusy(true);
    try {
      after(await api<unknown>(`${base}/${path}`, { method: 'POST', body: JSON.stringify(body) }));
    } catch {
      /* the card stays as it was; the next click tries again */
    } finally {
      setBusy(false);
    }
  }

  if (notes === undefined) return null;
  if (!notes?.active || (notes.folders.length === 0 && notes.rules.length === 0
    && notes.leftOut.length === 0 && notes.unsorted === 0 && !notes.sorting && !notes.ownRules)) {
    return <>{fallback}</>;
  }

  const refresh = (raw: unknown) => setState({ at, notes: parseAgentNotes(raw) });
  const payer = notes.runsOn === '' || notes.runsOn === null
    ? t('agentNotes.payer.key')
    : t('agentNotes.payer.plan', { agent: agents?.find((a) => a.slug === notes.runsOn)?.name ?? notes.runsOn });
  const main = mergeCard(notes);
  const names = notes.leftOut.join(locale === 'zh' ? '、' : ', ');
  const seen = () => void send('left-out-seen', { agent: pinned ?? '' }, refresh);
  const unsorted = notes.unsorted > 0 && notes.runsOn !== null;
  const own = ownRulesCard(notes);
  const working = progress !== null && !progress.stopped;
  if (!main && !working && notes.leftOut.length === 0 && !notes.sorting && !unsorted && !own) return null;
  return (
    <div className={`flex w-full flex-col gap-2 ${className}`}>
      {working && (
        <div className="flex items-center gap-2 px-3.5 text-left text-caption tabular-nums text-secondary" data-testid="agent-notes-merging">
          <Loader2 size={12} aria-hidden="true" className="shrink-0 animate-spin motion-reduce:animate-none" />
          <span className="min-w-0">
            {notes.sortLeft > 0
              ? t(`agentNotes.sortFirst.${notes.sortLeft === 1 ? 'one' : 'other'}`, { n: notes.sortLeft })
              : t('agentNotes.merging', { done: progress.done, n: progress.total })}
          </span>
        </div>
      )}
      {(main || notes.leftOut.length > 0) && (
        <div className={`${CARD} flex flex-col gap-2.5`} data-testid="agent-notes">
          {main}
          {notes.leftOut.length > 0 && (
            <div className={LINE} data-testid="agent-notes-left-out">
              <span className="min-w-0 flex-1 break-words">
                {t(`agentNotes.leftOut.${notes.leftOut.length === 1 ? 'one' : 'other'}`, { n: notes.leftOut.length, names })}
              </span>
              <button type="button" className={BUTTON} disabled={busy} onClick={seen}>{t('agentNotes.leftOut.seen')}</button>
            </div>
          )}
        </div>
      )}
      {notes.sorting && !working && <div className={CARD} data-testid="agent-notes-sorting">{t('agentNotes.sorting')}</div>}
      {unsorted && (
        <div className={`${CARD} ${LINE}`} data-testid="agent-notes-unsorted">
          <span className="min-w-0 flex-1">
            {t('agentNotes.sort.waiting', { tokens: notes.unsorted.toLocaleString('en-US') })}{' '}
            <HintSign label={t('agentNotes.sort.hintAria')} keepInside>{t('agentNotes.sort.hint', { payer })}</HintSign>
          </span>
          <OfferButton label={t('agentNotes.sort')} keep={t('agentNotes.sort.keep')} disabled={busy}
            onClick={() => void send('sort', { agent: pinned ?? '' }, refresh)} />
        </div>
      )}
      {own}
    </div>
  );

  function ownRulesCard(notes: AgentNotes): ReactNode {
    const own = notes.ownRules;
    if (!own) return null;
    const post = (path: string) => () => void send(path, { agent: pinned ?? '' }, refresh);
    if (own.state === 'cleaning') {
      return <div className={CARD} data-testid="agent-notes-cleaning">{t('agentNotes.clean.running')}</div>;
    }
    if (own.state === 'done') {
      const count = (n: number) => (n === 1 ? 'one' : 'other');
      const said = own.moved.map((m) => t(`agentNotes.clean.moved.${count(m.count)}`, { n: m.count, topic: m.topic }));
      if (own.repeats > 0) said.push(t(`agentNotes.clean.repeats.${count(own.repeats)}`, { n: own.repeats }));
      return (
        <div className={`${CARD} ${LINE}`} data-testid="agent-notes-cleaned">
          <span className="min-w-0 flex-1 break-words">
            {said.join(locale === 'zh' ? '' : ' ') || t('agentNotes.clean.nothing')}
          </span>
          <button type="button" className={BUTTON} disabled={busy} onClick={post('clean-rules-seen')}>
            {t('agentNotes.leftOut.seen')}
          </button>
        </div>
      );
    }
    if (notes.runsOn === null) return null;
    return (
      <div className={`${CARD} flex items-center gap-1.5 max-md:items-start`} data-testid="agent-notes-long-rules">
        <div className={`${LINE} min-w-0 flex-1`}>
          <span className="min-w-0 flex-1">
            {own.state === 'failed' ? t('agentNotes.clean.failed')
              : t('agentNotes.clean.waiting', { tokens: own.tokens.toLocaleString('en-US') })}{' '}
            <HintSign label={t('agentNotes.clean.hintAria')} keepInside>{t('agentNotes.clean.hint', { payer })}</HintSign>
          </span>
          {own.state === 'failed' ? (
            <button type="button" className={BUTTON} disabled={busy} onClick={post('clean-rules')}>{t('agentNotes.retry')}</button>
          ) : (
            <OfferButton label={t('agentNotes.clean')} keep={t('agentNotes.clean.keep')} disabled={busy} onClick={post('clean-rules')} />
          )}
        </div>
        <button type="button" disabled={busy} aria-label={t('agentNotes.clean.dismiss')} onClick={post('clean-rules-seen')}
          className="-mr-1.5 inline-flex shrink-0 items-center justify-center rounded-lg p-1.5 max-md:-mt-1 max-md:p-2 text-muted transition-colors duration-150 hover:text-primary disabled:opacity-50">
          <X aria-hidden="true" size={16} />
        </button>
      </div>
    );
  }

  function mergeCard(notes: AgentNotes): ReactNode {
    if (progress) {
      if (!progress.stopped) return null;      // the quiet line
      return (
        <div className={LINE} data-testid="agent-notes-stopped">
          <span className="min-w-0 flex-1">{t('agentNotes.stopped', { done: progress.done, n: progress.total })}</span>
          {notes.runsOn !== null && (
            <button type="button" className={BUTTON} disabled={busy}
              onClick={() => void send('merge', { agent: pinned ?? '' }, refresh)}>
              {t('agentNotes.retry')}
            </button>
          )}
        </div>
      );
    }

    if (notes.rules.length > 0) {
      const answer = (ids: string[]) =>
        void send('rules', { ids }, () => setState({ at, notes: { ...notes, rules: [] } }));
      return (
        <div className="flex flex-col gap-2.5" data-testid="agent-notes-rules">
          <p>{t('agentNotes.rules')}</p>
          <ul className="flex max-h-[40vh] flex-col gap-2 overflow-y-auto">
            {notes.rules.map((rule) => (
              <li key={rule.id}>
                <label className="flex cursor-pointer items-start gap-2.5">
                  <input
                    type="checkbox"
                    className="mt-1 shrink-0 accent-accent"
                    checked={ticked.has(rule.id)}
                    onChange={() => setTicked((was) => {
                      const next = new Set(was);
                      if (!next.delete(rule.id)) next.add(rule.id);
                      return next;
                    })}
                  />
                  <span className="min-w-0 break-words">{rule.text}</span>
                </label>
              </li>
            ))}
          </ul>
          <div className="flex flex-wrap gap-1.5">
            <button type="button" className={BUTTON} disabled={busy || ticked.size === 0}
              onClick={() => answer(notes.rules.filter((r) => ticked.has(r.id)).map((r) => r.id))}>
              {t('agentNotes.rules.save')}
            </button>
            <button type="button" className={BUTTON} disabled={busy} onClick={() => answer([])}>
              {t('agentNotes.rules.none')}
            </button>
          </div>
        </div>
      );
    }

    const found = notes.folders.filter((f) => f.state === 'found' && f.left > 0);
    if (found.length === 0 || notes.runsOn === null) return null;
    const n = found.reduce((sum, f) => sum + f.count, 0);
    const agentNames = [...new Set(found.map((f) => f.agent || 'memory/'))].join(locale === 'zh' ? '、' : ', ');
    const tokens = found.reduce((sum, f) => sum + f.tokens, 0).toLocaleString('en-US');
    return (
      <div className={LINE} data-testid="agent-notes-card">
        <span className="min-w-0 flex-1">
          {t(`agentNotes.found.${n === 1 ? 'one' : 'other'}`, { agents: agentNames, n })}{' '}
          <HintSign label={t('agentNotes.hintAria')} keepInside>{t('agentNotes.hint', { tokens, payer })}</HintSign>
        </span>
        <OfferButton label={t('agentNotes.merge')} keep={t('agentNotes.keep')} disabled={busy}
          onClick={() => void send('merge', { agent: pinned ?? '' }, refresh)} />
      </div>
    );
  }
}
