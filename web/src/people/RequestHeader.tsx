// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 226 — the slim header of a request session: the person, the state,
 * the due date, the buttons that apply now, and the outcome under them. The
 * outcome is open while the request waits on me (it is what I decide on) and
 * folds to its label otherwise.
 */

import { useState } from 'react';
import { ChevronRight, X } from '../components/icons';
import type { Project } from '../types';
import { useT } from '../i18n/useT';
import MarkdownContent from '../components/MarkdownContent';
import { stateWord, waitsOnMe } from './model';
import { decideRequest } from './store';
import { DueText, PersonMark, RequestLight } from './marks';
import RequestButtons from './RequestButtons';
import type { PersonRequest } from './types';
import './people.css';

export default function RequestHeader({ request, projects }: { request: PersonRequest; projects: readonly Project[] }) {
  const t = useT();
  const need = waitsOnMe(request);
  // My own open/close holds until the state changes.
  const [choice, setChoice] = useState<{ state: string; open: boolean } | null>(null);
  const open = choice?.state === request.state ? choice.open : need;
  const body = !!request.outcome_md || request.points.length > 0;
  return (
    <div className="pp-head" data-testid="request-header" data-state={request.state}>
      <div className="pp-headrow">
        <PersonMark name={request.contact_name} size={18} />
        <span className="who" title={request.contact_name}>{request.contact_name}</span>
        <span className="st"><RequestLight request={request} /><span>{stateWord(request, t)}</span></span>
        <DueText request={request} />
        {body && (
          <button type="button" className="pp-fold" aria-expanded={open} data-testid="request-outcome-toggle" onClick={() => setChoice({ state: request.state, open: !open })}>
            <span>{t(request.points.length > 0 ? 'people.kind.stuck' : 'people.kind.outcome')}</span>
            <ChevronRight size={12} aria-hidden="true" />
          </button>
        )}
        <span className="pp-ends">
          <RequestButtons request={request} projects={projects} />
          {request.actions.includes('close') && <Close request={request} />}
        </span>
      </div>
      {body && open && (
        <div className="pp-outcome" data-testid="request-outcome">
          {request.outcome_md && <MarkdownContent content={request.outcome_md} />}
          {request.points.length > 0 && <Points points={request.points} name={request.contact_name} />}
        </div>
      )}
    </div>
  );
}

/** Ends the request on both sides; it cannot be opened again, so it asks. */
function Close({ request }: { request: PersonRequest }) {
  const t = useT();
  const [asking, setAsking] = useState(false);
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  async function close() {
    setBusy(true);
    const refused = await decideRequest(request.id, 'close');
    setBusy(false);
    setAsking(false);
    setFailed(refused !== null);
  }
  if (!asking) {
    return (
      <>
        {failed && <span className="pp-err" role="status">{t('people.act.failed')}</span>}
        <button type="button" className="pp-ic" aria-label={t('people.act.close')} title={t('people.act.close')} data-testid="request-close" onClick={() => { setFailed(false); setAsking(true); }}>
          <X size={14} aria-hidden="true" />
        </button>
      </>
    );
  }
  return (
    <span className="pp-acts" data-testid="request-close-ask">
      <button type="button" className="pp-btn" disabled={busy} onClick={() => setAsking(false)}>{t('people.contact.cancel')}</button>
      <button type="button" className="pp-btn is-danger" disabled={busy} autoFocus data-testid="request-close-yes" onClick={() => void close()}>{t('people.act.close')}</button>
    </span>
  );
}

/** The points only a person can settle, each with who must settle it. */
export function Points({ points, name }: { points: PersonRequest['points']; name: string }) {
  const t = useT();
  return (
    <ul className="pp-points" data-testid="request-points">
      {points.map((p, i) => (
        <li key={i} data-who={p.who}>
          <span className="w" title={p.who === 'me' ? undefined : name}>{p.who === 'me' ? t('people.point.me') : name}</span>
          <span className="x">{p.text}</span>
        </li>
      ))}
    </ul>
  );
}
