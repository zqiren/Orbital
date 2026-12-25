// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/** Spec 226 — a new request to a person waits here for my word: a letter, who
 *  it is for and exactly what leaves. My notes for my own agent are not on it. */

import { useState } from 'react';
import { Paperclip } from '../components/icons';
import { useAgent } from '../hooks/useAgent';
import { useT } from '../i18n/useT';
import type { PersonCall } from './chat';
import { DueLine, PersonMark } from './marks';
import './people.css';

export default function SendConfirm({ call, toolCallId, projectId, sessionId, resolution, onResolved }: {
  call: PersonCall;
  toolCallId: string;
  projectId: string;
  sessionId?: string;
  resolution: 'approved' | 'denied' | null;
  onResolved: (resolution: 'approved' | 'denied') => void;
}) {
  const t = useT();
  const { approveToolCall, denyToolCall } = useAgent();
  const [note, setNote] = useState('');
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);

  // Sent: the request's own card follows in the chat and says the rest.
  if (resolution === 'approved') return null;
  if (resolution) return <div className="pp-unsent" data-testid="send-off">{t('people.confirm.off')}</div>;

  const change = note.trim();
  const answer = async (press: () => Promise<unknown>, as: 'approved' | 'denied') => {
    setBusy(true);
    setFailed(false);
    try {
      await press();
      onResolved(as);
    } catch {
      setBusy(false);
      setFailed(true);
    }
  };
  const send = () => answer(() => approveToolCall(projectId, toolCallId, undefined, undefined, sessionId), 'approved');
  const cancel = () => answer(() => denyToolCall(projectId, toolCallId, t('approval.deniedByUser'), sessionId), 'denied');
  // Not sent as it is: my words go back to the agent, which asks again.
  const revise = () => answer(() => denyToolCall(projectId, toolCallId, change, sessionId, undefined, change), 'denied');

  return (
    <div className="pp-send" data-testid="send-confirm">
      <div className="hd">
        <PersonMark name={call.to ?? ''} size={26} />
        <span className="who"><span className="to">{t('people.confirm.to')}</span> <span className="nm" title={call.to ?? ''}>{call.to}</span></span>
        {call.due && <DueLine due={call.due} className="pp-due" />}
      </div>
      {call.title && <div className="ti">{call.title}</div>}
      {/* All of it, always: nothing leaves that I have not been shown. */}
      <div className="words" data-testid="send-message">
        {call.message.trim().split(/\n{2,}/).map((p, i) => <p key={i}>{p}</p>)}
      </div>
      {call.files.length > 0 && (
        <div className="files">
          {call.files.map((f, i) => <span key={`${i}-${f}`} title={f}><Paperclip size={12} aria-hidden="true" /><span className="f">{f}</span></span>)}
        </div>
      )}
      <div className="ft">
        <input
          className="note" data-testid="send-note" value={note} disabled={busy}
          placeholder={t('people.confirm.change')} aria-label={t('people.confirm.change')}
          onChange={(e) => setNote(e.target.value)}
        />
        <span className="acts">
          <button type="button" className="pp-btn" disabled={busy} onClick={cancel}>{t('people.confirm.cancel')}</button>
          <button type="button" className="pp-btn is-main" disabled={busy} onClick={change ? revise : send}>
            {t(change ? 'people.confirm.revise' : 'people.confirm.send')}
          </button>
        </span>
      </div>
      {failed && <p className="pp-err" role="status">{t('approval.submitError')}</p>}
    </div>
  );
}
