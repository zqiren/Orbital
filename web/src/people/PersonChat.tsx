// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 226 — people in a conversation: the card of a request sent from this
 * chat (live from the store), and the exchange between the two agents. The
 * two sides keep the transcript's shape (left, a mark, a label, the text):
 * mine under my agent's mark, theirs under the person's. The right side stays
 * what it is everywhere else: words I typed.
 */

import { useState } from 'react';
import { ChevronRight, Paperclip } from '../components/icons';
import { useT } from '../i18n/useT';
import CopyButton from '../components/CopyButton';
import MarkdownContent from '../components/MarkdownContent';
import MessageAvatar from '../components/MessageAvatar';
import { callResult, quoted, refused, wentOut, type MessageKind, type PersonCall, type PersonRow } from './chat';
import { stateWord } from './model';
import type { ParsedAttachment } from '../lib/attachment-parsing';
import { DueLine, DueText, PersonMark, RequestLight } from './marks';
import { Points } from './RequestHeader';
import { usePeople, useRequestMessages } from './store';
import type { PersonRequest, RequestPoint } from './types';
import type { StringKey } from '../i18n/strings';
import './people.css';

const KIND_KEY: Partial<Record<MessageKind, StringKey>> = {
  answer: 'people.kind.answer', outcome: 'people.kind.outcome', stuck: 'people.kind.stuck', result: 'people.kind.result',
};

function clock(ts: string): string {
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return '';
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

function Bubble({ side, mark, label, kind = 'message', timestamp, title, text, files = [], points = [], due, name, notes }: {
  side: 'me' | 'them';
  mark: React.ReactNode;
  label: string;
  kind?: MessageKind;
  timestamp: string;
  title?: string;
  text: string;
  files?: Array<{ name: string; onOpen?: () => void }>;
  points?: RequestPoint[];
  due?: string | null;
  name: string;
  notes?: string;
}) {
  const t = useT();
  const kindKey = KIND_KEY[kind];
  const time = clock(timestamp);
  return (
    <div className="group relative flex gap-[10px]" data-testid="person-message" data-side={side} data-kind={kind} title={timestamp}>
      {mark}
      <div className="min-w-0 flex-1">
        <div className="pp-label font-mono text-micro">
          <span className="l">{label}</span>
          {time && <span className="shrink-0">· {time}</span>}
          <CopyButton text={text} ariaLabel={t('chat.message.copyAria')} className="pp-copy" />
        </div>
        <div className={`pp-bub is-${side}`}>
          {kindKey && <div className="pp-kind">{t(kindKey)}</div>}
          {title && <div className="pp-title">{title}</div>}
          {text && <MarkdownContent content={text} />}
          {due && <DueLine due={due} />}
          {points.length > 0 && <Points points={points} name={name} />}
          {files.length > 0 && (
            <div className="pp-files">
              {files.map((f, i) => {
                const inner = <><Paperclip size={12} aria-hidden="true" /><span className="f">{f.name}</span></>;
                return f.onOpen
                  ? <button key={`${i}-${f.name}`} type="button" title={f.name} onClick={f.onOpen}>{inner}</button>
                  : <span key={`${i}-${f.name}`} title={f.name}>{inner}</span>;
              })}
            </div>
          )}
        </div>
        {notes && <Notes text={notes} />}
      </div>
    </div>
  );
}

const named = (files: string[]) => files.map((name) => ({ name }));

function Notes({ text }: { text: string }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" className="pp-fold is-notes" aria-expanded={open} data-testid="person-notes-toggle" onClick={() => setOpen((v) => !v)}>
        <span>{t('people.msg.notes')}</span>
        <ChevronRight size={12} aria-hidden="true" />
      </button>
      {open && <div className="pp-notes" data-testid="person-notes">{text}</div>}
    </>
  );
}

/** A user row that is the exchange: their agent's words, or the seed. */
export function PersonRowMessage({ row, content, timestamp, agentName, onOpenPath }: {
  row: PersonRow; content: string; timestamp: string; agentName: string; onOpenPath?: (path: string) => void;
}) {
  const t = useT();
  if (row.row === 'pressed') {
    return (
      <div className="pp-event text-caption text-secondary" data-testid="person-pressed">{t(row.button === 'start' ? 'people.msg.started' : 'people.act.go')}</div>
    );
  }
  if (row.row === 'seed') {
    return (
      <Bubble
        side="me"
        mark={<MessageAvatar variant="agent" />}
        label={t('people.msg.to', { agent: agentName, name: row.name })}
        timestamp={timestamp}
        title={row.title}
        text={row.message}
        files={named(row.files)}
        name={row.name}
        notes={row.notes}
      />
    );
  }
  const said = quoted(content);
  return (
    <Bubble
      side="them"
      mark={<PersonMark name={row.name} size={26} />}
      label={row.name}
      kind={row.kind}
      timestamp={timestamp}
      text={said.text}
      points={said.points}
      due={said.due}
      files={said.files.map((f: ParsedAttachment) => ({
        name: f.path.split('/').pop() || f.path,
        onOpen: onOpenPath && (() => onOpenPath(f.path)),
      }))}
      name={row.name}
    />
  );
}

/** One `send_to_person` call: the card of the request it opened, or my
 *  agent's words inside a request. A refused or still running call draws
 *  nothing here (its step in the capsule says it). A worker's new request has
 *  a row of its own in the chat (`person_request`), which is its card. */
export function PersonCallItem({ call, result, timestamp, agent, agentName, sessionRequest, onOpenSession }: {
  call: PersonCall;
  result: string | null;
  timestamp: string;
  /** The worker that called; undefined = Orbital. */
  agent?: string;
  agentName: string;
  sessionRequest?: PersonRequest;
  onOpenSession?: (sessionId: string, projectId: string) => void;
}) {
  const t = useT();
  const { requests } = usePeople();
  const done = callResult(result);
  const id = done?.requestId ?? call.request;
  const request = requests.find((r) => r.id === id) ?? (done ? undefined : sessionRequest);
  const unsure = !done && !refused(result) && !!agent && !call.to;
  const messages = useRequestMessages(request, unsure);
  if (call.to) {
    if (agent || !done) return null;
    return (
      <PersonRequestCard
        requestId={done.requestId}
        name={call.to}
        title={call.title || call.message.split('\n')[0]}
        onOpenSession={onOpenSession}
      />
    );
  }
  if (!done && !(unsure && wentOut(call, messages, request?.state))) return null;
  const name = (request ?? sessionRequest)?.contact_name ?? '';
  return (
    <Bubble
      side="me"
      mark={<MessageAvatar variant="agent" agentHandle={agent} />}
      label={name ? t('people.msg.to', { agent: agentName, name }) : agentName}
      kind={call.kind}
      timestamp={timestamp}
      text={call.message}
      files={named(call.files)}
      points={call.points}
      due={call.due}
      name={name}
    />
  );
}

/** A request sent from this chat, live from the store. */
export function PersonRequestCard({ requestId, name: givenName, title: givenTitle, onOpenSession }: {
  requestId: string; name: string; title: string; onOpenSession?: (sessionId: string, projectId: string) => void;
}) {
  const t = useT();
  const { requests } = usePeople();
  const request = requests.find((r) => r.id === requestId);
  const name = request?.contact_name ?? givenName;
  const title = request?.title || givenTitle;
  const { session_id: sid, project_id: pid } = request ?? {};
  const open = onOpenSession && sid && pid ? () => onOpenSession(sid, pid) : undefined;
  return (
    <div className="ml-9 mt-2">
      <button type="button" className="pp-card" data-testid="request-card" data-state={request?.state} disabled={!open} onClick={open}>
        <PersonMark name={name} size={28} />
        <span className="m">
          <span className="ti" title={title}>{title}</span>
          <span className="me">
            <span className="n">{name}</span>
            {request && <span className="st"><RequestLight request={request} /><span>{stateWord(request, t)}</span></span>}
            {request && <DueText request={request} />}
          </span>
        </span>
        {open && <span className="go"><ChevronRight size={14} aria-hidden="true" /></span>}
      </button>
    </div>
  );
}
