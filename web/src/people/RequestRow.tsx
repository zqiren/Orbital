// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 226 — one request as one raised row (the To-do card's anatomy,
 * todo.css): its light, the title, who · when, the buttons that apply. A
 * click opens its session. The To-do page names the person; the person's own
 * page names the state and the direction instead.
 */

import type { KeyboardEvent } from 'react';
import { ArrowDownLeft, ArrowUpRight } from '../components/icons';
import type { Project } from '../types';
import { useT } from '../i18n/useT';
import { buttonsFor, stateWord } from './model';
import { DueText, PersonMark, RequestLight } from './marks';
import RequestButtons from './RequestButtons';
import type { PersonRequest } from './types';
import '../components/todo/todo.css';

export default function RequestRow({ request, projects, show, onOpen }: {
  request: PersonRequest;
  projects: readonly Project[];
  show: 'person' | 'state';
  onOpen: (projectId: string, sessionId: string) => void;
}) {
  const t = useT();
  const { project_id: projectId, session_id: sessionId } = request;
  const open = projectId && sessionId ? () => onOpen(projectId, sessionId) : undefined;
  const Arrow = request.direction === 'out' ? ArrowUpRight : ArrowDownLeft;
  const way = t(request.direction === 'out' ? 'people.requests.out' : 'people.requests.in');
  return (
    <div
      className={`td-card pp-req${open ? ' has-session' : ''}`}
      data-testid="request-row"
      data-id={request.id}
      data-state={request.state}
      role={open ? 'link' : undefined}
      tabIndex={open ? 0 : -1}
      onClick={open}
      onKeyDown={(e: KeyboardEvent<HTMLDivElement>) => {
        if (!open || e.target !== e.currentTarget || (e.key !== 'Enter' && e.key !== ' ')) return;
        e.preventDefault();
        open();
      }}
    >
      <span className="td-mark"><RequestLight request={request} /></span>
      <div className="td-main">
        <div className="td-title">{request.title}</div>
        <div className="td-sess pp-meta">
          {show === 'person' ? (
            <>
              <PersonMark name={request.contact_name} size={14} />
              <span className="td-sname" title={request.contact_name}>{request.contact_name}</span>
            </>
          ) : (
            <>
              <span className="pp-way" role="img" aria-label={way} title={way}><Arrow size={13} aria-hidden="true" /></span>
              <span className="td-sname">{stateWord(request, t)}</span>
            </>
          )}
          <DueText request={request} />
        </div>
      </div>
      {/* Points of mine are answered in the session: a lone Decline here would
          read as the only answer. */}
      {buttonsFor(request)[0] !== 'decline' && <RequestButtons request={request} projects={projects} />}
    </div>
  );
}
