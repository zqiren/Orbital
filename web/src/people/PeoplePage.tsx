// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 226 — the People page, beside the Workbench, To-do and Artifacts: my
 * name, an invite, an invite someone gave me, and the people. A person opens
 * in place (`route.contactId`): the requests in both directions, then what
 * they may reach. The frame is the To-do page's (`.wb-page`, `.td-col`, the
 * raised cards, the quiet add line).
 */

import { useState } from 'react';
import type { Dispatch, KeyboardEvent, SetStateAction } from 'react';
import { Plus } from '../components/icons';
import type { Project } from '../types';
import type { Route } from '../route';
import { useT } from '../i18n/useT';
import HintSign from '../components/HintSign';
import { NeedMark } from '../components/SessionStatusGlyph';
import { REASON_KEYS } from '../phone/anywhere';
import { acceptContact, joinError, joinInvite, parseInvite, removeContact, type JoinError } from './api';
import { dropContact, putContact, refreshPeople, updateMe, usePeople } from './store';
import { isFinished, waitsOnMe } from './model';
import { PersonMark } from './marks';
import InviteCard from './InviteCard';
import PersonView from './PersonView';
import type { Contact, PersonRequest } from './types';
import '../components/workbench/workbench.css';
import '../components/todo/todo.css';
import './people.css';

export interface PeoplePageProps {
  setRoute: Dispatch<SetStateAction<Route>>;
  projects: Project[];
  contactId?: string;
  phone?: boolean;
}

export default function PeoplePage({ setRoute, projects, contactId, phone = false }: PeoplePageProps) {
  const { contacts, requests } = usePeople();
  const contact = contactId ? contacts.find((c) => c.id === contactId) : undefined;
  return (
    <div className={`wb-page td-page pp-page relative flex-1 min-h-0 flex ${phone ? 'wb-phone' : 'sheet'}`} data-testid="people-page">
      <div className="td-scroller flex-1 min-w-0 min-h-0 overflow-y-auto overflow-x-hidden" key={contact?.id ?? ''}>
        <div className="td-col">
          {contact ? (
            <PersonView
              key={contact.id}
              contact={contact}
              requests={requests.filter((r) => r.contact_id === contact.id)}
              projects={projects}
              onBack={() => setRoute({ name: 'people' })}
              onOpenSession={(projectId, sessionId) => setRoute({ name: 'project', projectId, sessionId })}
            />
          ) : (
            <PeopleList
              contacts={contacts}
              requests={requests}
              onOpen={(id) => setRoute({ name: 'people', contactId: id })}
            />
          )}
        </div>
      </div>
    </div>
  );
}

function PeopleList({ contacts, requests, onOpen }: {
  contacts: Contact[];
  requests: PersonRequest[];
  onOpen: (id: string) => void;
}) {
  const t = useT();
  const { me } = usePeople();
  const why = me?.reason ? REASON_KEYS[me.reason] : undefined;
  const [inviting, setInviting] = useState(false);
  // Who asked to connect first, then by name; who left, last.
  const rank = { incoming: 0, connected: 1, outgoing: 2, disconnected: 3 };
  const sorted = [...contacts].sort((a, b) => rank[a.state] - rank[b.state] || a.name.localeCompare(b.name));
  return (
    <>
      <div className="pp-me">
        {me && (
          <>
            <PersonMark name={me.name} size={28} />
            <div className="pp-who">
              <div className="pp-whotop">
                <MyName key={me.name} name={me.name} />
                {!me.reachable && (
                  <span className="pp-off" data-testid="people-offline">
                    <i aria-hidden="true" />
                    <span>{t('people.me.offline')}</span>
                    {why && (
                      <HintSign label={t('people.me.offline')} keepInside>
                        {me.reason?.endsWith('_unreachable') ? t('people.me.offlineHint', { reason: t(why) }) : t(why)}
                      </HintSign>
                    )}
                  </span>
                )}
              </div>
              <MyLine key={`does:${me.does ?? ''}`} does={me.does ?? ''} />
            </div>
          </>
        )}
        <button
          type="button"
          className="pp-btn is-main is-lead"
          aria-expanded={inviting}
          data-testid="people-invite"
          onClick={() => setInviting((v) => !v)}
        >
          {t('people.invite')}
        </button>
      </div>
      {inviting && <InviteCard />}
      <JoinLine />
      <div className={sorted.length > 0 ? 'pp-set' : undefined} data-testid="people-list">
        {sorted.map((c) => (
          <ContactRow
            key={c.id}
            contact={c}
            open={requests.filter((r) => r.contact_id === c.id && !isFinished(r)).length}
            need={requests.some((r) => r.contact_id === c.id && waitsOnMe(r))}
            onOpen={() => onOpen(c.id)}
          />
        ))}
      </div>
    </>
  );
}

/** My name as others see it: text that can be edited, as wide as it is. */
function MyName({ name }: { name: string }) {
  const t = useT();
  const [text, setText] = useState(name);
  async function save() {
    const next = text.trim();
    if (next === name) { setText(name); return; }
    if (!(await updateMe({ name: next }))) setText(name);
  }
  return (
    <span className="pp-fit" data-text={text}>
      <input
        className="nm"
        size={1}
        value={text}
        title={t('people.me')}
        aria-label={t('people.me')}
        spellCheck={false}
        data-testid="people-me"
        onChange={(e) => setText(e.target.value)}
        onBlur={() => void save()}
        onKeyDown={(e) => { if (e.key === 'Enter' && !e.nativeEvent.isComposing && e.keyCode !== 229) e.currentTarget.blur(); }}
      />
    </span>
  );
}

/** What I do, in my own words: one line under my name. */
function MyLine({ does }: { does: string }) {
  const t = useT();
  const [text, setText] = useState(does);
  async function save() {
    const next = text.trim();
    if (next === does) { setText(does); return; }
    if (!(await updateMe({ does: next }))) setText(does);
  }
  return (
    <input
      className="pp-does"
      value={text}
      maxLength={80}
      placeholder={t('people.me.does')}
      aria-label={t('people.me.does')}
      title={text || undefined}
      autoComplete="off"
      spellCheck={false}
      data-testid="people-does"
      onChange={(e) => setText(e.target.value)}
      onBlur={() => void save()}
      onKeyDown={(e) => { if (e.key === 'Enter' && !e.nativeEvent.isComposing && e.keyCode !== 229) e.currentTarget.blur(); }}
    />
  );
}

/** An invite from someone else: the To-do page's quiet add line. */
function JoinLine() {
  const t = useT();
  const [text, setText] = useState('');
  const [focused, setFocused] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<JoinError | null>(null);
  const typing = text.trim() !== '';

  async function join() {
    if (!typing || busy) return;
    const invite = parseInvite(text);
    if (!invite) { setError('invalid'); return; }
    setBusy(true);
    setError(null);
    try {
      putContact(await joinInvite(invite));
      setText('');
      void refreshPeople();
    } catch (e) {
      setError(joinError(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="pp-join">
      <div className={`td-add${focused ? ' is-focus' : ''}`}>
        <span className="td-mark" aria-hidden="true"><span className="td-plus"><Plus size={14} /></span></span>
        <input
          className="td-addin"
          value={text}
          placeholder={t('people.join.input')}
          aria-label={t('people.join.input')}
          aria-invalid={error !== null}
          autoComplete="off"
          spellCheck={false}
          disabled={busy}
          data-testid="people-join-input"
          onChange={(e) => { setText(e.target.value); setError(null); }}
          onFocus={() => setFocused(true)}
          onBlur={() => setFocused(false)}
          onKeyDown={(e: KeyboardEvent<HTMLInputElement>) => {
            // An IME composing a word uses Enter to commit it.
            if (e.key !== 'Enter' || e.nativeEvent.isComposing || e.keyCode === 229) return;
            e.preventDefault();
            void join();
          }}
        />
        {typing && (
          <button type="button" className="pp-btn is-main" disabled={busy} data-testid="people-join" onClick={() => void join()}>
            {t('people.join')}
          </button>
        )}
      </div>
      {error && <p className="pp-err" role="alert" data-testid="people-join-error">{t(`people.join.${error}`)}</p>}
    </div>
  );
}

function ContactRow({ contact, open, need, onOpen }: {
  contact: Contact; open: number; need: boolean; onOpen: () => void;
}) {
  const t = useT();
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  const incoming = contact.state === 'incoming';
  const gone = contact.state === 'disconnected';
  async function answer(yes: boolean) {
    setBusy(true);
    setFailed(false);
    try {
      if (yes) putContact(await acceptContact(contact.id));
      else { await removeContact(contact.id); dropContact(contact.id); }
    } catch {
      setFailed(true);
    }
    setBusy(false);
    void refreshPeople();
  }
  return (
    <div
      className="pp-person"
      data-testid="person-row"
      data-id={contact.id}
      data-state={contact.state}
      role="link"
      tabIndex={0}
      onClick={onOpen}
      onKeyDown={(e) => {
        if (e.target !== e.currentTarget || (e.key !== 'Enter' && e.key !== ' ')) return;
        e.preventDefault();
        onOpen();
      }}
    >
      <PersonMark name={contact.name} size={28} />
      <span className="pp-who">
        <span className="pp-name" title={contact.name}>{contact.name}</span>
        {contact.does && <span className="pp-does" title={contact.does} data-testid="person-does">{contact.does}</span>}
      </span>
      {contact.state === 'outgoing' && <span className="pp-note">{t('people.contact.outgoing')}</span>}
      {gone && <span className="pp-note">{t('people.contact.disconnected')}</span>}
      {gone ? (
        <span className="pp-acts" onClick={(e) => e.stopPropagation()}>
          {failed && <span className="pp-err" role="status">{t('people.act.failed')}</span>}
          <button type="button" className="pp-btn" disabled={busy} data-testid="person-drop" onClick={() => void answer(false)}>{t('people.contact.remove')}</button>
        </span>
      ) : incoming ? (
        <span className="pp-acts" onClick={(e) => e.stopPropagation()}>
          {failed && <span className="pp-err" role="status">{t('people.act.failed')}</span>}
          <button type="button" className="pp-btn" disabled={busy} data-testid="person-decline" onClick={() => void answer(false)}>{t('people.act.decline')}</button>
          <button type="button" className="pp-btn is-main" disabled={busy} data-testid="person-accept" onClick={() => void answer(true)}>{t('people.act.accept')}</button>
        </span>
      ) : open > 0 && (
        <span
          className="pp-count"
          aria-label={open === 1 ? t('people.contact.open.one') : t('people.contact.open.other', { n: open })}
          title={open === 1 ? t('people.contact.open.one') : t('people.contact.open.other', { n: open })}
        >
          {need && <span className="pp-light is-need" aria-hidden="true"><NeedMark size={13} /></span>}
          {open}
        </span>
      )}
    </div>
  );
}
