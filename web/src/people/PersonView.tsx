// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 226 — one person: the requests both ways (finished ones folded, as the
 * To-do page folds its done ones), then what they may reach and what may
 * happen without me. Every setting saves as it changes. Someone who removed me
 * keeps only the past requests, and Remove.
 */

import { useState } from 'react';
import { ChevronDown, ChevronLeft, ChevronRight, Folder, Plus, X } from '../components/icons';
import type { Project } from '../types';
import type { StringKey } from '../i18n/strings';
import { useT } from '../i18n/useT';
import { projectDisplayName } from '../utils/projectDisplayName';
import HintSign from '../components/HintSign';
import { AnchoredProjectPicker } from '../components/workbench/ProjectPicker';
import { Switch } from '../components/sources/parts';
import { removeContact, type ContactPatch } from './api';
import { dropContact, refreshPeople, updateContact } from './store';
import { isFinished, sortRequests } from './model';
import { PersonMark } from './marks';
import RequestRow from './RequestRow';
import type { Contact, ContactSwitches, PersonRequest } from './types';

const SWITCHES: Array<[keyof ContactSwitches, StringKey]> = [
  ['answer_without_me', 'people.auto.answer'],
  ['start_without_me', 'people.auto.start'],
  ['deliver_without_me', 'people.auto.deliver'],
  ['send_without_confirm', 'people.auto.send'],
];

export default function PersonView({ contact, requests, projects, onBack, onOpenSession }: {
  contact: Contact;
  requests: PersonRequest[];
  projects: readonly Project[];
  onBack: () => void;
  onOpenSession: (projectId: string, sessionId: string) => void;
}) {
  const t = useT();
  const [name, setName] = useState(contact.name);
  const [showFinished, setShowFinished] = useState(false);
  const [picker, setPicker] = useState<{ kind: 'add' | 'landing'; at: HTMLElement } | null>(null);
  const [asking, setAsking] = useState(false);
  const [failed, setFailed] = useState(false);

  const save = async (patch: ContactPatch) => setFailed(!(await updateContact(contact.id, patch)));
  const own = projects.filter((p) => !p.is_scratch);
  const gone = contact.state === 'disconnected';
  const allowed = own.filter((p) => contact.projects.includes(p.project_id));
  const rest = own.filter((p) => !contact.projects.includes(p.project_id));
  const landing = allowed.find((p) => p.project_id === contact.fixed_project);

  const live = sortRequests(requests.filter((r) => !isFinished(r)));
  const finished = [...requests.filter(isFinished)].sort((a, b) => Date.parse(b.updated_at) - Date.parse(a.updated_at));
  const row = (r: PersonRequest) => (
    <RequestRow key={r.id} request={r} projects={projects} show="state" onOpen={onOpenSession} />
  );

  function saveName() {
    const next = name.trim();
    if (!next) setName(contact.name);
    else if (next !== contact.name) void save({ name: next });
  }

  async function remove() {
    try {
      await removeContact(contact.id);
      onBack();
      dropContact(contact.id);
      void refreshPeople();
    } catch {
      setAsking(false);
      setFailed(true);
    }
  }

  const togglePicker = (kind: 'add' | 'landing', at: HTMLElement) =>
    setPicker((cur) => (cur?.kind === kind ? null : { kind, at }));

  return (
    <div data-testid="person-view" data-id={contact.id}>
      <div className={`pp-me${gone ? ' is-gone' : ''}`}>
        <button type="button" className="pp-ic pp-back" aria-label={t('people.back')} title={t('people.back')} data-testid="person-back" onClick={onBack}>
          <ChevronLeft size={16} aria-hidden="true" />
        </button>
        <PersonMark name={contact.name} size={28} />
        <div className="pp-who">
          <input
            className="nm"
            value={name}
            readOnly={gone}
            aria-label={t('people.contact.name')}
            data-testid="person-name"
            onChange={(e) => setName(e.target.value)}
            onBlur={saveName}
            onKeyDown={(e) => { if (e.key === 'Enter' && !e.nativeEvent.isComposing && e.keyCode !== 229) e.currentTarget.blur(); }}
          />
          {contact.does && <span className="pp-does is-full" data-testid="person-does">{contact.does}</span>}
        </div>
        {contact.state === 'outgoing' && <span className="pp-note">{t('people.contact.outgoing')}</span>}
        {gone && <span className="pp-note">{t('people.contact.disconnected')}</span>}
      </div>

      {live.length > 0 && (
        <section className="td-group" data-testid="person-requests">
          <div className="td-glabel"><span className="nm">{t('people.requests')}</span></div>
          <div className="td-cards">{live.map(row)}</div>
        </section>
      )}
      {finished.length > 0 && (
        <>
          <div className="td-donebar">
            <button type="button" className="td-donebtn" aria-expanded={showFinished} data-testid="person-finished" onClick={() => setShowFinished((v) => !v)}>
              <span className="cv"><ChevronRight size={14} aria-hidden="true" /></span>
              <span>{t('people.finished')}</span>
              <span className="n">{finished.length}</span>
            </button>
          </div>
          {showFinished && <div className="td-donelist"><div className="td-cards">{finished.map(row)}</div></div>}
        </>
      )}

      {!gone && <>
      <section className="pp-sec">
        <div className="td-glabel">
          <span className="nm">{t('people.projects')}</span>
          <span className="pp-hint"><HintSign label={t('people.projects')}>{t('people.projects.hint')}</HintSign></span>
        </div>
        <div className="pp-set">
          {allowed.map((p) => {
            const pn = projectDisplayName(p, t);
            return (
              <div key={p.project_id} className="pp-srow" data-testid="person-project">
                <Folder size={14} aria-hidden="true" />
                <span className="l" title={pn}>{pn}</span>
                <button
                  type="button"
                  className="pp-ic"
                  aria-label={t('people.projects.remove', { name: pn })}
                  title={t('people.projects.remove', { name: pn })}
                  onClick={() => void save({
                    projects: contact.projects.filter((id) => id !== p.project_id),
                    ...(contact.fixed_project === p.project_id ? { fixed_project: null } : {}),
                  })}
                >
                  <X size={14} aria-hidden="true" />
                </button>
              </div>
            );
          })}
          {rest.length > 0 && (
            <button type="button" className="pp-srow pp-add" aria-haspopup="listbox" aria-expanded={picker?.kind === 'add'} data-testid="person-project-add" onClick={(e) => togglePicker('add', e.currentTarget)}>
              <Plus size={14} aria-hidden="true" />
              <span className="l">{t('people.projects.add')}</span>
            </button>
          )}
          {/* With one project or none there is nothing to choose between. */}
          {allowed.length > 1 && (
            <div className="pp-srow is-split">
              <span className="l">{t('people.projects.landing')}</span>
              <button type="button" className="wb-chip" aria-haspopup="listbox" aria-expanded={picker?.kind === 'landing'} data-testid="person-landing" onClick={(e) => togglePicker('landing', e.currentTarget)}>
                <span className="wb-nm">{landing ? projectDisplayName(landing, t) : t('workbench.composer.auto')}</span>
                <span className="wb-cv"><ChevronDown size={11} aria-hidden="true" /></span>
              </button>
            </div>
          )}
        </div>
      </section>

      <section className="pp-sec">
        <div className="td-glabel"><span className="nm">{t('people.auto')}</span></div>
        <div className="pp-set">
          {SWITCHES.map(([key, label]) => (
            <div key={key} className="pp-srow">
              <span className="l">{t(label)}</span>
              <Switch on={contact.switches[key]} label={t(label)} testId={`person-${key}`} onChange={(on) => void save({ switches: { [key]: on } })} />
            </div>
          ))}
        </div>
      </section>

      </>}

      <div className="pp-remove">
        {asking ? (
          <>
            <span className="q">{t('people.contact.removeAsk', { name: contact.name })}</span>
            <button type="button" className="pp-btn" onClick={() => setAsking(false)}>{t('people.contact.cancel')}</button>
            <button type="button" className="pp-btn is-danger" data-testid="person-remove-yes" onClick={() => void remove()}>{t('people.contact.remove')}</button>
          </>
        ) : (
          <button type="button" className="pp-btn is-danger" data-testid="person-remove" onClick={() => setAsking(true)}>{t('people.contact.remove')}</button>
        )}
        {failed && <span className="pp-err" role="status">{t('people.act.failed')}</span>}
      </div>

      {picker && (
        <AnchoredProjectPicker
          anchor={picker.at}
          projects={picker.kind === 'add' ? rest : allowed}
          selectedId={picker.kind === 'landing' ? contact.fixed_project : null}
          {...(picker.kind === 'landing' ? {
            auto: 'choose' as const,
            autoSelected: !landing,
            onAuto: () => { setPicker(null); void save({ fixed_project: null }); },
          } : {})}
          onPick={(id) => {
            const kind = picker.kind;
            setPicker(null);
            void save(kind === 'add' ? { projects: [...contact.projects, id] } : { fixed_project: id });
          }}
          onClose={() => setPicker(null)}
          testId="person-picker"
        />
      )}
    </div>
  );
}
