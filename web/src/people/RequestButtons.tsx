// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 226 — the buttons that apply to a request now (`buttonsFor`), used by
 * the request session's header, the To-do page and a person's page. A refused
 * press says so beside the buttons; the store re-reads, so the buttons are
 * right again.
 */

import { useMemo, useState } from 'react';
import type { Project } from '../types';
import type { StringKey } from '../i18n/strings';
import { useT } from '../i18n/useT';
import { AnchoredProjectPicker } from '../components/workbench/ProjectPicker';
import type { PressError } from './api';
import { buttonsFor, type RequestButton } from './model';
import { decideRequest, putInProject, usePeople } from './store';
import type { PersonRequest, RequestAction } from './types';
import './people.css';

const LABEL: Record<RequestButton, StringKey> = {
  place: 'people.act.place',
  accept: 'people.act.accept',
  go: 'people.act.go',
  start: 'people.act.start',
  deliver: 'people.act.deliver',
  decline: 'people.act.decline',
};
const ROUTE: Record<Exclude<RequestButton, 'place'>, RequestAction> = {
  accept: 'accept', go: 'accept', start: 'start', deliver: 'deliver', decline: 'decline',
};

export default function RequestButtons({ request, projects }: {
  request: PersonRequest;
  projects: readonly Project[];
}) {
  const t = useT();
  const { contacts } = usePeople();
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState<PressError | null>(null);
  // The pressed button, which the project picker opens under.
  const [picking, setPicking] = useState<HTMLElement | null>(null);
  const allowed = contacts.find((c) => c.id === request.contact_id)?.projects;
  // The projects this person may reach; every project while none is allowed
  // yet (that is why the request could not be placed).
  const pickable = useMemo(() => {
    const own = projects.filter((p) => !p.is_scratch);
    const open = own.filter((p) => allowed?.includes(p.project_id));
    return open.length > 0 ? open : own;
  }, [projects, allowed]);

  const buttons = buttonsFor(request);
  if (buttons.length === 0) return null;

  async function run(work: Promise<PressError | null>) {
    setBusy(true);
    setFailed(null);
    const refused = await work;
    setBusy(false);
    setFailed(refused);
  }

  // The main button sits last, at the row's end, as in every dialog here.
  return (
    <span
      className="pp-acts"
      data-testid="request-buttons"
      onClick={(e) => e.stopPropagation()}
      onKeyDown={(e) => e.stopPropagation()}
    >
      {failed && <span className="pp-err" role="status">{t(`people.act.${failed}`)}</span>}
      {[...buttons].reverse().map((b) => (
        <button
          key={b}
          type="button"
          className={`pp-btn${b === 'decline' ? '' : ' is-main'}`}
          disabled={busy}
          aria-haspopup={b === 'place' ? 'listbox' : undefined}
          aria-expanded={b === 'place' ? picking !== null : undefined}
          data-testid={`request-${b}`}
          onClick={(e) => {
            const at = e.currentTarget;
            if (b === 'place') setPicking((v) => (v ? null : at));
            else void run(decideRequest(request.id, ROUTE[b]));
          }}
        >
          {t(LABEL[b])}
        </button>
      ))}
      {picking && (
        <AnchoredProjectPicker
          anchor={picking}
          projects={pickable}
          selectedId={null}
          onPick={(projectId) => {
            setPicking(null);
            void run(putInProject(request.id, projectId));
          }}
          onClose={() => setPicking(null)}
          testId="request-place-picker"
        />
      )}
    </span>
  );
}
