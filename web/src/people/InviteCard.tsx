// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/** Spec 226 — an invite: the short code, large, and the line to paste in a
 *  chat app, each with its own expiry (the line outlives the code). One
 *  person or a team; each choice makes its own invite. */

import { useCallback, useEffect, useRef, useState } from 'react';
import { useT } from '../i18n/useT';
import { useLocale } from '../i18n/LocaleContext';
import CopyButton from '../components/CopyButton';
import { createInvite } from './api';
import { useMinute } from './useMinute';
import { momentWords } from './model';
import type { Invite } from './types';

export default function InviteCard() {
  const t = useT();
  const { locale } = useLocale();
  const now = useMinute();
  const [team, setTeam] = useState(false);
  const [invite, setInvite] = useState<Invite | null>(null);
  const [failed, setFailed] = useState(false);
  const asked = useRef(0);

  // Only the last choice's invite shows.
  const make = useCallback((forTeam: boolean) => {
    const mine = ++asked.current;
    createInvite(forTeam).then(
      (v) => { if (mine === asked.current) { setInvite(v); setFailed(false); } },
      () => { if (mine === asked.current) { setInvite(null); setFailed(true); } },
    );
  }, []);
  useEffect(() => { make(false); }, [make]);

  function pick(forTeam: boolean) {
    if (forTeam === team) return;
    setTeam(forTeam);
    setInvite(null);
    make(forTeam);
  }

  const over = (iso: string | null) => iso !== null && Date.parse(iso) <= now;
  const until = (iso: string) => (
    <div className="pp-until">{t('people.invite.until', { when: momentWords(new Date(iso), new Date(now), locale, t, true) })}</div>
  );
  const expired = !!invite && over(invite.expires_at);
  const again = (word: 'failed' | 'expired') => (
    <div className="pp-again">
      <span role="status">{t(`people.invite.${word}`)}</span>
      <button type="button" className="pp-btn is-main" data-testid="invite-renew" onClick={() => make(team)}>{t('people.invite.renew')}</button>
    </div>
  );
  return (
    <div className="td-card pp-invite" data-testid="invite-card">
      <div className="pp-seg" role="radiogroup" aria-label={t('people.invite')}>
        {[false, true].map((v) => (
          <button key={String(v)} type="button" role="radio" aria-checked={team === v} data-testid={v ? 'invite-team' : 'invite-one'} onClick={() => pick(v)}>
            {t(v ? 'people.invite.team' : 'people.invite.one')}
          </button>
        ))}
      </div>
      <div className="pp-invbody">
        {invite && !expired && (
          <>
            {invite.code && (over(invite.code_expires_at) ? again('expired') : (
              <div>
                <div className="pp-code">
                  <span aria-label={t('people.invite.code')} data-testid="invite-code">{invite.code}</span>
                  <CopyButton text={invite.code} size={16} ariaLabel={t('people.invite.copyCode')} data-testid="invite-copy-code" className="pp-ic" />
                </div>
                {invite.code_expires_at && until(invite.code_expires_at)}
              </div>
            ))}
            <div className="pp-invline">
              <div className="pp-line">
                <span data-testid="invite-line">{invite.line}</span>
                <CopyButton text={invite.line} size={14} ariaLabel={t('people.invite.copyLine')} data-testid="invite-copy-line" className="pp-ic" />
              </div>
              {until(invite.expires_at)}
            </div>
          </>
        )}
        {(failed || expired) && again(failed ? 'failed' : 'expired')}
      </div>
    </div>
  );
}
