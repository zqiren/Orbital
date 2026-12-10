// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Spec 212 — the accounts on a Claude Code / Codex card in Settings →
// Sub-agents (approved prototype, layout B, 2026-12-08, plus spec 7.12).
//
// One account: today's card, plus 添加账号 beside 退出登录 (offered only
// while the normal login is signed in). Two or more: one row per account —
// its name and address, its usage, 默认 on the default, and ⋯ with 设为默认 /
// 退出登录; a row that needs a sign-in shows 登录, which signs in inside that
// row's own folder. The first row is the normal login (`home`): 退出登录 on
// it keeps the row (需要登录 + 登录, 默认 stays). A sign-in Orbital could not
// confirm yet is a row named 账号 {n} with today's unverified line. Every
// 添加账号 adds a row; nothing is matched by identity. No confirmations,
// as today's Logout has none.

import { useCallback, useEffect, useRef, useState } from 'react';
import { MoreHorizontal, Plus } from 'lucide-react';
import { api } from '../config';
import { useWebSocket } from '../hooks/useWebSocket';
import { useAgentAvailability } from '../hooks/useAgentAvailability';
import { useT } from '../i18n/useT';
import { useLocale } from '../i18n/LocaleContext';
import type { AvailableAccount, SettingsAccount, WebSocketEvent } from '../types';
import { pickLoginUrl } from '../utils/loginUrl';
import { accountView, displayName, fullLabel } from '../utils/accounts';
import AccountLabel from './AccountLabel';
import { LINE_CLASS, usageLines, useNow } from './PinTargetSelect';

const accountIdOf = (event: WebSocketEvent): string | null => {
  const id = (event as { account_id?: unknown }).account_id;
  return typeof id === 'string' && id !== 'home' ? id : null;
};
const isUpdate = (event: WebSocketEvent) => (event as { kind?: unknown }).kind === 'update';
function withoutKey<V>(m: Record<string, V>, key: string): Record<string, V> {
  const next = { ...m };
  delete next[key];
  return next;
}

/** A login job is about an added account (Settings → 添加账号, or 登录 on its
 *  row): the card's own handlers, which are the normal login's, skip it. */
export function isAccountLoginEvent(event: WebSocketEvent): boolean {
  return accountIdOf(event) !== null;
}

export interface AccountJobs {
  /** Running sign-ins by account id: the link the CLI printed, once it did. */
  jobs: Record<string, { url: string | null }>;
  /** The last sign-in of that account (or of 添加账号: key `new`) failed. */
  failed: Record<string, boolean>;
  /** 添加账号 is running: the id the daemon gave it, once it answered. */
  adding: { accountId: string | null } | null;
  startAdd: () => Promise<void>;
  startLogin: (accountId: string) => Promise<void>;
}

/** The sign-in jobs of added accounts: the same login job and events as
 *  today's, told apart by `account_id`. */
export function useAccountJobs(slug: string, onChanged: () => void | Promise<void>): AccountJobs {
  const ws = useWebSocket();
  const [jobs, setJobs] = useState<Record<string, { url: string | null }>>({});
  const [failed, setFailed] = useState<Record<string, boolean>>({});
  const [adding, setAdding] = useState<{ accountId: string | null } | null>(null);
  // Read by the WS handlers without re-subscribing on every change.
  const addingRef = useRef(adding);
  useEffect(() => { addingRef.current = adding; }, [adding]);

  useEffect(() => {
    const own = (event: WebSocketEvent) => {
      const slugOf = (event as { slug?: unknown }).slug;
      if (slugOf !== slug || isUpdate(event)) return null;
      return accountIdOf(event);
    };
    const onProgress = (event: WebSocketEvent) => {
      if (event.type !== 'login.progress') return;
      const id = own(event);
      if (!id) return;
      // A job's first line can beat the POST's answer: it is the one being added.
      if (addingRef.current && addingRef.current.accountId === null) setAdding({ accountId: id });
      const url = pickLoginUrl(event.line);
      setJobs((m) => ({ ...m, [id]: { url: m[id]?.url ?? url ?? null } }));
    };
    const settle = (id: string, ok: boolean) => {
      setJobs((m) => withoutKey(m, id));
      const wasAdd = addingRef.current !== null
        && (addingRef.current.accountId === id || addingRef.current.accountId === null);
      if (wasAdd) setAdding(null);
      setFailed((m) => ({ ...m, [wasAdd ? 'new' : id]: !ok }));
      void onChanged();
    };
    const onComplete = (event: WebSocketEvent) => {
      if (event.type !== 'login.complete') return;
      const id = own(event);
      if (id) settle(id, true);
    };
    const onFailed = (event: WebSocketEvent) => {
      if (event.type !== 'login.failed') return;
      const id = own(event);
      if (id) settle(id, false);
    };
    ws.on('login.progress', onProgress);
    ws.on('login.complete', onComplete);
    ws.on('login.failed', onFailed);
    return () => {
      ws.off('login.progress', onProgress);
      ws.off('login.complete', onComplete);
      ws.off('login.failed', onFailed);
    };
  }, [ws, slug, onChanged]);

  const base = `/api/v2/settings/sub-agents/${encodeURIComponent(slug)}/accounts`;
  const startAdd = useCallback(async () => {
    setAdding({ accountId: null });
    setFailed((m) => ({ ...m, new: false }));
    try {
      const res = await api<{ job_id?: string; account_id?: string }>(base, { method: 'POST' });
      const id = res?.account_id ?? null;
      if (id) {
        setAdding((cur) => (cur ? { accountId: id } : cur));
        setJobs((m) => (m[id] ? m : { ...m, [id]: { url: null } }));
      }
    } catch {
      setAdding(null);
      setFailed((m) => ({ ...m, new: true }));
    }
  }, [base]);
  const startLogin = useCallback(async (accountId: string) => {
    setFailed((m) => ({ ...m, [accountId]: false }));
    setJobs((m) => ({ ...m, [accountId]: { url: null } }));
    try {
      await api(`${base}/${encodeURIComponent(accountId)}/login`, { method: 'POST' });
    } catch {
      setJobs((m) => withoutKey(m, accountId));
      setFailed((m) => ({ ...m, [accountId]: true }));
    }
  }, [base]);

  return { jobs, failed, adding, startAdd, startLogin };
}

/** "正在启动登录…" until the CLI prints its link, then the link. */
export function SigningLine({ url, testId }: { url: string | null; testId: string }) {
  const t = useT();
  return (
    <p className="m-0 flex items-center gap-2 py-1 text-caption text-secondary">
      <span
        aria-hidden="true"
        className="inline-block h-3 w-3 shrink-0 rounded-full border-2 border-accent border-t-transparent animate-spin"
      />
      {url ? (
        <span className="min-w-0">
          {t('subAgentCard.loginBrowserHint')}{' '}
          <a
            href={url}
            target="_blank"
            rel="noreferrer noopener"
            data-testid={testId}
            className="text-accent underline break-all"
          >
            {t('subAgentCard.loginOpenLink')}
          </a>
        </span>
      ) : (
        <span>{t('subAgentCard.startingLogin')}</span>
      )}
    </p>
  );
}

/** 添加账号 for the one-account card: a soft button beside 退出登录. */
export function AddAccountButton({ jobs }: { jobs: AccountJobs }) {
  const t = useT();
  return (
    <button
      type="button"
      onClick={() => void jobs.startAdd()}
      disabled={jobs.adding !== null}
      className="text-caption bg-sidebar border border-border text-primary rounded px-3 py-1.5 hover:bg-sidebar/80 transition-all duration-150 disabled:opacity-50"
    >
      {t('account.add')}
    </button>
  );
}

/** What 添加账号 is doing, under the button (one account) or the rows. */
export function AddingLine({ slug, jobs }: { slug: string; jobs: AccountJobs }) {
  const t = useT();
  if (jobs.adding) {
    const id = jobs.adding.accountId;
    return <SigningLine url={id ? jobs.jobs[id]?.url ?? null : null} testId={`sub-agent-account-login-url-${slug}-${id ?? 'new'}`} />;
  }
  if (jobs.failed.new) {
    return (
      <p data-testid={`sub-agent-account-error-new`} className="m-0 py-1 text-micro text-error-text">
        {t('subAgentCard.loginFailed')}
      </p>
    );
  }
  return null;
}

interface HomeLogin {
  /** Today's Login for the normal login, and its link once printed. */
  start: () => void;
  busy: boolean;
  url: string | null;
  failed: boolean;
  /** Today's Logout for the normal login (its own route, as today). */
  logout: () => Promise<{ ok: boolean; error?: string }>;
}

interface ListProps {
  slug: string;
  accounts: SettingsAccount[];
  canAdd: boolean;
  jobs: AccountJobs;
  home: HomeLogin;
  onChanged: () => void | Promise<void>;
}

/** Two or more accounts: one row each, then 添加账号. */
export function AccountList({ slug, accounts, canAdd, jobs, home, onChanged }: ListProps) {
  const t = useT();
  const { locale } = useLocale();
  const availability = useAgentAvailability();
  const now = useNow(true);
  const [menuFor, setMenuFor] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [errors, setErrors] = useState<Record<string, string>>({});
  const rootRef = useRef<HTMLDivElement>(null);

  // 默认 moves: it fades in from the accent once on its new row.
  const defaultId = accounts.find((a) => a.is_default)?.id ?? null;
  const lastDefault = useRef(defaultId);
  const [freshDefault, setFreshDefault] = useState<string | null>(null);
  useEffect(() => {
    if (lastDefault.current !== null && defaultId !== null && lastDefault.current !== defaultId) {
      setFreshDefault(defaultId);
    }
    lastDefault.current = defaultId;
  }, [defaultId]);

  useEffect(() => {
    if (!menuFor) return;
    const onDown = (e: MouseEvent) => {
      if (rootRef.current && !e.composedPath().some((n) => (n as HTMLElement).dataset?.accountMenu === menuFor)) {
        setMenuFor(null);
      }
    };
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setMenuFor(null); };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [menuFor]);

  const route = (id: string, action: string) =>
    `/api/v2/settings/sub-agents/${encodeURIComponent(slug)}/accounts/${encodeURIComponent(id)}/${action}`;

  const makeDefault = async (id: string) => {
    setMenuFor(null);
    setErrors((m) => ({ ...m, [id]: '' }));
    try {
      await api(route(id, 'default'), { method: 'POST' });
      await onChanged();
    } catch (e) {
      setErrors((m) => ({ ...m, [id]: e instanceof Error ? e.message : String(e) }));
    }
  };
  const logout = async (id: string) => {
    setMenuFor(null);
    setBusy(id);
    setErrors((m) => ({ ...m, [id]: '' }));
    try {
      if (id === 'home') {
        const r = await home.logout();
        if (!r.ok) setErrors((m) => ({ ...m, [id]: r.error || t('subAgentCard.logoutFailed') }));
      } else {
        const r = await api<{ return_code?: number; stderr?: string }>(route(id, 'logout'), { method: 'POST' });
        await onChanged();
        if (r && typeof r.return_code === 'number' && r.return_code !== 0) {
          setErrors((m) => ({ ...m, [id]: r.stderr?.trim() || t('subAgentCard.logoutFailed') }));
        }
      }
    } catch (e) {
      setErrors((m) => ({ ...m, [id]: e instanceof Error ? e.message : String(e) }));
    } finally {
      setBusy(null);
    }
  };

  const info = availability[slug];
  const live = (id: string): AvailableAccount | undefined => info?.accounts?.find((a) => a.id === id);
  const unnamed = (n: number) => t('account.unnamed', { n });
  // fullLabel reads the display fields only; the Settings row has them all.
  const asAvailable = (a: SettingsAccount): AvailableAccount => ({
    id: a.id, label: a.label, email: a.email, is_default: a.is_default,
    signed_in: a.signed_in, avoided: false, quota: live(a.id)?.quota ?? null,
  });
  const all = accounts.map(asAvailable);

  return (
    <div ref={rootRef} data-testid={`sub-agent-accounts-${slug}`} className="my-3 flex flex-col">
      {accounts.map((a, i) => {
        // `signed_in: null` = not probed yet: no claim either way.
        const needsLogin = !a.unverified && (a.signed_in === false || a.auth_expired);
        const isHome = a.id === 'home';
        const job = isHome ? (home.busy || home.url ? { url: home.url } : null) : jobs.jobs[a.id] ?? null;
        const loginFailed = isHome ? home.failed : jobs.failed[a.id] === true;
        const label = fullLabel(all[i], all, unnamed);
        const name = displayName(a);
        const view = info ? accountView(info, all[i]) : undefined;
        const line = busy === a.id
          ? { text: t('subAgentCard.loggingOut'), tone: 'muted' as const }
          : needsLogin
            ? { text: t('pinAgent.status.needsLogin'), tone: 'muted' as const }
            : a.unverified ? undefined : usageLines(slug, view ?? { slug, name: slug, ready: true }, now, t, locale)[0];
        const canMakeDefault = !a.is_default;
        // 退出登录 removes an added row, signed in or not; on `home` it only
        // means something while it is signed in (the row always stays).
        const canLogout = !isHome || (a.signed_in !== false && !a.auth_expired);
        const hasMenu = canMakeDefault || canLogout;
        const menuOpen = menuFor === a.id;
        return (
          <div key={a.id} className="flex flex-col">
            <div
              data-testid={`sub-agent-account-row-${a.id}`}
              className={`group relative -mx-2.5 flex min-h-[36px] min-w-0 items-center gap-2.5 rounded-md py-1.5 pl-2.5 pr-1
                         hover:bg-card-hover/45 max-md:min-h-[44px] max-md:flex-wrap max-md:gap-y-0`}
            >
              <span className={`flex min-w-0 flex-1 items-baseline gap-2 overflow-hidden ${busy === a.id ? 'text-secondary' : 'text-primary'}`}>
                {name ? (
                  <>
                    <span className="max-w-[60%] shrink-0 truncate text-body">{name}</span>
                    {a.email && (
                      <span className="flex min-w-0 text-caption text-secondary" title={a.email}>
                        <AccountLabel label={{ kind: 'email', email: a.email, clash: false }} />
                      </span>
                    )}
                  </>
                ) : (
                  <span className="flex min-w-0 text-body" title={a.email ?? undefined}>
                    <AccountLabel label={label} />
                  </span>
                )}
              </span>
              {line && (
                <span className={`shrink-0 whitespace-nowrap text-caption tabular-nums ${LINE_CLASS[line.tone]}`}>
                  {line.text}
                </span>
              )}
              {needsLogin && !job && (
                <button
                  type="button"
                  onClick={() => (isHome ? home.start() : void jobs.startLogin(a.id))}
                  className="shrink-0 rounded px-2 py-0.5 text-caption text-accent hover:bg-accent/10 focus-visible:outline-none focus-visible:bg-accent/10"
                >
                  {t('subAgentCard.login')}
                </button>
              )}
              <span
                title={a.is_default ? t('account.defaultTip') : undefined}
                className={`w-11 shrink-0 whitespace-nowrap text-right text-micro text-secondary ${
                  a.is_default && freshDefault === a.id ? 'account-default-fresh' : ''}`}
              >
                {a.is_default ? t('account.default') : ''}
              </span>
              <span className="relative flex h-7 w-7 shrink-0 max-md:h-9 max-md:w-9" data-account-menu={a.id}>
                {hasMenu && (
                  <button
                    type="button"
                    aria-label={t('account.more')}
                    aria-haspopup="menu"
                    aria-expanded={menuOpen}
                    disabled={busy === a.id}
                    onClick={() => setMenuFor(menuOpen ? null : a.id)}
                    className={`grid h-full w-full place-items-center rounded-md text-muted transition-opacity
                               hover:bg-card-hover hover:text-primary focus-visible:outline-none focus-visible:opacity-100
                               focus-visible:bg-card-hover disabled:!opacity-0 max-md:opacity-100 ${
                      menuOpen ? 'bg-card-hover text-primary opacity-100' : 'opacity-0 group-hover:opacity-100'}`}
                  >
                    <MoreHorizontal size={16} />
                  </button>
                )}
                {menuOpen && (
                  <div
                    role="menu"
                    className="surface-float-pop absolute right-0 top-[calc(100%-2px)] z-30 min-w-[148px] p-1"
                  >
                    {canMakeDefault && (
                      <button
                        type="button"
                        role="menuitem"
                        onClick={() => void makeDefault(a.id)}
                        className="block w-full whitespace-nowrap rounded-md px-2.5 py-1.5 text-left text-body text-primary hover:bg-card-hover/50"
                      >
                        {t('account.makeDefault')}
                      </button>
                    )}
                    {canLogout && (
                      <button
                        type="button"
                        role="menuitem"
                        onClick={() => void logout(a.id)}
                        className="block w-full whitespace-nowrap rounded-md px-2.5 py-1.5 text-left text-body text-error-text hover:bg-card-hover/50"
                      >
                        {t('subAgentCard.logout')}
                      </button>
                    )}
                  </div>
                )}
              </span>
            </div>
            {a.unverified && (
              <p data-testid={`sub-agent-account-unverified-${a.id}`} className="m-0 pb-1 text-micro text-warning-text">
                {t('subAgentCard.loginUnverified')}
              </p>
            )}
            {job && (
              <SigningLine url={job.url} testId={`sub-agent-account-login-url-${slug}-${a.id}`} />
            )}
            {loginFailed && !job && (
              <p data-testid={`sub-agent-account-error-${a.id}`} className="m-0 pb-1 text-micro text-error-text">
                {t('subAgentCard.loginFailed')}
              </p>
            )}
            {errors[a.id] && (
              <p className="m-0 pb-1 text-caption text-warning-text">{errors[a.id]}</p>
            )}
          </div>
        );
      })}
      {jobs.adding || jobs.failed.new ? <AddingLine slug={slug} jobs={jobs} /> : null}
      {canAdd && !jobs.adding && (
        <button
          type="button"
          onClick={() => void jobs.startAdd()}
          className="-ml-1 mt-0.5 inline-flex items-center gap-1.5 self-start rounded-md py-1 pl-1 pr-2 text-caption text-secondary
                     hover:bg-card-hover/45 hover:text-primary focus-visible:outline-none focus-visible:bg-card-hover/45"
        >
          <Plus size={14} />
          <span>{t('account.add')}</span>
        </button>
      )}
    </div>
  );
}
