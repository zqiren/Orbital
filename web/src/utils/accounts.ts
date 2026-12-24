// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Spec 212 — several accounts under one agent (Claude Code and Codex). Pure
// rules behind the switcher's account pill, the composer label and the
// usage-limit row. The frontend never works out which account a session is
// on: the params GET says (`accounts: {slug: id}`), and an agent missing from
// it shows its default. One account per agent = nothing here applies, and
// every surface looks exactly as it did before.

import type { AgentAvailability, AvailableAccount } from '../types';
import { summarizeQuota, switchTarget } from './quotaDisplay';

export function accountsOf(info: AgentAvailability | undefined): AvailableAccount[] {
  return Array.isArray(info?.accounts) ? info!.accounts : [];
}

/** The pill, the composer label and the account list exist only from two
 *  accounts up. */
export function hasSeveralAccounts(info: AgentAvailability | undefined): boolean {
  return accountsOf(info).length >= 2;
}

export function defaultAccount(list: AvailableAccount[]): AvailableAccount | undefined {
  return list.find((a) => a.is_default) ?? list[0];
}

/**
 * The account a row stands for, which is also what a click on it sends: the
 * params GET's answer for this agent, else the agent's default. Null for an
 * agent with fewer than two accounts.
 */
export function shownAccount(
  info: AgentAvailability | undefined,
  sessionAccounts: Record<string, string> | undefined,
): AvailableAccount | null {
  if (!info || !hasSeveralAccounts(info)) return null;
  const list = accountsOf(info);
  const id = sessionAccounts?.[info.slug];
  return list.find((a) => a.id === id) ?? defaultAccount(list) ?? null;
}

/** The agent's quota replaced by the account's (the limit row's cross-agent
 *  test: readiness stays the agent's, spec 212 7.9). */
export function withAccountQuota(info: AgentAvailability, account: AvailableAccount): AgentAvailability {
  const rest = { ...info };
  delete rest.quota;
  return account.quota ? { ...rest, quota: account.quota } : rest;
}

/** How one account reads on a row: its quota, and its own sign-in (a
 *  signed-out account is "needs login" with the grey dot). Reasons that are
 *  not about the sign-in (an update, a region refusal) stay the agent's. */
export function accountView(info: AgentAvailability, account: AvailableAccount): AgentAvailability {
  const view = withAccountQuota(info, account);
  if (info.update_needed) return view;
  const reason = info.not_ready?.reason;
  if (info.ready === false && reason && reason !== 'signed_out' && reason !== 'auth_expired') return view;
  // Not probed yet (`signed_in: null`): no sign-in fact, so none is shown.
  if (account.signed_in === null || account.signed_in === undefined) return view;
  return account.signed_in
    ? { ...view, ready: true, not_ready: null }
    : { ...view, ready: false, not_ready: { reason: 'signed_out' } };
}

// ---------------------------------------------------------------------------
// Labels
// ---------------------------------------------------------------------------

/** A label to render: plain text (end-truncated), or an email fitted to its
 *  box with one ellipsis (AccountLabel / FitEmail). */
export type AccountLabelValue =
  | { kind: 'name'; text: string }
  | { kind: 'email'; email: string; clash: boolean };

const at = (e: string) => e.lastIndexOf('@');
export const localPart = (e: string) => (at(e) > 0 ? e.slice(0, at(e)) : e);
const domainPart = (e: string) => (at(e) > 0 ? e.slice(at(e) + 1) : '');

/** The display name, if the vendor gave one. The daemon may fill `label`
 *  with the address when there is none (and the agent list may carry no
 *  `email`): an address in `label` is the address, not a name. */
export function displayName(a: { label?: string | null; email?: string | null }): string {
  const label = (a.label ?? '').trim();
  const email = (a.email ?? '').trim();
  if (!label || label === email || (!email && label.includes('@'))) return '';
  return label;
}
const nameOf = (a: AvailableAccount) => displayName(a);
const emailOf = (a: AvailableAccount): string => {
  const email = (a.email ?? '').trim();
  if (email) return email;
  const label = (a.label ?? '').trim();
  return label.includes('@') ? label : '';
};
const unnamedOf = (a: AvailableAccount, list: AvailableAccount[], unnamed: (n: number) => string) =>
  unnamed(Math.max(1, list.findIndex((x) => x.id === a.id) + 1));

/**
 * Chip, pill and limit button: the display name; else the part before @;
 * else, when another unnamed account of the agent has the same part before
 * @, the whole address (there the domain tells them apart); else
 * "Account {n}" by position.
 */
export function shortLabel(
  a: AvailableAccount, list: AvailableAccount[], unnamed: (n: number) => string,
): AccountLabelValue {
  if (nameOf(a)) return { kind: 'name', text: nameOf(a) };
  const email = emailOf(a);
  if (!email) return { kind: 'name', text: unnamedOf(a, list, unnamed) };
  const lp = localPart(email);
  const clash = list.some((x) => x.id !== a.id && !nameOf(x) && emailOf(x) && localPart(emailOf(x)) === lp);
  return clash ? { kind: 'email', email, clash: true } : { kind: 'name', text: lp };
}

/** The account list and Settings: the display name, else the whole address. */
export function fullLabel(
  a: AvailableAccount, list: AvailableAccount[], unnamed: (n: number) => string,
): AccountLabelValue {
  if (nameOf(a)) return { kind: 'name', text: nameOf(a) };
  const email = emailOf(a);
  return email ? { kind: 'email', email, clash: false } : { kind: 'name', text: unnamedOf(a, list, unnamed) };
}

export function labelText(l: AccountLabelValue): string {
  return l.kind === 'name' ? l.text : l.email;
}

/** The hover card's and tooltips' words for an account: "林小舟 ·
 *  lin@gmail.com", else the full label alone. */
export function accountTitle(
  a: AvailableAccount, list: AvailableAccount[], unnamed: (n: number) => string,
): string {
  const name = nameOf(a);
  const email = emailOf(a);
  return name && email ? `${name} · ${email}` : labelText(fullLabel(a, list, unnamed));
}

/**
 * The ways an address can be shortened, longest first, each with at most one
 * ellipsis. Normally the domain gives way first ("first.last@longco…", then
 * "first.last…"), the part before @ last. A clashing address keeps its domain
 * and shortens the part before @ ("lin…@outlook.com", then "@outlook.c…").
 * A trailing ".", "-", "_" or "+" before the ellipsis is dropped.
 */
export function emailCandidates(email: string, clash: boolean): string[] {
  const lp = localPart(email);
  const dm = domainPart(email);
  const cut = (s: string, k: number) => s.slice(0, k).replace(/[.\-_+]+$/, '');
  const out = [email];
  if (dm && clash) {
    for (let k = lp.length - 1; k >= 2; k--) out.push(`${cut(lp, k)}…@${dm}`);
    out.push(`@${dm}`);
    for (let k = dm.length - 1; k >= 3; k--) out.push(`@${cut(dm, k)}…`);
  } else {
    if (dm) {
      for (let k = dm.length - 1; k >= 1; k--) out.push(`${lp}@${cut(dm, k)}…`);
      out.push(`${lp}…`);
    }
    for (let k = lp.length - 1; k >= 3; k--) out.push(`${cut(lp, k)}…`);
  }
  return [...new Set(out.filter((c) => c !== '…'))];
}

// ---------------------------------------------------------------------------
// The usage-limit row
// ---------------------------------------------------------------------------

const limitedNow = (a: AvailableAccount, now: number) =>
  summarizeQuota(a.quota ?? undefined, now).kind === 'limited';

/** The limit button's same-agent target: the first other listed account that
 *  is signed in and does not read limited (spec 197's test, per account). */
export function nextFreeAccount(
  list: AvailableAccount[], currentId: string, now: number,
): AvailableAccount | null {
  return list.find((a) => a.id !== currentId && a.signed_in && !limitedNow(a, now)) ?? null;
}

/**
 * Where the usage-limit row's one button goes, or null for no button. Only
 * while the session's account of `current` reads limited: then the same
 * agent's next free account; else spec 197's next agent, each judged by its
 * effective account's quota (readiness stays the agent's). `account` is null
 * for an agent with one account (send the agent alone, as today).
 */
export function limitSwitch(args: {
  slugs: string[];
  current: string;
  availability: Record<string, AgentAvailability | undefined>;
  sessionAccounts: Record<string, string> | undefined;
  /** The account the limit row is about (its `_meta.account_id`, absent =
   *  `home`). Given, the button shows only while the session is still on it. */
  limitedAccount?: string;
  /** The reply failed for another reason than a limit: go straight to the
   *  next agent (another account of the same agent would not help). */
  failed?: boolean;
  now: number;
}): { slug: string; account: AvailableAccount | null } | null {
  const { slugs, current, availability, sessionAccounts, now, limitedAccount } = args;
  const info = availability[current];
  const cur = shownAccount(info, sessionAccounts);
  if (cur && limitedAccount !== undefined && cur.id !== limitedAccount) return null;
  const curQuota = cur ? cur.quota ?? undefined : info?.quota;
  if (!args.failed && summarizeQuota(curQuota, now).kind !== 'limited') return null;
  if (cur && !args.failed) {
    const next = nextFreeAccount(accountsOf(info), cur.id, now);
    if (next) return { slug: current, account: next };
  }
  const effective: Record<string, AgentAvailability | undefined> = {};
  for (const slug of slugs) {
    const a = availability[slug];
    const shown = shownAccount(a, sessionAccounts);
    effective[slug] = a && shown ? withAccountQuota(a, shown) : a;
  }
  const slug = switchTarget(slugs, current, effective, now);
  if (!slug) return null;
  return { slug, account: shownAccount(availability[slug], sessionAccounts) };
}
