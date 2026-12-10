// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 212 — several accounts under one agent: the pure rules behind the
 * switcher's pill, the composer label and the usage-limit row.
 */

import { describe, expect, it } from 'vitest';
import {
  accountView,
  emailCandidates,
  fullLabel,
  hasSeveralAccounts,
  labelText,
  limitSwitch,
  nextFreeAccount,
  shortLabel,
  shownAccount,
} from './accounts';
import type { AgentAvailability, AvailableAccount, QuotaSnapshot } from '../types';

const NOW = new Date('2026-12-09T14:00:00Z').getTime();
const inH = (h: number) => new Date(NOW + h * 3600_000).toISOString();
const unnamed = (n: number) => `Account ${n}`;

function snap(fiveUsed: number, extra: Partial<QuotaSnapshot> = {}): QuotaSnapshot {
  return {
    agent: 'claude-code', observed_at: inH(-0.1), plan: 'max', limited: false,
    windows: [
      { kind: 'five_hour', used_pct: fiveUsed, resets_at: inH(3) },
      { kind: 'weekly', used_pct: 10, resets_at: inH(48) },
    ],
    ...extra,
  };
}
const LIMITED = snap(100, { limited: true, resets_at: inH(2) });

function acct(id: string, o: Partial<AvailableAccount> = {}): AvailableAccount {
  return { id, label: null, email: null, is_default: false, signed_in: true, avoided: false, quota: snap(20), ...o };
}

function agent(slug: string, accounts?: AvailableAccount[], o: Partial<AgentAvailability> = {}): AgentAvailability {
  return { slug, name: slug, installed: true, ready: true, quota: snap(20), accounts, ...o };
}

describe('hasSeveralAccounts', () => {
  it('is true only from two accounts up', () => {
    expect(hasSeveralAccounts(undefined)).toBe(false);
    expect(hasSeveralAccounts(agent('claude-code'))).toBe(false);
    expect(hasSeveralAccounts(agent('claude-code', [acct('home', { is_default: true })]))).toBe(false);
    expect(hasSeveralAccounts(agent('claude-code', [acct('home'), acct('b')]))).toBe(true);
  });
});

describe('shownAccount: what a row shows is what a click sends', () => {
  const info = agent('claude-code', [acct('home'), acct('b', { is_default: true }), acct('c')]);
  it('takes the params GET answer for this agent', () => {
    expect(shownAccount(info, { 'claude-code': 'c' })?.id).toBe('c');
  });
  it('falls back to the default when the params GET has no answer for it', () => {
    expect(shownAccount(info, {})?.id).toBe('b');
    expect(shownAccount(info, undefined)?.id).toBe('b');
  });
  it('ignores an answer that is no longer listed', () => {
    expect(shownAccount(info, { 'claude-code': 'gone' })?.id).toBe('b');
  });
  it('is null for an agent with one account', () => {
    expect(shownAccount(agent('codex', [acct('home', { is_default: true })]), { codex: 'home' })).toBeNull();
  });
});

describe('accountView', () => {
  it("carries the account's own quota, not the agent's", () => {
    const info = agent('claude-code', [acct('home'), acct('b', { quota: LIMITED })]);
    expect(accountView(info, info.accounts![1]).quota).toBe(LIMITED);
  });
  it('a signed-out account reads not ready, signed out', () => {
    const info = agent('claude-code', [acct('home'), acct('b', { signed_in: false })]);
    const v = accountView(info, info.accounts![1]);
    expect(v.ready).toBe(false);
    expect(v.not_ready?.reason).toBe('signed_out');
  });
  it('an agent that needs an update keeps saying so', () => {
    const info = agent('claude-code', [acct('home'), acct('b')], { update_needed: true, ready: false });
    expect(accountView(info, info.accounts![1]).update_needed).toBe(true);
  });
  it('no reading yet reads as no reading', () => {
    const info = agent('claude-code', [acct('home'), acct('b', { quota: null })]);
    expect(accountView(info, info.accounts![1]).quota).toBeUndefined();
  });
});

describe('labels', () => {
  it('short: the display name first', () => {
    const list = [acct('home', { email: 'a@x.com' }), acct('b', { label: '林小舟', email: 'lin@gmail.com' })];
    expect(shortLabel(list[1], list, unnamed)).toEqual({ kind: 'name', text: '林小舟' });
  });
  it('short: else the part before @', () => {
    const list = [acct('home', { email: 'firstname.lastname@longco.com' }), acct('b', { label: '林小舟' })];
    expect(shortLabel(list[0], list, unnamed)).toEqual({ kind: 'name', text: 'firstname.lastname' });
  });
  it('short: the whole address when another account shares that part', () => {
    const list = [acct('home', { email: 'lin@outlook.com' }), acct('b', { email: 'lin@gmail.com' })];
    expect(shortLabel(list[0], list, unnamed)).toEqual({ kind: 'email', email: 'lin@outlook.com', clash: true });
  });
  it('short and full: an account with neither reads "Account {n}" by position, home = 1', () => {
    const list = [acct('home', { email: 'a@x.com' }), acct('b')];
    expect(shortLabel(list[1], list, unnamed)).toEqual({ kind: 'name', text: 'Account 2' });
    expect(fullLabel(list[1], list, unnamed)).toEqual({ kind: 'name', text: 'Account 2' });
  });
  it('full: the display name, else the whole address', () => {
    const list = [acct('home', { email: 'a@x.com' }), acct('b', { label: '林小舟', email: 'lin@gmail.com' })];
    expect(fullLabel(list[0], list, unnamed)).toEqual({ kind: 'email', email: 'a@x.com', clash: false });
    expect(fullLabel(list[1], list, unnamed)).toEqual({ kind: 'name', text: '林小舟' });
    expect(labelText(fullLabel(list[0], list, unnamed))).toBe('a@x.com');
  });
});

describe('labels when the daemon puts the address in `label`', () => {
  it('an address in label with no email field is the address', () => {
    const list = [acct('home', { label: 'firstname.lastname@longco.com' }), acct('b', { label: '林小舟' })];
    expect(shortLabel(list[0], list, unnamed)).toEqual({ kind: 'name', text: 'firstname.lastname' });
    expect(fullLabel(list[0], list, unnamed)).toEqual({ kind: 'email', email: 'firstname.lastname@longco.com', clash: false });
  });
  it('label equal to the email is not a name', () => {
    const list = [acct('home', { label: 'lin@outlook.com', email: 'lin@outlook.com' }), acct('b', { label: 'lin@gmail.com' })];
    expect(shortLabel(list[0], list, unnamed)).toEqual({ kind: 'email', email: 'lin@outlook.com', clash: true });
  });
  it('a sign-in not probed yet shows no sign-in fact', () => {
    const info = agent('claude-code', [acct('home'), acct('b', { signed_in: null as unknown as boolean })]);
    expect(accountView(info, info.accounts![1]).ready).toBe(true);
  });
});

describe('emailCandidates: one ellipsis, the domain gives way first', () => {
  it('shortens the domain before the part before @', () => {
    const c = emailCandidates('first.last@longco.com', false);
    expect(c[0]).toBe('first.last@longco.com');
    expect(c).toContain('first.last@longco…');
    expect(c).toContain('first.last…');
    expect(c.indexOf('first.last@lo…')).toBeLessThan(c.indexOf('first.last…'));
  });
  it('drops a trailing dot or dash before the ellipsis', () => {
    const c = emailCandidates('first.last@longco.com', false);
    expect(c).not.toContain('first.…');
    expect(c).toContain('first…');
  });
  it('a clashing address keeps the domain and shortens the part before @', () => {
    const c = emailCandidates('lin.xiaozhou@outlook.com', true);
    expect(c).toContain('lin…@outlook.com');
    expect(c).toContain('@outlook.com');
    expect(c.indexOf('lin…@outlook.com')).toBeLessThan(c.indexOf('@outlook.com'));
  });
});

describe('nextFreeAccount', () => {
  it('the first other listed account that is signed in and not limited', () => {
    const list = [acct('home', { quota: LIMITED }), acct('b', { signed_in: false }), acct('c', { quota: LIMITED }), acct('d')];
    expect(nextFreeAccount(list, 'home', NOW)?.id).toBe('d');
  });
  it('none when every other one is limited or signed out', () => {
    const list = [acct('home', { quota: LIMITED }), acct('b', { quota: LIMITED })];
    expect(nextFreeAccount(list, 'home', NOW)).toBeNull();
  });
  it('an account Orbital skips (avoided) is limited, so the button skips it too', () => {
    const list = [acct('home', { quota: LIMITED }), acct('b', { avoided: true, quota: LIMITED }), acct('c')];
    expect(nextFreeAccount(list, 'home', NOW)?.id).toBe('c');
  });
});

describe('limitSwitch (the usage-limit row button)', () => {
  const slugs = ['claude-code', 'codex'];
  it("the same agent's free account comes first", () => {
    const availability = {
      'claude-code': agent('claude-code', [acct('home', { quota: LIMITED, is_default: true }), acct('b')]),
      codex: agent('codex'),
    };
    const r = limitSwitch({ slugs, current: 'claude-code', availability, sessionAccounts: { 'claude-code': 'home' }, now: NOW });
    expect(r?.slug).toBe('claude-code');
    expect(r?.account?.id).toBe('b');
  });

  it('no button when the limit was hit on another account than the session is on now', () => {
    const availability = {
      'claude-code': agent('claude-code', [acct('home', { quota: LIMITED, is_default: true }), acct('b', { quota: LIMITED }), acct('c')]),
    };
    expect(limitSwitch({ slugs, current: 'claude-code', availability, sessionAccounts: { 'claude-code': 'b' }, limitedAccount: 'home', now: NOW })).toBeNull();
    expect(limitSwitch({ slugs, current: 'claude-code', availability, sessionAccounts: { 'claude-code': 'b' }, limitedAccount: 'b', now: NOW })?.account?.id).toBe('c');
  });

  it('no button once the session is on a free account', () => {
    const availability = {
      'claude-code': agent('claude-code', [acct('home', { quota: LIMITED, is_default: true }), acct('b')]),
    };
    expect(limitSwitch({ slugs, current: 'claude-code', availability, sessionAccounts: { 'claude-code': 'b' }, now: NOW })).toBeNull();
  });

  it("every account limited: another agent, judged by that agent's effective account", () => {
    const availability = {
      'claude-code': agent('claude-code', [acct('home', { quota: LIMITED, is_default: true }), acct('b', { quota: LIMITED })]),
      // codex: its default (home) reads fine at agent level, but this session's
      // codex account is x, which is limited — so codex is not offered.
      codex: agent('codex', [acct('home', { is_default: true }), acct('x', { quota: LIMITED })], { quota: snap(10) }),
      cursor: agent('cursor', undefined, { quota: undefined }),
    };
    const r = limitSwitch({
      slugs: ['claude-code', 'codex', 'cursor'], current: 'claude-code', availability,
      sessionAccounts: { 'claude-code': 'home', codex: 'x' }, now: NOW,
    });
    expect(r?.slug).toBe('cursor');
    expect(r?.account).toBeNull();
  });

  it("another agent with several accounts is offered with its effective account", () => {
    const availability = {
      'claude-code': agent('claude-code', [acct('home', { quota: LIMITED, is_default: true }), acct('b', { quota: LIMITED })]),
      codex: agent('codex', [acct('home', { quota: LIMITED }), acct('x', { is_default: true })], { quota: LIMITED }),
    };
    const r = limitSwitch({ slugs, current: 'claude-code', availability, sessionAccounts: { 'claude-code': 'home' }, now: NOW });
    expect(r?.slug).toBe('codex');
    expect(r?.account?.id).toBe('x');
  });

  it('one account per agent: exactly spec 197', () => {
    const availability = {
      'claude-code': agent('claude-code', [acct('home', { is_default: true, quota: LIMITED })], { quota: LIMITED }),
      codex: agent('codex', [acct('home', { is_default: true })]),
    };
    const r = limitSwitch({ slugs, current: 'claude-code', availability, sessionAccounts: {}, now: NOW });
    expect(r).toEqual({ slug: 'codex', account: null });
  });
});
