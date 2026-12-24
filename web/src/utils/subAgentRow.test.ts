// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect } from 'vitest';
import {
  addActionOf, modelTextOf, rowStateOf, sortInstalled, type RowEntry,
} from './subAgentRow';

function entry(over: Partial<RowEntry> = {}): RowEntry {
  return {
    slug: 'claude-code',
    installed: true,
    credentials_configured: true,
    missing_credentials: [],
    supports_login: true,
    ...over,
  };
}

describe('rowStateOf — one signal per row', () => {
  it('a signed-in, ready agent shows nothing but its model', () => {
    expect(rowStateOf(entry())).toEqual({ kind: 'ready' });
  });

  it('signed out with a login: Sign in', () => {
    expect(rowStateOf(entry({ credentials_configured: false }))).toEqual({ kind: 'action', action: 'signin' });
  });

  it('an expired sign-in: Sign in', () => {
    expect(rowStateOf(entry({ auth_expired: true }))).toEqual({ kind: 'action', action: 'signin' });
  });

  it('signed out of an account Orbital has no login for: the reason, no button', () => {
    const e = { supports_login: false, ready: false };
    expect(rowStateOf(entry({ ...e, credentials_configured: false, not_ready: { reason: 'signed_out' } })))
      .toEqual({ kind: 'issue', labelKey: 'agentIssue.signedOut' });
    expect(rowStateOf(entry({ ...e, auth_expired: true, credential_state: 'unknown', not_ready: { reason: 'auth_expired' } })))
      .toEqual({ kind: 'issue', labelKey: 'agentIssue.authExpired' });
  });

  it('codex (API-key flow) signed out: Sign in', () => {
    expect(rowStateOf(entry({ slug: 'codex', supports_login: false, credentials_configured: false })))
      .toEqual({ kind: 'action', action: 'signin' });
  });

  it('an Orbital-held key that is missing: Sign in (opens the key field)', () => {
    const e = entry({
      slug: 'keyed', supports_login: false, credentials_configured: false,
      credentials: [{ key: 'K', type: 'secret', required: true }],
    });
    expect(rowStateOf(e)).toEqual({ kind: 'action', action: 'signin' });
  });

  it('every Orbital-held key optional (dsh): no sign-in signal', () => {
    const e = entry({
      slug: 'dsh', supports_login: false, credentials_configured: false,
      credentials: [{ key: 'K', type: 'secret', required: false }],
    });
    expect(rowStateOf(e)).toEqual({ kind: 'ready' });
  });

  it('too old with an updater: Update, which outranks sign-in', () => {
    expect(rowStateOf(entry({ update_needed: true, credentials_configured: false })))
      .toEqual({ kind: 'action', action: 'update' });
  });

  it('too old without an updater: the short label, no button', () => {
    expect(rowStateOf(entry({ update_needed: true, supports_update: false })))
      .toEqual({ kind: 'issue', labelKey: 'agentIssue.needsUpdate' });
  });

  it('a failed handshake or a chosen file that is gone: Fix', () => {
    expect(rowStateOf(entry({ handshake: { state: 'failed' } }))).toEqual({ kind: 'action', action: 'fix' });
    expect(rowStateOf(entry({ override_missing: true }))).toEqual({ kind: 'action', action: 'fix' });
  });

  it('a region refusal or unknown reason: its short label', () => {
    expect(rowStateOf(entry({ not_ready: { reason: 'region_unavailable' } })))
      .toEqual({ kind: 'issue', labelKey: 'agentIssue.regionUnavailable' });
    expect(rowStateOf(entry({ not_ready: { reason: 'vendor_new_thing' } })))
      .toEqual({ kind: 'issue', labelKey: 'agentIssue.unavailable' });
  });

  it('a sign-in reason with no route here: the label, not a dead button', () => {
    const e = entry({ supports_login: false, credentials_configured: false, not_ready: { reason: 'signed_out' } });
    expect(rowStateOf(e)).toEqual({ kind: 'issue', labelKey: 'agentIssue.signedOut' });
  });

  it('no login route and no daemon verdict: ready', () => {
    expect(rowStateOf(entry({ supports_login: false, credentials_configured: false }))).toEqual({ kind: 'ready' });
  });

  it('Pi: a missing provider credential is a label; unknown still dispatches', () => {
    expect(rowStateOf(entry({ slug: 'pi', credential_state: 'missing' })))
      .toEqual({ kind: 'issue', labelKey: 'agentIssue.keyMissing' });
    expect(rowStateOf(entry({ slug: 'pi', credential_state: 'unknown', credentials_configured: false })))
      .toEqual({ kind: 'ready' });
  });

  it('several accounts: ready while any is signed in, else Sign in', () => {
    const acc = (signed_in: boolean | null, auth_expired = false) => ({ signed_in, auth_expired });
    expect(rowStateOf(entry({ credentials_configured: false, accounts: [acc(false), acc(true)] })))
      .toEqual({ kind: 'ready' });
    expect(rowStateOf(entry({ accounts: [acc(false), acc(true, true)] })))
      .toEqual({ kind: 'action', action: 'signin' });
  });
});

describe('sortInstalled', () => {
  it('puts working agents first, keeping catalogue order within each group', () => {
    const list = [
      entry({ slug: 'a', credentials_configured: false }),
      entry({ slug: 'b' }),
      entry({ slug: 'c', update_needed: true }),
      entry({ slug: 'd' }),
      entry({ slug: 'e', not_ready: { reason: 'region_unavailable' } }),
    ];
    expect(sortInstalled(list).map(e => e.slug)).toEqual(['b', 'd', 'a', 'c', 'e']);
  });
});

describe('modelTextOf', () => {
  const schema = { allowed: ['opus', 'sonnet'], default: 'sonnet', labels: { opus: 'Opus 5.5' } };
  it('names the saved model by its display label', () => {
    expect(modelTextOf(entry({ config: { model: 'opus' }, param_schema: { model: schema } }))).toBe('Opus 5.5');
  });
  it('falls back to the effective default, raw when unlabelled', () => {
    expect(modelTextOf(entry({ config: {}, param_schema: { model: schema } }))).toBe('sonnet');
  });
  it('empty when the CLI picks; null without a model parameter', () => {
    expect(modelTextOf(entry({ config: {}, param_schema: { model: { allowed: null } } }))).toBe('');
    expect(modelTextOf(entry({ param_schema: {} }))).toBeNull();
  });
});

describe('addActionOf', () => {
  it('Install when Orbital installs it here; Fix when the chosen file is gone; else Connect', () => {
    expect(addActionOf(entry({ installed: false, install: { supported: true, state: 'not_installed', platforms: ['macos'] } }))).toBe('install');
    expect(addActionOf(entry({ installed: false, override_missing: true }))).toBe('fix');
    expect(addActionOf(entry({ installed: false }))).toBe('connect');
    expect(addActionOf(entry({ installed: false, install: { supported: false, state: 'not_installed', platforms: ['windows'] } }))).toBe('connect');
  });
});
