// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * What one compact row on Global Settings → Sub-agents says (2026-12-14
 * layout): a working agent shows its model and nothing else; an agent that
 * needs something shows ONE button — Sign in, Update or Fix — and that button
 * is the only status signal. A not-ready reason with no action the page can
 * take shows its short label instead (utils/agentIssue).
 *
 * Kept pure so the mapping and the sort are tested on their own; the
 * component only renders what these return.
 */

import type { StringKey } from '../i18n/strings';
import { issueLabelKey, notReadyOf, type NotReady } from './agentIssue';

/** The subset of the /settings/sub-agents entry these rules read. */
export interface RowEntry {
  slug: string;
  installed: boolean;
  credentials_configured: boolean;
  missing_credentials?: string[];
  supports_login?: boolean;
  update_needed?: boolean;
  supports_update?: boolean;
  override_missing?: boolean;
  auth_expired?: boolean;
  credential_state?: 'configured' | 'missing' | 'unknown' | null;
  credentials?: Array<{
    key: string;
    type?: string | null;
    required?: boolean;
    has_setup_command?: boolean;
  }>;
  handshake?: { state: string } | null;
  not_ready?: NotReady | null;
  accounts?: Array<{ signed_in: boolean | null; auth_expired: boolean }>;
  install?: { supported: boolean; state: string; platforms?: string[] };
  config?: Record<string, string>;
  param_schema?: Record<string, {
    allowed: string[] | null;
    default?: string | null;
    labels?: Record<string, string> | null;
  }>;
}

export type RowAction = 'signin' | 'update' | 'fix';

export type RowState =
  | { kind: 'ready' }
  | { kind: 'action'; action: RowAction }
  | { kind: 'issue'; labelKey: StringKey };

/** Sub-agents that ALSO accept an API key via stdin (codex). They keep the
 *  interactive login too: for codex that is the ChatGPT sign-in. */
export const API_KEY_LOGIN_SLUGS = new Set<string>(['codex']);

/** The credentials the card can take a value for: manifest-declared secrets
 *  the agent's own CLI does not ingest. Falls back to the required-and-missing
 *  keys on daemons that don't declare credentials. */
export function credentialFieldsFor<C extends { key: string; type?: string | null; required?: boolean; has_setup_command?: boolean }>(
  entry: { credentials?: C[]; missing_credentials?: string[] },
): Array<C | { key: string; required: boolean; configured: boolean }> {
  if (entry.credentials && entry.credentials.length > 0) {
    return entry.credentials.filter(
      c => (c.type ?? 'secret') === 'secret' && c.has_setup_command !== true,
    );
  }
  return (entry.missing_credentials ?? []).map(key => ({ key, required: true, configured: false }));
}

/** Orbital holds the key itself: no login flow, no CLI credential store. */
export function usesManagedCredentials(entry: RowEntry): boolean {
  return entry.supports_login === false
    && !API_KEY_LOGIN_SLUGS.has(entry.slug)
    && credentialFieldsFor(entry).length > 0;
}

/** Every Orbital-held key optional (dsh on its own providers). */
export function keyOptional(entry: RowEntry): boolean {
  return usesManagedCredentials(entry)
    && credentialFieldsFor(entry).every(f => f.required === false);
}

/** Is there a sign-in route the page can open (a login, an API key form, an
 *  Orbital-held key field)? */
function hasSignInRoute(entry: RowEntry): boolean {
  return entry.supports_login !== false
    || API_KEY_LOGIN_SLUGS.has(entry.slug)
    || usesManagedCredentials(entry);
}

/** Reasons the row answers from the entry's own fields. Any other not-ready
 *  reason (a region refusal, a missing dependency, an unknown one) is shown
 *  as its label. */
const SIGN_IN_REASONS = new Set(['signed_out', 'key_missing', 'auth_expired']);

/** What an installed agent's row shows on its right-hand side. */
export function rowStateOf(entry: RowEntry): RowState {
  const issue = notReadyOf(entry.not_ready);

  // Too old to drive: the updater, when the manifest declares one.
  if (entry.update_needed === true || issue?.reason === 'update_needed') {
    return entry.supports_update === false
      ? { kind: 'issue', labelKey: 'agentIssue.needsUpdate' }
      : { kind: 'action', action: 'update' };
  }
  // Found but it did not answer, or the file the user chose is gone.
  if (entry.handshake?.state === 'failed' || entry.override_missing === true
      || issue?.reason === 'handshake_failed') {
    return { kind: 'action', action: 'fix' };
  }

  const signIn = signInStateOf(entry);
  if (signIn) return signIn;

  if (issue) {
    if (SIGN_IN_REASONS.has(issue.reason)) {
      return hasSignInRoute(entry)
        ? { kind: 'action', action: 'signin' }
        : { kind: 'issue', labelKey: issueLabelKey(issue.reason) };
    }
    return { kind: 'issue', labelKey: issueLabelKey(issue.reason) };
  }
  return { kind: 'ready' };
}

/** The sign-in part of the mapping; null when signed in (or nothing to say). */
function signInStateOf(entry: RowEntry): RowState | null {
  // Pi: the credential follows the configured model's provider. Orbital has
  // no login for it; the opened row says where to set it up.
  if (entry.credential_state) {
    return entry.credential_state === 'missing'
      ? { kind: 'issue', labelKey: 'agentIssue.keyMissing' }
      : null;
  }
  const accounts = entry.accounts ?? [];
  if (accounts.length >= 2) {
    // Spec 212: one signal per agent — at least one account signed in.
    return accounts.some(a => a.signed_in && !a.auth_expired)
      ? null
      : { kind: 'action', action: 'signin' };
  }
  if (usesManagedCredentials(entry)) {
    if (keyOptional(entry) || entry.credentials_configured) return null;
    return { kind: 'action', action: 'signin' };
  }
  const authExpired = entry.auth_expired === true && entry.credentials_configured;
  if (authExpired) {
    return entry.supports_login !== false
      ? { kind: 'action', action: 'signin' }
      : { kind: 'issue', labelKey: 'agentIssue.authExpired' };
  }
  if (!entry.credentials_configured) {
    if (entry.supports_login !== false || API_KEY_LOGIN_SLUGS.has(entry.slug)) {
      return { kind: 'action', action: 'signin' };
    }
    // No route here: only the daemon's own verdict may call it a problem.
    const issue = notReadyOf(entry.not_ready);
    return issue ? { kind: 'issue', labelKey: issueLabelKey(issue.reason) } : null;
  }
  return null;
}

/** Working agents first, then the ones that need something; the daemon's
 *  (catalogue) order within each group. */
export function sortInstalled<E extends RowEntry>(entries: readonly E[]): E[] {
  return entries
    .map((entry, i) => ({ entry, i, needs: rowStateOf(entry).kind === 'ready' ? 0 : 1 }))
    .sort((a, b) => a.needs - b.needs || a.i - b.i)
    .map(x => x.entry);
}

/** What the row says in the model slot: the saved model's display name, ''
 *  when it runs on the CLI's default, null when the agent has no model
 *  parameter. */
export function modelTextOf(entry: RowEntry): string | null {
  const schema = entry.param_schema?.model;
  if (!schema) return null;
  const value = entry.config?.model || schema.default || '';
  if (!value) return '';
  return schema.labels?.[value] ?? value;
}

/** The button on a not-installed row ("Add more"): Orbital's own install,
 *  Fix for a chosen file that is gone, Connect otherwise. */
export type AddAction = 'install' | 'fix' | 'connect';

export function addActionOf(entry: RowEntry): AddAction {
  if (entry.install?.supported === true) return 'install';
  if (entry.override_missing === true) return 'fix';
  return 'connect';
}
