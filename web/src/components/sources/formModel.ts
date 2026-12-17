// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Task sources — the catalogue → form model. Every connect form is drawn from
 * the daemon's catalogue entry for its type: the connect method (a CLI
 * account, fixed fields, a QR scan, nothing), the arrival kinds and their
 * params. Pure functions; the components only render what these return.
 */

import type { Locale } from '../../i18n/locales';
import type { CreateBody } from './sourcesApi';
import type { Catalog, CatalogField, CatalogPick, CatalogType, ChoiceItem, QrState, SourceSummary } from './types';

export type Kinds = Record<string, Record<string, unknown>>;

export interface Draft {
  type: string;
  name: string;
  kinds: Kinds;
  /** The pinned CLI account (cli types). */
  account: string | null;
  /** Non-secret field values. */
  config: Record<string, string>;
  /** Secret field values; leave the browser only in the create/reconnect call. */
  secrets: Record<string, string>;
  qrId: string | null;
  qrState: QrState | null;
  /** QR types: the user chose the fields instead. */
  manual: boolean;
  /** E-mail: the server was filled from the address (the user has not typed one). */
  autoServer?: boolean;
  /**
   * A type with a source-level list (calendar: which calendars): the listed
   * values and the ticked ones; 'loading' while it is read; null when it
   * could not be read (connecting then means every one, the default).
   */
  pick?: PickState | 'loading' | null;
}

/** A source-level multi-select: every value listed, and the ticked ones. */
export interface PickState { all: string[]; on: string[] }

export const pickOf = (t: CatalogType): CatalogPick | null => (t.connect.pick?.multi ? t.connect.pick : null);

/** Ticked for a stored value: nothing stored means every listed one; stored ids no longer listed are not shown. */
export function pickState(stored: unknown, items: ChoiceItem[]): PickState {
  const all = items.map((i) => i.value);
  if (!Array.isArray(stored)) return { all, on: [...all] };
  const kept = new Set(stored.filter((x): x is string => typeof x === 'string'));
  return { all, on: all.filter((v) => kept.has(v)) };
}

export function togglePick(p: PickState, value: string): PickState {
  const on = p.on.includes(value) ? p.on.filter((v) => v !== value) : p.all.filter((v) => v === value || p.on.includes(v));
  return { ...p, on };
}

/**
 * What a connect or a change sends: everything ticked is null (no key is
 * stored, so calendars added later are read too, and a PATCH drops an older
 * narrowed list); otherwise the ticked ids, exactly as listed.
 */
export function pickPayload(p: PickState | 'loading' | null | undefined): string[] | null {
  if (!p || p === 'loading') return null;
  if (p.all.every((v) => p.on.includes(v))) return null;
  return p.all.filter((v) => p.on.includes(v));
}

/** The list's groups (a calendar's account), in the order the service lists them. */
export function pickGroups(items: ChoiceItem[]): Array<{ group: string; items: ChoiceItem[] }> {
  const out: Array<{ group: string; items: ChoiceItem[] }> = [];
  for (const it of items) {
    const g = it.group ?? '';
    const hit = out.find((x) => x.group === g);
    if (hit) hit.items.push(it); else out.push({ group: g, items: [it] });
  }
  return out;
}

/** The connect list: my accounts, then my bots (the reader's likely ones first), then the website check. */
const ACCOUNT_ORDER = ['github', 'gitlab', 'jira', 'email', 'calendar'];
const BOT_ORDER: Record<Locale, string[]> = {
  zh: ['feishu', 'dingtalk', 'wecom', 'telegram', 'slack', 'discord'],
  en: ['telegram', 'slack', 'discord', 'feishu', 'dingtalk', 'wecom'],
};

function ordered(types: CatalogType[], order: string[]): CatalogType[] {
  const rank = (t: CatalogType) => { const i = order.indexOf(t.type); return i < 0 ? order.length : i; };
  return [...types].sort((a, b) => rank(a) - rank(b));
}

/**
 * Only what this daemon can run: a type this platform cannot run (calendar
 * off a Mac) or this build has no adapter for is left out, not shown off.
 * `other`: a type registered from outside (the check command) that carries
 * an agent prompt, shown as 自定义 / Custom: its pane is that prompt only.
 */
export function connectGroups(catalog: Catalog | null, locale: Locale) {
  const types = (catalog?.types ?? []).filter((t) => t.available);
  return {
    account: ordered(types.filter((t) => t.family === 'account'), ACCOUNT_ORDER),
    bot: ordered(types.filter((t) => t.family === 'bot'), BOT_ORDER[locale] ?? BOT_ORDER.en),
    check: types.filter((t) => t.family === 'check'),
    other: types.filter((t) => t.family === 'external' && !!t.agent_prompt),
  };
}

export const formFields = (t: CatalogType): CatalogField[] => t.connect.fields ?? [];

/** Fields as rows: a `pair` field shares its row with the next pair field. */
export function fieldRows(fields: CatalogField[]): Array<CatalogField | [CatalogField, CatalogField]> {
  const rows: Array<CatalogField | [CatalogField, CatalogField]> = [];
  for (let i = 0; i < fields.length; i++) {
    const f = fields[i];
    const n = fields[i + 1];
    if (f.pair && n?.pair) { rows.push([f, n]); i++; } else rows.push(f);
  }
  return rows;
}

function kindDefaults(t: CatalogType, key: string): Record<string, unknown> {
  const k = t.kinds.find((x) => x.key === key);
  const out: Record<string, unknown> = {};
  for (const p of k?.params ?? []) if (p.default !== undefined && p.default !== null) out[p.key] = p.default;
  return out;
}

export function initDraft(t: CatalogType): Draft {
  const kinds: Kinds = {};
  for (const k of t.kinds) if (k.default) kinds[k.key] = kindDefaults(t, k.key);
  if (!Object.keys(kinds).length && t.kinds[0]) kinds[t.kinds[0].key] = kindDefaults(t, t.kinds[0].key);
  const config: Record<string, string> = {};
  for (const f of formFields(t)) if (!f.secret && f.default) config[f.key] = f.default;
  return {
    type: t.type, name: '', kinds, account: null, config, secrets: {}, qrId: null, qrState: null, manual: false,
    ...(pickOf(t) ? { pick: 'loading' as const } : {}),
  };
}

/** A kind on or off; the last kind on stays on (a source brings in something). */
export function toggleKind(t: CatalogType, kinds: Kinds, key: string): Kinds {
  if (kinds[key]) {
    if (Object.keys(kinds).length <= 1) return kinds;
    const next = { ...kinds };
    delete next[key];
    return next;
  }
  return { ...kinds, [key]: kindDefaults(t, key) };
}

/** A param of a kind; the params that depend on it are cleared when it changes. */
export function setParam(t: CatalogType, kinds: Kinds, kind: string, param: string, value: unknown): Kinds {
  const cur = kinds[kind] ?? {};
  if (cur[param] === value) return kinds;
  const next: Record<string, unknown> = { ...cur, [param]: value };
  const k = t.kinds.find((x) => x.key === kind);
  for (const p of k?.params ?? []) if (p.depends_on === param) delete next[p.key];
  return { ...kinds, [kind]: next };
}

const filled = (v: unknown) => v !== undefined && v !== null && String(v).trim() !== '';

export function kindsReady(t: CatalogType, kinds: Kinds): boolean {
  const on = Object.keys(kinds);
  if (!on.length) return false;
  return on.every((key) => {
    const k = t.kinds.find((x) => x.key === key);
    return (k?.params ?? []).every((p) => !p.required || filled(kinds[key][p.key]));
  });
}

/** E-mail providers whose IMAP server is known (the prototype's list). */
const MAIL_HOSTS: Record<string, string> = {
  'gmail.com': 'imap.gmail.com', 'googlemail.com': 'imap.gmail.com', 'qq.com': 'imap.qq.com', 'foxmail.com': 'imap.qq.com',
  '163.com': 'imap.163.com', '126.com': 'imap.126.com', 'icloud.com': 'imap.mail.me.com', 'me.com': 'imap.mail.me.com',
  'outlook.com': 'outlook.office365.com', 'hotmail.com': 'outlook.office365.com',
};

export function setField(t: CatalogType, d: Draft, key: string, value: string): Draft {
  const f = formFields(t).find((x) => x.key === key);
  if (f?.secret) return { ...d, secrets: { ...d.secrets, [key]: value } };
  const config = { ...d.config, [key]: value };
  let autoServer = d.autoServer;
  if (t.type === 'email' && key === 'acct') {
    const host = MAIL_HOSTS[value.split('@')[1]?.trim().toLowerCase() ?? ''];
    if (host && (!filled(d.config.server) || d.autoServer)) { config.server = host; autoServer = true; }
  }
  if (t.type === 'email' && key === 'server') autoServer = false;
  return { ...d, config, autoServer };
}

export function usesQr(t: CatalogType, d: Pick<Draft, 'manual'>): boolean {
  return t.connect.method === 'qr' && !d.manual;
}

/** The host of a website address as typed (`shop.acme.com`, `https://…/x`). */
export function websiteHost(v: string | undefined | null): string {
  const s = String(v ?? '').trim().replace(/^[a-z][a-z0-9+.-]*:\/\//i, '');
  return s.split(/[/?#]/)[0].trim();
}

export function fieldsReady(t: CatalogType, d: Draft): boolean {
  return formFields(t).every((f) => f.optional || filled(f.secret ? d.secrets[f.key] : d.config[f.key]));
}

export function draftReady(t: CatalogType, d: Draft): boolean {
  if (!kindsReady(t, d.kinds)) return false;
  if (pickOf(t)) {
    if (d.pick === 'loading') return false;
    // A listed one must stay ticked; no list (unreadable, or none) connects every one.
    if (d.pick && d.pick.all.length > 0 && d.pick.on.length === 0) return false;
  }
  switch (t.connect.method) {
    case 'cli_account': return filled(d.account);
    case 'qr': return usesQr(t, d) ? d.qrState === 'done' && !!d.qrId : fieldsReady(t, d);
    case 'fields':
      if (t.family === 'check' && !websiteHost(d.config.url)) return false;
      return fieldsReady(t, d);
    default: return true;
  }
}

/** The values a create (or reconnect) sends: only what was filled. */
export function credentials(t: CatalogType, d: Draft): { config: Record<string, unknown>; secrets: Record<string, string> } {
  const config: Record<string, unknown> = {};
  const secrets: Record<string, string> = {};
  if (!usesQr(t, d)) {
    for (const f of formFields(t)) {
      const v = (f.secret ? d.secrets[f.key] : d.config[f.key]) ?? '';
      if (!filled(v)) continue;
      if (f.secret) secrets[f.key] = v.trim();
      else config[f.key] = v.trim();
    }
  }
  if (t.family === 'check' && typeof config.url === 'string' && !/^[a-z][a-z0-9+.-]*:\/\//i.test(config.url)) {
    config.url = `https://${config.url}`;
  }
  return { config, secrets };
}

export function createBody(t: CatalogType, d: Draft): CreateBody {
  const { config, secrets } = credentials(t, d);
  const pick = pickOf(t);
  if (pick) config[pick.key] = pickPayload(d.pick);
  return {
    type: t.type,
    name: d.name.trim(),
    kinds: d.kinds,
    account: t.connect.method === 'cli_account' ? d.account : null,
    config,
    secrets,
    qr_id: usesQr(t, d) ? d.qrId : null,
    instruction: '',
  };
}

/**
 * Which control a refusal marks: a form field, the CLI account, or a kind's
 * param (repo, label, folder); null when it names none (the line then sits
 * by the button).
 */
export function markedField(t: CatalogType, field: string | null): string | null {
  if (!field) return null;
  if (formFields(t).some((f) => f.key === field)) return field;
  if (field === 'account' && t.connect.method === 'cli_account') return field;
  if (t.kinds.some((k) => k.params.some((p) => p.key === field))) return field;
  return null;
}

/** The catalogue key of a verify failure's line under the field (or the form). */
export function verifyMessageKey(type: string, reason: string | null, secretField: boolean) {
  switch (reason) {
    case 'rejected': return type === 'email' ? 'sources.verify.login' : secretField ? 'sources.verify.token' : 'sources.verify.rejected';
    case 'not_found': return 'sources.verify.notFound';
    case 'signed_out': return 'sources.verify.signedOut';
    case 'cli_missing': return 'sources.verify.cliMissing';
    case 'permission': return 'sources.verify.permission';
    case 'unreachable': return 'sources.verify.unreachable';
    case 'invalid': return 'sources.verify.invalid';
    default: return 'sources.verify.error';
  }
}

/** How often a check command checks, typed in minutes (a minute to a day,
 *  the daemon's bounds); saved on blur or Enter. */
export const MIN_INTERVAL_MIN = 1;
export const MAX_INTERVAL_MIN = 1440;

export function minutesOf(intervalS: number | null | undefined): number {
  return Math.max(MIN_INTERVAL_MIN, Math.round((intervalS ?? 300) / 60));
}

/** The typed minutes as seconds to save, or null when nothing valid changed. */
export function intervalToSave(typed: string, currentS: number | null | undefined): number | null {
  const n = Math.round(Number(typed.trim()));
  if (!typed.trim() || !Number.isFinite(n)) return null;
  const mins = Math.min(MAX_INTERVAL_MIN, Math.max(MIN_INTERVAL_MIN, n));
  return mins === minutesOf(currentS) ? null : mins * 60;
}

/** Registered from outside and never switched on: waiting for the user. */
export const isWaitingNew = (s: Pick<SourceSummary, 'is_new' | 'on'>) => s.is_new && !s.on;

/**
 * The list's order: the sources that arrived new first (connected order
 * within), then the rest. `group` is every id seen new while the panel is
 * open, so switching one on does not make its row jump away.
 */
export function listOrder<T extends { id: string }>(list: readonly T[], group: ReadonlySet<string>): T[] {
  return [...list.filter((s) => group.has(s.id)), ...list.filter((s) => !group.has(s.id))];
}
