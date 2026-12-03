// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Spec 074 — the composer pin control. The sticky selection IS the session's
// sub-agent pin: choosing a worker PATCHes `pinned_target`, and while pinned
// every composer send dispatches straight to that worker with zero
// management-agent turns. Selecting Orbital (the manager) back is the unpin.
//
// Design (aligned 2026-08-31 via the "Composer Pin Header" mockup): a
// permanent logo-only mark fused to the input row's left edge — Orbital's own
// mark at rest, the pinned agent's mark while pinned. Colorless chrome: no
// tint, no name; identity comes from the avatar itself, the tooltip, and the
// "Message {agent}…" placeholder. Hidden entirely when no sub-agents are
// installed: zero surface for users without workers.
//
// Spec 099 (approved mockup, 2026-09-27): each row carries an availability
// dot and, for claude-code / codex, what is left of the subscription's
// 5-hour window (weekly when tighter). A hover card beside the menu shows
// every window with reset times; phones get both windows stacked in the row
// instead. The collapsed control stays colorless — it only gains a corner
// dot when the pinned worker needs attention (low, limited, not ready,
// running). Hovering the collapsed control shows no usage card (2026-12-01):
// the composer's weekly usage ring beside it (WeeklyUsageRing) carries it.
//
// Keyless onboarding (2026-10-21): with no API key Orbital's own agent cannot
// run. Its row stays first but says "API key required", and choosing it opens
// Global Settings at the LLM cards instead of unpinning onto a manager that
// would only fail.

// Layout 2b (2026-11-29): in the composer the control is the agent picker on
// the left of the composer's control row — the agent's logo and name (Orbital
// at rest) with a chevron, a quiet pill like the row's other controls. The
// name gives way to the logo alone on a narrow composer. The model + thinking
// choice that spec 149 put on each row's second line moved to its own control
// on the right of the row (ComposerModelPicker), so rows are name + usage
// again.

import {
  memo, useEffect, useLayoutEffect, useRef, useState,
  type KeyboardEvent as ReactKeyboardEvent, type ReactNode,
} from 'react';
import { ChevronDown } from 'lucide-react';
import MessageAvatar from './MessageAvatar';
import { getAgentIcon } from '../utils/agentIcons';
import { COMPOSER_DD } from './composerControls';
import { useT } from '../i18n/useT';
import { useLocale } from '../i18n/LocaleContext';
import {
  refreshAgentAvailability,
  useAgentAvailability,
} from '../hooks/useAgentAvailability';
import {
  ageParts,
  formatResetTime,
  leftTone,
  relativeParts,
  statusDot,
  summarizeQuota,
  windowLeft,
  type DotColor,
  type QuotaTone,
  type ShownWindow,
} from '../utils/quotaDisplay';
import type { AgentAvailability, QuotaWindowKind } from '../types';

/** The rows of an open composer menu a key can land on, in order: its
 *  options / menu items, minus disabled ones. */
export function menuRows(menu: HTMLElement | null): HTMLElement[] {
  if (!menu) return [];
  return [...menu.querySelectorAll<HTMLElement>('[role="option"], [role="menuitemradio"], [role="menuitem"]')]
    .filter((el) => !(el as HTMLButtonElement).disabled);
}

/** Where Up / Down / Home / End take the focus among `rows` (Up and Down
 *  wrap; with the focus outside the rows, Down starts at the first and Up at
 *  the last). Null for any other key, or no rows. */
export function nextMenuRow(rows: HTMLElement[], key: string): HTMLElement | null {
  if (rows.length === 0) return null;
  const at = rows.indexOf(document.activeElement as HTMLElement);
  switch (key) {
    case 'ArrowDown': return rows[at < 0 ? 0 : (at + 1) % rows.length];
    case 'ArrowUp': return rows[at < 0 ? rows.length - 1 : (at - 1 + rows.length) % rows.length];
    case 'Home': return rows[0];
    case 'End': return rows[rows.length - 1];
    default: return null;
  }
}
import { issueLabelKey, notReadyOf } from '../utils/agentIssue';
import BetaBadge from './BetaBadge';

/** Result of resolving one composer send against the session pin. */
export interface ResolvedSendTarget {
  /** Slug to dispatch to, or undefined for the management agent. */
  target?: string;
  /** Message text, always verbatim — a leading `@slug` is ordinary text. */
  content: string;
  /** True whenever `target` is set: the sticky dropdown pin is the composer's
   *  only direct-to-worker send (spec 091). The backend maps every `target`
   *  send to initiator="user_pinned" — the wake-suppressed dispatch class. */
  pinned: boolean;
}

/**
 * Target resolution (spec 091, replacing spec 074 §3.2's @mention
 * precedence): the sticky pin applies, otherwise the management agent. There
 * is no `@` parse. `@codex do X` sent to Orbital is an ordinary request for
 * Orbital to dispatch (its supervised path); sent while pinned, it reaches
 * the pinned worker as typed. Switching who you talk to is the dropdown.
 */
export function resolveSendTarget(
  text: string,
  pinnedTarget: string | null | undefined,
): ResolvedSendTarget {
  if (pinnedTarget) {
    return { target: pinnedTarget, content: text, pinned: true };
  }
  return { target: undefined, content: text, pinned: false };
}

interface PinTargetSelectProps {
  /** Installed sub-agents (App-level `/agents/available`, built-in excluded). */
  agents: Array<{ slug: string; name: string; beta?: boolean }>;
  /** Currently pinned slug, or null when talking to Orbital (the manager). */
  value: string | null;
  /** Fired with the new slug, or null when Orbital is selected (unpin). */
  onChange: (slug: string | null) => void;
  disabled?: boolean;
  /**
   * Spec 079 — where this control is mounted.
   *
   * `'composer'` (the default, and ChatView's only spelling) is the agent
   * picker in the composer's control row (layout 2b): logo + name + chevron,
   * and a menu that opens upward off a control sitting at the bottom of the
   * viewport.
   *
   * `'standalone'` is the same menu as an ordinary inline form control — a
   * self-contained bordered pill that claims no space it wasn't given. Used by
   * the queue composer's option row and the automation form, neither of which
   * sits in the composer's control row.
   */
  variant?: 'composer' | 'standalone';
  /** Accessible name + tooltip for the manager (unassigned) state. Defaults to
   *  the chat pin's wording; the queue and automation surfaces say "runs this"
   *  rather than "talking to". */
  managerLabel?: string;
  /** Spec 099: slugs with an open turn in this session (from the shared
   *  useSubAgentStatus pipeline) — their dot pulses green. */
  runningSlugs?: readonly string[];
  /**
   * The project's management agent has a key (`project.manager_ready`).
   * Default true. When false the Orbital row carries an "API key required"
   * pill and choosing it opens Global Settings → LLM (the
   * `open-global-settings` event, detail.section 'llm') instead of
   * calling onChange(null).
   */
  managerReady?: boolean;
  'data-testid'?: string;
}

const MENU_ROW =
  'w-full flex items-center gap-2.5 px-3 py-2 text-body text-primary text-left ' +
  'hover:bg-card-hover/50 max-md:min-h-[52px]';

const ELEVATED = 'surface-float-pop';

/** Agents whose subscription quota Orbital can read (spec 099 §2.1). */
const QUOTA_SLUGS = new Set(['claude-code', 'codex']);

type T = ReturnType<typeof useT>;

// ---------------------------------------------------------------------------
// Dot
// ---------------------------------------------------------------------------

const DOT_FILL: Record<DotColor, string> = {
  green: 'bg-success text-success',
  amber: 'bg-warning text-warning',
  red: 'bg-error text-error',
  grey: 'bg-card shadow-[inset_0_0_0_1.5px_var(--color-muted)]',
};

const DOT_LABEL = {
  green: 'pinAgent.status.running',
  amber: 'pinAgent.status.low',
  red: 'pinAgent.status.limited',
  grey: 'pinAgent.status.needsLogin',
} as const;

function StatusDot({ color, pulse, testId, t, small = false }: {
  color: DotColor; pulse: boolean; testId: string; t: T; small?: boolean;
}) {
  return (
    <span
      data-testid={testId}
      data-color={color}
      data-pulse={pulse ? 'true' : 'false'}
      role="img"
      aria-label={t(DOT_LABEL[color])}
      className={`absolute rounded-full border-2 border-card box-content ${
        small ? '-right-[3px] -bottom-[3px] w-[7px] h-[7px]' : '-right-[3px] -bottom-[3px] w-[9px] h-[9px]'
      } ${DOT_FILL[color]}`}
    >
      {pulse && (
        <span
          aria-hidden
          className="absolute -inset-[3px] rounded-full border-2 border-current
                     motion-safe:animate-ping [animation-duration:1.6s] motion-reduce:opacity-40"
        />
      )}
    </span>
  );
}

function AvatarWithDot({ slug, dot, dotTestId, t, decorative = false }: {
  slug?: string;
  dot: { color: DotColor; pulse: boolean } | null;
  dotTestId: string;
  t: T;
  /** Inside a menu option the row's own text names it: the logo's alt (the
   *  slug) and the dot's label would only repeat it, slug first. */
  decorative?: boolean;
}) {
  return (
    <div className="relative shrink-0" aria-hidden={decorative || undefined}>
      <MessageAvatar variant="agent" agentHandle={slug} />
      {dot && <StatusDot {...dot} testId={dotTestId} t={t} />}
    </div>
  );
}

/**
 * The composer control's mark (layout 2b): the agent's logo at 18px, on the
 * logo tile in dark mode, with the attention dot in its corner. `pin-mark`
 * carries the handle (absent = Orbital) for tests and tooling.
 */
function MarkWithDot({ slug, dot, t }: {
  slug?: string;
  dot: { color: DotColor; pulse: boolean } | null;
  t: T;
}) {
  const icon = getAgentIcon(slug || 'orbital');
  const [failed, setFailed] = useState(false);
  return (
    <span className="relative flex shrink-0">
      <span
        data-testid="pin-mark"
        data-agent-handle={slug}
        className="grid h-[18px] w-[18px] place-items-center overflow-hidden rounded-[5px] dark:bg-logo-tile dark:p-[2px]"
        style={icon.src && !failed ? undefined : { backgroundColor: icon.color }}
      >
        {icon.src && !failed ? (
          <img src={icon.src} alt="" onError={() => setFailed(true)} className="h-full w-full object-contain" />
        ) : (
          <span className="text-[8px] font-semibold leading-none text-white">{icon.monogram}</span>
        )}
      </span>
      {dot && <StatusDot {...dot} testId="pin-control-dot" t={t} small />}
    </span>
  );
}

// ---------------------------------------------------------------------------
// Row usage text
// ---------------------------------------------------------------------------

type LineTone = 'ok' | 'low' | 'out' | 'muted';
interface Line { text: string; tone: LineTone }

const LINE_CLASS: Record<LineTone, string> = {
  ok: 'text-secondary',
  low: 'text-warning-text',
  out: 'text-error-text',
  muted: 'text-secondary',
};

function windowText(w: ShownWindow, t: T): string {
  return t('pinAgent.quota.left', {
    window: t(w.kind === 'weekly' ? 'pinAgent.quota.window.weekly' : 'pinAgent.quota.window.fiveHour'),
    n: w.left,
  });
}

/** [top line, optional second line]: the desktop row shows the first, a
 *  phone row stacks both (no hover to hide the other window behind). */
function usageLines(
  slug: string, info: AgentAvailability | undefined, now: number,
  t: T, locale: 'en' | 'zh',
): Line[] {
  if (!info) return [];
  // Spec 116 D4: "needs update" BEFORE the generic not-ready branch — a CLI
  // too old to know `auth status` reads as signed-out too, and the user
  // must hear "update", not "login".
  if (info.update_needed) return [{ text: t('pinAgent.status.needsUpdate'), tone: 'ok' }];
  if (info.ready === false) return [{ text: notReadyLine(info, t), tone: 'ok' }];
  const s = summarizeQuota(info.quota, now);
  // Spec 197: any agent can be limited (from its own failed turn); only the
  // two with a quota reading say anything else.
  if (!QUOTA_SLUGS.has(slug) && s.kind !== 'limited') return [];
  if (s.kind === 'none') return [{ text: t('pinAgent.quota.noReading'), tone: 'muted' }];
  if (s.kind === 'stale') return [{ text: t('pinAgent.quota.noCurrent'), tone: 'muted' }];
  const second = (o: ShownWindow | null): Line[] =>
    o ? [{ text: windowText(o, t), tone: 'muted' }] : [];
  if (s.kind === 'limited') {
    const text = s.resetsAt
      ? t('pinAgent.quota.limitReached', { time: formatResetTime(s.resetsAt, now, locale) })
      : t('pinAgent.quota.limitReachedNoTime');
    return [{ text, tone: 'out' }, ...second(s.other)];
  }
  return [{ text: windowText(s.shown, t), tone: s.tone }, ...second(s.other)];
}

// ---------------------------------------------------------------------------
// Hover card
// ---------------------------------------------------------------------------

const CARD_WINDOWS: Array<[QuotaWindowKind, Parameters<T>[0]]> = [
  ['five_hour', 'pinAgent.card.window.fiveHour'],
  ['weekly', 'pinAgent.card.window.weekly'],
  ['weekly_opus', 'pinAgent.card.window.weeklyOpus'],
  ['weekly_sonnet', 'pinAgent.card.window.weeklySonnet'],
];

const BAR_FILL: Record<QuotaTone, string> = {
  ok: 'bg-accent', low: 'bg-warning', out: 'bg-error',
};

const titleCase = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

function unitText(unit: 'minutes' | 'hours' | 'days', n: number, prefix: 'age' | 'in', t: T) {
  return t(`pinAgent.quota.${prefix}.${unit}` as Parameters<T>[0], { n });
}

/** The row's line for a not-ready agent: the daemon's reason when it gave
 *  one (a region refusal is not a missing login), "needs login" from an
 *  older daemon. */
function notReadyLine(info: AgentAvailability, t: T): string {
  const issue = notReadyOf(info.not_ready);
  if (!issue || issue.reason === 'signed_out') return t('pinAgent.status.needsLogin');
  return t(issueLabelKey(issue.reason));
}

/** The hover card's body for a not-ready agent: the sign-in sentence for a
 *  missing login (or an older daemon), else the short label and the
 *  vendor's own words under it. */
function notReadyCardBody(
  info: AgentAvailability, name: string, t: T, note: (text: string) => ReactNode,
): ReactNode {
  const issue = notReadyOf(info.not_ready);
  if (!issue || issue.reason === 'signed_out') return note(t('pinAgent.card.needsLogin', { name }));
  return (
    <>
      <p className="m-0 text-caption text-warning-text" data-testid="pin-card-issue">{t(issueLabelKey(issue.reason))}</p>
      {issue.detail && <p className="m-0 text-caption text-secondary break-words">{issue.detail}</p>}
    </>
  );
}

function hasCard(slug: string | null, info: AgentAvailability | undefined): boolean {
  if (!slug || !info) return false;
  return info.update_needed === true || info.ready === false
    || QUOTA_SLUGS.has(slug) || slug === 'cursor';
}

/** The usage card: the pin menu's hover card, and the composer's weekly
 *  usage ring's (WeeklyUsageRing). */
export function QuotaCard({ slug, name, info, now, t, locale }: {
  slug: string; name: string; info: AgentAvailability; now: number;
  t: T; locale: 'en' | 'zh';
}) {
  const shell = (header: ReactNode, body: ReactNode) => (
    <div
      role="tooltip"
      data-testid="pin-quota-card"
      className={`${ELEVATED} w-[300px] px-3.5 py-3 flex flex-col gap-2.5 text-left`}
    >
      <div className="flex items-center gap-2">{header}</div>
      {body}
    </div>
  );
  const note = (text: string) => <p className="m-0 text-caption text-secondary">{text}</p>;

  if (info.update_needed || info.ready === false) {
    return shell(
      <>
        <AvatarWithDot slug={slug} dot={{ color: 'grey', pulse: false }} dotTestId="pin-card-dot" t={t} />
        <b className="text-body font-medium">{name}</b>
      </>,
      info.update_needed
        ? note(t('pinAgent.card.needsUpdate', {
            name,
            version: info.version?.match(/\d+\.\d+\.\d+/)?.[0] ?? info.version ?? '?',
            min: info.min_version ?? '?',
          }))
        : notReadyCardBody(info, name, t, note),
    );
  }
  if (!QUOTA_SLUGS.has(slug)) {
    return shell(
      <>
        <MessageAvatar variant="agent" agentHandle={slug} />
        <b className="text-body font-medium">{name}</b>
      </>,
      note(t('pinAgent.card.cursor')),
    );
  }

  const quota = info.quota;
  const header = (
    <>
      <MessageAvatar variant="agent" agentHandle={slug} />
      <b className="text-body font-medium">{t('pinAgent.card.usage', { name })}</b>
      {quota?.plan && (
        <span className="ml-auto text-micro text-secondary">
          {t('pinAgent.card.plan', { plan: titleCase(quota.plan) })}
        </span>
      )}
    </>
  );
  if (!quota) {
    return shell(header, note(t(slug === 'codex'
      ? 'pinAgent.card.noReadingCodex' : 'pinAgent.card.noReadingClaude')));
  }

  const blocks = CARD_WINDOWS.flatMap(([kind, labelKey]) => {
    const w = quota.windows?.find((x) => x.kind === kind);
    if (!w) return [];
    const left = windowLeft(w, now);
    const resets = w.resets_at ? new Date(w.resets_at) : null;
    const time = resets ? formatResetTime(resets, now, locale) : null;
    let sub: string;
    if (left === null) sub = t('pinAgent.card.void');
    else if (left <= 0 && time) sub = t('pinAgent.card.reached', { time });
    else if (time && resets) {
      const rel = relativeParts(resets, now);
      sub = rel
        ? t('pinAgent.card.remainRel', { n: left, time, rel: unitText(rel.unit, rel.n, 'in', t) })
        : t('pinAgent.card.remain', { n: left, time });
    } else sub = t('pinAgent.card.remainNoReset', { n: left });
    const tone = left === null ? 'ok' : leftTone(left);
    return [(
      <div key={kind} className="flex flex-col gap-1">
        <div className="flex justify-between gap-2 text-caption">
          <b className="font-medium">{t(labelKey)}</b>
          <span className="text-secondary tabular-nums">{left === null ? '—' : `${left}%`}</span>
        </div>
        <div className="h-1.5 rounded-[3px] bg-card-hover overflow-hidden">
          <i
            className={`block h-full rounded-[3px] ${BAR_FILL[tone]}`}
            style={{ width: `${left ?? 0}%` }}
          />
        </div>
        <div className="text-micro text-secondary tabular-nums">{sub}</div>
      </div>
    )];
  });

  const age = ageParts(quota.observed_at, now);
  const fromReply = slug === 'claude-code';
  const footer = age === null ? null : age.unit === 'now'
    ? t(fromReply ? 'pinAgent.card.updatedNowReply' : 'pinAgent.card.updatedNow')
    : t(fromReply ? 'pinAgent.card.updatedAgoReply' : 'pinAgent.card.updatedAgo',
      { ago: unitText(age.unit, age.n, 'age', t) });

  return shell(header, (
    <>
      {blocks}
      {footer && (
        <div className="text-micro text-secondary border-t border-border pt-2">{footer}</div>
      )}
    </>
  ));
}

/** Date.now(), re-read every 30 s while `active` (ages, reset voiding). */
export function useNow(active: boolean): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    setNow(Date.now());
    const id = setInterval(() => setNow(Date.now()), 30_000);
    return () => clearInterval(id);
  }, [active]);
  return active ? now : Date.now();
}

function PinTargetSelect({
  agents,
  value,
  onChange,
  disabled,
  variant = 'composer',
  managerLabel,
  runningSlugs,
  managerReady = true,
  'data-testid': testId,
}: PinTargetSelectProps) {
  const t = useT();
  const { locale } = useLocale();
  const [open, setOpen] = useState(false);
  // The composer can sit far enough right that the menu and the card beside it
  // run off a narrow window. Slide them back on screen, as far as the left edge
  // allows. Every render: which card shows changes the width.
  const menuWrapRef = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const wrap = menuWrapRef.current;
    if (!wrap) return;
    wrap.style.transform = '';
    const { left, right } = wrap.getBoundingClientRect();
    const shift = Math.min(right - (window.innerWidth - 8), left - 8);
    if (shift > 0) wrap.style.transform = `translateX(-${shift}px)`;
  });
  // Whose hover card shows while the menu is open (defaults to the pinned
  // worker's).
  const [cardFor, setCardFor] = useState<string | null>(null);
  const availability = useAgentAvailability();
  const now = useNow(open);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  // Arrow keys on the closed trigger open the menu and land on a row
  // ('selected', or 'last' for ArrowUp) once it has rendered.
  const [focusOnOpen, setFocusOnOpen] = useState<'selected' | 'last' | null>(null);
  useEffect(() => {
    if (!open || !focusOnOpen) return;
    const rows = menuRows(listRef.current);
    const target = focusOnOpen === 'last'
      ? rows[rows.length - 1]
      : rows.find((r) => r.getAttribute('aria-selected') === 'true') ?? rows[0];
    target?.focus();
    setFocusOnOpen(null);
  }, [open, focusOnOpen]);

  useEffect(() => {
    if (!open) return;
    const onDocMouseDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) setOpen(false);
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      // Esc from inside the control hands the focus back to the trigger (the
      // focused row is about to unmount, which would drop it on <body>).
      if (rootRef.current?.contains(document.activeElement)) triggerRef.current?.focus();
      setOpen(false);
    };
    document.addEventListener('mousedown', onDocMouseDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onDocMouseDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [open]);

  // No sub-agents installed → no pin surface at all.
  if (agents.length === 0) return null;

  // A stale pin (agent uninstalled since) still renders so the user can see
  // and clear it — the avatar lookup falls back to a monogram badge, and the
  // menu appends a bare-slug row instead of silently showing Orbital while
  // the session is actually still pinned.
  const known = agents.some((a) => a.slug === value);
  const pinnedName = value ? (agents.find((a) => a.slug === value)?.name ?? value) : null;

  const pick = (slug: string | null) => {
    setOpen(false);
    if (slug === null && !managerReady) {
      // Unpinning onto a manager with no key would only fail; send the user
      // to where the key goes. App's listener scrolls to the cards block.
      window.dispatchEvent(
        new CustomEvent('open-global-settings', { detail: { section: 'llm' } }),
      );
      return;
    }
    onChange(slug);
  };

  const toggle = () => {
    // Decided from the rendered `open`, never inside a setState updater
    // (updaters must stay pure; CLAUDE.md React anti-patterns).
    if (!open) {
      setCardFor(value);
      // One backend-cached REST hit; also kicks the codex read-through.
      refreshAgentAvailability();
    }
    setOpen(!open);
  };

  // Up/Down on the trigger: open if closed, then move into the rows.
  const onTriggerKeyDown = (e: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    e.preventDefault();
    if (!open) toggle();
    setFocusOnOpen(e.key === 'ArrowUp' ? 'last' : 'selected');
  };
  // Inside the list: Up/Down wrap, Home/End jump. Enter and Space pick (the
  // rows are buttons), and Tab still walks them as before.
  const onListKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    const next = nextMenuRow(menuRows(listRef.current), e.key);
    if (!next) return;
    e.preventDefault();
    next.focus();
  };
  // A pick or Esc from the keyboard leaves the focus on the trigger.
  const pickRow = (slug: string | null) => {
    if (rootRef.current?.contains(document.activeElement)) triggerRef.current?.focus();
    pick(slug);
  };

  const standalone = variant === 'standalone';
  const managerText = managerLabel ?? t('pinAgent.tooltipManager');
  const running = new Set(runningSlugs ?? []);
  const dotFor = (slug: string) => statusDot({
    ready: availability[slug]?.ready,
    running: running.has(slug),
    // Spec 197: every agent's limit lights the red dot.
    quota: availability[slug]?.quota,
    now,
  });
  const nameOf = (slug: string) => agents.find((a) => a.slug === slug)?.name ?? slug;
  const card = (slug: string | null) => (slug && hasCard(slug, availability[slug]) ? (
    <QuotaCard
      slug={slug}
      name={nameOf(slug)}
      info={availability[slug]}
      now={now}
      t={t}
      locale={locale}
    />
  ) : null);
  const hoverRow = (slug: string | null) => setCardFor(slug);

  const controlDot = value ? dotFor(value) : null;
  const menuCard = open ? card(cardFor) : null;

  const orbitalTrailing = (
    <span className="ml-auto flex items-center gap-2 text-caption text-secondary whitespace-nowrap">
      {managerReady ? (
        <span>{t('pinAgent.managerRole')}</span>
      ) : (
        <span
          data-testid="pin-orbital-key-required"
          className="rounded-full border border-warning/40 bg-warning/10 px-2 py-px text-micro font-medium text-warning-text"
        >
          {t('pinAgent.orbital.keyRequired')}
        </span>
      )}
      <span className="w-3 text-center">{value === null ? '✓' : ''}</span>
    </span>
  );

  return (
    <div
      ref={rootRef}
      className="relative flex shrink-0"
      data-testid={testId ?? 'pin-target-select'}
      data-tour="pin-select"
    >
      <button
        type="button"
        onClick={toggle}
        disabled={disabled}
        aria-label={managerLabel ?? t('pinAgent.aria')}
        ref={triggerRef}
        onKeyDown={onTriggerKeyDown}
        aria-haspopup="listbox"
        aria-expanded={open}
        title={pinnedName
          ? t('pinAgent.tooltipPinned', { name: pinnedName })
          : managerText}
        className={
          standalone
            ? `flex items-center gap-1 px-1.5 py-1 rounded-md border border-border
               hover:bg-card-hover/50 disabled:opacity-50 focus-visible:outline-none
               focus-visible:bg-card-hover/50 max-md:min-h-[36px]`
            : `${COMPOSER_DD} ${open ? 'is-open' : ''}`
        }
      >
        {standalone ? (
          <AvatarWithDot
            slug={value ?? undefined}
            dot={controlDot}
            dotTestId="pin-control-dot"
            t={t}
          />
        ) : (
          <>
            <MarkWithDot slug={value ?? undefined} dot={controlDot} t={t} />
            {/* The name gives way to the logo alone on a narrow composer. */}
            <span
              data-testid="pin-name"
              className="max-w-[140px] truncate @max-[520px]/composer:hidden"
            >
              {pinnedName ?? t('pinAgent.orbital')}
            </span>
          </>
        )}
        <ChevronDown size={standalone ? 10 : 12} className="text-muted shrink-0" />
      </button>

      {open && (
        // Menu and hover card share one positioned wrapper so the card sits
        // beside the menu, bottom-aligned with it (top-aligned when the
        // standalone menu opens downward).
        <div
          ref={menuWrapRef}
          className={`absolute ${standalone ? 'top-full mt-1 items-start' : 'bottom-full mb-2 items-end'}
                     left-0 z-50 flex gap-2`}
        >
          <div
            role="listbox"
            aria-label={managerLabel ?? t('pinAgent.aria')}
            ref={listRef}
            onKeyDown={onListKeyDown}
            // Standalone opens downward: it is an ordinary field in the middle of
            // a form, where an upward menu would clip against the surface above.
            className={`${ELEVATED} min-w-[300px] max-w-[calc(100vw-2rem)] overflow-hidden ${
              standalone ? '' : 'max-md:max-h-[calc(100dvh-7rem)] max-md:overflow-y-auto'}`}
          >
            <button
              type="button"
              role="option"
              aria-selected={value === null}
              onClick={() => pickRow(null)}
              onMouseEnter={() => hoverRow(null)}
              onFocus={() => hoverRow(null)}
              className={MENU_ROW}
            >
              <span aria-hidden className="contents"><MessageAvatar variant="agent" /></span>
              <span className="font-medium whitespace-nowrap">{t('pinAgent.orbital')}</span>
              {orbitalTrailing}
            </button>
            <div className="h-px bg-border/60" aria-hidden />
            {agents.map((a) => {
              const lines = usageLines(a.slug, availability[a.slug], now, t, locale);
              const highlight = cardFor === a.slug && Boolean(menuCard);
              return (
                <button
                  key={a.slug}
                  type="button"
                  role="option"
                  aria-selected={value === a.slug}
                  // Name and first usage line, as the released rows read; the
                  // phone stack would otherwise repeat that line.
                  aria-label={[a.name, lines[0]?.text].filter(Boolean).join(', ')}
                  onClick={() => pickRow(a.slug)}
                  onMouseEnter={() => hoverRow(a.slug)}
                  onFocus={() => hoverRow(a.slug)}
                  className={`${MENU_ROW} ${highlight ? 'md:bg-card-hover/50' : ''}`}
                >
                  <AvatarWithDot
                    slug={a.slug}
                    dot={dotFor(a.slug)}
                    dotTestId={`pin-dot-${a.slug}`}
                    t={t}
                    decorative
                  />
                  <span className="font-medium whitespace-nowrap">{a.name}</span>
                  {a.beta && <BetaBadge />}
                  <span className="ml-auto flex items-center gap-2 text-caption text-secondary whitespace-nowrap tabular-nums">
                    {lines[0] && (
                      <span
                        data-testid={`pin-quota-${a.slug}`}
                        data-tone={lines[0].tone}
                        className={`max-md:hidden ${LINE_CLASS[lines[0].tone]}`}
                      >
                        {lines[0].text}
                      </span>
                    )}
                    {lines[0] && (
                      <span
                        data-testid={`pin-quota-stack-${a.slug}`}
                        className="hidden max-md:flex flex-col items-end gap-px"
                      >
                        {lines.map((l, i) => (
                          <span key={i} className={LINE_CLASS[l.tone]}>{l.text}</span>
                        ))}
                      </span>
                    )}
                    <span className="w-3 text-center">{value === a.slug ? '✓' : ''}</span>
                  </span>
                </button>
              );
            })}
            {value && !known && (
              <button
                type="button"
                role="option"
                aria-selected
                onClick={() => pickRow(value)}
                onMouseEnter={() => hoverRow(null)}
                className={MENU_ROW}
              >
                <span aria-hidden className="contents"><MessageAvatar variant="agent" agentHandle={value} /></span>
                <span className="font-medium">{value}</span>
                <span className="ml-auto flex items-center gap-2 text-caption text-secondary">
                  <span className="w-3 text-center">✓</span>
                </span>
              </button>
            )}
          </div>
          {menuCard && <div className="max-md:hidden">{menuCard}</div>}
        </div>
      )}
    </div>
  );
}

// Spec 171 A8: ChatView renders on every keystroke and stream frame; with
// stable props from there this control skips those renders. Its own state,
// context (locale) and the availability store still re-render it.
export default memo(PinTargetSelect);
