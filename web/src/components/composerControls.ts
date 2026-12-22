// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Shared look of the composer's control row (layout 2b, 2026-11-29): the
 * attach button, the agent picker, the access level, the model picker and
 * the context ring sit in one row inside the composer box, as quiet pills
 * that tint on hover and while their menu is open. 32px tall on a desktop,
 * 44px targets on a phone.
 *
 * Narrow composers collapse labels in a fixed order, through container
 * queries on the composer box (`@container/composer` in ChatView):
 *   ≤640px  the on/off pills' labels go (worktree, supervisor; icons stay)
 *   ≤520px  the agent name goes (its logo stays), the ring's inline offer goes
 *   ≤440px  the access label goes (its shield stays)
 *   always  the model name truncates last, with an ellipsis and a title.
 *
 * A phone (the viewport's max-md, not the container) keeps only +, the agent
 * and send in the row; the model, access level and working folder move into
 * the `+` menu (ComposerPhoneMenu), and the weekly ring shows only once the
 * week runs low or a limit is in force.
 */

const DD_BASE =
  'inline-flex h-8 min-w-0 items-center gap-1.5 rounded-full px-2 text-caption ' +
  'transition-colors duration-150 focus-visible:outline-none disabled:opacity-50 max-md:h-11 ';

const DD_TONE =
  'text-secondary hover:bg-card-hover/60 hover:text-primary focus-visible:bg-card-hover/60 ' +
  '[&.is-open]:bg-card-hover/60 [&.is-open]:text-primary';

/** A dropdown pill: icon, optional label, chevron. Add `is-open` while open. */
export const COMPOSER_DD = DD_BASE + 'shrink-0 ' + DD_TONE;

/** The pill that gives way first (the model): it shrinks and its label
 *  truncates, inside a `min-w-0 shrink` wrapper. */
export const COMPOSER_DD_SHRINK = DD_BASE + 'shrink max-w-full ' + DD_TONE;

/** An on/off pill while on (new worktree, supervisor): accent tint and text, pressed. */
export const COMPOSER_DD_ON = DD_BASE + 'shrink-0 ' +
  'bg-accent/10 text-accent-text ring-1 ring-inset ring-accent/30 ' +
  'hover:bg-accent/15 focus-visible:bg-accent/15';

/** The same pill in the warning tone (完全访问: the agent has your access). */
export const COMPOSER_DD_DANGER = DD_BASE + 'shrink-0 ' +
  'text-error-text hover:bg-error-surface focus-visible:bg-error-surface [&.is-open]:bg-error-surface';

/** A round icon button (attach). */
export const COMPOSER_ICON_BTN =
  'grid h-8 w-8 shrink-0 place-items-center rounded-full text-secondary transition-colors duration-150 ' +
  'hover:bg-card-hover/60 hover:text-primary focus-visible:outline-none focus-visible:bg-card-hover/60 ' +
  'max-md:h-11 max-md:w-11';
