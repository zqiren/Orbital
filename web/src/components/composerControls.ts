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
 * 2026-12-24: the agent picker is the row's one choice that should catch the
 * eye (tinted, with the other ready agents' logos beside the current one), so
 * every other control is quiet at rest: muted ink, no chevron.
 *
 * 2026-12-25: the permission mode, a toggle that is on and a started session's
 * branch are icons alone at every width, named on hover.
 *
 * Narrow composers collapse labels in a fixed order, through container
 * queries on the composer box (`@container/composer` in ChatView):
 *   ≤640px  an off toggle's name goes (its icon stays)
 *   ≤520px  the ring's inline offer goes
 *   ≤400px  the agent name goes (its logo and the other agents' stay)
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
  'text-muted hover:bg-card-hover/60 hover:text-primary focus-visible:bg-card-hover/60 focus-visible:text-primary ' +
  '[&.is-open]:bg-card-hover/60 [&.is-open]:text-primary';

/** The agent picker: logo, name, the other ready agents, chevron. */
export const COMPOSER_SWITCH =
  'relative inline-flex h-8 min-w-0 shrink-0 items-center gap-[7px] rounded-full bg-accent/10 pl-2 pr-2 ' +
  'text-caption font-medium text-primary transition-colors duration-150 hover:bg-accent/[0.17] ' +
  'focus-visible:bg-accent/[0.17] focus-visible:outline-none disabled:opacity-50 [&.is-open]:bg-accent/[0.17] ' +
  'max-md:h-9 max-md:after:absolute max-md:after:inset-x-0 max-md:after:-inset-y-1';

/** A dropdown pill: icon, optional label. Add `is-open` while open. */
export const COMPOSER_DD = DD_BASE + 'shrink-0 ' + DD_TONE;

/** The pill that gives way first (the model): it shrinks and its label
 *  truncates, inside a `min-w-0 shrink` wrapper. */
export const COMPOSER_DD_SHRINK = DD_BASE + 'shrink max-w-full ' + DD_TONE;

/** An icon-only control of the row (2026-12-25): the permission mode, a toggle
 *  that is on, a session's branch. Its name is the hover label. */
const ICON_BASE =
  'grid h-8 w-8 shrink-0 place-items-center rounded-full transition-colors duration-150 ' +
  'focus-visible:outline-none disabled:opacity-50 max-md:h-11 max-md:w-11 ';

/** At rest: quiet, like the pills. */
export const COMPOSER_ICON = ICON_BASE + DD_TONE;

/** Chosen (a toggle that is on, a mode other than the agent's own start):
 *  accent tint. Never the warning tone, whatever the mode (2026-12-24). */
export const COMPOSER_ICON_ON = ICON_BASE +
  'bg-accent/10 text-accent-text ring-1 ring-inset ring-accent/30 ' +
  'hover:bg-accent/[0.17] focus-visible:bg-accent/[0.17] [&.is-open]:bg-accent/[0.17]';

/** A round icon button (attach). */
export const COMPOSER_ICON_BTN =
  'grid h-8 w-8 shrink-0 place-items-center rounded-full text-secondary transition-colors duration-150 ' +
  'hover:bg-card-hover/60 hover:text-primary focus-visible:outline-none focus-visible:bg-card-hover/60 ' +
  'max-md:h-11 max-md:w-11';
