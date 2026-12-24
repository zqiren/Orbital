// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 197 (approved prototype, scene 6): the row a worker's turn ends on
 * when it hit its usage limit. It states the value, "[logo] Usage limit ·
 * back at 17:23", with the vendor's own sentence behind hover (tap on a
 * phone), and, while this conversation is still talking to the limited
 * agent, one button under it, "Continue with Codex", that switches it to the
 * next agent that is not limited (ContinueWith). The button is the pin menu's
 * own change; nothing is resent.
 *
 * Spec 212: when the agent has another account that is free, the button goes
 * there instead, "Continue with 林小舟". Only when every account is limited
 * does it offer another agent, on that agent's account for this conversation.
 */

import { useEffect, useId, useRef, useState } from 'react';
import { useT } from '../i18n/useT';
import { useLocale } from '../i18n/LocaleContext';
import { formatResetTime } from '../utils/quotaDisplay';
import AgentGlyph from './welcome/AgentGlyph';
import ContinueWith from './ContinueWith';
import type { AccountLabelValue } from '../utils/accounts';

interface UsageLimitRowProps {
  handle: string;
  /** Name of the limited agent (its logo's tooltip). */
  name: string;
  /** ISO-8601, null when the vendor gave no reset. */
  resetsAt: string | null;
  /** The vendor's own sentence; empty hides the hover. */
  vendorText: string;
  /** The agent the button switches to; null hides the button. Spec 212:
   *  `account` is the account to send with it (an agent with two or more);
   *  on the limited agent itself the button names that account. */
  switchTo: {
    slug: string; name: string;
    account?: { id: string; label: AccountLabelValue; title: string };
  } | null;
  onSwitch: (slug: string, accountId?: string) => void;
}

// The hint opens upward: the row is usually the chat's last, right above
// the composer, where one opening downward is cut off.
const TIP =
  'absolute left-0 bottom-full z-30 mb-1.5 w-max max-w-[min(320px,calc(100vw-48px))] rounded-lg ' +
  'border border-border bg-sidebar px-2.5 py-1.5 text-left text-caption font-normal font-sans ' +
  'text-secondary shadow-lg whitespace-normal break-words';

export default function UsageLimitRow({
  handle, name, resetsAt, vendorText, switchTo, onSwitch,
}: UsageLimitRowProps) {
  const t = useT();
  const { locale } = useLocale();
  const [open, setOpen] = useState(false);
  const tipId = useId();
  const rootRef = useRef<HTMLDivElement>(null);
  const closeTimer = useRef<number | undefined>(undefined);
  const lastPointer = useRef<string>('touch');

  useEffect(() => {
    if (!open) return;
    const onDoc = (e: MouseEvent) => {
      // composedPath, not contains(): a press that unmounts its target
      // would otherwise read as outside.
      if (rootRef.current && !e.composedPath().includes(rootRef.current)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false); };
    document.addEventListener('click', onDoc);
    document.addEventListener('keydown', onKey, true);
    return () => {
      document.removeEventListener('click', onDoc);
      document.removeEventListener('keydown', onKey, true);
    };
  }, [open]);
  useEffect(() => () => window.clearTimeout(closeTimer.current), []);

  const reset = resetsAt ? new Date(resetsAt) : null;
  const value = reset && !Number.isNaN(reset.getTime())
    ? t('leftOff.cause.usageLimitAt', { time: formatResetTime(reset, Date.now(), locale) })
    : t('leftOff.cause.usageLimit');
  const hasTip = vendorText.trim().length > 0;
  // Same agent, another account: the account is the news, so it shows.
  const sameAgent = switchTo?.account && switchTo.slug === handle ? switchTo.account : null;

  return (
    <div
      ref={rootRef}
      data-testid="usage-limit-row"
      data-handle={handle}
      className="flex flex-col items-start gap-2 py-1 pl-9 pr-2"
    >
    <div className="flex max-w-full items-center gap-2 text-caption text-warning-text">
      <AgentGlyph slug={handle} size={16} title={name} />
      <span className="relative min-w-0">
        <span
          data-testid="usage-limit-value"
          tabIndex={hasTip ? 0 : undefined}
          aria-describedby={open ? tipId : undefined}
          onPointerEnter={(e) => {
            if (!hasTip || e.pointerType === 'touch') return;
            window.clearTimeout(closeTimer.current);
            setOpen(true);
          }}
          onPointerLeave={(e) => {
            if (e.pointerType === 'touch') return;
            closeTimer.current = window.setTimeout(() => setOpen(false), 200);
          }}
          onPointerDown={(e) => { lastPointer.current = e.pointerType; }}
          onClick={() => {
            if (!hasTip) return;
            // A mouse already opened it on hover: a click keeps it open. A
            // tap (no hover on a phone) toggles it.
            if (lastPointer.current === 'touch') setOpen((v) => !v);
            else setOpen(true);
          }}
          onKeyDown={(e) => {
            if (hasTip && (e.key === 'Enter' || e.key === ' ')) {
              e.preventDefault();
              setOpen((v) => !v);
            }
          }}
          className={`block truncate ${hasTip ? 'cursor-default' : ''}`}
        >
          {value}
        </span>
        {open && hasTip && (
          <span id={tipId} role="tooltip" data-testid="usage-limit-vendor" className={TIP}>
            {vendorText}
          </span>
        )}
      </span>
    </div>
    {switchTo && (
      <ContinueWith
        slug={switchTo.slug}
        name={sameAgent ? sameAgent.title : switchTo.name}
        testId="usage-limit-switch"
        onClick={() => {
          if (switchTo.account) onSwitch(switchTo.slug, switchTo.account.id);
          else onSwitch(switchTo.slug);
        }}
      />
    )}
    </div>
  );
}
