// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import CopyButton from './CopyButton';
import { useT } from '../i18n/useT';

interface LoginLinkProps {
  /** The sign-in page the agent's CLI printed. */
  url: string;
  /** Layout of the link + icon pair at the call site. */
  className?: string;
  /** Typography of the link itself (each surface keeps its own). */
  linkClassName?: string;
  /** On the link; the copy button gets `${data-testid}-copy`. */
  'data-testid'?: string;
}

/**
 * The fallback sign-in link plus a copy icon after it (spec 204). Opening the
 * link goes through the system's default browser, and when that open lands
 * somewhere invisible (a windowless Chrome instance took it) the copy icon is
 * the only way to get the page into a browser the user can see. One component
 * for the three places that show the link, so they cannot drift apart.
 *
 * The icon sits outside the link, so a truncating link never clips it.
 */
export default function LoginLink({
  url,
  className = '',
  linkClassName = '',
  'data-testid': testId = 'login-link',
}: LoginLinkProps) {
  const t = useT();
  return (
    <span className={`inline-flex min-w-0 max-w-full items-center gap-1 ${className}`}>
      <a
        href={url}
        target="_blank"
        rel="noreferrer noopener"
        data-testid={testId}
        className={`min-w-0 ${linkClassName}`}
      >
        {t('subAgentCard.loginOpenLink')}
      </a>
      <CopyButton
        text={url}
        ariaLabel={t('subAgentCard.loginCopyLink')}
        className="shrink-0"
        data-testid={`${testId}-copy`}
      />
    </span>
  );
}
