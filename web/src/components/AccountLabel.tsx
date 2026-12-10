// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Spec 212 — an account's label wherever it sits (switcher pill, composer
// label, account list, limit button, Settings row). A display name
// end-truncates. An address is fitted to its box after layout with at most
// one ellipsis, the domain giving way first ("first.last@longco…", then
// "first.last…"); an address that shares its part before @ with another
// account keeps its domain instead ("lin…@outlook.com"). Approved prototype,
// 2026-12-08.

import { useLayoutEffect, useRef } from 'react';
import { emailCandidates, type AccountLabelValue } from '../utils/accounts';

/** The longest candidate that fits, found by bisection (the candidates
 *  shrink monotonically). The text is written straight into the element:
 *  React renders no children here, so it never fights the measurement. */
function fitInto(el: HTMLElement, candidates: string[]): void {
  const fits = () => el.scrollWidth <= el.clientWidth + 0.5;
  el.textContent = candidates[0];
  if (fits()) return;
  let lo = 1;
  let hi = candidates.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    el.textContent = candidates[mid];
    if (fits()) hi = mid; else lo = mid + 1;
  }
  el.textContent = candidates[lo];
}

export function FitEmail({ email, clash, className = '' }: {
  email: string; clash: boolean; className?: string;
}) {
  const ref = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const candidates = emailCandidates(email, clash);
    fitInto(el, candidates);
    // Refit when the box changes width (a window resize, the menu sliding).
    const box = el.parentElement;
    if (!box || typeof ResizeObserver === 'undefined') return;
    let width = box.clientWidth;
    const ro = new ResizeObserver(() => {
      if (box.clientWidth === width) return;
      width = box.clientWidth;
      fitInto(el, candidates);
    });
    ro.observe(box);
    return () => ro.disconnect();
  }, [email, clash]);
  return (
    <span
      ref={ref}
      data-email={email}
      className={`block min-w-0 max-w-full overflow-hidden whitespace-nowrap ${className}`}
    />
  );
}

export default function AccountLabel({ label, className = '' }: {
  label: AccountLabelValue; className?: string;
}) {
  if (label.kind === 'email') return <FitEmail email={label.email} clash={label.clash} className={className} />;
  return <span className={`block min-w-0 truncate ${className}`}>{label.text}</span>;
}
