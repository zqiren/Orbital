// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The project page's controls (automations, Settings), at its top right on
 * the name's line. The page itself is the shared one (src/vendor), so they
 * sit over it, and their measured width is what its heading leaves free
 * (projectPageActions.css): a long name ends before them.
 */

import { useLayoutEffect, useRef, type ReactNode } from 'react';
import './projectPageActions.css';

export default function ProjectPageActions({ children }: { children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const el = ref.current;
    const host = el?.closest<HTMLElement>('[data-testid="chat-tab-conversation"]');
    if (!el || !host) return;
    const measure = () => host.style.setProperty('--project-actions-w', `${el.offsetWidth}px`);
    measure();
    const ro = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(measure);
    ro?.observe(el);
    return () => {
      ro?.disconnect();
      host.style.removeProperty('--project-actions-w');
    };
  }, []);
  return <div ref={ref} className="project-actions" data-testid="project-actions">{children}</div>;
}
