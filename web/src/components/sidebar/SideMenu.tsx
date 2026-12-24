// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * SideMenu — a small menu beside a sidebar control (a project's "…", the "+"
 * of PROJECTS). Portalled and fixed, so the scrolling column never clips it;
 * it flips above where there is no room below. Esc, a press outside and a
 * scroll close it; arrows move, and focus goes back to the control.
 */

import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Check, type LucideIcon } from '../icons';

export interface SideMenuItem {
  id: string;
  label: string;
  icon?: LucideIcon;
  /** Set = a choice of one (menuitemradio). */
  checked?: boolean;
  onPick: () => void;
}

export default function SideMenu({ anchor, label, items, onClose, testId }: {
  /** The control, or the point that was right-clicked. */
  anchor: HTMLElement | { x: number; y: number };
  label: string;
  items: SideMenuItem[];
  onClose: () => void;
  testId: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState<{ left: number; top: number } | null>(null);
  const closeRef = useRef(onClose);
  useEffect(() => { closeRef.current = onClose; });

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const r = anchor instanceof HTMLElement
      ? anchor.getBoundingClientRect()
      : { left: anchor.x, top: anchor.y, bottom: anchor.y };
    const below = r.bottom + 4;
    setPos({
      left: Math.max(8, Math.min(r.left, window.innerWidth - el.offsetWidth - 8)),
      top: below + el.offsetHeight <= window.innerHeight - 8 ? below : Math.max(8, r.top - 4 - el.offsetHeight),
    });
  }, [anchor]);

  // Once placed (a hidden element takes no focus).
  const placed = pos !== null;
  useEffect(() => {
    if (placed) ref.current?.querySelector<HTMLElement>('button')?.focus({ preventScroll: true });
  }, [placed]);

  useEffect(() => {
    const close = () => closeRef.current();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        close();
        if (anchor instanceof HTMLElement) anchor.focus({ preventScroll: true });
        return;
      }
      if (e.key === 'Tab') { close(); return; }
      if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
      e.preventDefault();
      const all = [...(ref.current?.querySelectorAll<HTMLElement>('button') ?? [])];
      const at = all.indexOf(document.activeElement as HTMLElement);
      all[(at + (e.key === 'ArrowDown' ? 1 : all.length - 1)) % all.length]?.focus();
    };
    const onDown = (e: Event) => {
      const path = e.composedPath();
      // A press on the control itself is its own toggle.
      if (ref.current && path.includes(ref.current)) return;
      if (anchor instanceof HTMLElement && path.includes(anchor)) return;
      close();
    };
    window.addEventListener('keydown', onKey, true);
    document.addEventListener('pointerdown', onDown, true);
    window.addEventListener('scroll', close, true);
    window.addEventListener('resize', close);
    return () => {
      window.removeEventListener('keydown', onKey, true);
      document.removeEventListener('pointerdown', onDown, true);
      window.removeEventListener('scroll', close, true);
      window.removeEventListener('resize', close);
    };
  }, [anchor]);

  return createPortal(
    <div
      ref={ref}
      role="menu"
      aria-label={label}
      data-testid={testId}
      className="side-menu surface-float-pop"
      style={pos ?? { left: 0, top: 0, visibility: 'hidden' }}
    >
      {items.map(({ id, label: text, icon: Icon, checked, onPick }) => (
        <button
          key={id}
          type="button"
          role={checked === undefined ? 'menuitem' : 'menuitemradio'}
          aria-checked={checked}
          data-testid={`${testId}-${id}`}
          onClick={() => { onClose(); onPick(); }}
        >
          {Icon && <Icon size={14} className="shrink-0 text-secondary" aria-hidden="true" />}
          <span className="min-w-0 flex-1 truncate">{text}</span>
          {checked && <Check size={14} className="shrink-0 text-accent" aria-hidden="true" />}
        </button>
      ))}
    </div>,
    document.body,
  );
}
