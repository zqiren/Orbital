// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Hover labels for icon buttons (2026-12-19). One layer, mounted once, reads
 * attributes off any element:
 *
 *   data-tip="Workbench"          the action's name (already translated)
 *   data-tip-keys="mod+0"         optional shortcut; `mod` is ⌘ on a Mac and
 *                                 Ctrl elsewhere. Without it the element's
 *                                 `aria-keyshortcuts` is shown, if it has one.
 *   data-tip-note="…"            optional: one sentence on what it does, under
 *                                 the name (alone where the name is on screen)
 *   data-tip-side="right"         optional: top | bottom (default) | right | left
 *
 * After a short pause the label appears beside the element: the name, then
 * the key in a muted tone. Moving straight on to a neighbouring labelled
 * button shows its label at once. It goes on leave, on click, on Esc, and
 * when a scroll moves the element (not when a pane beside it scrolls);
 * keyboard focus shows it too; a touch never does.
 *
 * The label is drawn in a portal fixed to the window, so a pane with
 * overflow hidden cannot clip it, and is kept inside the window on the axis
 * along the element, never over the element itself.
 *
 * A label that would only repeat words the element shows in full is not
 * drawn (a pill's name, until a narrow composer hides it).
 *
 * Screen readers: the element's aria-label already says the same name, and
 * `aria-keyshortcuts` carries the key, so the label is aria-hidden and is not
 * linked with aria-describedby (that would read the name twice).
 */
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { clientOS, type ClientOS } from '../utils/clientPlatform';

/** Pause before the first label shows. */
export const SHOW_DELAY_MS = 350;
/** After a label goes, the next one within this window shows at once. */
const WARM_MS = 400;
const GAP = 6;
const EDGE = 8;

type Side = 'top' | 'bottom' | 'left' | 'right';

const MAC_MOD: Record<string, string> = { mod: '⌘', meta: '⌘', ctrl: '⌃', control: '⌃', alt: '⌥', option: '⌥', shift: '⇧' };
const PC_MOD: Record<string, string> = { mod: 'Ctrl', meta: 'Win', ctrl: 'Ctrl', control: 'Ctrl', alt: 'Alt', option: 'Alt', shift: 'Shift' };
const MOD_ORDER = ['mod', 'meta', 'ctrl', 'control', 'alt', 'option', 'shift'];

function keyName(k: string): string {
  const low = k.toLowerCase();
  if (low === 'space') return 'Space';
  if (low === 'escape' || low === 'esc') return 'Esc';
  if (low === 'enter') return 'Enter';
  if (low === 'period') return '.';
  return k.length === 1 ? k.toUpperCase() : k.charAt(0).toUpperCase() + k.slice(1);
}

/**
 * A shortcut as this platform names it: `mod+shift+b` → ⌘⇧B on a Mac,
 * Ctrl+Shift+B elsewhere. Also reads `aria-keyshortcuts` values
 * ("Meta+N", "Control+Shift+Space"; the first alternative only).
 */
export function formatShortcut(spec: string, os: ClientOS = clientOS()): string {
  const first = spec.trim().split(/\s+/)[0] ?? '';
  if (!first) return '';
  // A trailing "+" key ("mod++") would split into an empty token.
  const parts = first.split('+').map((p, i, all) => (p === '' && i === all.length - 1 ? '+' : p)).filter(Boolean);
  const mods = parts.slice(0, -1).map((m) => m.toLowerCase())
    .sort((a, b) => MOD_ORDER.indexOf(a) - MOD_ORDER.indexOf(b));
  const key = keyName(parts[parts.length - 1] ?? '');
  if (os === 'mac') return mods.map((m) => MAC_MOD[m] ?? m).join('') + key;
  return [...mods.map((m) => PC_MOD[m] ?? m), key].join('+');
}

function touchOnly(): boolean {
  try {
    return typeof window !== 'undefined' && !!window.matchMedia
      && window.matchMedia('(hover: none) and (pointer: coarse)').matches;
  } catch {
    return false;
  }
}

function labelled(target: EventTarget | null): HTMLElement | null {
  const el = target as Element | null;
  if (!el || typeof el.closest !== 'function') return null;
  const hit = el.closest('[data-tip]');
  return hit instanceof HTMLElement && hit.dataset.tip ? hit : null;
}

interface Shown {
  el: HTMLElement;
  text: string;
  keys: string;
  note: string;
}

/**
 * A pill whose words already say the label, in full, needs none: its words
 * hide on a narrow composer (then the label shows) or are cut off (then it
 * shows the whole name). jsdom has no innerText; there it never repeats.
 */
export function repeatsVisibleText(el: HTMLElement, text: string): boolean {
  const seen = typeof el.innerText === 'string' ? el.innerText.replace(/\s+/g, ' ').trim() : '';
  if (!seen || seen !== text.replace(/\s+/g, ' ').trim()) return false;
  for (const n of [el, ...Array.from(el.querySelectorAll<HTMLElement>('*'))]) {
    if (n.scrollWidth > n.clientWidth + 1) return false;
  }
  return true;
}

function read(el: HTMLElement): Shown | null {
  const text = el.dataset.tip ?? '';
  const note = el.dataset.tipNote ?? '';
  const seen = !!text && repeatsVisibleText(el, text);
  if (!text || (seen && !note)) return null;
  const spec = el.dataset.tipKeys ?? el.getAttribute('aria-keyshortcuts') ?? '';
  return { el, text: seen ? '' : text, keys: spec ? formatShortcut(spec) : '', note };
}

/** Where the label goes: beside `a` on `side`, flipped when the window has no
 *  room there, slid along the element to stay inside the window. */
export function placeLabel(
  a: { top: number; left: number; right: number; bottom: number; width: number; height: number },
  w: number,
  h: number,
  side: Side,
  win: { width: number; height: number },
): { top: number; left: number; side: Side } {
  let s = side;
  if (s === 'bottom' && a.bottom + GAP + h > win.height - EDGE && a.top - GAP - h >= EDGE) s = 'top';
  else if (s === 'top' && a.top - GAP - h < EDGE && a.bottom + GAP + h <= win.height - EDGE) s = 'bottom';
  else if (s === 'right' && a.right + GAP + w > win.width - EDGE && a.left - GAP - w >= EDGE) s = 'left';
  else if (s === 'left' && a.left - GAP - w < EDGE && a.right + GAP + w <= win.width - EDGE) s = 'right';
  const clampX = (x: number) => Math.max(EDGE, Math.min(x, win.width - EDGE - w));
  const clampY = (y: number) => Math.max(EDGE, Math.min(y, win.height - EDGE - h));
  if (s === 'top') return { side: s, top: a.top - GAP - h, left: clampX(a.left + a.width / 2 - w / 2) };
  if (s === 'bottom') return { side: s, top: a.bottom + GAP, left: clampX(a.left + a.width / 2 - w / 2) };
  if (s === 'right') return { side: s, left: a.right + GAP, top: clampY(a.top + a.height / 2 - h / 2) };
  return { side: s, left: a.left - GAP - w, top: clampY(a.top + a.height / 2 - h / 2) };
}

export default function HoverLabels() {
  const [shown, setShown] = useState<Shown | null>(null);
  const [pos, setPos] = useState<{ top: number; left: number } | null>(null);
  const tipRef = useRef<HTMLDivElement>(null);

  // Read by the document listeners, which outlive any one render.
  const state = useRef({
    current: null as HTMLElement | null,
    pending: null as HTMLElement | null,
    timer: undefined as number | undefined,
    lastHidden: 0,
    // A click or Esc silences that element until the pointer leaves it.
    quiet: null as HTMLElement | null,
    hovered: null as HTMLElement | null,
  });

  useEffect(() => {
    const st = state.current;

    const cancel = () => {
      window.clearTimeout(st.timer);
      st.timer = undefined;
      st.pending = null;
    };
    const hide = () => {
      cancel();
      if (st.current) st.lastHidden = Date.now();
      st.current = null;
      setShown(null);
      setPos(null);
    };
    const show = (el: HTMLElement) => {
      const next = read(el);
      if (!next) return;
      cancel();
      st.current = el;
      setPos(null);
      setShown(next);
    };
    const request = (el: HTMLElement) => {
      if (st.current === el || st.pending === el || st.quiet === el) return;
      const warm = st.current !== null || Date.now() - st.lastHidden < WARM_MS;
      if (st.current) hide();
      if (warm) {
        show(el);
        return;
      }
      cancel();
      st.pending = el;
      st.timer = window.setTimeout(() => {
        st.timer = undefined;
        st.pending = null;
        if (el.isConnected) show(el);
      }, SHOW_DELAY_MS);
    };

    const onOver = (e: PointerEvent) => {
      if (e.pointerType === 'touch' || touchOnly()) return;
      const el = labelled(e.target);
      if (el !== st.hovered) {
        st.quiet = null;
        st.hovered = el;
      }
      if (!el) {
        if (st.current && !st.current.contains(document.activeElement)) hide();
        else cancel();
        return;
      }
      request(el);
    };
    const onOut = (e: PointerEvent) => {
      const to = e.relatedTarget as Node | null;
      const from = st.hovered;
      if (from && to && from.contains(to)) return;
      if (from && (!to || !labelled(to))) {
        st.hovered = null;
        st.quiet = null;
        if (st.current === from || st.pending === from) hide();
      }
    };
    const onFocusIn = (e: FocusEvent) => {
      const target = e.target as Element | null;
      if (touchOnly() || !target || typeof target.matches !== 'function') return;
      let keyboard = false;
      try {
        keyboard = target.matches(':focus-visible');
      } catch {
        keyboard = false;
      }
      if (!keyboard) return;
      const el = labelled(target);
      if (el) request(el);
    };
    const onFocusOut = (e: FocusEvent) => {
      const el = labelled(e.target);
      if (el && (st.current === el || st.pending === el) && st.hovered !== el) hide();
    };
    const silence = (e: Event) => {
      if (!st.current && !st.pending) return;
      const el = labelled(e.target);
      if (el) st.quiet = el;
      hide();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (st.current || st.pending) st.quiet = st.current ?? st.pending;
        hide();
      } else if (e.key === 'Enter' || e.key === ' ') {
        silence(e);
      }
    };
    const onAway = () => hide();
    // Only a scroll that moves the labelled element hides its label: a chat
    // streaming beside it (auto-follow scrolls the transcript) must not.
    const onScroll = (e: Event) => {
      const el = st.current ?? st.pending;
      if (!el) return;
      const t = e.target;
      if (t === document || t === document.documentElement || (t instanceof Node && t.contains(el))) hide();
    };

    document.addEventListener('pointerover', onOver, true);
    document.addEventListener('pointerout', onOut, true);
    document.addEventListener('pointerdown', silence, true);
    document.addEventListener('click', silence, true);
    document.addEventListener('focusin', onFocusIn, true);
    document.addEventListener('focusout', onFocusOut, true);
    document.addEventListener('keydown', onKey, true);
    window.addEventListener('scroll', onScroll, true);
    window.addEventListener('resize', onAway);
    window.addEventListener('blur', onAway);
    return () => {
      cancel();
      document.removeEventListener('pointerover', onOver, true);
      document.removeEventListener('pointerout', onOut, true);
      document.removeEventListener('pointerdown', silence, true);
      document.removeEventListener('click', silence, true);
      document.removeEventListener('focusin', onFocusIn, true);
      document.removeEventListener('focusout', onFocusOut, true);
      document.removeEventListener('keydown', onKey, true);
      window.removeEventListener('scroll', onScroll, true);
      window.removeEventListener('resize', onAway);
      window.removeEventListener('blur', onAway);
    };
  }, []);

  // The element may change its name while labelled (Hide → Show), drop its
  // label, or leave the page; follow it.
  useEffect(() => {
    const el = shown?.el;
    if (!el) return;
    const st = state.current;
    const sync = () => {
      if (!el.isConnected || !el.dataset.tip) {
        st.current = null;
        st.lastHidden = Date.now();
        setShown(null);
        setPos(null);
        return;
      }
      const next = read(el);
      setShown((prev) => (prev && next && prev.el === el && (prev.text !== next.text || prev.keys !== next.keys || prev.note !== next.note) ? next : prev));
    };
    const mo = new MutationObserver(sync);
    mo.observe(el, { attributes: true, attributeFilter: ['data-tip', 'data-tip-keys', 'data-tip-note', 'aria-keyshortcuts'] });
    if (el.parentNode) mo.observe(document.body, { childList: true, subtree: true });
    return () => mo.disconnect();
  }, [shown?.el]);

  useLayoutEffect(() => {
    const tip = tipRef.current;
    if (!shown || !tip) return;
    const r = shown.el.getBoundingClientRect();
    const side = (shown.el.dataset.tipSide as Side | undefined) ?? 'bottom';
    const p = placeLabel(r, tip.offsetWidth, tip.offsetHeight, side, {
      width: document.documentElement.clientWidth || window.innerWidth,
      height: document.documentElement.clientHeight || window.innerHeight,
    });
    setPos({ top: Math.round(p.top), left: Math.round(p.left) });
  }, [shown]);

  if (!shown) return null;
  return createPortal(
    <div
      ref={tipRef}
      className={`qtip hover-label${shown.note ? ' has-note' : ''}`}
      data-testid="hover-label"
      aria-hidden="true"
      style={pos ? { top: pos.top, left: pos.left } : { top: 0, left: 0, visibility: 'hidden' }}
    >
      {shown.text && <span>{shown.text}</span>}
      {shown.keys && <span className="hover-label-key">{shown.keys}</span>}
      {shown.note && <span className="hover-label-note">{shown.note}</span>}
    </div>,
    document.body,
  );
}
