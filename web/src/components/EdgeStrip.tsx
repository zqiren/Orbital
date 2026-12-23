// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * EdgeStrip — the 20px left-edge rail shown in place of the full Sidebar
 * while a project is open on desktop (spec 078 §4), and the toggle that pins
 * the Sidebar back beside it as a docked column.
 *
 * Hovering the rail floats the real `Sidebar` (passed in as `children`,
 * verbatim — D3) over the session column in an absolutely positioned flyout.
 * Clicking (or Enter/Space on) the rail PINS the list: the flyout stops
 * floating and the content to its right slides over to make room, and the
 * list stays until the rail is clicked again. The rail never navigates — the
 * old "click → home" sent the user to a route with nothing on it (the
 * project IS the work interface; every destination the list offers is inside
 * the list itself), which read as the whole UI going blank.
 *
 * The rail is cut from the list's width, not added to it: the column is 260
 * whether the rail is there or not — the same 260 every non-project route
 * (Calendar, Workbench, Settings) gives the full Sidebar — so `<main>` starts
 * at x=260 whether the list is pinned here or the user has navigated to one
 * of those routes. The list's content is inset 28px from BOTH edges of that
 * column in every state (Sidebar `narrow` vs its desktop default), so it
 * reads centered and nothing inside it shifts when the rail comes or goes.
 * To make that add up the 20px rail shares 8px with the list's own left
 * padding: the list is 248px at x=12, the rail sits above it (z-21) in the
 * same nav colour, and rows start at x=20 — the rail's right edge — so no
 * row highlight is ever clipped. The list does not move between hover and
 * pin either: the flyout already sits exactly where the docked column lives,
 * so pinning only widens this wrapper — one width transition, no transform,
 * no remount.
 *
 * Nothing about other projects is shown while the flyout is closed except
 * one aggregate dot (§4.4): red (error) beats amber (approval pending) beats
 * nothing. Running elsewhere is deliberately not surfaced here — that's what
 * the dot rows inside the flyout are for. Pinned, the real per-project dots
 * are on screen, so the aggregate dot hides.
 *
 * Spec 154 §5.9: the one thing at the top of the strip is the Workbench
 * glyph — a 14px four-square grid with a small blue dot while anything waits
 * on the user. Clicking it goes home and never toggles the list. It shows
 * only while the list is out of sight (2026-11-18): the list's own 工作台 row
 * takes over once it is visible. The rail and its controls carry no hover
 * tips (2026-11-18; the glyph's `工作台 ⌘0` tip went with them).
 * A button cannot hold a button, so it is a sibling stacked above
 * the rail; the rail keeps its toggle, hover-intent and aggregate dot. The
 * strip also frames home (no current project), so `currentProjectId` is
 * optional.
 *
 * 2026-12-17: the compose icon (the New session page, as ⌘N) sits on the
 * strip between the chevron and the Workbench glyph, in the same thin line
 * as the list's own compose icon, and steps aside with the glyph whenever
 * the list is on screen. The chevron is drawn in that line too.
 */

import { useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';
import { Files, LayoutGrid, ListTodo, Users } from './icons';
import type { Project, AgentRunStatus } from '../types';
import { useT } from '../i18n/useT';
import { getProjectDotColor } from '../utils/projectStatus';
import { ComposeIcon, ThinChevron } from './newsession/ComposeIcon';
import { newSessionShortcutLabel } from '../hooks/useHomeShortcut';
import { appShortcutAria } from '../hooks/usePanelShortcuts';
import './newsession/newsession.css';

// Hover-intent timings (§4.2). Short enough that a deliberate hover feels
// instant, long enough that a cursor passing over the 20px rail on its way
// elsewhere never pops the flyout open.
const OPEN_DELAY_MS = 120;
const CLOSE_DELAY_MS = 160;

interface EdgeStripProps {
  projects: Project[];
  /** Excluded from the aggregate dot — the strip never reports on itself.
   *  Absent on home (the Workbench), which has no current project. */
  currentProjectId?: string;
  /** Spec 154: anything is waiting on the user (the glyph's blue dot). */
  waiting?: boolean;
  /** Spec 154: the Workbench glyph was clicked. Absent = no glyph. */
  onHome?: () => void;
  /** The Workbench is on screen (`aria-current="page"` on the glyph). */
  homeActive?: boolean;
  /** 2026-12-17: the compose icon was clicked. Absent = no icon. */
  onNewSession?: () => void;
  /** The New session page is on screen. */
  newSessionActive?: boolean;
  /** Spec 225: the To-do glyph was clicked. Absent = no glyph. */
  onTodo?: () => void;
  /** The To-do page is on screen. */
  todoActive?: boolean;
  /** Spec 225: a session needs the user (the To-do glyph's blue dot).
   *  Recorded to-dos alone never light it. */
  todoNeedsYou?: boolean;
  /** Spec 225: the Artifacts glyph was clicked. Absent = no glyph. */
  onArtifacts?: () => void;
  /** The Artifacts page is on screen. */
  artifactsActive?: boolean;
  /** Spec 226: the People glyph was clicked. Absent = no glyph. */
  onPeople?: () => void;
  /** Someone asks to connect (the glyph's blue dot). */
  peopleAsking?: boolean;
  agentStatuses: Record<string, AgentRunStatus>;
  pendingApprovals: Record<string, number>;
  /** run-status `sub_agents_running` per project (spec 095). */
  subAgentsRunning?: Record<string, boolean>;
  /** Docked: the list is a real column and hover-intent is off. */
  pinned: boolean;
  /** Click / Enter / Space on the rail. The owner flips `pinned` and persists it. */
  onTogglePin: () => void;
  /** The real `Sidebar` element (rendered `narrow`, 248px), verbatim inside the flyout (D3). */
  children: ReactNode;
}

/** `edge`: the pointer went off the page through its left edge, past the
 *  rail. Pushing the mouse to the far left of the screen is the plainest way
 *  to ask for the list, and it ends up there, not on the rail: on the
 *  window's own resize border (which takes the mouse from the page), or on
 *  the desktop beside a window that is not flush with the screen. */
type HoverZone = 'strip' | 'flyout' | 'edge';

// The rail's width: the pointer left the page over the rail's column.
const RAIL_PX = 20;

/** Aggregate dot color + count over every project except `currentProjectId`.
 *  Precedence: failed beats needs-you beats nothing (running elsewhere is not
 *  shown — D4). Uses the same `getProjectDotColor` as Sidebar's rows so the
 *  two agree byte-for-byte; spec 222's colour rule: amber = failed, accent =
 *  needs you. */
function aggregateDot(
  projects: Project[],
  currentProjectId: string | undefined,
  agentStatuses: Record<string, AgentRunStatus>,
  pendingApprovals: Record<string, number>,
  subAgentsRunning: Record<string, boolean>,
): { color: 'bg-warning-text' | 'bg-accent' | null; count: number } {
  let color: 'bg-warning-text' | 'bg-accent' | null = null;
  let count = 0;
  for (const project of projects) {
    if (project.project_id === currentProjectId) continue;
    const dot = getProjectDotColor(
      project.project_id, agentStatuses, pendingApprovals, subAgentsRunning,
    );
    if (dot !== 'bg-warning-text' && dot !== 'bg-accent') continue;
    count += 1;
    if (dot === 'bg-warning-text') {
      color = 'bg-warning-text';
    } else if (color !== 'bg-warning-text') {
      color = 'bg-accent';
    }
  }
  return { color, count };
}

/** The shortcut the glyph's tooltip names: ⌘0 on a Mac, Ctrl+0 elsewhere. */
export function homeShortcutLabel(): string {
  const nav = typeof navigator !== 'undefined' ? navigator : undefined;
  const platform = (nav as { userAgentData?: { platform?: string } } | undefined)?.userAgentData?.platform
    ?? nav?.platform ?? '';
  return /mac|iphone|ipad/i.test(platform) ? '⌘0' : 'Ctrl+0';
}

export default function EdgeStrip({
  projects,
  currentProjectId,
  waiting = false,
  onHome,
  homeActive = false,
  onNewSession,
  newSessionActive = false,
  onTodo,
  todoActive = false,
  todoNeedsYou = false,
  onArtifacts,
  artifactsActive = false,
  onPeople,
  peopleAsking = false,
  agentStatuses,
  pendingApprovals,
  subAgentsRunning = {},
  pinned,
  onTogglePin,
  children,
}: EdgeStripProps) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const stripRef = useRef<HTMLButtonElement>(null);
  const openTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const closeTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  // Read from setTimeout callbacks outside React's render cycle, so this has
  // to be a ref (not state) — a value captured in a closure at schedule time
  // would go stale by the time the timer fires (see CLAUDE.md's note on
  // closures + setState updaters; same hazard, same fix here).
  const insideRef = useRef<Record<HoverZone, boolean>>({ strip: false, flyout: false, edge: false });

  // What the user sees: docked, or floated by hover-intent.
  const visible = pinned || open;

  function clearOpenTimer() {
    if (openTimerRef.current !== null) {
      clearTimeout(openTimerRef.current);
      openTimerRef.current = null;
    }
  }

  function clearCloseTimer() {
    if (closeTimerRef.current !== null) {
      clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }

  useEffect(() => () => {
    clearOpenTimer();
    clearCloseTimer();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function handleZoneEnter(zone: HoverZone) {
    insideRef.current[zone] = true;
    if (pinned) return;
    clearCloseTimer();
    if (open) return;
    clearOpenTimer();
    openTimerRef.current = setTimeout(() => {
      openTimerRef.current = null;
      setOpen(true);
    }, OPEN_DELAY_MS);
  }

  function handleZoneLeave(zone: HoverZone) {
    insideRef.current[zone] = false;
    if (pinned) return;
    // Still on another zone (the pointer went from the rail off the left
    // edge): nothing was left.
    if (insideRef.current.strip || insideRef.current.flyout || insideRef.current.edge) return;
    // A brush-past that never reached the open delay must not open later.
    clearOpenTimer();
    if (!open) return;
    clearCloseTimer();
    closeTimerRef.current = setTimeout(() => {
      closeTimerRef.current = null;
      // Re-check at fire time: entering the flyout (or strip) in the
      // meantime cancels this close, per §4.2.
      if (!insideRef.current.strip && !insideRef.current.flyout && !insideRef.current.edge) {
        setOpen(false);
      }
    }, CLOSE_DELAY_MS);
  }

  function closeFlyout() {
    clearOpenTimer();
    clearCloseTimer();
    insideRef.current = { strip: false, flyout: false, edge: false };
    setOpen(false);
  }

  // The left edge of the page counts as the rail. React hears nothing when
  // the pointer leaves the page, so these listen on the document: leaving
  // over the rail's column (not through the top or bottom) is an enter; the
  // next pointer move on the page, or the window losing focus, is the leave.
  // A move that lands on the rail or the list has already fired that zone's
  // own enter, so the leave here finds it inside and closes nothing.
  // No dependency list: the handlers read this render's `pinned` and `open`.
  useEffect(() => {
    function onPageLeave(e: MouseEvent) {
      if (e.clientX >= RAIL_PX || e.clientY <= 0 || e.clientY >= window.innerHeight) return;
      handleZoneEnter('edge');
    }
    function onBack() {
      if (insideRef.current.edge) handleZoneLeave('edge');
    }
    const root = document.documentElement;
    root.addEventListener('mouseleave', onPageLeave);
    document.addEventListener('mousemove', onBack);
    window.addEventListener('blur', onBack);
    return () => {
      root.removeEventListener('mouseleave', onPageLeave);
      document.removeEventListener('mousemove', onBack);
      window.removeEventListener('blur', onBack);
    };
  });

  function closeAndFocusStrip() {
    closeFlyout();
    stripRef.current?.focus();
  }

  // Pin: the pending hover timers are moot (hover-intent is off while
  // docked). Unpin: the list stays floated — the cursor is still on the rail
  // after the click, so it closes on the usual leave, and the toggle reads as
  // one continuous control rather than a mode switch. Keyboard unpin leaves
  // it floated too; Esc or a later hover-leave closes it.
  function handleToggle() {
    clearOpenTimer();
    clearCloseTimer();
    setOpen(pinned);
    onTogglePin();
  }

  // Every interactive control inside Sidebar (project row, Calendar,
  // Workbench, New project, Settings) navigates somewhere — there is nothing
  // clickable in it that isn't a selection. So closing on any click that
  // bubbles up from the flyout's content is exactly "selecting a project (or
  // any other row) closes it" (§4.3), with no extra plumbing into Sidebar's
  // own onSelectProject/onSettings callbacks (out of this component's file
  // scope). A completed drag-reorder doesn't emit a trailing click, so this
  // doesn't fire mid-drag. Docked, a selection is just a selection.
  function handleFlyoutClick() {
    if (pinned) return;
    closeFlyout();
  }

  // Esc closes the floated flyout regardless of where focus is inside it
  // (mirrors FilePreviewDrawer's window-level Esc handling). It never unpins:
  // Esc in the chat has other jobs, and a docked list is not a transient.
  useEffect(() => {
    if (!open || pinned) return;
    function onKeyDown(e: globalThis.KeyboardEvent) {
      if (e.key === 'Escape') closeAndFocusStrip();
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, pinned]);

  function handleStripKeyDown(e: KeyboardEvent<HTMLButtonElement>) {
    // preventDefault so a native button's own Enter/Space → click synthesis
    // never fires alongside this handler and toggles twice.
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      handleToggle();
    }
  }

  const { color: dotColor, count: dotCount } = aggregateDot(
    projects,
    currentProjectId,
    agentStatuses,
    pendingApprovals,
    subAgentsRunning,
  );
  const dotTitle = dotCount === 1
    ? t('strip.needsYou.one')
    : t('strip.needsYou.other', { n: dotCount });

  return (
    // The wrapper is the only thing that changes size: 20px floated, 260px
    // (the full column) docked. The flyout below is absolutely positioned at
    // left-3 in both states, so pinning never moves the list — the width
    // transition here is what slides `<main>` over. Width, not transform,
    // because WKWebView blinks a stale layer on the first frame after a
    // transformed layer's visibility swap (reference_wkwebview_compositor_quirks).
    <div
      data-testid="edge-strip-wrapper"
      data-tour="edge-strip"
      data-pinned={pinned ? 'true' : 'false'}
      className={`relative h-full shrink-0 transition-[width] duration-200 ease-out motion-reduce:transition-none ${
        pinned ? 'w-[260px]' : 'w-5'
      }`}
    >
      <button
        ref={stripRef}
        type="button"
        aria-label={t('strip.projects')}
        aria-expanded={visible}
        aria-pressed={pinned}
        aria-keyshortcuts={appShortcutAria('projects')}
        // Hover label (2026-12-19, reverses the 2026-11-18 no-tip call) only
        // while nothing is beside it: hovering floats the list out at 120 ms,
        // before any label could show, and a label then would sit on the
        // list's header. So keyboard focus is what shows it.
        data-tip={visible ? undefined : t('strip.projects')}
        data-tip-keys="mod+b"
        data-tip-side="right"
        onClick={handleToggle}
        onKeyDown={handleStripKeyDown}
        onMouseEnter={() => handleZoneEnter('strip')}
        onMouseLeave={() => handleZoneLeave('strip')}
        // Design pass D: the rail is part of the window's chrome — no fill and
        // no edge line of its own; the tint itself is the edge.
        className="group absolute inset-y-0 left-0 z-[21] flex w-5 flex-col items-center pt-chrome focus:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-accent"
      >
        {/* pt-titlebar (above) clears the mac band on its own; this inner
            span carries the strip's own visual padding so the two pt-*
            declarations never compete on one element. pt-4 puts the 28px
            chevron box on the wordmark row's centre line, where the docked
            list's own collapse chevron sits (2026-11-18), so the two read as
            one header line.

            The chevron is the column's expand sign, in the look the session
            column's chevrons share: muted, 14px, a rounded box that lights
            while the rail is hovered. Docked, the list's header carries the
            collapse chevron (Sidebar `onCollapse`), so the rail shows none;
            it is still the toggle. */}
        <span className="flex flex-col items-center gap-2 pb-3 pt-4">
          {!pinned && (
            <span
              data-testid="strip-chevron"
              className="flex h-7 w-5 shrink-0 items-center justify-center rounded-md text-[var(--ink-icon)] transition-colors group-hover:bg-chrome-hover group-hover:text-primary"
            >
              <ThinChevron dir="right" size={16} />
            </span>
          )}
          {dotColor && !pinned && (
            <span
              data-testid="strip-dot"
              role="img"
              aria-label={dotTitle}
              className={`h-1.5 w-1.5 shrink-0 rounded-full ${dotColor}`}
            />
          )}
        </span>
      </button>

      {/* Spec 154: the Workbench glyph, a sibling above the rail (a button
          cannot hold a button). It sits at the height of the list's 工作台
          row icon (2026-11-04), so collapsing or expanding the list keeps the
          icon in place: brand row 56px + 工作区 header 26px + half the 32px
          row = 98px below the titlebar band, minus half its own 22px = 87.
          Whenever the list is on screen — docked, or floated by hover — the
          list's own 工作台 row (with its own blue dot) is right beside it, so
          the glyph steps aside (2026-11-18: it read as a duplicate). It is
          absolutely placed, so its going moves nothing else on the rail, and
          it is not part of the hover zones, so its going cannot close the
          list. The band itself passes clicks to the rail; only the glyph
          takes them. Hover label to the right, with its key (2026-12-19,
          reverses the 2026-11-18 no-tip call). */}
      {/* The compose icon: under the chevron (16 + 28px) with an 8px gap,
          above the Workbench glyph (87px), on the same band rules. */}
      {onNewSession && !visible && (
        <div className="pointer-events-none absolute inset-x-0 top-0 z-[22] w-5 pt-chrome">
          <button
            type="button"
            data-testid="strip-new-session"
            aria-label={t('newSession.title')}
            data-tip={t('newSession.title')}
            data-tip-side="right"
            aria-current={newSessionActive ? 'page' : undefined}
            aria-keyshortcuts={newSessionShortcutLabel() === '⌘N' ? 'Meta+N' : 'Control+N'}
            onClick={onNewSession}
            className={`thin-ic pointer-events-auto mt-[52px] flex h-[26px] w-5 items-center justify-center rounded-md focus:outline-none focus-visible:ring-1 focus-visible:ring-accent${newSessionActive ? ' is-on' : ''}`}
          >
            <ComposeIcon size={15} />
          </button>
        </div>
      )}
      {onHome && !visible && (
        <div className="pointer-events-none absolute inset-x-0 top-0 z-[22] w-5 pt-chrome">
          <button
            type="button"
            data-testid="strip-workbench"
            aria-label={t('workbench.title')}
            data-tip={t('workbench.title')}
            data-tip-side="right"
            aria-current={homeActive ? 'page' : undefined}
            aria-keyshortcuts={homeShortcutLabel() === '⌘0' ? 'Meta+0' : 'Control+0'}
            onClick={onHome}
            className={`pointer-events-auto relative mt-[87px] flex h-[22px] w-5 items-center justify-center rounded-[5px] focus:outline-none focus-visible:ring-1 focus-visible:ring-accent ${
              homeActive ? 'text-accent' : 'text-secondary hover:text-primary'
            }`}
          >
            <LayoutGrid size={14} aria-hidden="true" />
            {waiting && !homeActive && (
              <span
                data-testid="strip-workbench-dot"
                className="absolute right-px top-0.5 h-1.5 w-1.5 rounded-full bg-accent shadow-[0_0_0_1.5px_var(--color-nav)]"
              />
            )}
          </button>
        </div>
      )}

      {/* Spec 225: To-do and Artifacts, under the Workbench glyph at the
          list rows' 34px pitch (a 32px row + 2px gap), so each glyph sits
          level with its own row: 87 + 34 = 121, + 34 = 155. Same band rules
          as the Workbench glyph. */}
      {onTodo && !visible && (
        <div className="pointer-events-none absolute inset-x-0 top-0 z-[22] w-5 pt-chrome">
          <button
            type="button"
            data-testid="strip-todo"
            aria-label={t('todo.title')}
            data-tip={t('todo.title')}
            data-tip-side="right"
            aria-current={todoActive ? 'page' : undefined}
            onClick={onTodo}
            className={`pointer-events-auto relative mt-[121px] flex h-[22px] w-5 items-center justify-center rounded-[5px] focus:outline-none focus-visible:ring-1 focus-visible:ring-accent ${
              todoActive ? 'text-accent' : 'text-secondary hover:text-primary'
            }`}
          >
            <ListTodo size={14} aria-hidden="true" />
            {todoNeedsYou && !todoActive && (
              <span
                data-testid="strip-todo-dot"
                className="absolute right-px top-0.5 h-1.5 w-1.5 rounded-full bg-accent shadow-[0_0_0_1.5px_var(--color-nav)]"
              />
            )}
          </button>
        </div>
      )}
      {onArtifacts && !visible && (
        <div className="pointer-events-none absolute inset-x-0 top-0 z-[22] w-5 pt-chrome">
          <button
            type="button"
            data-testid="strip-artifacts"
            aria-label={t('artifacts.title')}
            data-tip={t('artifacts.title')}
            data-tip-side="right"
            aria-current={artifactsActive ? 'page' : undefined}
            onClick={onArtifacts}
            className={`pointer-events-auto relative mt-[155px] flex h-[22px] w-5 items-center justify-center rounded-[5px] focus:outline-none focus-visible:ring-1 focus-visible:ring-accent ${
              artifactsActive ? 'text-accent' : 'text-secondary hover:text-primary'
            }`}
          >
            <Files size={14} aria-hidden="true" />
          </button>
        </div>
      )}
      {/* Spec 226: People, one 34px step under Artifacts: 155 + 34 = 189. */}
      {onPeople && !visible && (
        <div className="pointer-events-none absolute inset-x-0 top-0 z-[22] w-5 pt-chrome">
          <button
            type="button"
            data-testid="strip-people"
            aria-label={t('people.title')}
            data-tip={t('people.title')}
            data-tip-side="right"
            onClick={onPeople}
            className="pointer-events-auto relative mt-[189px] flex h-[22px] w-5 items-center justify-center rounded-[5px] text-secondary hover:text-primary focus:outline-none focus-visible:ring-1 focus-visible:ring-accent"
          >
            <Users size={14} aria-hidden="true" />
            {peopleAsking && (
              <span
                data-testid="strip-people-dot"
                className="absolute right-px top-0.5 h-1.5 w-1.5 rounded-full bg-accent shadow-[0_0_0_1.5px_var(--color-nav)]"
              />
            )}
          </button>
        </div>
      )}

      {/* Flyout: overlays while floated, never pushes (only the wrapper's
          width changes, and only when pinned). 248px at x=12 — the list's
          width with the rail cut out of it, sharing 8px of padding under the
          rail (see the header comment). Painted while hidden — opacity + a 6px
          slide, not display:none — because WKWebView blinks a stale layer on
          the first frame after an off-screen-to-visible display swap (spec
          078 §11.7 / reference_wkwebview_compositor_quirks). z-20 sits above
          the static session column and chat, below drawer/modal overlays
          (z-30+). Docked, the shadow goes: a column doesn't cast one. */}
      <div
        role="presentation"
        data-testid="edge-strip-flyout"
        onMouseEnter={() => handleZoneEnter('flyout')}
        onMouseLeave={() => handleZoneLeave('flyout')}
        onClick={handleFlyoutClick}
        className={`absolute left-3 top-0 bottom-0 z-20 w-[248px] transition-all duration-150 ease-out motion-reduce:transition-none ${
          // The list always repaints the chrome (edge-flyout): docked it
          // lands exactly on the window's own chrome and is invisible, and
          // while it slides in or out it covers the project column instead
          // of fading over its text. Floated over a sheet it also casts the
          // column edge shadow.
          pinned
            ? 'edge-flyout translate-x-0 opacity-100'
            : open
              ? 'edge-flyout edge-flyout-floating translate-x-0 opacity-100'
              : 'edge-flyout edge-flyout-floating pointer-events-none -translate-x-1.5 opacity-0'
        }`}
      >
        {children}
      </div>
    </div>
  );
}
