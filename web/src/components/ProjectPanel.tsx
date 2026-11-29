// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * ProjectPanel — the project list on desktop, on every route (2026-11-29;
 * replaces the edge strip's hover peek). It used to fold only inside a
 * project, so on 工作台 (where the app opens) and Settings there was no
 * toggle at all.
 *
 * The real `Sidebar` (children, verbatim: its rows, order, drag-reorder,
 * Workbench and import entries, new project, settings) stays on screen as a
 * 260px column. It folds to a 44px strip with ONE toggle, which sits in the
 * same place in both states: below the macOS band (whose native drag strip
 * swallows clicks), at the left of the list's wordmark row. Folded, the strip
 * also keeps the Workbench glyph (spec 154), the aggregate "needs you" dot
 * of other projects, and 设置 at its foot.
 *
 * Inside a project below ~1180px wide (`overlay`) the panel starts folded and opening it
 * floats the list over the session column instead of squeezing it; a project
 * click, Esc or a press outside closes it again. No hover opens anything.
 */

import { useEffect, useRef, type ReactNode } from 'react';
import { LayoutGrid, PanelLeft, Settings } from 'lucide-react';
import type { Project, AgentRunStatus } from '../types';
import { useT } from '../i18n/useT';
import { getProjectDotColor } from '../utils/projectStatus';

/** Window width below which the panel starts folded and opens as an overlay. */
export const PANEL_OVERLAY_BELOW = 1180;

interface ProjectPanelProps {
  projects: Project[];
  /** Excluded from the aggregate dot — the strip never reports on itself. */
  currentProjectId?: string;
  /** Anything waits on the user (spec 154): the glyph's blue dot. */
  waiting?: boolean;
  /** The Workbench glyph was clicked. Absent = no glyph. */
  onHome?: () => void;
  homeActive?: boolean;
  /** Folded: the 设置 glyph at the foot of the strip (the list's 设置 row).
   *  Absent = no glyph. */
  onSettings?: () => void;
  settingsActive?: boolean;
  agentStatuses: Record<string, AgentRunStatus>;
  pendingApprovals: Record<string, number>;
  subAgentsRunning?: Record<string, boolean>;
  /** The list is on screen (docked, or floated in overlay mode). */
  open: boolean;
  /** Narrow window: open floats over the session column. */
  overlay: boolean;
  onToggle: () => void;
  /** Overlay only: close it (a selection inside, Esc, a press outside). */
  onClose: () => void;
  /** The real `Sidebar`, rendered with `toggleSpace`. */
  children: ReactNode;
}

/** Aggregate dot over every project except the current one: red (error)
 *  beats amber (approval pending) beats nothing (spec 078 §4.4). */
function aggregateDot(
  projects: Project[],
  currentProjectId: string | undefined,
  agentStatuses: Record<string, AgentRunStatus>,
  pendingApprovals: Record<string, number>,
  subAgentsRunning: Record<string, boolean>,
): { color: 'bg-error-text' | 'bg-warning-text' | null; count: number } {
  let color: 'bg-error-text' | 'bg-warning-text' | null = null;
  let count = 0;
  for (const project of projects) {
    if (project.project_id === currentProjectId) continue;
    const dot = getProjectDotColor(project.project_id, agentStatuses, pendingApprovals, subAgentsRunning);
    if (dot !== 'bg-error-text' && dot !== 'bg-warning-text') continue;
    count += 1;
    if (dot === 'bg-error-text') color = 'bg-error-text';
    else if (color !== 'bg-error-text') color = 'bg-warning-text';
  }
  return { color, count };
}

/** The shortcut the glyph names: ⌘0 on a Mac, Ctrl+0 elsewhere. */
export function homeShortcutLabel(): string {
  const nav = typeof navigator !== 'undefined' ? navigator : undefined;
  const platform = (nav as { userAgentData?: { platform?: string } } | undefined)?.userAgentData?.platform
    ?? nav?.platform ?? '';
  return /mac|iphone|ipad/i.test(platform) ? '⌘0' : 'Ctrl+0';
}

export default function ProjectPanel({
  projects,
  currentProjectId,
  waiting = false,
  onHome,
  homeActive = false,
  onSettings,
  settingsActive = false,
  agentStatuses,
  pendingApprovals,
  subAgentsRunning = {},
  open,
  overlay,
  onToggle,
  onClose,
  children,
}: ProjectPanelProps) {
  const t = useT();
  const rootRef = useRef<HTMLDivElement>(null);
  const docked = open && !overlay;
  const floating = open && overlay;

  // Overlay: Esc and a press outside close it.
  useEffect(() => {
    if (!floating) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !e.defaultPrevented) onClose();
    };
    const onDown = (e: PointerEvent) => {
      if (rootRef.current && !e.composedPath().includes(rootRef.current)) onClose();
    };
    window.addEventListener('keydown', onKey);
    document.addEventListener('pointerdown', onDown);
    return () => {
      window.removeEventListener('keydown', onKey);
      document.removeEventListener('pointerdown', onDown);
    };
  }, [floating, onClose]);

  const { color: dotColor, count: dotCount } = aggregateDot(
    projects, currentProjectId, agentStatuses, pendingApprovals, subAgentsRunning,
  );
  const dotTitle = dotCount === 1 ? t('strip.needsYou.one') : t('strip.needsYou.other', { n: dotCount });

  return (
    // Only this wrapper changes size: 260 docked, 44 folded (and in overlay
    // mode, where the open list floats). Width, not transform (WKWebView
    // blinks a stale layer after a transformed layer's visibility swap).
    <div
      ref={rootRef}
      data-testid="edge-strip-wrapper"
      data-tour="edge-strip"
      data-pinned={docked ? 'true' : 'false'}
      data-open={open ? 'true' : 'false'}
      className={`relative h-full shrink-0 transition-[width] duration-200 ease-out motion-reduce:transition-none ${
        docked ? 'w-[260px]' : 'w-[44px]'
      }`}
    >
      {/* The one toggle: same place folded and open (the list's wordmark row
          leaves room for it), below the macOS band. */}
      <button
        type="button"
        data-testid="project-panel-toggle"
        aria-label={t(open ? 'sidebar.collapse' : 'sidebar.expand')}
        aria-expanded={open}
        onClick={onToggle}
        className="absolute left-2 top-[calc(var(--chrome-top)+12px)] z-[23] inline-flex h-7 w-7 items-center justify-center rounded-md text-secondary transition-colors hover:bg-chrome-hover hover:text-primary focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
      >
        <PanelLeft size={18} strokeWidth={1.8} aria-hidden="true" />
      </button>

      {/* Folded: the Workbench glyph at the height of the list's 工作台 row,
          and the aggregate dot under it. */}
      {!docked && !floating && (
        <div className="pointer-events-none absolute inset-x-0 top-0 z-[22] flex flex-col items-center pt-chrome">
          {onHome && (
            <button
              type="button"
              data-testid="strip-workbench"
              aria-label={t('workbench.title')}
              aria-current={homeActive ? 'page' : undefined}
              aria-keyshortcuts={homeShortcutLabel() === '⌘0' ? 'Meta+0' : 'Control+0'}
              onClick={onHome}
              className={`pointer-events-auto relative mt-[87px] flex h-7 w-7 items-center justify-center rounded-md hover:bg-chrome-hover focus:outline-none focus-visible:ring-1 focus-visible:ring-accent ${
                homeActive ? 'text-accent' : 'text-secondary hover:text-primary'
              }`}
            >
              <LayoutGrid size={14} strokeWidth={2} aria-hidden="true" />
              {waiting && !homeActive && (
                <span
                  data-testid="strip-workbench-dot"
                  className="absolute right-1 top-1 h-1.5 w-1.5 rounded-full bg-accent shadow-[0_0_0_1.5px_var(--color-nav)]"
                />
              )}
            </button>
          )}
          {dotColor && (
            <span
              data-testid="strip-dot"
              role="img"
              aria-label={dotTitle}
              className={`mt-3 h-1.5 w-1.5 shrink-0 rounded-full ${dotColor}`}
            />
          )}
        </div>
      )}
      {/* Folded: 设置 at the height of the list's 设置 row, so it stays one
          click away (2026-11-29). */}
      {!docked && !floating && onSettings && (
        <button
          type="button"
          data-testid="strip-settings"
          aria-label={t('sidebar.settings')}
          aria-current={settingsActive ? 'page' : undefined}
          onClick={onSettings}
          className={`absolute bottom-[46px] left-2 z-[22] flex h-7 w-7 items-center justify-center rounded-md hover:bg-chrome-hover focus:outline-none focus-visible:ring-1 focus-visible:ring-accent ${
            settingsActive ? 'text-accent' : 'text-secondary hover:text-primary'
          }`}
        >
          <Settings size={15} strokeWidth={1.9} aria-hidden="true" />
        </button>
      )}

      {/* The list. Docked it lands on the window's own chrome; floated it is
          a surface of its own with the column edge shadow, over the session
          column (z-20: above the column and chat, below drawers / modals).
          A click on anything inside closes the overlay: every control in the
          list is a selection. Not mounted while folded. */}
      {open && (
        <div
          role="presentation"
          data-testid="edge-strip-flyout"
          onClick={floating ? onClose : undefined}
          className={`absolute left-0 top-0 bottom-0 z-20 w-[260px] ${
            floating ? 'edge-flyout edge-flyout-floating' : 'edge-flyout'
          }`}
        >
          {children}
        </div>
      )}
    </div>
  );
}
