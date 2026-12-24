// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useT } from '../i18n/useT';
import type { StringKey } from '../i18n/strings';
import { PROJECT_DOT_WORKING } from '../utils/projectStatus';

export type ProjectMarkState = 'idle' | 'running' | 'approval' | 'error' | 'unread';

/**
 * The project row's state, read off `getProjectDotColor`'s class so the row
 * and the edge strip's aggregate dot keep one source. Spec 222's colour rule
 * decides the colours below: green = working, accent = needs you (an
 * approval), amber = failed.
 */
export function projectMarkState(dotClass: string): ProjectMarkState {
  if (dotClass === PROJECT_DOT_WORKING) return 'running';
  if (dotClass === 'bg-accent') return 'approval';
  if (dotClass === 'bg-warning-text') return 'error';
  return 'idle';
}

const BADGE: Record<Exclude<ProjectMarkState, 'idle'>, { className: string; labelKey: StringKey }> = {
  running: { className: 'bg-success-text project-badge-running', labelKey: 'status.active' },
  approval: { className: 'bg-accent', labelKey: 'status.awaitingApproval' },
  error: { className: 'bg-warning-text', labelKey: 'status.error' },
  /** The desktop sidebar's folded row: a conversation inside is unread. */
  unread: { className: 'bg-accent', labelKey: 'sidebar.session.state.unread' },
};

/** Lucide's folder redrawn on the 14px grid: a 1px stroke on half pixels,
 *  crisp at 1x and 2x (lucide's own at stroke 1.5 renders soft). */
const FOLDER_PATH =
  'M12.5 10.5V5.5a1 1 0 0 0-1-1H7L5.75 2.9Q5.5 2.5 5 2.5H2.5a1 1 0 0 0-1 1v7a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1Z';

/** The badge's ring is cut out of the folder, not painted, so it matches
 *  whatever is behind the row (the chrome gradient, hover, selected). The
 *  hole is centred on the badge's centre (the box's top-right corner). */
const CUT = 'radial-gradient(circle at 14px 0, transparent 4.5px, #000 5px)';

/**
 * Every project row's mark (2026-12-18, prototype C1): a thin muted folder
 * in the 14px leading box, with a 6px status badge on its top-right corner
 * where the 工作台 row's waiting dot sits. Idle shows the folder alone.
 */
export default function ProjectMark({ projectId, state }: { projectId: string; state: ProjectMarkState }) {
  const t = useT();
  const badge = state === 'idle' ? null : BADGE[state];
  const label = badge ? t(badge.labelKey) : undefined;
  return (
    <span className="relative flex w-3.5 shrink-0 items-center justify-center text-muted">
      <svg
        data-testid={`project-folder-${projectId}`}
        width={14}
        height={14}
        viewBox="0 0 14 14"
        fill="none"
        stroke="currentColor"
        strokeWidth={1}
        strokeLinejoin="round"
        aria-hidden="true"
        style={badge ? { WebkitMaskImage: CUT, maskImage: CUT } : undefined}
      >
        <path d={FOLDER_PATH} />
      </svg>
      {badge && (
        <span
          data-testid={`project-badge-${projectId}`}
          data-state={state}
          role="img"
          aria-label={label}
          title={label}
          className={`absolute -right-[3px] -top-[3px] h-1.5 w-1.5 rounded-full ${badge.className}`}
        />
      )}
    </span>
  );
}
