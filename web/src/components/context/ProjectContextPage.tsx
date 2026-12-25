// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The project page, shown when a project is opened, above the composer. The
 * page itself is shared with the Orbit plugin's dashboard: its home is the
 * plugin repo (web/src/project-page/), and the app renders the copy in
 * src/vendor/project-page/ (scripts/sync_project_page.py). This file is the
 * app's side of it: the data (GET /api/v2/projects/{id}/context, one fetch
 * per project shared by every mount), the locale and theme, the agents'
 * names and marks, and where a file opens (ChatTab's full-size viewer).
 */

import { useEffect, useState } from 'react';
import { isBlank, ProjectPage, type AgentMark, type ProjectPageData } from '@orbital/project-page/index.ts';
import { api } from '../../config';
import { useLocale } from '../../i18n/LocaleContext';
import { getAgentIcon } from '../../utils/agentIcons';
import { AgentLogo } from '../history/AgentLogo';
import { agentName } from '../history/historyModel';
import './projectPageTheme.css';

// One fetch per project, shared by every mount of the page.
const cache = new Map<string, ProjectPageData>();
// The projects whose cached answer is a fresh build (not the server's stored copy).
const freshIn = new Set<string>();
// The projects whose page could not be read: nothing is drawn for them.
const unread = new Set<string>();
const listeners = new Set<() => void>();

/** The route's answer: the page's data, and `stale` when it is the server's stored copy of the last answer, served at
 *  once while it builds a fresh one (asked for with `?fresh=1`). */
type ContextAnswer = ProjectPageData & { stale?: boolean };

function keep(projectId: string, d: ContextAnswer | undefined): boolean {
  if (!d || !Array.isArray(d.sessions)) return false;
  // A stored copy never replaces a fresh answer already drawn.
  if (d.stale && freshIn.has(projectId)) return true;
  if (!d.stale) freshIn.add(projectId);
  cache.set(projectId, d);
  listeners.forEach((l) => l());
  return true;
}

function markUnread(projectId: string): void {
  if (cache.has(projectId) || unread.has(projectId)) return;
  unread.add(projectId);
  listeners.forEach((l) => l());
}

/** How far a project has come: `empty` draws nothing on its page, so the composer takes the middle of it; `untouched`
 *  holds files but no session yet; `unknown` until its answer arrives. */
export type ProjectStart = 'unknown' | 'empty' | 'untouched' | 'used';

/** Read from the page's own kept answer (ProjectContextPage asks for it). */
export function useProjectStart(projectId: string): ProjectStart {
  const [, bump] = useState(0);
  useEffect(() => {
    const l = () => bump((n) => n + 1);
    listeners.add(l);
    l();   // an answer kept between the render and this effect
    return () => { listeners.delete(l); };
  }, []);
  const d = cache.get(projectId);
  if (!d) return unread.has(projectId) ? 'empty' : 'unknown';
  if (isBlank(d)) return 'empty';
  return d.sessions.length === 0 ? 'untouched' : 'used';
}

function useProjectContext(projectId: string, refreshKey: number): ProjectPageData | null {
  const [, bump] = useState(0);
  useEffect(() => {
    const l = () => bump((n) => n + 1);
    listeners.add(l);
    return () => { listeners.delete(l); };
  }, []);
  useEffect(() => {
    let live = true;
    const url = `/api/v2/projects/${encodeURIComponent(projectId)}/context`;
    api<ContextAnswer>(url)
      .then((d) => {
        if (!live) return;
        if (!keep(projectId, d)) { markUnread(projectId); return; }
        if (!d.stale) return;
        // The stored copy is drawn; the fresh build follows.
        return api<ContextAnswer>(`${url}?fresh=1`).then((f) => { if (live) keep(projectId, f); });
      })
      .catch(() => { if (live) markUnread(projectId); });
    return () => { live = false; };
  }, [projectId, refreshKey]);
  return cache.get(projectId) ?? null;
}

/** True when the project's kept answer lists `path` as one of its memory files and says it is not written yet (a new
 *  project's Goals, Now, Decisions, Lessons). False when there is no answer yet, or for any other file: only what the
 *  page already knows is told, nothing is asked. Follows the answer: a later one that has the file turns it false. */
export function useUnwrittenMemoryFile(projectId: string, path: string): boolean {
  const [, bump] = useState(0);
  useEffect(() => {
    const l = () => bump((n) => n + 1);
    listeners.add(l);
    return () => { listeners.delete(l); };
  }, []);
  const rel = path.split('\\').join('/').replace(/^\.\//, '');
  const file = cache.get(projectId)?.memory?.files?.find((f) => f.path === rel);
  return !!file && file.exists === false;
}

const readTheme = (): 'light' | 'dark' => (document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light');

/** The app's theme, as the document element names it. */
function useTheme(): 'light' | 'dark' {
  const [theme, setTheme] = useState(readTheme);
  useEffect(() => {
    const mo = new MutationObserver(() => setTheme(readTheme()));
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => mo.disconnect();
  }, []);
  return theme;
}

const agentMark = (slug: string): AgentMark => {
  const icon = getAgentIcon(slug);
  return { src: icon.src || undefined, color: icon.color, letter: icon.monogram, tile: slug !== 'orbital' };
};
const Logo = ({ slug }: { slug: string }) => <AgentLogo slug={slug} />;
// A file opened from the page shows over it (ContextFileView): the sheet stays up under it.
const covered = () => !!document.querySelector('[data-testid="context-file-view"]');

export interface ProjectContextPageProps {
  projectId: string;
  projectName: string;
  workspace: string;
  refreshKey: number;
  onOpenFile: (rel: string) => void;
  /** Open one of the project's sessions (the orbit's session points). */
  onOpenSession?: (sessionId: string) => void;
}

export default function ProjectContextPage({ projectId, projectName, workspace, refreshKey, onOpenFile, onOpenSession }: ProjectContextPageProps) {
  const data = useProjectContext(projectId, refreshKey);
  const { locale } = useLocale();
  const theme = useTheme();
  // The server names the folder home-relative (~/…) when it is under the user's home; the full path is the tip.
  return (
    <ProjectPage data={data} name={projectName} folder={data?.project.path ?? workspace} folderTitle={workspace}
      locale={locale} theme={theme} openFile={onOpenFile} openSession={onOpenSession} agentName={agentName} agentMark={agentMark} Logo={Logo}
      covered={covered} />
  );
}
