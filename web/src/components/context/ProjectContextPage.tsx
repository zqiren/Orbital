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
import { ProjectPage, type AgentMark, type ProjectPageData } from '@orbital/project-page/index.ts';
import { api } from '../../config';
import { useLocale } from '../../i18n/LocaleContext';
import { getAgentIcon } from '../../utils/agentIcons';
import { AgentLogo } from '../history/AgentLogo';
import { agentName } from '../history/historyModel';
import './projectPageTheme.css';

// One fetch per project, shared by every mount of the page.
const cache = new Map<string, ProjectPageData>();
const listeners = new Set<() => void>();

function useProjectContext(projectId: string, refreshKey: number): ProjectPageData | null {
  const [, bump] = useState(0);
  useEffect(() => {
    const l = () => bump((n) => n + 1);
    listeners.add(l);
    return () => { listeners.delete(l); };
  }, []);
  useEffect(() => {
    let live = true;
    api<ProjectPageData>(`/api/v2/projects/${encodeURIComponent(projectId)}/context`)
      .then((d) => {
        if (!live || !d || !Array.isArray(d.sessions)) return;
        cache.set(projectId, d);
        listeners.forEach((l) => l());
      })
      .catch(() => {});
    return () => { live = false; };
  }, [projectId, refreshKey]);
  return cache.get(projectId) ?? null;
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
}

export default function ProjectContextPage({ projectId, projectName, workspace, refreshKey, onOpenFile }: ProjectContextPageProps) {
  const data = useProjectContext(projectId, refreshKey);
  const { locale } = useLocale();
  const theme = useTheme();
  // The server names the folder home-relative (~/…) when it is under the user's home; the full path is the tip.
  return (
    <ProjectPage data={data} name={projectName} folder={data?.project.path ?? workspace} folderTitle={workspace}
      locale={locale} theme={theme} openFile={onOpenFile} agentName={agentName} agentMark={agentMark} Logo={Logo} covered={covered} />
  );
}
