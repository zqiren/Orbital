// SPDX-License-Identifier: GPL-3.0-or-later
//
// What a host gives the project page: everything host-specific comes in
// here, and the page imports nothing from either host. README.md lists the
// CSS variables a host defines.

import type { ReactNode } from 'react';
import type { ProjectPageData } from './data.ts';
import type { Picture } from './model.ts';
import type { Locale } from './strings.ts';

/** An agent's mark for the canvas and the pictures' tooltips: its image, or a colour and a letter. */
export interface AgentMark {
  src?: string;
  color: string;
  letter: string;
  /** drawn on a small tile (the marks that need a light ground in dark) */
  tile?: boolean;
}

/** One more item on the line under the picture: pressed, it raises the sheet with its body. */
export interface PageTab {
  key: string;
  label: string;
  count?: number;
  /** 'full': the sheet covers the whole picture (a file browser); default: the artifact list's height */
  size?: 'sheet' | 'full';
  body: ReactNode;
}

export interface ProjectPageProps {
  /** The page's data, fetched by the host; null until its first answer. A new object is the refresh: the page keeps
   *  where it is (the picture, an open folder, the sheet) and draws what was added. */
  data: ProjectPageData | null;
  /** The head, shown before the data arrives: the project's name, its folder as printed, the full folder as the tip. */
  name: string;
  folder: string;
  folderTitle?: string;
  locale: Locale;
  theme: 'light' | 'dark';
  /** Open a file of the project, by its path relative to the project folder (an artifact, or a memory file). */
  openFile: (rel: string) => void;
  /** Open one of the project's sessions (`PageSession.id`); absent: the orbit's session points are only pointed at. */
  openSession?: (id: string) => void;
  agentName: (slug: string) => string;
  agentMark: (slug: string) => AgentMark;
  /** An agent's mark in the page's rows and figures: the host's own, so it looks as it does elsewhere in the host. */
  Logo: (p: { slug: string }) => ReactNode;
  /** The picture shown, when the host keeps the choice (default: the page's, remembered on this device). */
  picture?: { view: Picture; onView: (v: Picture) => void };
  /** Under the figures (the plugin: Start and Record). */
  figuresExtra?: ReactNode;
  /** More items on the line under the picture, before 产出 (the plugin: its sessions and files). */
  tabs?: PageTab[];
  /** The sheet open when the page opens: 'artifacts', or one of `tabs`' keys (the plugin: a link to a project's list). */
  initialSheet?: string;
  /** The tree's Save image, with the brand set on the saved picture; absent: no button. */
  saveImage?: { icon: string; name: string };
  /** True while the host shows something over the page that a press may land on (a file it opened from the
   *  sheet): the sheet stays up under it. */
  covered?: () => boolean;
}
