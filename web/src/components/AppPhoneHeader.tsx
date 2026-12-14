// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { PanelLeft } from 'lucide-react';
import { useT } from '../i18n/useT';

interface AppPhoneHeaderProps {
  /** The Workbench's top wash behind the header (home only). */
  wash: boolean;
  onHome: () => void;
  onProjects: () => void;
}

/** The app-wide phone header (spec 154 §5.9). When it shows: utils/appPhoneHeader. */
export default function AppPhoneHeader({ wash, onHome, onProjects }: AppPhoneHeaderProps) {
  const t = useT();
  return (
    <div
      data-testid="mobile-header"
      className={`flex items-center gap-2 pl-4 pr-3 pt-4 pb-2.5 shrink-0 ${wash ? 'wb-wash-top' : ''}`}
    >
      <button
        type="button"
        onClick={onHome}
        aria-label={t('workbench.title')}
        data-testid="mobile-home"
        className="flex min-w-0 flex-1 items-center gap-2 min-h-[44px] text-left"
      >
        <img src="/icon-192.png" alt="" aria-hidden="true" className="h-6 w-6 shrink-0 rounded-md" />
        <span className="text-title font-semibold text-primary">{t('sidebar.wordmark')}</span>
      </button>
      <button
        type="button"
        onClick={onProjects}
        aria-label={t('sidebar.projects')}
        title={t('sidebar.projects')}
        data-testid="mobile-projects"
        className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-lg text-secondary hover:text-primary"
      >
        <PanelLeft size={17} strokeWidth={1.8} aria-hidden="true" />
      </button>
    </div>
  );
}
