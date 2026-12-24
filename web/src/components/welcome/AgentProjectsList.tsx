// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The Projects band's list (2026-12-23): the user's projects by the agent
 * they come from. A project from an agent's own project list is ticked
 * (`preticked`, the daemon's call); a folder known only from conversations is
 * not. Everything else sits unticked behind one "other folders" line, whose
 * fold never hides a ticked row: what Start counts is what is on screen.
 */

import { useState, type Dispatch, type SetStateAction } from 'react';
import { Check, ChevronDown, ChevronRight, ICON_STROKE_STRONG } from '../icons';
import { useT } from '../../i18n/useT';
import { getAgentIcon } from '../../utils/agentIcons';
import { formatRelativeTime } from '../../utils/relativeTime';
import {
  agentDisplayName, folderKey, isFolderChecked, sectionToggle, withAdded, withLateRowsUnchecked, withTickChange,
  withTicksChange, type ImportCandidate, type ImportChoices, type ImportableResponse,
} from '../../utils/onboarding';
import AgentGlyph from './AgentGlyph';
import { rowGroup } from './welcomeModel';

function Box({ state }: { state: 'all' | 'some' | 'none' }) {
  return (
    <span
      aria-hidden="true"
      className={`inline-grid h-4 w-4 shrink-0 place-items-center rounded-[4px] border transition-colors duration-150 ${
        state === 'none' ? 'border-muted bg-card' : 'border-accent bg-accent text-white'
      }`}
    >
      {state === 'all' && <Check size={12} strokeWidth={ICON_STROKE_STRONG} />}
      {state === 'some' && <span className="h-[2px] w-2 rounded bg-white" />}
    </span>
  );
}

const shortPath = (p: string) => p.replace(/^\/Users\/(?!Shared\/)[^/]+/, '~');

export default function AgentProjectsList({ data, choices: [choices, setChoices] }: {
  data: ImportableResponse;
  choices: [ImportChoices, Dispatch<SetStateAction<ImportChoices>>];
}) {
  const t = useT();
  const [otherOpen, setOtherOpen] = useState(false);
  // Folding "other folders" leaves the rows ticked at that moment in view,
  // also after they are unticked: a row never vanishes under the pointer.
  const [kept, setKept] = useState<readonly string[]>([]);
  const shown = withAdded(data, choices.added);
  const ticks = withLateRowsUnchecked(shown, choices.ticks, choices.offered);
  const addedKeys = new Set((choices.added ?? []).flatMap((a) => a.rows.map((r) => r.key ?? r.path)));
  const rows = shown.candidates;
  const groupOf = (c: ImportCandidate) => (addedKeys.has(c.key ?? c.path) ? 'added' : rowGroup(c));
  const order = [...new Set(rows.map(groupOf))].filter((g) => g !== 'other' && g !== 'added');
  if (addedKeys.size > 0) order.unshift('added');
  const other = rows.filter((c) => groupOf(c) === 'other');
  const isOn = (c: ImportCandidate) => isFolderChecked(c, ticks);
  const otherShown = otherOpen ? other : other.filter((c) => isOn(c) || kept.includes(c.path));
  const toggleOther = () => {
    if (otherOpen) setKept(other.filter(isOn).map((c) => c.path));
    setOtherOpen(!otherOpen);
  };

  const row = (c: ImportCandidate, home: string) => {
    const on = isOn(c);
    // The group's own agent is the heading; the row shows only the others.
    const also = [...new Set([...(c.native_in ?? []), ...Object.keys(c.by_agent ?? {}).filter((a) => (c.by_agent?.[a] ?? 0) > 0)])]
      .filter((a) => a !== home)
      // One mark once: Claude Code and Claude Cowork share theirs.
      .filter((a, i, all) => all.findIndex((b) => getAgentIcon(b).src === getAgentIcon(a).src) === i);
    return (
      <li key={c.path}>
        <button
          type="button"
          role="checkbox"
          aria-checked={on}
          disabled={c.already_imported}
          onClick={() => setChoices((prev) => withTickChange(prev, data, folderKey(c.path), !on))}
          data-testid={`import-check-${c.path}`}
          className="flex h-9 w-full min-w-0 items-center gap-2.5 rounded-[8px] px-2.5 text-left transition-colors duration-150 hover:bg-card-hover max-md:h-11"
        >
          <Box state={on ? 'all' : 'none'} />
          <span className="max-w-[60%] shrink-0 truncate text-body text-primary">{c.name}</span>
          <span className="min-w-0 flex-1 truncate text-caption text-muted" title={c.path}>{shortPath(c.path)}</span>
          {also.length > 0 && (
            <span className="flex shrink-0 items-center gap-0.5">
              {also.slice(0, 4).map((a) => <AgentGlyph key={a} slug={a} size={14} title={agentDisplayName(a)} />)}
            </span>
          )}
          <span className="w-[72px] shrink-0 truncate text-right text-caption text-secondary">
            {c.already_imported ? t('importProjects.alreadyImported') : c.last_activity ? formatRelativeTime(c.last_activity, t) : ''}
          </span>
        </button>
      </li>
    );
  };

  return (
    <div className="p-1.5" data-testid="agent-projects">
      {order.map((g) => {
        const list = rows.filter((c) => groupOf(c) === g);
        const on = new Map(list.filter((c) => !c.already_imported).map((c) => [folderKey(c.path), isOn(c)]));
        const section = sectionToggle([...on.keys()], [], (k) => on.get(k) ?? false);
        const name = g === 'added' ? t('importProjects.addedGroup') : agentDisplayName(g);
        return (
          <section key={g} className="mb-2" data-testid={`agent-projects-${g}`}>
            <button
              type="button"
              role="checkbox"
              aria-checked={section.state === 'all' ? true : section.state === 'some' ? 'mixed' : false}
              aria-label={name}
              onClick={() => setChoices((prev) => withTicksChange(prev, data, section.keys, section.checked))}
              className="flex h-9 w-full items-center gap-2.5 px-2.5 text-left"
            >
              <Box state={section.state} />
              {g !== 'added' && <AgentGlyph slug={g} size={18} />}
              <span className="truncate text-body font-medium text-primary">{name}</span>
            </button>
            <ul className="pl-[26px]">{list.map((c) => row(c, g))}</ul>
          </section>
        );
      })}
      {other.length > 0 && (
        <section data-testid="agent-projects-other">
          <button
            type="button"
            onClick={toggleOther}
            aria-expanded={otherOpen}
            className="flex h-9 w-full items-center gap-2.5 px-2.5 text-left text-body text-secondary transition-colors duration-150 hover:text-primary"
          >
            <span className="grid h-4 w-4 place-items-center">
              {otherOpen ? <ChevronDown size={14} aria-hidden="true" /> : <ChevronRight size={14} aria-hidden="true" />}
            </span>
            {t(other.length === 1 ? 'importProjects.other.one' : 'importProjects.other.other', { n: other.length })}
          </button>
          {otherShown.length > 0 && <ul className="pl-[26px]">{otherShown.map((c) => row(c, 'other'))}</ul>}
        </section>
      )}
    </div>
  );
}
