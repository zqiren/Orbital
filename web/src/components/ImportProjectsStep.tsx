// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * ImportProjectsStep — the project checklist built from the user's agent
 * history (spec 138, wizard step 2 and the "Import projects from your agents"
 * dialog).
 *
 * The daemon decides what is offered checked (`preticked`, 1216): folders they
 * worked in (git repos, folders with AGENTS.md / CLAUDE.md, or 3+
 * conversations) during the last 30 days; then — collapsed and unchecked —
 * the older ones, under a fold whose checkbox brings them all in; then —
 * collapsed and unchecked — folders with only one or two conversations; then
 * groups of scattered conversations that belong together. A group needs a
 * folder before it can be imported; without one it stays on the list but is
 * neither sent nor counted. One POST /onboarding/import creates them all
 * (link-only: Orbital writes nothing into a folder until it is first used,
 * and starts nothing: batch 1114 removed the background read). Each section
 * heading carries one checkbox that clears or ticks its rows (spec 178).
 *
 * 1219: Add folder, on the folders heading, opens the folder picker. The
 * folder picked comes in as one block (its path, one checkbox for all its
 * sub-folders, each untickable) or, when it is itself a project or has no
 * sub-folders, as one row; ticked either way. A detected row for a folder in
 * the block moves into it. Nothing is stored before the import, which is the
 * same one POST.
 *
 * Candidates render at once; groups arrive when the scan is ready (the
 * `scan` prop polls). Data comes from `useOnboardingScan` so the wizard can
 * decide whether to show this step before it does.
 */

import { useState, type Dispatch, type SetStateAction } from 'react';
import { Check, ChevronDown, ChevronRight, FolderOpen, FolderPlus, Loader2, Search } from './icons';
import { api } from '../config';
import { useT } from '../i18n/useT';
import type { StringKey } from '../i18n/strings';
import { formatRelativeTime } from '../utils/relativeTime';
import {
  agentDisplayName,
  buildImportRequest,
  folderKey,
  groupFolder,
  groupKey,
  isFolderChecked,
  isGroupChecked,
  isOlderFolder,
  landingProjectId,
  sectionToggle,
  uncheckedCount,
  withLateRowsUnchecked,
  withAdded,
  withAddedFolder,
  withTickChange,
  withTicksChange,
  NO_CHOICES,
  type AddedFolder,
  type FolderCandidatesResponse,
  type GroupReason,
  type ImportChoices,
  type ImportCandidate,
  type ImportGroup,
  type ImportResult,
} from '../utils/onboarding';
import { sendTelemetry } from '../utils/telemetry';
import type { OnboardingScan } from '../hooks/useOnboardingScan';
import FolderBrowserPanel from './FolderBrowserPanel';

interface ImportProjectsStepProps {
  scan: OnboardingScan;
  /** After a successful import: what was created, and the project to land in
   *  (the most recently active one; null when nothing was created). */
  onImported: (result: ImportResult, landingProjectId: string | null) => void;
  onBack?: () => void;
  /** Leave without importing. The wizard labels it Skip, the dialog Cancel. */
  onSkip?: () => void;
  skipLabel?: string;
  /** The dialog's layout: the list scrolls and the actions sit in a footer
   *  below it, always in view (a long list used to hide Cancel and Import). */
  scrollable?: boolean;
  /** Controlled choices (the Welcome page's), so they outlive this list's mount. */
  choices?: [ImportChoices, Dispatch<SetStateAction<ImportChoices>>];
  /** The Welcome page's checklist: no actions (its Start imports), no scan
   *  states (its band line shows them), and a search over a long list. */
  embedded?: boolean;
}

/** A list this long gets a search field (embedded only). */
const SEARCH_FROM = 12;

const basename = (p: string) => p.replace(/\\/g, '/').split('/').filter(Boolean).pop() ?? p;

/** "Claude Code 182 · Codex 41" — product names and numbers, not translated. */
function agentCounts(byAgent: Record<string, number> | undefined): string {
  return Object.entries(byAgent ?? {})
    .filter(([, n]) => n > 0)
    .sort((a, b) => b[1] - a[1])
    .map(([slug, n]) => `${agentDisplayName(slug)} ${n}`)
    .join(' · ');
}

const REASON_KEY: Record<string, StringKey> = {
  same_skill: 'importProjects.reason.sameSkill',
  same_files: 'importProjects.reason.sameFiles',
  same_request: 'importProjects.reason.sameRequest',
  same_folder: 'importProjects.reason.sameFolder',
};

function reasonText(t: ReturnType<typeof useT>, r: GroupReason): string | null {
  const key = REASON_KEY[r.kind];
  return key ? t(key, { value: r.value, count: r.count }) : null;
}

const checkboxClass = 'mt-0.5 h-4 w-4 shrink-0 accent-accent cursor-pointer';

/** A section heading's checkbox: ticked, indeterminate or empty; no text. */
function SectionCheckbox({ state, label, onToggle, testId }: {
  state: 'all' | 'some' | 'none';
  label: string;
  onToggle: () => void;
  testId: string;
}) {
  return (
    <input
      type="checkbox"
      checked={state === 'all'}
      ref={(el) => { if (el) el.indeterminate = state === 'some'; }}
      onChange={onToggle}
      aria-label={label}
      data-testid={testId}
      className="h-4 w-4 shrink-0 accent-accent cursor-pointer"
    />
  );
}

export default function ImportProjectsStep({
  scan,
  onImported,
  onBack,
  onSkip,
  skipLabel,
  scrollable = false,
  choices,
  embedded = false,
}: ImportProjectsStepProps) {
  const t = useT();
  // The user's choices. The wizard holds them itself so they survive Back to
  // Agents and forward again (this step remounts); the dialog keeps its own.
  const ownChoices = useState<ImportChoices>(NO_CHOICES);
  const [{ ticks: userTicks, offered, chosen, added: addedFolders }, setChoices] = choices ?? ownChoices;
  const added: AddedFolder[] = addedFolders ?? [];
  const setChosen = (update: (prev: Record<string, string>) => Record<string, string>) =>
    setChoices((prev) => ({ ...prev, chosen: update(prev.chosen) }));
  const [showMinor, setShowMinor] = useState(false);
  const [showOlder, setShowOlder] = useState(false);
  const [browsingGroup, setBrowsingGroup] = useState<string | null>(null);
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState(false);
  const [query, setQuery] = useState('');
  const [addOpen, setAddOpen] = useState(false);
  const [addBusy, setAddBusy] = useState(false);
  const [addError, setAddError] = useState<'unreadable' | 'empty' | null>(null);

  const raw = scan.importable;
  // The list with the added folders' rows in it: counts, ticks and the
  // import request treat them like every row.
  const data = withAdded(raw, added);
  const candidates = data?.candidates ?? [];
  const inBlock = new Set(added.flatMap((b) => b.rows.map((r) => folderKey(r.path))));
  const detected = candidates.filter((c) => !inBlock.has(folderKey(c.path)));
  const allGroups = data?.groups ?? [];
  const q = embedded ? query.trim().toLowerCase() : '';
  const hit = (text: string) => !q || text.toLowerCase().includes(q);
  const searching = q.length > 0;
  const shownCandidates = detected.filter((c) => hit(`${c.name} ${c.path}`));
  const shownBlocks = added
    .map((b) => ({ ...b, rows: b.rows.filter((c) => hit(`${c.name} ${c.path}`)) }))
    .filter((b) => b.rows.length > 0);
  const blockRows = shownBlocks.flatMap((b) => b.rows);
  const groups = allGroups.filter((g) => hit(`${groupFolder(g, chosen) ?? ''} ${(g.reasons ?? []).map((r) => r.value).join(' ')}`));
  const major = shownCandidates.filter((c) => !c.minor && !isOlderFolder(c));
  const older = shownCandidates.filter(isOlderFolder);
  const minor = shownCandidates.filter((c) => c.minor);
  const minorOpen = showMinor || searching;
  const olderOpen = showOlder || searching;
  const ticks = data ? withLateRowsUnchecked(data, userTicks, offered) : userTicks;
  const request = data ? buildImportRequest(data, ticks, chosen) : { folders: [], groups: [] };
  const count = request.folders.length + request.groups.length;
  const scanning = !scan.settled && data?.status === 'scanning';

  // The first change pins every row to the tick it shows; after it only the
  // user's clicks check a row (withTickChange, withLateRowsUnchecked). `data`
  // is the list on screen at the click.
  const toggle = (key: string, checked: boolean) => {
    setChoices((prev) => withTickChange(prev, data, key, checked));
  };

  // Spec 178 §5.1: one checkbox per section heading. The folders one governs
  // the rows on screen and any collapsed older or minor folder that is ticked.
  const open = (rows: ImportCandidate[]) => rows.filter((c) => !c.already_imported);
  const folderTicked = new Map(candidates.map((c) => [folderKey(c.path), isFolderChecked(c, ticks)]));
  const isFolderTicked = (key: string) => folderTicked.get(key) ?? false;
  const keysOf = (rows: ImportCandidate[]) => open(rows).map((c) => folderKey(c.path));
  const folderSection = sectionToggle(
    [...keysOf(blockRows), ...keysOf(major), ...(olderOpen ? keysOf(older) : []), ...(minorOpen ? keysOf(minor) : [])],
    [...(olderOpen ? [] : keysOf(older)), ...(minorOpen ? [] : keysOf(minor))],
    isFolderTicked,
  );
  // 1216: the older fold's own checkbox governs all its rows, folded or not,
  // and opens the fold when it ticks them, so what it brings in is in view.
  const olderSection = sectionToggle(keysOf(older), [], isFolderTicked);
  const groupTicked = new Map(groups.map((g) => [groupKey(g.id), isGroupChecked(g, ticks)]));
  const groupSection = sectionToggle(
    groups.map((g) => groupKey(g.id)), [], (key) => groupTicked.get(key) ?? false);
  const toggleSection = (section: { keys: string[]; checked: boolean }) => {
    setChoices((prev) => withTicksChange(prev, data, section.keys, section.checked));
  };

  async function addFolder(path: string) {
    if (addBusy) return;
    setAddBusy(true);
    setAddError(null);
    try {
      const picked = await api<FolderCandidatesResponse>(
        `/api/v2/onboarding/folder-candidates?path=${encodeURIComponent(path)}`,
      );
      if (!picked || !Array.isArray(picked.candidates) || picked.candidates.length === 0) {
        setAddError('empty');
        return;
      }
      setChoices((prev) => withAddedFolder(prev, raw, picked));
      setAddOpen(false);
    } catch {
      // 403 unreadable, 404 gone: the picker stays open for another choice.
      setAddError('unreadable');
    } finally {
      setAddBusy(false);
    }
  }

  function renderAdded(b: AddedFolder) {
    if (b.single) {
      return <ul key={b.key} className="mb-2 space-y-2" data-testid={`import-added-${b.path}`}>{b.rows.map(renderFolder)}</ul>;
    }
    const section = sectionToggle(keysOf(b.rows), [], isFolderTicked);
    const name = basename(b.path);
    return (
      <div key={b.key} className="mb-3" data-testid={`import-added-${b.path}`}>
        <div className="mb-2 flex min-w-0 items-center gap-3 px-3">
          {section.keys.length > 0 && (
            <SectionCheckbox
              state={section.state}
              label={t('importProjects.addFolder.toggleAll', { name })}
              onToggle={() => toggleSection(section)}
              testId={`import-added-check-${b.path}`}
            />
          )}
          <span className="flex min-w-0 flex-1 items-baseline gap-2" title={b.path}>
            <span className="max-w-[60%] shrink-0 truncate text-body font-medium text-primary">{name}</span>
            <span className="min-w-0 flex-1 truncate font-mono text-micro text-secondary" data-testid={`import-added-path-${b.path}`}>{b.path}</span>
          </span>
        </div>
        <ul className="space-y-2">{b.rows.map(renderFolder)}</ul>
      </div>
    );
  }

  async function handleImport() {
    if (!data || count === 0 || importing) return;
    setImporting(true);
    setImportError(false);
    sendTelemetry('projects_unchecked', { n: uncheckedCount(data, userTicks) });
    try {
      const result = await api<ImportResult>('/api/v2/onboarding/import', {
        method: 'POST',
        body: JSON.stringify(request),
      });
      const safe: ImportResult = {
        created: Array.isArray(result?.created) ? result.created : [],
        skipped: Array.isArray(result?.skipped) ? result.skipped : [],
      };
      onImported(safe, landingProjectId(safe, request, data));
    } catch {
      setImportError(true);
    } finally {
      setImporting(false);
    }
  }

  function renderFolder(c: ImportCandidate) {
    const checked = isFolderChecked(c, ticks);
    const counts = c.source === 'obsidian' && !c.by_agent ? t('importProjects.vault') : agentCounts(c.by_agent ?? { [c.source]: c.session_count });
    const body = (
      <div className="min-w-0 flex-1">
        <div className="flex items-baseline gap-2">
          <span className="min-w-0 flex-1 truncate text-body font-medium text-primary">{c.name}</span>
          {c.already_imported && (
            <span className="shrink-0 text-caption text-success" data-testid={`import-imported-${c.path}`}>
              {t('importProjects.alreadyImported')}
            </span>
          )}
          {c.last_activity && (
            <span className="shrink-0 text-caption text-secondary">{formatRelativeTime(c.last_activity, t)}</span>
          )}
        </div>
        <p className="truncate font-mono text-micro text-secondary" title={c.path}>{c.path}</p>
        {counts && <p className="text-caption text-secondary">{counts}</p>}
      </div>
    );
    if (c.already_imported) {
      return (
        <li key={c.path} data-testid={`import-candidate-${c.path}`} className="flex items-start gap-3 surface-float-static surface-float-nested px-3 py-2.5 opacity-75">
          <Check size={16} className="mt-0.5 h-4 w-4 shrink-0 text-success" aria-hidden="true" />
          {body}
        </li>
      );
    }
    return (
      <li key={c.path} data-testid={`import-candidate-${c.path}`}>
        <label className="flex cursor-pointer items-start gap-3 surface-float surface-float-nested px-3 py-2.5 max-md:min-h-[44px]">
          <input
            type="checkbox"
            checked={checked}
            onChange={(e) => toggle(folderKey(c.path), e.target.checked)}
            data-testid={`import-check-${c.path}`}
            className={checkboxClass}
          />
          {body}
        </label>
      </li>
    );
  }

  function renderGroup(g: ImportGroup) {
    const checked = isGroupChecked(g, ticks);
    const folder = groupFolder(g, chosen);
    const agents = Object.keys(g.by_agent ?? {})
      .filter((s) => (g.by_agent[s] ?? 0) > 0)
      .map((s) => agentDisplayName(s))
      .join(', ');
    const meta = t(g.session_count === 1 ? 'importProjects.group.meta.one' : 'importProjects.group.meta.other', {
      n: g.session_count,
      agents,
      when: formatRelativeTime(g.last_activity, t),
    });
    const reasons = (g.reasons ?? []).map((r) => reasonText(t, r)).filter((s): s is string => !!s);
    const titleId = `import-group-title-${g.id}`;
    return (
      <li key={g.id} data-testid={`import-group-${g.id}`} className="surface-float-static surface-float-nested px-3 py-2.5">
        <div className="flex items-start gap-3">
          <input
            type="checkbox"
            checked={checked}
            onChange={(e) => toggle(groupKey(g.id), e.target.checked)}
            aria-labelledby={titleId}
            data-testid={`import-group-check-${g.id}`}
            className={checkboxClass}
          />
          <div className="min-w-0 flex-1">
            <p
              id={titleId}
              className={`truncate text-body font-medium ${folder ? 'text-primary' : 'text-warning-text'}`}
              data-testid={`import-group-title-${g.id}`}
            >
              {folder ? basename(folder) : t('importProjects.group.needsFolder')}
            </p>
            <p className="text-caption text-secondary">{meta}</p>
            {reasons.length > 0 && (
              <div className="mt-1.5 flex flex-wrap gap-1.5">
                {reasons.map((r) => (
                  <span key={r} className="max-w-full truncate rounded-full border border-border bg-sidebar px-2 py-0.5 text-micro text-secondary">
                    {r}
                  </span>
                ))}
              </div>
            )}
            <div className="mt-2 flex items-center gap-2">
              <span className="shrink-0 text-caption text-secondary">{t('importProjects.group.folder')}</span>
              <span
                className={`min-w-0 flex-1 truncate text-caption ${folder ? 'font-mono text-primary' : 'text-warning-text'}`}
                title={folder ?? undefined}
              >
                {folder ?? t('importProjects.group.chooseHint')}
              </span>
              <button
                type="button"
                onClick={() => setBrowsingGroup((cur) => (cur === g.id ? null : g.id))}
                aria-expanded={browsingGroup === g.id}
                data-testid={`import-group-choose-${g.id}`}
                className="shrink-0 inline-flex items-center gap-1 rounded-lg border border-border px-2.5 py-1 text-caption font-medium text-primary transition-colors duration-150 hover:bg-surface max-md:min-h-[44px]"
              >
                <FolderOpen size={14} className="h-3.5 w-3.5" aria-hidden="true" />
                {folder ? t('importProjects.group.change') : t('importProjects.group.choose')}
              </button>
            </div>
            {browsingGroup === g.id && (
              <div className="mt-2 overflow-hidden rounded-lg border border-border" data-testid={`import-group-browser-${g.id}`}>
                <FolderBrowserPanel
                  compact
                  suggestedFolderName={folder ? basename(folder) : ''}
                  onSelect={(path) => {
                    setChosen((prev) => ({ ...prev, [g.id]: path }));
                    setBrowsingGroup(null);
                  }}
                />
              </div>
            )}
          </div>
        </div>
      </li>
    );
  }

  const nothing = scan.settled && !scan.error && candidates.length === 0 && allGroups.length === 0;
  const rowCount = candidates.filter((c) => !c.already_imported).length + allGroups.length;

  const content = (
    <>
      {embedded && rowCount >= SEARCH_FROM && (
        <div className="mb-3 flex h-8 items-center gap-2 rounded-[9px] bg-sidebar px-2.5" data-testid="import-search">
          <Search size={14} aria-hidden="true" className="h-3.5 w-3.5 shrink-0 text-muted" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={t('importProjects.search')}
            aria-label={t('importProjects.search')}
            data-testid="import-search-input"
            className="h-full min-w-0 flex-1 bg-transparent text-body text-primary outline-none placeholder:text-muted"
          />
          <span className="shrink-0 font-mono text-micro text-secondary">{count}/{rowCount}</span>
        </div>
      )}
      {!embedded && scan.error && (
        <div className="mb-4 text-body text-error" role="alert" data-testid="import-error">
          {t('importProjects.error')}{' '}
          <button type="button" onClick={scan.retry} className="underline hover:no-underline" data-testid="import-retry">
            {t('importProjects.retry')}
          </button>
        </div>
      )}

      {!embedded && !data && !scan.error && (
        <div className="mb-4 inline-flex items-center gap-2 text-body text-secondary">
          <Loader2 size={16} className="h-4 w-4 animate-spin" aria-hidden="true" />
          {t('importProjects.scanning')}
        </div>
      )}

      {!embedded && nothing && (
        <p className="mb-4 text-body text-secondary" data-testid="import-empty">{t('importProjects.empty')}</p>
      )}

      {(major.length > 0 || older.length > 0 || minor.length > 0 || shownBlocks.length > 0 || (!searching && !!data)) && (
        <section className="mb-5" aria-labelledby="import-folders-heading">
          <div className="mb-2 flex min-w-0 items-center gap-3 px-3">
            {folderSection.keys.length > 0 && (
              <SectionCheckbox
                state={folderSection.state}
                label={t('importProjects.folders.toggleAll')}
                onToggle={() => toggleSection(folderSection)}
                testId="import-folders-toggle"
              />
            )}
            <h2 id="import-folders-heading" className="min-w-0 flex-1 truncate text-body font-medium text-primary">
              {t('importProjects.folders.heading')}
            </h2>
            <button
              type="button"
              onClick={() => { setAddOpen((v) => !v); setAddError(null); }}
              aria-expanded={addOpen}
              data-testid="import-add-folder"
              className="-mr-1 inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md px-1 text-caption font-medium text-secondary transition-colors duration-150 hover:text-primary max-md:min-h-[44px]"
            >
              {addBusy
                ? <Loader2 size={14} className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                : <FolderPlus size={14} className="h-3.5 w-3.5" aria-hidden="true" />}
              {t('importProjects.addFolder')}
            </button>
          </div>
          {addOpen && (
            <div className="mb-3">
              <div className="overflow-hidden rounded-lg border border-border" data-testid="import-add-folder-browser">
                <FolderBrowserPanel compact onSelect={(path) => { void addFolder(path); }} />
              </div>
              {addError && (
                <p className="mt-1.5 px-3 text-caption text-error" role="alert" data-testid="import-add-folder-error">
                  {t(addError === 'empty' ? 'importProjects.addFolder.empty' : 'importProjects.addFolder.unreadable')}
                </p>
              )}
            </div>
          )}
          {shownBlocks.map(renderAdded)}
          {major.length > 0 && <ul className="space-y-2" data-testid="import-list">{major.map(renderFolder)}</ul>}
          {older.length > 0 && (
            <>
              {!searching && (
                <div className="mt-2 flex items-center gap-3 px-3">
                  <SectionCheckbox
                    state={olderSection.state}
                    label={t('importProjects.older.toggleAll')}
                    onToggle={() => {
                      toggleSection(olderSection);
                      if (olderSection.checked) setShowOlder(true);
                    }}
                    testId="import-older-check"
                  />
                  <button
                    type="button"
                    onClick={() => setShowOlder((v) => !v)}
                    aria-expanded={showOlder}
                    data-testid="import-older-toggle"
                    className="inline-flex items-center gap-1 text-caption font-medium text-secondary transition-colors duration-150 hover:text-primary max-md:min-h-[44px]"
                  >
                    {showOlder ? <ChevronDown size={14} className="h-3.5 w-3.5" aria-hidden="true" /> : <ChevronRight size={14} className="h-3.5 w-3.5" aria-hidden="true" />}
                    {t(older.length === 1 ? 'importProjects.older.toggle.one' : 'importProjects.older.toggle.other', { n: older.length })}
                  </button>
                </div>
              )}
              {olderOpen && <ul className="mt-2 space-y-2" data-testid="import-older-list">{older.map(renderFolder)}</ul>}
            </>
          )}
          {minor.length > 0 && (
            <>
              {!searching && <button
                type="button"
                onClick={() => setShowMinor((v) => !v)}
                aria-expanded={showMinor}
                data-testid="import-minor-toggle"
                className="mt-2 inline-flex items-center gap-1 pl-10 text-caption font-medium text-secondary transition-colors duration-150 hover:text-primary max-md:min-h-[44px]"
              >
                {showMinor ? <ChevronDown size={14} className="h-3.5 w-3.5" aria-hidden="true" /> : <ChevronRight size={14} className="h-3.5 w-3.5" aria-hidden="true" />}
                {t(minor.length === 1 ? 'importProjects.minor.toggle.one' : 'importProjects.minor.toggle.other', { n: minor.length })}
              </button>}
              {minorOpen && <ul className="mt-2 space-y-2" data-testid="import-minor-list">{minor.map(renderFolder)}</ul>}
            </>
          )}
        </section>
      )}

      {(groups.length > 0 || scanning) && (
        <section className="mb-5" aria-labelledby="import-groups-heading">
          <div className="flex items-center gap-3 px-3">
            {groups.length > 0 && (
              <SectionCheckbox
                state={groupSection.state}
                label={t('importProjects.groups.toggleAll')}
                onToggle={() => toggleSection(groupSection)}
                testId="import-groups-toggle"
              />
            )}
            <h2 id="import-groups-heading" className="min-w-0 text-body font-medium text-primary">
              {t('importProjects.groups.heading')}
            </h2>
          </div>
          <p className={`mb-2 text-caption text-secondary px-3${groups.length > 0 ? ' pl-10' : ''}`}>{t('importProjects.groups.sub')}</p>
          {groups.length > 0 && <ul className="space-y-2" data-testid="import-groups">{groups.map(renderGroup)}</ul>}
          {scanning && (
            <div className="mt-1 inline-flex items-center gap-2 text-caption text-secondary" data-testid="import-groups-scanning">
              <Loader2 size={14} className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
              {t('importProjects.scanning')}
            </div>
          )}
        </section>
      )}

      {importError && (
        <p className="mb-2 text-right text-caption text-error" role="alert" data-testid="import-failed">
          {t('importProjects.importFailed')}
        </p>
      )}

    </>
  );

  const actions = (
    <div className={`flex items-center gap-3${scrollable ? '' : ' mt-6'}`} data-testid="import-actions">
      {onBack && (
        <button
          type="button"
          onClick={onBack}
          data-testid="import-back"
          className="text-body font-medium text-secondary transition-colors duration-150 hover:text-primary max-md:min-h-[44px]"
        >
          {t('global.back')}
        </button>
      )}
      <div className="ml-auto flex items-center gap-3">
        {onSkip && (
          <button
            type="button"
            onClick={onSkip}
            data-testid="import-skip"
            className="rounded-lg border border-border px-5 py-2.5 text-body font-medium text-primary transition-all duration-150 hover:bg-surface"
          >
            {skipLabel ?? t('wizard.skip')}
          </button>
        )}
        <button
          type="button"
          onClick={handleImport}
          disabled={count === 0 || importing}
          data-testid="import-submit"
          className="inline-flex items-center gap-2 rounded-lg bg-accent px-5 py-2.5 text-body font-medium text-white transition-all duration-150 hover:bg-accent/90 disabled:opacity-50"
        >
          {importing && <Loader2 size={16} className="h-4 w-4 animate-spin" aria-hidden="true" />}
          {importing
            ? t('importProjects.importing')
            : t(count === 1 ? 'importProjects.import.one' : 'importProjects.import.other', { n: count })}
        </button>
      </div>
    </div>
  );

  if (embedded) {
    return <div data-testid="import-projects">{content}</div>;
  }

  if (scrollable) {
    return (
      <div data-testid="import-projects" className="flex min-h-0 flex-1 flex-col">
        <div data-testid="import-dialog-scroll" className="min-h-0 flex-1 overflow-y-auto px-6 pt-3 pb-4">
          {content}
        </div>
        <div className="border-t border-border px-6 py-3">{actions}</div>
      </div>
    );
  }

  return (
    <div data-testid="import-projects">
      {content}
      {actions}
    </div>
  );
}
