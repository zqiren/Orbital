// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect } from 'vitest';
import {
  conversationCount,
  agentDisplayName,
  buildImportRequest,
  folderKey,
  groupKey,
  hasImportables,
  hasLeftOff,
  landingProjectId,
  notesBreakdown,
  notesCount,
  parseImportedNotes,
  showNotesCard,
  parseLeftOff,
  sectionToggle,
  uncheckedCount,
  withLateRowsUnchecked,
  withTickChange,
  withTicksChange,
  isFolderChecked,
  isGroupChecked,
  keepShownOrder,
  NO_CHOICES,
  type ImportCandidate,
  type ImportGroup,
  type ImportableResponse,
} from './onboarding';

function cand(over: Partial<ImportCandidate> = {}): ImportCandidate {
  return {
    source: 'claude-code',
    name: 'alpha',
    path: '/Users/x/alpha',
    session_count: 12,
    last_activity: '2026-10-20T08:00:00+00:00',
    already_imported: false,
    kind: 'folder',
    minor: false,
    is_git: true,
    by_agent: { 'claude-code': 12 },
    ...over,
  };
}

function group(over: Partial<ImportGroup> = {}): ImportGroup {
  return {
    id: 'grp_1',
    session_count: 5,
    last_activity: '2026-10-21T08:00:00+00:00',
    by_agent: { codex: 5 },
    reasons: [{ kind: 'same_skill', value: 'pptx', count: 3 }],
    suggested_folder: '/Users/x/decks',
    members: [{ agent: 'codex', native_id: 'a' }],
    ...over,
  };
}

const DATA: ImportableResponse = {
  status: 'ready',
  candidates: [
    cand({ name: 'alpha', path: '/Users/x/alpha' }),
    cand({ name: 'beta', path: '/Users/x/beta', minor: true, is_git: false, session_count: 2 }),
    cand({ name: 'gamma', path: '/Users/x/gamma', already_imported: true }),
  ],
  groups: [
    group({ id: 'grp_1' }),
    group({ id: 'grp_2', suggested_folder: null }),
  ],
};

describe('buildImportRequest — what "Import N projects" sends', () => {
  it('defaults: major folders checked, minor unchecked, imported excluded, groups need a folder', () => {
    const req = buildImportRequest(DATA, {}, {});
    expect(req.folders).toEqual(['/Users/x/alpha']);
    // grp_2 has no folder: checked, but neither sent nor counted.
    expect(req.groups).toEqual([{ id: 'grp_1', workspace: '/Users/x/decks' }]);
  });

  it('honours the user\'s ticks and a chosen folder', () => {
    const req = buildImportRequest(
      DATA,
      { [folderKey('/Users/x/alpha')]: false, [folderKey('/Users/x/beta')]: true, [groupKey('grp_1')]: false },
      { grp_2: '/Users/x/new-folder' },
    );
    expect(req.folders).toEqual(['/Users/x/beta']);
    expect(req.groups).toEqual([{ id: 'grp_2', workspace: '/Users/x/new-folder' }]);
  });

  it('never sends an already-imported folder even if something ticked it', () => {
    const req = buildImportRequest(DATA, { [folderKey('/Users/x/gamma')]: true }, {});
    expect(req.folders).not.toContain('/Users/x/gamma');
  });

  it('tolerates a response without groups (older daemon)', () => {
    const req = buildImportRequest({ candidates: [cand()] }, {}, {});
    expect(req).toEqual({ folders: ['/Users/x/alpha'], groups: [] });
  });
});

describe('uncheckedCount — projects_unchecked telemetry', () => {
  it('counts only items that were offered checked and are now unchecked', () => {
    expect(uncheckedCount(DATA, {})).toBe(0);
    expect(
      uncheckedCount(DATA, {
        [folderKey('/Users/x/alpha')]: false,
        [groupKey('grp_2')]: false,
        // minor folder left unchecked is the default, not an uncheck
        [folderKey('/Users/x/beta')]: false,
      }),
    ).toBe(2);
  });
});

describe('withTickChange + withLateRowsUnchecked — after the first change only clicks check a row (1111 pass 2)', () => {
  const shown = (data: ImportableResponse, choices: { ticks: Record<string, boolean>; offered: string[] | null }) => {
    const ticks = withLateRowsUnchecked(data, choices.ticks, choices.offered);
    return {
      folders: Object.fromEntries(data.candidates.filter((c) => !c.already_imported).map((c) => [c.path, isFolderChecked(c, ticks)])),
      groups: Object.fromEntries((data.groups ?? []).map((g) => [g.id, isGroupChecked(g, ticks)])),
    };
  };

  it('a row offered unchecked (minor) whose default later flips to checked stays unchecked', () => {
    const first: ImportableResponse = { status: 'scanning', candidates: [cand(), cand({ name: 'beta', path: '/Users/x/beta', minor: true })], groups: [] };
    const choices = withTickChange(NO_CHOICES, first, folderKey('/Users/x/alpha'), false);
    // The analysed list: beta now has 3+ conversations, so its default is checked.
    const ready: ImportableResponse = { status: 'ready', candidates: [cand(), cand({ name: 'beta', path: '/Users/x/beta', minor: false })], groups: [] };
    expect(shown(ready, choices).folders).toEqual({ '/Users/x/alpha': false, '/Users/x/beta': false });
  });

  it('rows left checked keep their tick under the same identity; new and renamed rows come in unchecked', () => {
    const first: ImportableResponse = { status: 'scanning', candidates: [cand(), cand({ name: 'beta', path: '/Users/x/beta' })], groups: [group({ id: 'grp_1' })] };
    const choices = withTickChange(NO_CHOICES, first, folderKey('/Users/x/alpha'), false);
    const ready: ImportableResponse = {
      status: 'ready',
      candidates: [cand(), cand({ name: 'beta', path: '/Users/x/beta', minor: true }), cand({ name: 'beta2', path: '/Users/x/beta/' })],
      groups: [group({ id: 'grp_1' }), group({ id: 'grp_9' })],
    };
    expect(shown(ready, choices)).toEqual({
      folders: { '/Users/x/alpha': false, '/Users/x/beta': true, '/Users/x/beta/': false },
      groups: { grp_1: true, grp_9: false },
    });
  });

  it('before any change, everything is offered by its default', () => {
    expect(withLateRowsUnchecked(DATA, {}, null)).toEqual({});
  });

  it('later changes only set the clicked row', () => {
    const first: ImportableResponse = { status: 'scanning', candidates: [cand()], groups: [] };
    const a = withTickChange(NO_CHOICES, first, folderKey('/Users/x/alpha'), false);
    const ready: ImportableResponse = { status: 'ready', candidates: [cand(), cand({ name: 'late', path: '/Users/x/late' })], groups: [] };
    const b = withTickChange(a, ready, folderKey('/Users/x/late'), true);
    expect(b.offered).toEqual(a.offered);
    expect(shown(ready, b).folders).toEqual({ '/Users/x/alpha': false, '/Users/x/late': true });
  });
});

describe('withTicksChange + sectionToggle — a section heading checkbox (spec 178 §5.1)', () => {
  it('a bulk click writes every key and pins the list like a single click', () => {
    const data: ImportableResponse = { status: 'scanning', candidates: [cand(), cand({ name: 'beta', path: '/Users/x/beta' })], groups: [group({ id: 'grp_1' })] };
    const keys = [folderKey('/Users/x/alpha'), folderKey('/Users/x/beta')];
    const next = withTicksChange(NO_CHOICES, data, keys, false);
    expect(next.ticks).toMatchObject({ [keys[0]]: false, [keys[1]]: false, [groupKey('grp_1')]: true });
    expect(next.offered).toEqual([...keys, groupKey('grp_1')]);
    // A row that arrives later stays unchecked.
    const late: ImportableResponse = { ...data, candidates: [...data.candidates, cand({ name: 'late', path: '/Users/x/late' })] };
    expect(withLateRowsUnchecked(late, next.ticks, next.offered)[folderKey('/Users/x/late')]).toBe(false);
  });

  it('no keys is no change', () => {
    expect(withTicksChange(NO_CHOICES, DATA, [], true)).toBe(NO_CHOICES);
  });

  it('state over the rows on screen plus hidden ticked ones; click clears all or ticks the visible', () => {
    const t = (on: string[]) => (k: string) => on.includes(k);
    expect(sectionToggle(['a', 'b'], ['m'], t(['a', 'b']))).toEqual({ state: 'all', keys: ['a', 'b', 'm'], checked: false });
    expect(sectionToggle(['a', 'b'], ['m'], t(['a']))).toEqual({ state: 'some', keys: ['a', 'b', 'm'], checked: false });
    expect(sectionToggle(['a', 'b'], ['m'], t([]))).toEqual({ state: 'none', keys: ['a', 'b'], checked: true });
    // A hidden row that is ticked counts, and is cleared.
    expect(sectionToggle(['a'], ['m'], t(['m']))).toEqual({ state: 'some', keys: ['a', 'm'], checked: false });
    expect(sectionToggle([], ['m'], t(['m']))).toEqual({ state: 'all', keys: ['m'], checked: false });
  });
});

describe('hasImportables — whether the Projects step shows at all', () => {
  it('false when there is nothing to import', () => {
    expect(hasImportables({ status: 'ready', candidates: [], groups: [] })).toBe(false);
    expect(hasImportables({ status: 'ready', candidates: [cand({ already_imported: true })], groups: [] })).toBe(false);
  });
  it('true with a candidate or a group', () => {
    expect(hasImportables({ status: 'ready', candidates: [cand()], groups: [] })).toBe(true);
    expect(hasImportables({ status: 'ready', candidates: [], groups: [group()] })).toBe(true);
  });
});

describe('landingProjectId — where Finish lands', () => {
  it('picks the created project whose source was most recently active', () => {
    const req = { folders: ['/Users/x/alpha'], groups: [{ id: 'grp_1', workspace: '/Users/x/decks' }] };
    const result = {
      created: [
        { project_id: 'p_alpha', name: 'alpha', workspace: '/Users/x/alpha', from: 'folder' as const },
        { project_id: 'p_decks', name: 'decks', workspace: '/Users/x/decks', from: 'group' as const },
      ],
      skipped: [],
    };
    // grp_1 (Oct 21) is newer than alpha (Oct 20).
    expect(landingProjectId(result, req, DATA)).toBe('p_decks');
  });

  it('null when nothing was created', () => {
    expect(landingProjectId({ created: [], skipped: [] }, { folders: [], groups: [] }, DATA)).toBeNull();
  });

  it('falls back to the first created project when no activity is known', () => {
    const result = {
      created: [{ project_id: 'p_z', name: 'z', workspace: '/Users/x/z', from: 'folder' as const }],
      skipped: [],
    };
    expect(landingProjectId(result, { folders: ['/Users/x/z'], groups: [] }, DATA)).toBe('p_z');
  });
});

describe('left-off parsing and selection', () => {
  it('an empty project (or a junk body) has nothing to show', () => {
    expect(hasLeftOff(parseLeftOff({ last_time: null, unfinished: [] }))).toBe(false);
    expect(hasLeftOff(parseLeftOff([]))).toBe(false);
    expect(hasLeftOff(parseLeftOff(undefined))).toBe(false);
  });

  it('shows with only a last-time card or only unfinished rows', () => {
    const last = { session_id: 's', agent: 'codex', user_text: 'hi', at: '2026-10-26T10:00:00Z', git: null };
    expect(hasLeftOff(parseLeftOff({ last_time: last, unfinished: [] }))).toBe(true);
    const row = { session_id: 'u', agent: null, user_text: 'x', at: '2026-10-26T10:00:00Z', cause: 'no_reply', resets_at: null };
    expect(hasLeftOff(parseLeftOff({ last_time: null, unfinished: [row] }))).toBe(true);
  });

  it('caps unfinished at three and drops malformed rows', () => {
    const row = (i: number) => ({ session_id: `u${i}`, agent: 'codex', user_text: 't', at: '2026-10-26T10:00:00Z', cause: 'interrupted', resets_at: null });
    const parsed = parseLeftOff({ last_time: null, unfinished: [row(1), { bogus: true }, row(2), row(3), row(4)] });
    expect(parsed?.unfinished.map((r) => r.session_id)).toEqual(['u1', 'u2', 'u3']);
  });
});

describe('agentDisplayName', () => {
  it('prefers the installed agent list, then the known history agents, then the slug', () => {
    expect(agentDisplayName('codex', [{ slug: 'codex', name: 'OpenAI Codex' }])).toBe('OpenAI Codex');
    expect(agentDisplayName('kimi-code')).toBe('Kimi Code');
    expect(agentDisplayName('minimax-code')).toBe('MiniMax Code');
    expect(agentDisplayName('mystery')).toBe('mystery');
    expect(agentDisplayName(null)).toBe('Orbital');
  });
});

describe('conversationCount — the Agents step count', () => {
  it('shows a count only when the agent has history here', () => {
    const by = { 'claude-code': 214, 'kimi-code': 0 };
    expect(conversationCount(by, 'claude-code')).toBe(214);
    expect(conversationCount(by, 'kimi-code')).toBeNull();
    expect(conversationCount(by, 'gemini-cli')).toBeNull();
    expect(conversationCount(undefined, 'codex')).toBeNull();
  });
});

describe('spec 153 — private notes helpers', () => {
  const history = {
    status: 'ready' as const,
    sessions_total: 10,
    by_agent: { 'claude-code': 10 },
    notes_by_agent: { 'claude-code': 9, codex: 0 },
    notes_by_folder: [
      { agent: 'claude-code', folder: null, encoded: '-Users-x-gone', n: 4 },
      { agent: 'claude-code', folder: 'C:\\Users\\x\\app\\', encoded: 'C--Users-x-app', n: 4 },
      { agent: 'codex', folder: '/x/other', encoded: 'o', n: 2 },
      { folder: '/Users/x/old-shape', encoded: 'old', n: 1 },
    ],
  };

  it('notesCount hides zero, missing fields and other agents', () => {
    expect(notesCount(history, 'claude-code')).toBe(9);
    expect(notesCount(history, 'codex')).toBeNull();
    expect(notesCount({ status: 'ready', sessions_total: 0, by_agent: {} }, 'claude-code')).toBeNull();
    expect(notesCount(null, 'claude-code')).toBeNull();
  });

  it('notesBreakdown: one row per folder, most first, known folders before unknown on a tie', () => {
    expect(notesBreakdown(history, 'claude-code')).toEqual([
      { label: 'app', notFound: false, n: 4 },
      { label: '-Users-x-gone', notFound: true, n: 4 },
      { label: 'old-shape', notFound: false, n: 1 },
    ]);
    expect(notesBreakdown(history, 'codex')).toEqual([{ label: 'other', notFound: false, n: 2 }]);
  });

  it('parseImportedNotes + showNotesCard', () => {
    const notes = parseImportedNotes({ agent: 'claude-code', count: 3, folded: true, index_path: 'orbital/imported/claude-code/INDEX.md' });
    expect(notes).toEqual({ agent: 'claude-code', count: 3, folded: true, index_path: 'orbital/imported/claude-code/INDEX.md' });
    expect(parseImportedNotes({ count: 'x' })).toBeNull();
    expect(parseImportedNotes(null)).toBeNull();
    expect(showNotesCard(notes, { imported: true, available_workers: ['a', 'b'] })).toBe(true);
    expect(showNotesCard(notes, { imported: true, available_workers: ['a'] })).toBe(false);
    expect(showNotesCard(notes, { imported: false, available_workers: ['a', 'b'] })).toBe(false);
    expect(showNotesCard(notes, { imported: true })).toBe(false);
    expect(showNotesCard({ ...notes!, count: 0 }, { imported: true, available_workers: ['a', 'b'] })).toBe(false);
  });
});

describe('keepShownOrder — the list fills in without moving (batch 1115)', () => {
  const paths = (d: ImportableResponse) => d.candidates.map((c) => c.name);
  const a = cand({ name: 'a', path: '/a' });
  const b = cand({ name: 'b', path: '/b' });
  const c = cand({ name: 'c', path: '/c' });
  const repo = cand({ name: 'repo', path: '/repo', source: 'git', by_agent: {}, session_count: 0 });

  it('the first answer is shown as ranked', () => {
    const first: ImportableResponse = { status: 'scanning', candidates: [b, a], groups: [] };
    expect(keepShownOrder(null, first)).toBe(first);
  });

  it('rows on screen keep their order; a row the daemon ranks first is appended instead', () => {
    const shown: ImportableResponse = { status: 'scanning', candidates: [a, b], groups: [group({ id: 'g1' })] };
    const next: ImportableResponse = {
      status: 'ready', candidates: [repo, b, c, a], groups: [group({ id: 'g2' }), group({ id: 'g1' })],
    };
    const out = keepShownOrder(shown, next);
    expect(paths(out)).toEqual(['a', 'b', 'repo', 'c']);
    expect(out.groups!.map((g) => g.id)).toEqual(['g1', 'g2']);
    expect(out.status).toBe('ready');
  });

  it('a row the daemon no longer sends is dropped; the rest keep their places', () => {
    const shown: ImportableResponse = { status: 'scanning', candidates: [a, b, c], groups: [] };
    expect(paths(keepShownOrder(shown, { status: 'ready', candidates: [c, a], groups: [] }))).toEqual(['a', 'c']);
  });

  it('takes the new copy of a kept row (its fields can change)', () => {
    const shown: ImportableResponse = { status: 'scanning', candidates: [a], groups: [] };
    const out = keepShownOrder(shown, { status: 'ready', candidates: [{ ...a, session_count: 99 }] });
    expect(out.candidates[0].session_count).toBe(99);
    expect(out.groups).toBeUndefined();
  });
});

describe('1216 — the default ticks come from the daemon (`preticked`)', () => {
  // recent: worked on in the last 30 days; old: not; the daemon decides.
  const RECENT = cand({ name: 'recent', path: '/Users/x/recent', preticked: true });
  const OLD = cand({ name: 'old', path: '/Users/x/old', preticked: false });
  const TINY = cand({ name: 'tiny', path: '/Users/x/tiny', minor: true, preticked: false });
  const D: ImportableResponse = {
    status: 'ready',
    candidates: [RECENT, OLD, TINY],
    groups: [group({ id: 'g_new', preticked: true }), group({ id: 'g_old', suggested_folder: '/Users/x/slides', preticked: false })],
  };

  it('a row ticks by default only when the daemon pre-ticked it', () => {
    expect(isFolderChecked(RECENT, {})).toBe(true);
    expect(isFolderChecked(OLD, {})).toBe(false);
    expect(isFolderChecked(TINY, {})).toBe(false);
    expect(isGroupChecked(D.groups![0], {})).toBe(true);
    expect(isGroupChecked(D.groups![1], {})).toBe(false);
    // An imported folder is never offered, whatever the daemon says.
    expect(isFolderChecked(cand({ already_imported: true, preticked: true }), {})).toBe(false);
    // The user's tick wins.
    expect(isFolderChecked(OLD, { [folderKey(OLD.path)]: true })).toBe(true);
  });

  it('a daemon without the field keeps the old default (not minor; every group)', () => {
    expect(isFolderChecked(cand(), {})).toBe(true);
    expect(isFolderChecked(cand({ minor: true }), {})).toBe(false);
    expect(isGroupChecked(group(), {})).toBe(true);
  });

  it('Start sends only the pre-ticked rows by default', () => {
    expect(buildImportRequest(D, {}, {})).toEqual({
      folders: ['/Users/x/recent'],
      groups: [{ id: 'g_new', workspace: '/Users/x/decks' }],
    });
  });

  it('projects_unchecked counts only rows unticked from the pre-ticked set', () => {
    // Untouched: older rows start unticked, and that is not an uncheck.
    expect(uncheckedCount(D, {})).toBe(0);
    // Ticking an older row is not an uncheck either.
    expect(uncheckedCount(D, { [folderKey(OLD.path)]: true, [groupKey('g_old')]: true })).toBe(0);
    // Unticking the pre-ticked ones is.
    expect(uncheckedCount(D, { [folderKey(RECENT.path)]: false, [groupKey('g_new')]: false })).toBe(2);
  });

  it('after the first click an older row stays unticked even if a rescan pre-ticks it', () => {
    const c = withTickChange(NO_CHOICES, D, folderKey(RECENT.path), false);
    const rescanned: ImportableResponse = {
      ...D,
      candidates: [RECENT, { ...OLD, preticked: true, last_activity: new Date().toISOString() }, TINY],
      groups: [D.groups![0], { ...D.groups![1], preticked: true }],
    };
    const ticks = withLateRowsUnchecked(rescanned, c.ticks, c.offered);
    expect(buildImportRequest(rescanned, ticks, {})).toEqual({
      folders: [],
      groups: [{ id: 'g_new', workspace: '/Users/x/decks' }],
    });
  });

  it('and a pre-ticked row stays ticked if a rescan drops its default', () => {
    const c = withTickChange(NO_CHOICES, D, folderKey(OLD.path), true);
    const rescanned: ImportableResponse = { ...D, candidates: [{ ...RECENT, preticked: false }, OLD, TINY] };
    const ticks = withLateRowsUnchecked(rescanned, c.ticks, c.offered);
    expect(buildImportRequest(rescanned, ticks, {}).folders).toEqual(['/Users/x/recent', '/Users/x/old']);
  });
});
