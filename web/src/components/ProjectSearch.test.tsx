// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/** 2026-12-19: ⌘K opens a search box for projects. */
import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest';
import { render, screen, cleanup, fireEvent, act } from '@testing-library/react';
import { useState } from 'react';

const listing = vi.hoisted(() => ({ lists: {} as Record<string, unknown[]>, fetched: [] as string[] }));
vi.mock('../hooks/useSessions', () => ({
  cachedSessions: () => undefined,
  fetchSessions: async (id: string) => { listing.fetched.push(id); return listing.lists[id] ?? []; },
}));

import ProjectSearch, { filterSearchItems, projectSearchItems } from './ProjectSearch';
import type { Project } from '../types';
import { translate } from '../i18n/useT';

const t = (k: Parameters<typeof translate>[1]) => translate('en', k);

function proj(id: string, name: string, workspace: string, extra: Partial<Project> = {}): Project {
  return { project_id: id, name, workspace, ...extra } as Project;
}

const PROJECTS: Project[] = [
  proj('scratch', 'Quick Tasks', '/tmp/scratch', { is_scratch: true }),
  proj('p1', 'Orbital Website', '/Users/a/work/site'),
  proj('p2', '季度报告', '/Users/a/docs/q4-report'),
  proj('p3', 'Notes', '/Users/a/notes'),
  proj('p4', 'Notes', '/Users/a/archive/notes-2024'),
];

beforeEach(() => {
  vi.spyOn(navigator, 'platform', 'get').mockReturnValue('MacIntel');
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  document.body.innerHTML = '';
  listing.lists = {};
  listing.fetched = [];
});

function cmdK(target: EventTarget = document.activeElement ?? document.body) {
  act(() => {
    target.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', metaKey: true, bubbles: true, cancelable: true }));
  });
}

function setup(onOpenProject = vi.fn(), onOpenSession = vi.fn()) {
  function Harness() {
    const [open, setOpen] = useState(false);
    return (
      <>
        <button type="button" onClick={() => setOpen(true)}>icon</button>
        <ProjectSearch
          projects={PROJECTS}
          agentStatuses={{ p1: 'running' } as never}
          pendingApprovals={{}}
          onOpenProject={onOpenProject}
          onOpenSession={onOpenSession}
          open={open}
          onOpenChange={setOpen}
        />
      </>
    );
  }
  render(<Harness />);
  return onOpenProject;
}

function rows() {
  return screen.queryAllByRole('option').map((r) => r.getAttribute('data-testid')!.replace('project-search-row-', ''));
}

describe('projectSearchItems / filterSearchItems', () => {
  const items = projectSearchItems(PROJECTS, t);

  it('lists the project list’s rows in its order, without Quick Tasks', () => {
    expect(items.map((i) => i.id)).toEqual(['p1', 'p2', 'p3', 'p4']);
  });

  it('shows the folder path only where two projects share a name', () => {
    expect(items.map((i) => i.detail)).toEqual([undefined, undefined, '/Users/a/notes', '/Users/a/archive/notes-2024']);
  });

  it('filters by name, case-insensitive substring, Chinese included, and by folder name', () => {
    expect(filterSearchItems(items, 'WEB').map((i) => i.id)).toEqual(['p1']);
    expect(filterSearchItems(items, '报告').map((i) => i.id)).toEqual(['p2']);
    expect(filterSearchItems(items, 'q4-rep').map((i) => i.id)).toEqual(['p2']);
    expect(filterSearchItems(items, '2024').map((i) => i.id)).toEqual(['p4']);
    expect(filterSearchItems(items, '  ').map((i) => i.id)).toEqual(['p1', 'p2', 'p3', 'p4']);
    expect(filterSearchItems(items, 'zzz')).toEqual([]);
  });

  it('matches a Windows path’s folder name', () => {
    const [w] = projectSearchItems([proj('w', 'X', 'C:\\Users\\a\\Projects\\Hello')], t);
    expect(filterSearchItems([w], 'hello')).toHaveLength(1);
  });
});

describe('ProjectSearch', () => {
  it('⌘K opens it with the field focused and every project listed; ⌘K again closes it', () => {
    setup();
    expect(screen.queryByTestId('project-search')).toBeNull();
    cmdK();
    expect(document.activeElement).toBe(screen.getByTestId('project-search-input'));
    expect(rows()).toEqual(['p1', 'p2', 'p3', 'p4']);
    // The row carries the list's folder mark and status.
    expect(screen.getByTestId('project-badge-p1').getAttribute('data-state')).toBe('running');
    cmdK();
    expect(screen.queryByTestId('project-search')).toBeNull();
  });

  it('typing filters; nothing matching lists nothing and says nothing', () => {
    setup();
    cmdK();
    const input = screen.getByTestId('project-search-input');
    fireEvent.change(input, { target: { value: '报告' } });
    expect(rows()).toEqual(['p2']);
    fireEvent.change(input, { target: { value: 'nothing-like-this' } });
    expect(rows()).toEqual([]);
    expect(screen.queryByTestId('project-search-list')).toBeNull();
  });

  it('does not filter on half-typed input-method text, and Enter while composing opens nothing', () => {
    const open = setup();
    cmdK();
    const input = screen.getByTestId('project-search-input');
    fireEvent.compositionStart(input);
    fireEvent.change(input, { target: { value: 'ji' } });
    expect(rows()).toEqual(['p1', 'p2', 'p3', 'p4']);
    fireEvent.keyDown(input, { key: 'Enter', isComposing: true });
    expect(open).not.toHaveBeenCalled();
    fireEvent.change(input, { target: { value: '季度' } });
    fireEvent.compositionEnd(input);
    expect(rows()).toEqual(['p2']);
  });

  it('↑/↓ move the selection and Enter opens that project', () => {
    const open = setup();
    cmdK();
    const input = screen.getByTestId('project-search-input');
    const selected = () => screen.getAllByRole('option').findIndex((r) => r.getAttribute('aria-selected') === 'true');
    expect(selected()).toBe(0);
    fireEvent.keyDown(input, { key: 'ArrowDown' });
    fireEvent.keyDown(input, { key: 'ArrowDown' });
    expect(selected()).toBe(2);
    fireEvent.keyDown(input, { key: 'ArrowUp' });
    expect(selected()).toBe(1);
    fireEvent.keyDown(input, { key: 'ArrowUp' });
    fireEvent.keyDown(input, { key: 'ArrowUp' });
    expect(selected()).toBe(0);
    fireEvent.keyDown(input, { key: 'ArrowDown' });
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(open).toHaveBeenCalledWith('p2');
    expect(screen.queryByTestId('project-search')).toBeNull();
  });

  it('a click on a row opens it', () => {
    const open = setup();
    cmdK();
    fireEvent.click(screen.getByTestId('project-search-row-p3'));
    expect(open).toHaveBeenCalledWith('p3');
  });

  it('Esc closes it, takes the key from what is under it, and gives focus back', () => {
    setup();
    const composer = document.createElement('textarea');
    document.body.appendChild(composer);
    composer.focus();
    const under = vi.fn();
    window.addEventListener('keydown', under);
    cmdK(composer);
    fireEvent.keyDown(screen.getByTestId('project-search-input'), { key: 'Escape' });
    window.removeEventListener('keydown', under);
    expect(screen.queryByTestId('project-search')).toBeNull();
    expect(under.mock.calls.filter(([e]) => (e as KeyboardEvent).key === 'Escape')).toHaveLength(0);
    expect(document.activeElement).toBe(composer);
  });

  it('a click outside closes it and gives focus back; ⌘K closing does too', () => {
    setup();
    const field = document.createElement('input');
    document.body.appendChild(field);
    field.focus();
    cmdK(field);
    fireEvent.pointerDown(screen.getByTestId('project-search'));
    expect(screen.queryByTestId('project-search')).toBeNull();
    expect(document.activeElement).toBe(field);
    cmdK(field);
    cmdK();
    expect(document.activeElement).toBe(field);
  });

  it('a click inside the box does not close it', () => {
    setup();
    cmdK();
    fireEvent.pointerDown(screen.getByTestId('project-search-box'));
    expect(screen.getByTestId('project-search')).toBeTruthy();
  });

  it('never opens on a touch-only device', () => {
    vi.stubGlobal('matchMedia', (q: string) => ({
      matches: q.includes('hover: none'), media: q, onchange: null,
      addListener: vi.fn(), removeListener: vi.fn(), addEventListener: vi.fn(), removeEventListener: vi.fn(), dispatchEvent: vi.fn(),
    }) as unknown as MediaQueryList);
    setup();
    cmdK();
    expect(screen.queryByTestId('project-search')).toBeNull();
    vi.unstubAllGlobals();
  });
});

// 2026-12-24: the session column's own search went with the column.
describe('ProjectSearch — sessions', () => {
  const at = (h: number) => new Date(Date.now() - h * 3600_000).toISOString();
  const sess = (id: string, name: string, h: number, extra = {}) => ({
    session_id: id, session_uuid: id, status: 'idle', name, last_terminal_event: null, last_activity_at: at(h), ...extra,
  });

  it('the icon opens it; sessions of every project are read, and listed once something is typed', async () => {
    listing.lists = {
      p1: [sess('a', 'Fix the header', 30), sess('b', 'Other', 1)],
      p2: [sess('c', '重做 header 设计', 2)],
      scratch: [sess('d', 'What is a header?', 5)],
    };
    const onOpenSession = vi.fn();
    setup(vi.fn(), onOpenSession);
    fireEvent.click(screen.getByText('icon'));
    await act(async () => { await new Promise((r) => setTimeout(r, 0)); });
    expect([...listing.fetched].sort()).toEqual(['p1', 'p2', 'p3', 'p4', 'scratch']);
    expect(screen.queryByTestId('session-search-row-a')).toBeNull();
    fireEvent.change(screen.getByTestId('project-search-input'), { target: { value: 'HEADER' } });
    // Newest first, whichever project; a session with no project says so.
    expect(rows()).toEqual(['session-search-row-c', 'session-search-row-d', 'session-search-row-a']);
    expect(screen.getAllByTestId('session-search-project').map((e) => e.textContent))
      .toEqual(['季度报告', 'No project', 'Orbital Website']);
    fireEvent.click(screen.getByTestId('session-search-row-c'));
    expect(onOpenSession).toHaveBeenCalledWith('p2', 'c');
    expect(screen.queryByTestId('project-search')).toBeNull();
  });

  it('"No project" lists every session with no project, untitled ones too', async () => {
    listing.lists = {
      p1: [sess('a', 'Fix the header', 30)],
      scratch: [sess('d', 'What is a header?', 5), sess('e', null as unknown as string, 900)],
    };
    const onOpenSession = vi.fn();
    setup(vi.fn(), onOpenSession);
    fireEvent.click(screen.getByText('icon'));
    await act(async () => { await new Promise((r) => setTimeout(r, 0)); });
    fireEvent.change(screen.getByTestId('project-search-input'), { target: { value: 'no project' } });
    expect(rows()).toEqual(['session-search-row-d', 'session-search-row-e']);
    expect(screen.getByTestId('session-search-row-e')).toHaveTextContent('Untitled task');
    fireEvent.click(screen.getByTestId('session-search-row-e'));
    expect(onOpenSession).toHaveBeenCalledWith('scratch', 'e');
  });

  it('projects come before sessions, and an automation is one row, its newest run', async () => {
    const run = (id: string, h: number) => sess(id, "[Triggered by schedule 'Notes digest' (0 9 * * *)]", h, { trigger_type: 'schedule' });
    listing.lists = { p3: [run('r1', 50), run('r2', 3), run('r3', 20)] };
    setup();
    cmdK();
    await act(async () => { await new Promise((r) => setTimeout(r, 0)); });
    fireEvent.change(screen.getByTestId('project-search-input'), { target: { value: 'notes' } });
    expect(rows()).toEqual(['p3', 'p4', 'session-search-row-r2']);
  });
});
