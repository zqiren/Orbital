import { describe, expect, it } from 'vitest';
import type { WorkbenchFeedRow } from '../../types';
import type { FeedState, TodoEntry } from '../../hooks/useWorkbenchFeed';
import type { PersonRequest } from '../../people/types';
import { buildTodo, todoKey, todoNavSummary } from './todoModel';

const PROJECTS = [
  { project_id: 'p_scratch', name: 'Quick Tasks', is_scratch: true },
  { project_id: 'p_a', name: 'Alpha' },
  { project_id: 'p_b', name: 'Beta' },
];

function todo(over: Partial<TodoEntry> & Pick<TodoEntry, 'project_id' | 'id'>): TodoEntry {
  return {
    text: `to-do ${over.id}`, detail: '', due: null, opened: '2026-12-15', options: [], order: 0,
    session_id: null, session_uuid: null, session_name: null, agent: null,
    answered: false, closed_by: null, closed_at: null, ...over,
  };
}

function row(over: Partial<WorkbenchFeedRow> & Pick<WorkbenchFeedRow, 'project_id' | 'session_id'>): WorkbenchFeedRow {
  return {
    session_uuid: null, name: `session ${over.session_id}`, agent: null, status: 'idle',
    worker_running: false, last_user_at: null, last_reply_at: '2026-12-16T10:00:00Z',
    checked_reply_at: null, ask: null, result_line: null, stop: null, ...over,
  } as WorkbenchFeedRow;
}

function feed(over: Partial<FeedState>): FeedState {
  return {
    rows: [], recent: [], loaded: true, error: false, pending: [], activity: {},
    held: new Map(), closedAsks: new Set(), unmarked: new Set(), moves: new Map(),
    todos: [], ticked: [], tickedTodos: new Set(), ...over,
  } as FeedState;
}

describe('buildTodo', () => {
  it('groups by project, no project first, then projects by their newest item', () => {
    const f = feed({
      todos: [
        todo({ project_id: 'p_a', id: 'a1', opened: '2026-12-10' }),
        todo({ project_id: 'p_b', id: 'b1', opened: '2026-12-14' }),
        todo({ project_id: 'p_scratch', id: 's1', opened: '2026-12-01' }),
        todo({ project_id: 'p_a', id: 'a2', opened: '2026-12-12' }),
      ],
    });
    const { groups } = buildTodo(f, PROJECTS);
    expect(groups.map((g) => g.projectId)).toEqual(['p_scratch', 'p_b', 'p_a']);
    expect(groups[0].scratch).toBe(true);
    expect(groups[2].name).toBe('Alpha');
    expect(groups[2].items.map((i) => i.askId)).toEqual(['a2', 'a1']);
  });

  it('breaks a same-day tie by file order, newest last in the file first', () => {
    const f = feed({
      todos: [
        todo({ project_id: 'p_a', id: 'a1', opened: '2026-12-15', order: 1 }),
        todo({ project_id: 'p_a', id: 'a2', opened: '2026-12-15', order: 4 }),
      ],
    });
    expect(buildTodo(f, PROJECTS).groups[0].items.map((i) => i.askId)).toEqual(['a2', 'a1']);
  });

  it('lists sessions that need the user (approval, question) without a ring, and draws a session with an ask once', () => {
    const f = feed({
      todos: [todo({ project_id: 'p_a', id: 'a1', session_id: 's_ask', session_name: 'With ask', agent: 'codex' })],
      rows: [
        row({ project_id: 'p_a', session_id: 's_ask', needs_you: { kind: 'ask', text: 'q', source: 'manager' } }),
        row({ project_id: 'p_a', session_id: 's_perm', agent: 'claude-code',
          needs_you: { kind: 'approval', text: 'Allow Bash: rm -rf build', source: 'claude-code' } }),
        row({ project_id: 'p_b', session_id: 's_q', needs_you: { kind: 'question', text: 'Which one?', source: 'codex' } }),
        // An approval on a session that also has a listed to-do: drawn once (the to-do).
        row({ project_id: 'p_a', session_id: 's_both' }),
        row({ project_id: 'p_a', session_id: 's_run', status: 'running' }),
        // A session-less ask row (the feed's own) is not a session item.
        row({ project_id: 'p_a', session_id: null, needs_you: { kind: 'ask', text: 'x', source: 'manager' } }),
      ],
    });
    const { groups } = buildTodo(f, PROJECTS);
    const items = groups.flatMap((g) => g.items);
    expect(items.map((i) => i.key).sort()).toEqual(
      ['p_a/a1', 'p_a/s_perm/approval', 'p_b/s_q/question'].sort());
    const ask = items.find((i) => i.key === 'p_a/a1')!;
    expect(ask).toMatchObject({ kind: 'ask', sessionId: 's_ask', sessionName: 'With ask', agent: 'codex', state: 'need' });
    const perm = items.find((i) => i.kind === 'session' && i.sessionId === 's_perm')!;
    expect(perm).toMatchObject({ text: 'Allow Bash: rm -rf build', agent: 'claude-code', state: 'need', askId: null });
  });

  it('marks a to-do whose session is working with the spinner', () => {
    const f = feed({
      todos: [todo({ project_id: 'p_a', id: 'a1', session_id: 's1' })],
      rows: [row({ project_id: 'p_a', session_id: 's1', status: 'running' })],
    });
    expect(buildTodo(f, PROJECTS).groups[0].items[0].state).toBe('run');
  });

  it('lists every to-do the feed carries, with or without a session', () => {
    const f = feed({
      todos: [
        todo({ project_id: 'p_a', id: 'a1' }),
        todo({ project_id: 'p_a', id: 'a2', answered: true, closed_by: 'answer', session_id: 's2' }),
      ],
    });
    const items = buildTodo(f, PROJECTS).groups[0].items;
    expect(items.map((i) => i.askId).sort()).toEqual(['a1', 'a2']);
    expect(items.find((i) => i.askId === 'a2')!.state).toBeNull();
  });

  it('hides a to-do ticked in the client until the feed agrees', () => {
    const f = feed({
      todos: [todo({ project_id: 'p_a', id: 'a1' }), todo({ project_id: 'p_a', id: 'a2' })],
      tickedTodos: new Set([todoKey('p_a', 'a1')]),
    });
    expect(buildTodo(f, PROJECTS).groups[0].items.map((i) => i.askId)).toEqual(['a2']);
    expect(buildTodo(f, PROJECTS).count).toBe(1);
  });

  it('puts the Done fold newest first, from the ticked list', () => {
    const f = feed({
      ticked: [
        todo({ project_id: 'p_a', id: 'a1', closed_by: 'user', closed_at: '2026-12-19' }),
        todo({ project_id: 'p_b', id: 'b1', closed_by: 'user', closed_at: '2026-12-20' }),
      ],
    });
    expect(buildTodo(f, PROJECTS).done.map((i) => i.askId)).toEqual(['b1', 'a1']);
  });

  it('a project the list does not know still gets a group, named by its id', () => {
    const f = feed({ todos: [todo({ project_id: 'p_gone', id: 'g1' })] });
    expect(buildTodo(f, PROJECTS).groups[0]).toMatchObject({ projectId: 'p_gone', name: 'p_gone', scratch: false });
  });
});

describe('todoNavSummary', () => {
  it('counts every listed to-do; the dot is only for a session that needs the user', () => {
    const onlyAsks = feed({
      todos: [todo({ project_id: 'p_a', id: 'a1' })],
      rows: [row({ project_id: 'p_a', session_id: null, needs_you: { kind: 'ask', text: 'x', source: 'manager' } })],
    });
    expect(todoNavSummary(onlyAsks)).toEqual({ count: 1, needsYou: false });
    const withSession = feed({
      todos: [todo({ project_id: 'p_a', id: 'a1' })],
      rows: [row({ project_id: 'p_a', session_id: 's1', needs_you: { kind: 'question', text: 'x', source: 'codex' } })],
    });
    expect(todoNavSummary(withSession)).toEqual({ count: 2, needsYou: true });
  });
});

describe('requests from people (spec 226)', () => {
  const req = (over: Partial<PersonRequest>): PersonRequest => ({
    id: 'r', contact_id: 'c', contact_name: '小王', direction: 'in', title: '海报', state: 'agreed', waiting_on: ['me'],
    outcome_md: null, points: [], due: null, due_soon: false, late: false, project_id: 'p_a', session_id: 's1',
    origin_session_id: null, exchanges: 0, actions: [], held: false, created_at: '2026-12-24T00:00:00Z', updated_at: '2026-12-24T00:00:00Z', ...over,
  });

  it('lists only the ones that wait on me, and counts them', () => {
    const f = feed({ todos: [todo({ project_id: 'p_a', id: 'a1' })] });
    const people = [req({ id: 'mine' }), req({ id: 'theirs', state: 'waiting', waiting_on: ['them'] }), req({ id: 'done', state: 'delivered' })];
    const model = buildTodo(f, PROJECTS, people);
    expect(model.requests.map((r) => r.id)).toEqual(['mine']);
    expect(model.count).toBe(2);
    expect(todoNavSummary(f, people)).toEqual({ count: 2, needsYou: true });
    expect(todoNavSummary(f)).toEqual({ count: 1, needsYou: false });
  });

  it('draws a session once: as its request, not as a waiting session too', () => {
    const f = feed({ rows: [row({ project_id: 'p_a', session_id: 's1', needs_you: { kind: 'question', text: 'q', source: 'manager' } })] });
    expect(buildTodo(f, PROJECTS, [req({})]).count).toBe(1);
    expect(buildTodo(f, PROJECTS, []).count).toBe(1);
  });
});
