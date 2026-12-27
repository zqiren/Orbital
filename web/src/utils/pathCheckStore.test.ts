// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  BATCH_WINDOW_MS,
  NONE_TTL_MS,
  createPathCheckStore,
  listenForPathCheckInvalidation,
  pathCheckKey,
  type PathCheckAnswer,
} from './pathCheckStore';
import type { WebSocketEvent } from '../types';

type Send = (projectId: string, filesSession: string | undefined, paths: string[]) =>
  Promise<Record<string, PathCheckAnswer>>;

/** A send that answers from a fixed table; every call is recorded. */
function fakeSend(table: Record<string, PathCheckAnswer> = {}) {
  const calls: Array<{ projectId: string; filesSession: string | undefined; paths: string[] }> = [];
  const send = vi.fn<Send>(async (projectId, filesSession, paths) => {
    calls.push({ projectId, filesSession, paths: [...paths] });
    const out: Record<string, PathCheckAnswer> = {};
    for (const p of paths) out[p] = table[p] ?? { status: 'none', matches: [] };
    return out;
  });
  return { send, calls };
}

let clock = 0;
const now = () => clock;

beforeEach(() => {
  vi.useFakeTimers();
  clock = 1_000_000;
});
afterEach(() => {
  vi.useRealTimers();
});

async function settle(ms = BATCH_WINDOW_MS) {
  await vi.advanceTimersByTimeAsync(ms);
}

describe('pathCheckStore — batching', () => {
  it('sends nothing before the 50 ms window, then one call for everything queued', async () => {
    const { send, calls } = fakeSend({ 'a.md': { status: 'exact', matches: ['a.md'] } });
    const store = createPathCheckStore(send, now);
    store.request(pathCheckKey('p1', undefined, 'a.md'));
    await vi.advanceTimersByTimeAsync(BATCH_WINDOW_MS - 1);
    store.request(pathCheckKey('p1', undefined, 'b.md'));
    expect(send).not.toHaveBeenCalled();
    await settle(1);
    expect(calls).toEqual([{ projectId: 'p1', filesSession: undefined, paths: ['a.md', 'b.md'] }]);
    expect(store.get(pathCheckKey('p1', undefined, 'a.md'))).toEqual({ status: 'exact', matches: ['a.md'] });
    expect(store.get(pathCheckKey('p1', undefined, 'b.md'))?.status).toBe('none');
  });

  it('one call per project + files session', async () => {
    const { calls } = (() => {
      const f = fakeSend();
      const store = createPathCheckStore(f.send, now);
      store.request(pathCheckKey('p1', undefined, 'a.md'));
      store.request(pathCheckKey('p2', undefined, 'a.md'));
      store.request(pathCheckKey('p1', 'wt-session', 'a.md'));
      store.request(pathCheckKey('p1', undefined, 'c.md'));
      return f;
    })();
    await settle();
    expect(calls).toHaveLength(3);
    expect(calls).toContainEqual({ projectId: 'p1', filesSession: undefined, paths: ['a.md', 'c.md'] });
    expect(calls).toContainEqual({ projectId: 'p2', filesSession: undefined, paths: ['a.md'] });
    expect(calls).toContainEqual({ projectId: 'p1', filesSession: 'wt-session', paths: ['a.md'] });
  });

  it('at most 200 paths per call', async () => {
    const { calls, send } = fakeSend();
    const store = createPathCheckStore(send, now);
    for (let i = 0; i < 450; i++) store.request(pathCheckKey('p1', undefined, `f${i}.md`));
    await settle();
    expect(calls.map((c) => c.paths.length)).toEqual([200, 200, 50]);
  });

  it('a path with a "|" in it survives the key', async () => {
    const { calls, send } = fakeSend();
    const store = createPathCheckStore(send, now);
    store.request(pathCheckKey('p1', undefined, 'odd|name.md'));
    await settle();
    expect(calls[0].paths).toEqual(['odd|name.md']);
  });
});

describe('pathCheckStore — repeat requests are free', () => {
  it('requesting the same key while queued, in flight, or answered sends nothing more', async () => {
    let release: () => void = () => {};
    const gate = new Promise<void>((r) => { release = r; });
    const send = vi.fn<Send>(async (_p, _s, paths) => {
      await gate;
      return Object.fromEntries(paths.map((p) => [p, { status: 'exact', matches: [p] } as PathCheckAnswer]));
    });
    const store = createPathCheckStore(send, now);
    const key = pathCheckKey('p1', undefined, 'a.md');
    for (let i = 0; i < 50; i++) store.request(key); // queued
    await settle();
    expect(send).toHaveBeenCalledTimes(1);
    for (let i = 0; i < 50; i++) store.request(key); // in flight
    release();
    await settle();
    for (let i = 0; i < 50; i++) store.request(key); // answered
    await settle(1000);
    expect(send).toHaveBeenCalledTimes(1);
    expect(send.mock.calls[0][2]).toEqual(['a.md']);
  });

  it('subscribers hear when answers land', async () => {
    const { send } = fakeSend();
    const store = createPathCheckStore(send, now);
    const listener = vi.fn();
    const unsubscribe = store.subscribe(listener);
    store.request(pathCheckKey('p1', undefined, 'a.md'));
    await settle();
    expect(listener).toHaveBeenCalled();
    unsubscribe();
    listener.mockClear();
    store.request(pathCheckKey('p1', undefined, 'b.md'));
    await settle();
    expect(listener).not.toHaveBeenCalled();
  });
});

describe('pathCheckStore — how long answers last', () => {
  it('exact / unique / ambiguous last the page lifetime', async () => {
    const { send } = fakeSend({
      'a.md': { status: 'exact', matches: ['a.md'] },
      'b.md': { status: 'unique', matches: ['x/b.md'] },
      'c.md': { status: 'ambiguous', matches: ['x/c.md', 'y/c.md'] },
    });
    const store = createPathCheckStore(send, now);
    for (const p of ['a.md', 'b.md', 'c.md']) store.request(pathCheckKey('p1', undefined, p));
    await settle();
    clock += 24 * 3600 * 1000;
    store.invalidateProject('p1');
    expect(store.get(pathCheckKey('p1', undefined, 'a.md'))?.status).toBe('exact');
    expect(store.get(pathCheckKey('p1', undefined, 'b.md'))).toEqual({ status: 'unique', matches: ['x/b.md'] });
    expect(store.get(pathCheckKey('p1', undefined, 'c.md'))?.status).toBe('ambiguous');
  });

  it('none expires after 30 s and is then asked again', async () => {
    const { send } = fakeSend();
    const store = createPathCheckStore(send, now);
    const key = pathCheckKey('p1', undefined, 'later.md');
    store.request(key);
    await settle();
    expect(store.get(key)?.status).toBe('none');
    clock += NONE_TTL_MS - 1;
    store.request(key);
    await settle();
    expect(send).toHaveBeenCalledTimes(1);
    clock += 1;
    expect(store.get(key)).toBeUndefined();
    store.request(key);
    await settle();
    expect(send).toHaveBeenCalledTimes(2);
  });

  it('a failed call answers none (asked again after 30 s), never a link', async () => {
    const send = vi.fn<Send>(async () => { throw new Error('404'); });
    const store = createPathCheckStore(send, now);
    const key = pathCheckKey('p1', undefined, 'a.md');
    store.request(key);
    await settle();
    expect(store.get(key)?.status).toBe('none');
  });

  it('a malformed answer counts as none', async () => {
    const send = vi.fn<Send>(async () => ({ 'a.md': { status: 'maybe', matches: 'x' } as unknown as PathCheckAnswer }));
    const store = createPathCheckStore(send, now);
    const key = pathCheckKey('p1', undefined, 'a.md');
    store.request(key);
    await settle();
    expect(store.get(key)?.status).toBe('none');
  });
});

describe('pathCheckStore — invalidation', () => {
  it('invalidateProject drops that project\'s none answers only, and tells subscribers', async () => {
    const { send } = fakeSend({ 'a.md': { status: 'exact', matches: ['a.md'] } });
    const store = createPathCheckStore(send, now);
    const k1 = pathCheckKey('p1', undefined, 'missing.md');
    const k2 = pathCheckKey('p2', undefined, 'missing.md');
    const k3 = pathCheckKey('p1', undefined, 'a.md');
    const kw = pathCheckKey('p1', 'wt', 'missing.md');
    for (const k of [k1, k2, k3, kw]) store.request(k);
    await settle();
    const listener = vi.fn();
    store.subscribe(listener);
    store.invalidateProject('p1');
    expect(listener).toHaveBeenCalled();
    expect(store.get(k1)).toBeUndefined();
    expect(store.get(kw)).toBeUndefined();
    expect(store.get(k2)?.status).toBe('none');
    expect(store.get(k3)?.status).toBe('exact');
  });

  it('a none that was in flight when the project changed is asked again', async () => {
    let answer: PathCheckAnswer = { status: 'none', matches: [] };
    let release: () => void = () => {};
    let gate = new Promise<void>((r) => { release = r; });
    const send = vi.fn<Send>(async (_p, _s, paths) => {
      const onDiskWhenAsked = answer; // the walk ran before the write
      await gate;
      return Object.fromEntries(paths.map((p) => [p, onDiskWhenAsked]));
    });
    const store = createPathCheckStore(send, now);
    const key = pathCheckKey('p1', undefined, 'new.md');
    store.request(key);
    await settle();
    expect(send).toHaveBeenCalledTimes(1);
    // The agent writes the file while the first check is out.
    store.invalidateProject('p1');
    answer = { status: 'exact', matches: ['new.md'] };
    const first = release;
    gate = new Promise<void>((r) => { release = r; });
    first();
    await settle();
    expect(send).toHaveBeenCalledTimes(2);
    release();
    await settle();
    expect(store.get(key)?.status).toBe('exact');
  });

  it('drop forgets one answer (a file gone since the check)', async () => {
    const { send } = fakeSend({ 'a.md': { status: 'exact', matches: ['a.md'] } });
    const store = createPathCheckStore(send, now);
    const key = pathCheckKey('p1', undefined, 'a.md');
    store.request(key);
    await settle();
    const listener = vi.fn();
    store.subscribe(listener);
    store.drop(key);
    expect(listener).toHaveBeenCalled();
    expect(store.get(key)).toBeUndefined();
  });

  it('turn ends and file events for a project invalidate it; other events and projects do not', () => {
    const handlers = new Map<string, (e: WebSocketEvent) => void>();
    const on = vi.fn((type: string, fn: (e: WebSocketEvent) => void) => { handlers.set(type, fn); });
    const off = vi.fn((type: string) => { handlers.delete(type); });
    const emit = (type: string, e: object) => handlers.get(type)?.(e as WebSocketEvent);
    const store = { invalidateProject: vi.fn() };
    const stop = listenForPathCheckInvalidation(on, off, store);
    emit('agent.activity', { project_id: 'p1', category: 'tool_call' });
    expect(store.invalidateProject).not.toHaveBeenCalled();
    emit('agent.activity', { project_id: 'p1', category: 'tool_result' });
    expect(store.invalidateProject).toHaveBeenLastCalledWith('p1');
    emit('agent.status', { project_id: 'p2', status: 'idle' });
    expect(store.invalidateProject).toHaveBeenLastCalledWith('p2');
    emit('chat.sub_agent_message', { project_id: 'p3' });
    expect(store.invalidateProject).toHaveBeenLastCalledWith('p3');
    emit('sub_agent.continued', { project_id: 'p4' });
    expect(store.invalidateProject).toHaveBeenLastCalledWith('p4');
    stop();
    expect(handlers.size).toBe(0);
  });
});

// 2026-12-16: the chat session scopes outside paths.
describe('pathCheckStore — the chat session (outside paths)', () => {
  it('one call per project + files session + chat session, which carries the chat session', async () => {
    const send = vi.fn<Send>(async (_p, _s, paths) =>
      Object.fromEntries(paths.map((p) => [p, { status: 'none', matches: [] } as PathCheckAnswer])));
    const store = createPathCheckStore(send, now);
    store.request(pathCheckKey('p1', undefined, '/tmp/a.log', 'sess-1'));
    store.request(pathCheckKey('p1', undefined, '/tmp/b.log', 'sess-1'));
    store.request(pathCheckKey('p1', undefined, '/tmp/a.log', 'sess-2'));
    store.request(pathCheckKey('p1', undefined, 'x.md'));
    await settle();
    expect(send).toHaveBeenCalledTimes(3);
    expect(send).toHaveBeenCalledWith('p1', undefined, ['/tmp/a.log', '/tmp/b.log'], 'sess-1');
    expect(send).toHaveBeenCalledWith('p1', undefined, ['/tmp/a.log'], 'sess-2');
    expect(send).toHaveBeenCalledWith('p1', undefined, ['x.md']);
  });

  it('the same path in two sessions is two answers', async () => {
    const send = vi.fn<Send>(async (_p, _s, paths, chat?: string) =>
      Object.fromEntries(paths.map((p) => [p, chat === 'sess-1'
        ? { status: 'outside', matches: [p] } as PathCheckAnswer
        : { status: 'none', matches: [] } as PathCheckAnswer])));
    const store = createPathCheckStore(send as unknown as Send, now);
    store.request(pathCheckKey('p1', undefined, '/tmp/a.log', 'sess-1'));
    store.request(pathCheckKey('p1', undefined, '/tmp/a.log', 'sess-2'));
    await settle();
    expect(store.get(pathCheckKey('p1', undefined, '/tmp/a.log', 'sess-1'))?.status).toBe('outside');
    expect(store.get(pathCheckKey('p1', undefined, '/tmp/a.log', 'sess-2'))?.status).toBe('none');
  });

  it('folder and outside answers are well formed and last the page lifetime', async () => {
    const { send } = fakeSend({
      'docs': { status: 'dir', matches: ['docs'] },
      '/tmp/a.log': { status: 'outside', matches: ['/tmp/a.log'] },
      '/tmp/run/': { status: 'outside_dir', matches: ['/tmp/run'] },
    });
    const store = createPathCheckStore(send, now);
    for (const p of ['docs', '/tmp/a.log', '/tmp/run/']) store.request(pathCheckKey('p1', undefined, p, 's'));
    await settle();
    clock += 24 * 3600 * 1000;
    store.invalidateProject('p1');
    expect(store.get(pathCheckKey('p1', undefined, 'docs', 's'))?.status).toBe('dir');
    expect(store.get(pathCheckKey('p1', undefined, '/tmp/a.log', 's'))?.status).toBe('outside');
    expect(store.get(pathCheckKey('p1', undefined, '/tmp/run/', 's'))?.status).toBe('outside_dir');
  });

  it('invalidating a project drops its none answers in every session', async () => {
    const { send } = fakeSend();
    const store = createPathCheckStore(send, now);
    store.request(pathCheckKey('p1', undefined, '/tmp/a.log', 'sess-1'));
    await settle();
    store.invalidateProject('p1');
    expect(store.get(pathCheckKey('p1', undefined, '/tmp/a.log', 'sess-1'))).toBeUndefined();
  });
});
