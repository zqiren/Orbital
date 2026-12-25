// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from 'vitest';
import { translate } from '../i18n/useT';
import { joinError, parseInvite, pressError } from './api';
import { ApiError } from '../config';
import { buttonsFor, dueInfo, lightOf, momentWords, sortRequests, stateWord, waitsOnMe, type TFn } from './model';
import type { PersonRequest } from './types';

const zh: TFn = (k, v) => translate('zh', k, v);

function request(over: Partial<PersonRequest> = {}): PersonRequest {
  return {
    id: 'r1', contact_id: 'c1', contact_name: '小王', direction: 'in', title: '海报', state: 'aligning',
    waiting_on: [], outcome_md: null, points: [], due: null, due_soon: false, late: false,
    project_id: 'p1', session_id: 's1', origin_session_id: null, exchanges: 0, actions: [], held: false,
    created_at: '2026-12-24T00:00:00Z', updated_at: '2026-12-24T00:00:00Z', ...over,
  };
}

describe('buttonsFor: the daemon\'s actions, one main button', () => {
  const cases: Array<[string, Partial<PersonRequest>, string[]]> = [
    ['nothing while the agents align', { actions: ['decline', 'close'] }, []],
    ['the recipient starts an agreed request', { state: 'agreed', waiting_on: ['me'], actions: ['start', 'decline', 'close'] }, ['start', 'decline']],
    ['the sender never starts it', { state: 'agreed', direction: 'out', waiting_on: ['them'], actions: ['decline', 'close'] }, []],
    ['Start says yes to a changed outcome too', { state: 'waiting', waiting_on: ['me'], outcome_md: 'x', actions: ['accept', 'start', 'decline', 'close'] }, ['start', 'decline']],
    ['a changed outcome is the sender\'s to accept', { state: 'waiting', waiting_on: ['me'], direction: 'out', outcome_md: 'x', actions: ['accept', 'decline', 'close'] }, ['accept', 'decline']],
    ['a held request goes on, even with an outcome', { state: 'waiting', waiting_on: ['me'], outcome_md: 'x', held: true, actions: ['accept', 'decline', 'close'] }, ['go', 'decline']],
    ['held after Start has no Decline', { state: 'waiting', waiting_on: ['me'], held: true, actions: ['accept', 'close'] }, ['go']],
    ['my open points are answered in the session', { state: 'waiting', waiting_on: ['me'], points: [{ who: 'me', text: 'x' }], actions: ['decline', 'close'] }, ['decline']],
    ['the recipient delivers a finished one', { state: 'ready', waiting_on: ['me'], actions: ['deliver', 'close'] }, ['deliver']],
    ['a request in no project offers one', { project_id: null, session_id: null, state: 'sent', waiting_on: ['me'], actions: ['place', 'decline', 'close'] }, ['place', 'decline']],
    ['an answered question', { state: 'answered', actions: [] }, []],
    ['a finished one', { state: 'delivered', actions: [] }, []],
  ];
  it.each(cases)('%s', (_name, over, want) => expect(buttonsFor(request(over))).toEqual(want));
});

describe('light and state', () => {
  it('one light: what waits on me wins', () => {
    expect(lightOf(request({ state: 'agreed', waiting_on: ['me'] }))).toBe('need');
    expect(lightOf(request({ state: 'agreed', waiting_on: ['them'] }))).toBe('wait');
    expect(lightOf(request({ state: 'in_progress' }))).toBe('work');
    expect(lightOf(request({ state: 'delivered', waiting_on: ['me'] }))).toBe('done');
    expect(lightOf(request({ state: 'answered' }))).toBe('done');
    expect(waitsOnMe(request({ state: 'answered', waiting_on: ['me'], project_id: null }))).toBe(false);
    expect(lightOf(request({ state: 'closed' }))).toBe('off');
  });
  it('an unplaced request waits on me even when the daemon lists nobody', () => {
    expect(waitsOnMe(request({ project_id: null, state: 'sent' }))).toBe(true);
    expect(waitsOnMe(request({ project_id: null, state: 'sent', direction: 'out' }))).toBe(false);
  });
  it('names who a waiting request waits for', () => {
    expect(stateWord(request({ state: 'waiting', waiting_on: ['me', 'them'] }), zh)).toBe('待确认');
    expect(stateWord(request({ state: 'waiting', waiting_on: ['them'] }), zh)).toBe('等对方确认');
  });
});

describe('dueInfo', () => {
  const now = new Date(2026, 11, 24, 10, 0).getTime();
  const at = (d: number, h: number, m = 0) => new Date(2026, 11, d, h, m).toISOString();
  const due = (iso: string, over: Partial<PersonRequest> = {}) => dueInfo(request({ due: iso, ...over }), now, 'zh', zh);
  it('names the day by distance', () => {
    expect(due(at(24, 18))).toEqual({ text: '今天 18:00 截止', tone: 'plain' });
    expect(due(at(25, 9, 5))?.text).toBe('明天 09:05 截止');
    expect(due(at(28, 18))?.text).toBe('周一 18:00 截止');
    expect(due(at(31, 18))?.text).toBe('12月31日 18:00 截止');
  });
  it('an invite that ends the next day reads as one, with its hour, in both languages', () => {
    const en: TFn = (k, v) => translate('en', k, v);
    const words = (t: TFn, l: string, d: number, h: number, m: number) =>
      t('people.invite.until', { when: momentWords(new Date(2026, 11, d, h, m), new Date(now), l, t, true) });
    expect(words(zh, 'zh', 25, 14, 22)).toBe('明天 14:22 前有效');
    expect(words(en, 'en', 25, 14, 22)).toBe('Valid until tomorrow 14:22');
    expect(words(zh, 'zh', 25, 23, 59)).toBe('明天 23:59 前有效');
    expect(words(zh, 'zh', 31, 10, 0)).toBe('12月31日 10:00 前有效');
  });
  it('drops the hour of a whole-day date', () => expect(due(at(25, 23, 59))?.text).toBe('明天 截止'));
  it('marks soon and late by the clock, without a new read', () => {
    expect(due(at(24, 12))?.tone).toBe('soon');
    expect(due(at(24, 9))).toEqual({ text: '已逾期 · 今天 09:00', tone: 'late' });
  });
  it('never marks a finished request', () => {
    expect(due(at(23, 9), { state: 'delivered', late: true })?.tone).toBe('plain');
  });
  it('no date, or one that is not a date, shows nothing', () => {
    expect(dueInfo(request(), now, 'zh', zh)).toBeNull();
    expect(due('Tuesday')).toBeNull();
  });
});

it('lists what waits on me first, then by due date', () => {
  const list = [
    request({ id: 'late', due: '2026-12-20T00:00:00Z' }),
    request({ id: 'none', state: 'agreed', waiting_on: ['me'] }),
    request({ id: 'due', state: 'agreed', waiting_on: ['me'], due: '2026-12-29T00:00:00Z' }),
  ];
  expect(sortRequests(list).map((r) => r.id)).toEqual(['due', 'none', 'late']);
});

describe('parseInvite', () => {
  it('reads a code as people type it', () => {
    for (const s of ['k7qm-4xwd', ' K7QM4XWD ', 'k7qm 4xwd']) expect(parseInvite(s)).toEqual({ code: 'K7QM-4XWD' });
  });
  it('finds the line inside a chat message', () => {
    expect(parseInvite('加我：orbital-invite:abC_-9 谢谢')).toEqual({ line: 'orbital-invite:abC_-9' });
  });
  it('refuses anything else', () => expect(parseInvite('hello there')).toBeNull());
  it('reads the daemon\'s error word', () => {
    expect(joinError(new ApiError(400, '{"code":"expired"}'))).toBe('expired');
    expect(joinError(new ApiError(400, '{"code":"invalid"}'))).toBe('invalid');
    expect(joinError(new TypeError('network'))).toBe('unreachable');
    expect(pressError(new ApiError(409, '{"code":"file_missing"}'))).toBe('missing');
    expect(pressError(new ApiError(409, '{"code":"not_now"}'))).toBe('failed');
  });
});
