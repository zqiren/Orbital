// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { Project } from '../types';
import { LocaleProvider } from '../i18n/LocaleContext';
import PeoplePage from './PeoplePage';
import RequestHeader from './RequestHeader';
import { PersonCallItem } from './PersonChat';
import RequestRow from './RequestRow';
import { personCall } from './chat';
import { peopleBackend, peopleFixture } from './mock';
import { __setPeople, refreshPeople } from './store';

const PROJECTS = [{ project_id: 'p_a', name: 'Alpha' }, { project_id: 'p_b', name: 'Beta' }, { project_id: 'p_c', name: 'Gamma' }] as Project[];

/** The routes, answered at `fetch`, and every call made to them. */
let calls: Array<[string, string, unknown]>;
beforeEach(async () => {
  calls = [];
  const db = peopleFixture(['p_a', 'p_b']);
  const answer = peopleBackend(db);
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const path = new URL(url, 'http://x').pathname;
    const body = init?.body ? JSON.parse(String(init.body)) : {};
    if ((init?.method ?? 'GET') !== 'GET') calls.push([init!.method!, path, body]);
    const [status, out] = answer(init?.method ?? 'GET', path, body);
    return new Response(JSON.stringify(out), { status });
  }));
  await refreshPeople();
});
afterEach(() => { vi.unstubAllGlobals(); act(() => __setPeople({})); });

const page = (contactId?: string, setRoute = vi.fn()) => {
  render(<LocaleProvider><PeoplePage setRoute={setRoute} projects={PROJECTS} contactId={contactId} /></LocaleProvider>);
  return setRoute;
};

describe('PeoplePage', () => {
  it('says why nobody can reach this computer, and what to do when there is something', () => {
    const me = (reachable: boolean, reason: string | null) => act(() => __setPeople({ me: { name: 'L', reachable, reason } }));
    page();
    const hint = () => {
      fireEvent.click(within(screen.getByTestId('people-offline')).getByRole('button'));
      return screen.getByRole('tooltip').textContent;
    };
    me(false, 'relay_unreachable');
    expect(hint()).toBe("Can't reach Orbital's server. Check this computer's network");
    me(true, null);
    expect(screen.queryByTestId('people-offline')).toBeNull();
    me(false, 'rate_limited');
    expect(hint()).toBe('Too many new addresses this week. Try again later');
    // Nothing to add: the words beside the light are all that is known.
    me(true, null);
    me(false, 'internal');
    expect(screen.getByTestId('people-offline')).toHaveTextContent("Can't be reached");
    expect(within(screen.getByTestId('people-offline')).queryByRole('button')).toBeNull();
  });

  it('accepts someone who asks to connect; the others have no such button', async () => {
    page();
    const row = screen.getAllByTestId('person-row').find((r) => r.dataset.id === 'c_in')!;
    expect(screen.getAllByTestId('person-accept')).toHaveLength(2);
    fireEvent.click(within(row).getByTestId('person-accept'));
    await waitFor(() => expect(screen.getAllByTestId('person-accept')).toHaveLength(1));
    expect(calls).toEqual([['POST', '/api/v2/people/c_in/accept', {}]]);
  });

  it('shows an invite as a code and a line, and a team invite', async () => {
    page();
    fireEvent.click(screen.getByTestId('people-invite'));
    expect(await screen.findByTestId('invite-code')).toHaveTextContent('K7QM-4XWD');
    expect(screen.getByTestId('invite-line').textContent).toMatch(/^orbital-invite:/);
    fireEvent.click(screen.getByTestId('invite-team'));
    await waitFor(() => expect(calls[1]).toEqual(['POST', '/api/v2/people/invites', { team: true }]));
  });

  it('the code and the line each show their own expiry; an expired code can be made again beside a line that still works', async () => {
    vi.useFakeTimers({ toFake: ['Date', 'setInterval', 'clearInterval'], now: new Date(2026, 11, 24, 14, 22) });
    try {
      page();
      fireEvent.click(screen.getByTestId('people-invite'));
      const code = await screen.findByTestId('invite-code');
      const card = within(screen.getByTestId('invite-card'));
      expect(card.getAllByText(/^Valid until/).map((e) => e.textContent)).toEqual(['Valid until today 14:32', 'Valid until tomorrow 14:22']);
      act(() => { vi.advanceTimersByTime(11 * 60_000); });
      expect(code).not.toBeInTheDocument();
      expect(card.getByRole('status')).toHaveTextContent('Expired');
      expect(screen.getByTestId('invite-line')).toBeInTheDocument();
      fireEvent.click(screen.getByTestId('invite-renew'));
      expect(await screen.findByTestId('invite-code')).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it('someone who removed me is last, and can only be removed', async () => {
    page();
    const row = screen.getAllByTestId('person-row').at(-1)!;
    expect(row.dataset.state).toBe('disconnected');
    expect(row).toHaveTextContent('Disconnected');
    expect(within(row).getAllByRole('button')).toHaveLength(1);
    fireEvent.click(within(row).getByTestId('person-drop'));
    await waitFor(() => expect(calls).toEqual([['DELETE', '/api/v2/people/c_gone', {}]]));
    await waitFor(() => expect(row).not.toBeInTheDocument());
  });

  it('their page keeps the past requests and offers only Remove', () => {
    page('c_gone');
    expect(screen.getByTestId('person-finished')).toBeInTheDocument();
    expect(screen.queryByTestId('person-project-add')).toBeNull();
    expect(screen.queryByTestId('person-answer_without_me')).toBeNull();
    expect(screen.getByTestId('person-name')).toHaveAttribute('readonly');
    expect(screen.getByTestId('person-remove')).toBeInTheDocument();
  });

  it('joins by code or line, says why it failed, and does not ask the daemon about nonsense', async () => {
    page();
    const input = screen.getByTestId('people-join-input');
    const submit = (v: string) => { fireEvent.change(input, { target: { value: v } }); fireEvent.click(screen.getByTestId('people-join')); };
    submit('not a code');
    expect(screen.getByTestId('people-join-error')).toHaveTextContent('isn\'t valid');
    expect(calls).toHaveLength(0);
    submit('0000-1234');
    await waitFor(() => expect(screen.getByTestId('people-join-error')).toHaveTextContent('expired'));
    submit('k7qm4xwd');
    await waitFor(() => expect(input).toHaveValue(''));
    expect(calls.at(-1)).toEqual(['POST', '/api/v2/people/join', { code: 'K7QM-4XWD' }]);
    expect(screen.getAllByTestId('person-row').some((r) => r.dataset.state === 'outgoing' && r.textContent!.includes('新同事'))).toBe(true);
  });

  it('a person: requests both ways, and settings that save as they change', async () => {
    const setRoute = page('c_xw');
    const rows = screen.getAllByTestId('request-row');
    fireEvent.click(rows.find((r) => r.dataset.id === 'work')!);
    expect(setRoute).toHaveBeenCalledWith({ name: 'project', projectId: 'p_a', sessionId: 's_work' });
    fireEvent.click(screen.getByTestId('person-start_without_me'));
    await waitFor(() => expect(calls).toEqual([['PATCH', '/api/v2/people/c_xw', { switches: { start_without_me: true } }]]));
    fireEvent.click(screen.getByTestId('person-project-add'));
    fireEvent.click(within(screen.getByTestId('person-picker')).getByText('Gamma'));
    await waitFor(() => expect(calls[1]).toEqual(['PATCH', '/api/v2/people/c_xw', { projects: ['p_a', 'p_b', 'p_c'] }]));
  });

  it('my name is mine to change', async () => {
    page();
    const input = screen.getByTestId('people-me');
    fireEvent.blur(input);
    expect(calls).toHaveLength(0);
    fireEvent.change(input, { target: { value: '林达（门店）' } });
    fireEvent.blur(input);
    await waitFor(() => expect(calls).toEqual([['PATCH', '/api/v2/people/me', { name: '林达（门店）' }]]));
    expect(screen.getByTestId('people-me')).toHaveValue('林达（门店）');
  });

  it('what I do is mine to write, and to clear', async () => {
    page();
    const input = () => screen.getByTestId('people-does');
    fireEvent.blur(input());
    expect(calls).toHaveLength(0);
    for (const does of ['活动排期', '']) {
      fireEvent.change(input(), { target: { value: ` ${does} ` } });
      fireEvent.blur(input());
      await waitFor(() => expect(calls.at(-1)).toEqual(['PATCH', '/api/v2/people/me', { does }]));
      await waitFor(() => expect(input()).toHaveValue(does));
    }
    expect(input()).toHaveAttribute('placeholder', 'What I do');
    expect(screen.getByTestId('people-me')).toHaveValue('林达');
  });

  it('what a person does is under their name, and nothing when they wrote none', () => {
    page();
    const row = (id: string) => within(screen.getAllByTestId('person-row').find((r) => r.dataset.id === id)!);
    expect(row('c_xw').getByTestId('person-does')).toHaveTextContent('平面设计，海报和品牌物料');
    expect(row('c_out').queryByTestId('person-does')).toBeNull();
    cleanup();
    page('c_xw');
    expect(screen.getByTestId('person-does')).toHaveTextContent('平面设计，海报和品牌物料');
  });

  it('removing asks first', async () => {
    const setRoute = page('c_xw');
    fireEvent.click(screen.getByTestId('person-remove'));
    expect(calls).toHaveLength(0);
    fireEvent.click(screen.getByTestId('person-remove-yes'));
    await waitFor(() => expect(setRoute).toHaveBeenCalledWith({ name: 'people' }));
    expect(calls).toEqual([['DELETE', '/api/v2/people/c_xw', {}]]);
  });
});

const fixture = (id: string) => peopleFixture(['p_a', 'p_b']).requests.find((r) => r.id === id)!;

describe('a request', () => {
  it('its header opens on the outcome while it waits on me, and Start leaves no button', async () => {
    const r = fixture('agreed');
    const { rerender } = render(<LocaleProvider><RequestHeader request={r} projects={PROJECTS} /></LocaleProvider>);
    expect(screen.getByTestId('request-outcome')).toHaveTextContent('周一 18:00');
    fireEvent.click(screen.getByTestId('request-start'));
    await waitFor(() => expect(calls).toEqual([['POST', '/api/v2/people/requests/agreed/start', {}]]));
    rerender(<LocaleProvider><RequestHeader request={{ ...r, state: 'in_progress', waiting_on: [], actions: ['close'] }} projects={PROJECTS} /></LocaleProvider>);
    expect(screen.queryByTestId('request-buttons')).toBeNull();
    expect(screen.queryByTestId('request-outcome')).toBeNull();
    fireEvent.click(screen.getByTestId('request-outcome-toggle'));
    expect(screen.getByTestId('request-outcome')).toBeInTheDocument();
  });

  it('Close asks first, and shows wherever the daemon allows it', async () => {
    render(<LocaleProvider><RequestHeader request={fixture('work')} projects={PROJECTS} /></LocaleProvider>);
    fireEvent.click(screen.getByTestId('request-close'));
    expect(calls).toHaveLength(0);
    fireEvent.click(screen.getByTestId('request-close-yes'));
    await waitFor(() => expect(calls).toEqual([['POST', '/api/v2/people/requests/work/close', {}]]));
  });

  it('a press the daemon refuses is said, not swallowed', async () => {
    render(<LocaleProvider><RequestHeader request={{ ...fixture('agreed'), id: 'gone' }} projects={PROJECTS} /></LocaleProvider>);
    fireEvent.click(screen.getByTestId('request-start'));
    expect(await screen.findByRole('status')).toHaveTextContent('Try again');
  });

  it('with no project offers one, and does not open a session it has not got', async () => {
    const onOpen = vi.fn();
    render(<LocaleProvider><RequestRow request={fixture('place')} projects={PROJECTS} show="person" onOpen={onOpen} /></LocaleProvider>);
    fireEvent.click(screen.getByTestId('request-row'));
    fireEvent.click(screen.getByTestId('request-place'));
    fireEvent.click(within(screen.getByTestId('request-place-picker')).getByText('Beta'));
    await waitFor(() => expect(calls).toEqual([['POST', '/api/v2/people/requests/place/place', { project_id: 'p_b' }]]));
    expect(onOpen).not.toHaveBeenCalled();
  });
});

it('an answered question is finished: no button, no outcome, a check', () => {
  const r = fixture('answered');
  render(<LocaleProvider><RequestHeader request={r} projects={PROJECTS} /><RequestRow request={r} projects={PROJECTS} show="state" onOpen={vi.fn()} /></LocaleProvider>);
  for (const id of ['request-header', 'request-row']) expect(screen.getByTestId(id)).toHaveTextContent('Answered');
  expect(screen.queryAllByRole('button')).toEqual([]);
  expect(screen.getAllByTestId('request-light').map((e) => e.dataset.light)).toEqual(['done', 'done']);
});

it('what waits on me says To confirm, in the header and in a row', () => {
  const r = fixture('accept');
  render(<LocaleProvider><RequestHeader request={r} projects={PROJECTS} /><RequestRow request={r} projects={PROJECTS} show="person" onOpen={vi.fn()} /></LocaleProvider>);
  expect(screen.getAllByRole('img', { name: 'To confirm' }).length).toBeGreaterThanOrEqual(2);
});

describe('PersonCallItem', () => {
  const item = (args: Record<string, unknown>, result: string | null, open = vi.fn()) => {
    render(<LocaleProvider><PersonCallItem call={personCall('send_to_person', args)!} result={result} timestamp="2026-12-24T10:00:00Z" agentName="Orbital" onOpenSession={open} /></LocaleProvider>);
    return open;
  };
  it('a new request is a card, live from the store, that opens its session', async () => {
    const open = item({ to: '小王', title: 't', message: 'm' }, '{"request_id":"aligning","state":"sent"}');
    const card = screen.getByTestId('request-card');
    expect(card.dataset.state).toBe('aligning');
    fireEvent.click(card);
    expect(open).toHaveBeenCalledWith('s_aligning', 'p_a');
    await act(async () => { await fetch('/api/v2/people/requests/aligning/deliver', { method: 'POST' }); await refreshPeople(); });
    expect(card.dataset.state).toBe('delivered');
  });
  it('a request this machine no longer has keeps a plain card', () => {
    item({ to: '小王', title: '旧请求', message: 'm' }, '{"request_id":"gone","state":"sent"}');
    expect(screen.getByTestId('request-card')).toBeDisabled();
    expect(screen.getByTestId('request-card')).toHaveTextContent('旧请求');
  });
  it('words inside a request are my agent\'s message', () => {
    item({ message: '尺寸？', kind: 'message' }, '{"request_id":"agreed","state":"aligning"}');
    expect(screen.getByTestId('person-message')).toHaveTextContent('Orbital to 小王');
  });
  it('a worker\'s new request leaves the card to the daemon\'s row', () => {
    render(<LocaleProvider><PersonCallItem call={personCall('orbital.send_to_person', { to: '小王', message: 'm' })!} result={'{"request_id":"aligning","state":"sent"}'} timestamp="" agent="codex" agentName="Codex" /></LocaleProvider>);
    expect(screen.queryByTestId('request-card')).toBeNull();
  });
  it('a refused or running call draws nothing', () => {
    item({ to: '小', message: 'm' }, 'Error: two people match');
    item({ to: '小', message: 'm' }, null);
    expect(screen.queryByTestId('request-card')).toBeNull();
  });
});
