// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 226 — the People routes answered from made-up data, at the network
 * boundary (`fetch`), so nothing above it knows. Dev server only, asked for
 * with `?people=mock` (main.tsx). To drop it: delete this file, its branch in
 * main.tsx; the tests use its fixture.
 */

import type { Contact, PeopleAnswer, PersonRequest } from './types';

const HOUR = 3_600_000;
const iso = (ms: number) => new Date(ms).toISOString();

function contact(over: Partial<Contact> & Pick<Contact, 'id' | 'name'>): Contact {
  return {
    state: 'connected', added_at: iso(Date.now() - 48 * HOUR), projects: [], fixed_project: null,
    switches: { answer_without_me: true, start_without_me: false, deliver_without_me: false, send_without_confirm: false },
    open: { from_me: 0, to_me: 0 }, ...over,
  };
}

const LONG = 'Alexandria Wolfeschlegelsteinhausenbergerdorff-Montgomery';
const OUTCOME = `**周一 18:00 前交海报初稿**，比原来说的周二早一天。

- 尺寸 1080 × 1920，用于门店竖屏和朋友圈
- 文案用已定的“一月上新，满 300 减 50”
- 周三 9:00 活动上线，周二由林达审定`;

/** What the daemon's `people/rules.py` offers in the fixture's states. */
function actionsOf(r: Omit<PersonRequest, 'actions'>): PersonRequest['actions'] {
  if (['delivered', 'answered', 'declined', 'closed'].includes(r.state)) return [];
  const mine = r.waiting_on.includes('me');
  const working = r.state === 'in_progress' || r.state === 'ready';
  return [
    ...(r.direction === 'in' && r.project_id === null ? ['place' as const] : []),
    ...(r.state === 'waiting' && mine && r.points.length === 0 ? ['accept' as const] : []),
    ...(r.state === 'agreed' && r.direction === 'in' ? ['start' as const] : []),
    ...(r.state === 'ready' && r.direction === 'in' ? ['deliver' as const] : []),
    ...(working ? [] : ['decline' as const]), 'close',
  ];
}

const withActions = (r: Omit<PersonRequest, 'actions'>): PersonRequest => ({ ...r, actions: actionsOf(r) });

/** Fixtures for the project ids that exist on this daemon. */
export function peopleFixture(projectIds: string[], now = Date.now()): PeopleAnswer & { requests: PersonRequest[] } {
  const [a = 'p_a', b = 'p_b'] = projectIds;
  const req = (over: Partial<PersonRequest> & Pick<PersonRequest, 'id' | 'state'>): PersonRequest => withActions({
    contact_id: 'c_xw', contact_name: '小王', direction: 'in', title: '起草一月促销海报', waiting_on: [],
    outcome_md: null, points: [], due: null, due_soon: false, late: false, project_id: a,
    session_id: `s_${over.id}`, origin_session_id: null, exchanges: 4,
    created_at: iso(now - 5 * HOUR), updated_at: iso(now - HOUR), held: false,
    read_only: over.direction === 'out' || !['in_progress', 'ready', 'delivered'].includes(over.state), ...over,
  });
  const requests = [
    req({ id: 'aligning', state: 'aligning', direction: 'out', origin_session_id: 's_origin', due: iso(now + 72 * HOUR) }),
    req({ id: 'agreed', state: 'agreed', waiting_on: ['me'], outcome_md: OUTCOME, due: iso(now + 50 * HOUR) }),
    req({ id: 'accept', state: 'waiting', direction: 'out', waiting_on: ['me'], title: '春季目录的排版和校对', outcome_md: `${OUTCOME}\n\n${'补充说明：图片由门店提供，授权已经确认。\n\n'.repeat(14)}`, due: iso(now + 2 * HOUR), due_soon: true }),
    req({ id: 'stuck', state: 'waiting', contact_id: 'c_long', contact_name: LONG, waiting_on: ['me', 'them'], title: 'Decide who pays for the stock photos used across every January store display, window poster and social post before printing', points: [{ who: 'me', text: '图库照片 480 元由谁付' }, { who: 'them', text: 'Can the window poster use last year\'s photo?' }] }),
    req({ id: 'ready', state: 'ready', waiting_on: ['me'], title: '门店陈列清单', outcome_md: OUTCOME, due: iso(now - 26 * HOUR), late: true }),
    req({ id: 'go', state: 'waiting', held: true, waiting_on: ['me'], title: '问一下上周的到店人数' }),
    req({ id: 'place', state: 'sent', waiting_on: ['me'], contact_id: 'c_long', contact_name: LONG, project_id: null, session_id: null, title: 'Review the supplier contract', exchanges: 0 }),
    req({ id: 'them', state: 'waiting', direction: 'out', waiting_on: ['them'], title: '供应商报价对比', outcome_md: OUTCOME }),
    req({ id: 'work', state: 'in_progress', direction: 'out', title: '一月排班表', outcome_md: OUTCOME, due: iso(now - 3 * HOUR), late: true }),
    req({ id: 'sent', state: 'sent', direction: 'out', title: '核对会员名单', exchanges: 0 }),
    req({ id: 'delivered', state: 'delivered', direction: 'out', title: '十二月总结', outcome_md: OUTCOME, due: iso(now - 90 * HOUR) }),
    req({ id: 'answered', state: 'answered', direction: 'out', title: '横幅的源文件还在吗', exchanges: 1 }),
    req({ id: 'declined', state: 'declined', title: '周末加班安排' }),
    req({ id: 'closed', state: 'closed', direction: 'out', title: '旧海报归档' }),
    req({ id: 'past', state: 'closed', contact_id: 'c_gone', contact_name: '许晴', title: '核对交接清单' }),
  ];
  const contacts = [
    contact({ id: 'c_in', name: '赵敏', does: '短视频拍摄和剪辑', state: 'incoming' }),
    contact({ id: 'c_in2', name: `${LONG} II`, state: 'incoming' }),
    contact({ id: 'c_xw', name: '小王', does: '平面设计，海报和品牌物料', projects: [a, b].filter((x, i, l) => l.indexOf(x) === i), open: { from_me: 5, to_me: 3 } }),
    contact({ id: 'c_long', name: LONG, does: '合同审阅、供应商谈判和采购流程，也管仓库盘点'.repeat(4).slice(0, 80), open: { from_me: 0, to_me: 2 } }),
    contact({ id: 'c_out', name: '陈师傅', state: 'outgoing' }),
    contact({ id: 'c_gone', name: '许晴', state: 'disconnected', projects: [a] }),
    ...['周雯', '吴磊', 'Priya Raman', '郑浩', 'Tom', '孙悦', '钱进', '冯涛'].map((name, i) => contact({ id: `c_${i}`, name })),
  ];
  return { me: { name: '林达', does: '门店运营和活动排期', reachable: false, reason: 'relay_unreachable' }, contacts, requests };
}

type Answer = [number, unknown];

/** The routes of spec 226 §3.7 over the fixture. */
export function peopleBackend(db: ReturnType<typeof peopleFixture>) {
  const refuse = (status: number, code: string): Answer => [status, { detail: { code } }];
  return (method: string, path: string, body: Record<string, unknown>): Answer => {
    const p = path.split('?')[0].replace(/^\/api\/v2\/people\/?/, '').split('/').map(decodeURIComponent);
    if (p[0] === '') return [200, { me: { ...db.me }, contacts: db.contacts }];
    if (p[0] === 'me') {
      if (body.name !== undefined) db.me.name = String(body.name).trim() || 'linda';
      if (body.does !== undefined) db.me.does = String(body.does).trim();
      return [200, { me: { ...db.me } }];
    }
    if (p[0] === 'invites') {
      const team = body.team === true;
      return [200, { line: `orbital-invite:${'bXktbWFjaGluZS1jYXJk'.repeat(9)}`, code: 'K7QM-4XWD', expires_at: iso(Date.now() + (team ? 168 : 24) * HOUR), code_expires_at: iso(Date.now() + HOUR / 6) }];
    }
    if (p[0] === 'join') {
      const text = String(body.line ?? body.code ?? '');
      if (text.startsWith('0000')) return refuse(400, 'expired');
      if (text.startsWith('1111')) return refuse(502, 'unreachable');
      if (text.startsWith('2222')) return refuse(400, 'invalid');
      const c = contact({ id: `c_new${db.contacts.length}`, name: '新同事', state: 'outgoing' });
      db.contacts.push(c);
      return [200, { contact: c }];
    }
    if (p[0] === 'requests') {
      if (!p[1]) return [200, { requests: db.requests }];
      const r = db.requests.find((x) => x.id === p[1]);
      if (!r) return refuse(404, 'not_found');
      const to = (next: Partial<PersonRequest>): Answer => [200, Object.assign(r, withActions({ ...r, held: false, ...next, updated_at: iso(Date.now()) }))];
      if (!p[2]) return [200, r];
      if (p[2] === 'place') return to({ project_id: String(body.project_id), session_id: `s_${r.id}`, state: 'aligning', waiting_on: [] });
      if (p[2] === 'start') return to({ state: 'in_progress', waiting_on: [] });
      if (p[2] === 'deliver') return to({ state: 'delivered', waiting_on: [] });
      if (p[2] === 'decline') return to({ state: 'declined', waiting_on: [] });
      if (p[2] === 'close') return to({ state: 'closed', waiting_on: [] });
      if (p[2] === 'accept') return r.outcome_md ? to({ state: 'agreed', waiting_on: r.direction === 'in' ? ['me'] : ['them'] }) : to({ state: 'aligning', waiting_on: [] });
      return refuse(404, 'not_found');
    }
    const c = db.contacts.find((x) => x.id === p[0]);
    if (!c) return refuse(404, 'not_found');
    if (method === 'DELETE') { db.contacts = db.contacts.filter((x) => x !== c); return [200, {}]; }
    if (p[1] === 'accept') c.state = 'connected';
    else if (method === 'PATCH') Object.assign(c, body, { switches: { ...c.switches, ...(body.switches as object) } });
    return [200, { contact: { ...c } }];
  };
}

export function installPeopleMock(): void {
  const real = window.fetch.bind(window);
  let backend: Promise<ReturnType<typeof peopleBackend>> | null = null;
  const ready = () => (backend ??= real('/api/v2/projects')
    .then((r) => r.json() as Promise<Array<{ project_id: string; is_scratch?: boolean }>>)
    .then((l) => peopleBackend(peopleFixture(l.filter((x) => !x.is_scratch).map((x) => x.project_id)))));
  window.fetch = async (input, init) => {
    const url = new URL(input instanceof Request ? input.url : String(input), window.location.href);
    if (!/^\/api\/v2\/people(\/|$)/.test(url.pathname)) return real(input, init);
    const answer = await ready();
    const [status, out] = answer(init?.method ?? 'GET', url.pathname, init?.body ? JSON.parse(String(init.body)) : {});
    return new Response(JSON.stringify(out), { status, headers: { 'Content-Type': 'application/json' } });
  };
}
