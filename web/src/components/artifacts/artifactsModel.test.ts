// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from 'vitest';
import { artifactsUrl, buildBlocks, colsFor, type ArtifactItem, type ArtifactSession } from './artifactsModel';

function item(n: number): ArtifactItem {
  return { path: `d/${n}.md`, name: `${n}.md`, kind: 'md', at: `2026-12-0${(n % 9) + 1}T00:00:00Z`,
    attrib: 'inferred', size: 1, mtime: '' };
}

function session(id: string, total: number, shown = Math.min(total, 8)): ArtifactSession {
  return { project_id: 'p', project_name: 'P', scratch: false, session_id: id, session_uuid: id, name: id,
    agent: 'orbital', listed: true, at: '', total, items: Array.from({ length: shown }, (_, i) => item(i)) };
}

describe('colsFor', () => {
  it('fits 150px cards with 14px gaps, at least two', () => {
    expect(colsFor(860)).toBe(5);
    expect(colsFor(600)).toBe(3);
    expect(colsFor(200)).toBe(2);
    expect(colsFor(0)).toBe(4);
  });
});

describe('buildBlocks', () => {
  it('a session with more than fit ends its row with a +N tile', () => {
    const [b] = buildBlocks([session('a', 20)], 5, {});
    expect(b.type).toBe('section');
    if (b.type !== 'section') return;
    expect(b.shown).toHaveLength(4);
    expect(b.more).toEqual({ count: 16, peek: [item(4), item(5), item(6), item(7)] });
    expect(b.less).toBe(false);
  });

  it('a session that fits shows all its cards and no tile', () => {
    const [b] = buildBlocks([session('a', 5)], 5, {});
    expect(b.type === 'section' && b.shown.length === 5 && b.more === null).toBe(true);
  });

  it('expanded shows the full list with Show less', () => {
    const all = Array.from({ length: 20 }, (_, i) => item(i));
    const [b] = buildBlocks([session('a', 20)], 5, { 'p/a': all });
    expect(b.type === 'section' && b.shown.length === 20 && b.less && b.more === null).toBe(true);
  });

  it('consecutive single-document sessions share one grid', () => {
    const blocks = buildBlocks([session('a', 1), session('b', 1), session('c', 3), session('d', 1)], 5, {});
    expect(blocks.map((b) => (b.type === 'singles' ? b.sessions.map((s) => s.session_id).join(',') : b.session.session_id)))
      .toEqual(['a,b', 'c', 'd']);
  });
});

describe('artifactsUrl', () => {
  it('carries only what is set', () => {
    expect(artifactsUrl({})).toBe('/api/v2/artifacts');
    expect(artifactsUrl({ q: ' 报告 ', projectId: 'p1', cursor: '30' }))
      .toBe('/api/v2/artifacts?q=%E6%8A%A5%E5%91%8A&project_id=p1&cursor=30');
    expect(artifactsUrl({ session: 'p1/p1_ab', limit: 60 })).toBe('/api/v2/artifacts?session=p1%2Fp1_ab&limit=60');
  });
});
