// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { render } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import ReportBox, { ReportLeadAnchor } from './ReportBox';
import type { ReportBox as ReportBoxModel } from '../utils/reportBoxes';

const box = (lead: string): ReportBoxModel => ({
  id: 'b1',
  workers: [{ handle: 'codex', label: 'Fix the pricing page in Safari', outcome: 'completed' }],
  lead,
  markerIndex: 0,
  start: 1,
  end: 2,
  firstSentence: 'Codex fixed the Safari layout.',
  replyAt: '2026-11-29T10:00:21Z',
  followedByUser: true,
  askIds: [],
  approvalIds: [],
});

const names: Record<string, string> = { codex: 'Codex', 'claude-code': 'Claude Code' };
const nameOf = (h: string) => names[h] ?? h;

describe('ReportBox: the lead speaks with its own mark', () => {
  it('folded: lead mark, the lead\'s sentence, then the worker\'s mark and task', () => {
    const { container } = render(
      <ReportBox box={box('management')} open={false} unread={false} nameOf={nameOf} leadName="Orbital" onToggle={() => {}} />,
    );
    const head = container.querySelector('[data-testid="report-box-head"]')!;
    const marks = [...head.querySelectorAll('[data-testid="dispatch-card-mark"]')].map((m) => m.getAttribute('aria-label'));
    expect(marks).toEqual(['Orbital', 'Codex']);
    expect(head.querySelector('[data-testid="report-box-lead-mark"]')!.getAttribute('data-handle')).toBe('management');
  });

  it('a pinned worker holding the lead seat speaks with its own mark', () => {
    const { container } = render(
      <ReportBox box={box('claude-code')} open unread nameOf={nameOf} leadName="Claude Code" onToggle={() => {}}>
        <ReportLeadAnchor>
          <p>Codex fixed the Safari layout.</p>
        </ReportLeadAnchor>
      </ReportBox>,
    );
    const head = container.querySelector('[data-testid="report-box-head"]')!;
    // Open: the header is the worker's task only.
    expect(head.querySelector('[data-testid="report-box-lead-mark"]')).toBeNull();
    expect(head.querySelector('[aria-label="Codex"]')).not.toBeNull();
    const anchor = container.querySelector('[data-testid="report-box-lead-anchor"]')!;
    const mark = anchor.querySelector('[data-testid="report-box-lead-mark"]')!;
    expect(mark.getAttribute('data-handle')).toBe('claude-code');
    expect(mark.querySelector('[aria-label="Claude Code"]')).not.toBeNull();
  });
});
