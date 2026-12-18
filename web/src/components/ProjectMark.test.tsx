// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { describe, it, expect } from 'vitest';
import { getProjectDotColor } from '../utils/projectStatus';
import { projectMarkState } from './ProjectMark';

// The row's badge must say what the edge strip's aggregate dot says for the
// same inputs: both read getProjectDotColor.
describe('projectMarkState', () => {
  const state = (...a: Parameters<typeof getProjectDotColor>) => projectMarkState(getProjectDotColor(...a));

  it('idle and unknown statuses have no badge', () => {
    expect(state('p', {}, {})).toBe('idle');
    expect(state('p', { p: 'idle' }, {})).toBe('idle');
    expect(state('p', { p: 'new_session' }, {})).toBe('idle');
  });

  it('working (manager or a worker alone) is running', () => {
    expect(state('p', { p: 'running' }, {})).toBe('running');
    expect(state('p', { p: 'waiting' }, {})).toBe('running');
    expect(state('p', { p: 'idle' }, {}, { p: true })).toBe('running');
  });

  it('an approval wins over everything', () => {
    expect(state('p', { p: 'error' }, { p: 1 })).toBe('approval');
    expect(state('p', { p: 'pending_approval' }, {})).toBe('approval');
  });

  it('a manager error is error, even with a worker running', () => {
    expect(state('p', { p: 'error' }, {}, { p: true })).toBe('error');
  });
});
