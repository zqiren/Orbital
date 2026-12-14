// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from 'vitest';
import { insertDictation } from './dictationText';

describe('insertDictation', () => {
  it('puts the words at the caret, as if typed', () => {
    expect(insertDictation('', 0, 0, 'Hello there')).toEqual({ value: 'Hello there', caret: 11 });
  });

  it('replaces a selection', () => {
    const r = insertDictation('fix the bug now', 4, 11, 'the crash');
    expect(r).toEqual({ value: 'fix the crash now', caret: 13 });
  });

  it('adds a space between English words', () => {
    expect(insertDictation('Ask Codex', 9, 9, 'to open a worktree')).toEqual({
      value: 'Ask Codex to open a worktree', caret: 28,
    });
  });

  it('adds a space after when the next word follows directly', () => {
    expect(insertDictation('Ask then stop', 4, 4, 'Codex')).toEqual({
      value: 'Ask Codex then stop', caret: 9,
    });
  });

  it('never adds spaces around Chinese', () => {
    expect(insertDictation('帮我', 2, 2, '跑一遍测试')).toEqual({ value: '帮我跑一遍测试', caret: 7 });
    expect(insertDictation('run 测试', 4, 4, '全部')).toEqual({ value: 'run 全部测试', caret: 6 });
  });

  it('adds a space after sentence punctuation, not after an opening bracket or quote', () => {
    expect(insertDictation('Note:', 5, 5, 'Please')).toEqual({ value: 'Note: Please', caret: 12 });
    expect(insertDictation('Done.', 5, 5, 'Next')).toEqual({ value: 'Done. Next', caret: 10 });
    expect(insertDictation('(', 1, 1, 'aside')).toEqual({ value: '(aside', caret: 6 });
    expect(insertDictation('好。', 2, 2, 'Next')).toEqual({ value: '好。Next', caret: 6 });
  });

  it('does not double a space that is already there', () => {
    expect(insertDictation('Ask ', 4, 4, 'Codex')).toEqual({ value: 'Ask Codex', caret: 9 });
  });

  it('no space before punctuation-led text, none after a newline', () => {
    expect(insertDictation('Done', 4, 4, ', thanks')).toEqual({ value: 'Done, thanks', caret: 12 });
    expect(insertDictation('Line\n', 5, 5, 'next')).toEqual({ value: 'Line\nnext', caret: 9 });
  });

  it('trims what the model returns and inserts nothing for nothing', () => {
    expect(insertDictation('abc', 1, 1, '  ')).toEqual({ value: 'abc', caret: 1 });
    expect(insertDictation('abc', 3, 3, ' word ')).toEqual({ value: 'abc word', caret: 8 });
  });

  it('clamps a caret beyond the text (the draft changed meanwhile)', () => {
    expect(insertDictation('ab', 10, 12, 'cd')).toEqual({ value: 'ab cd', caret: 5 });
  });
});
