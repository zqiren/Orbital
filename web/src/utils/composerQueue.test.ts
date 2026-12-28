// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from 'vitest';
import {
  chipsFromWire, fromPendingWire, mergeIntoDraft, queueRows, sendNowOutcome, takeAnswersBack,
  type OwnQueued, type WorkerQueued,
} from './composerQueue';
import { STRINGS } from '../i18n/strings';
import { QUOTES_HEADING } from './annotations';
import { appendPastedBlocks } from '../lib/pasted-text';

const own = (sessionId: string, text: string, queuedAt: string): OwnQueued => ({
  sessionId, text, chips: [], editable: true, queuedAt,
});
const worker = (dispatchId: string, sessionId: string, text: string, queuedAt: string): WorkerQueued => ({
  dispatchId, handle: 'codex', sessionId, text, chips: [], editable: true, queuedAt,
});

describe('queueRows', () => {
  it('shows both kinds for the viewed session, oldest first', () => {
    const rows = queueRows(
      new Map([
        ['n2', own('s1', 'second', '2026-11-24T10:00:02Z')],
        ['n9', own('other', 'elsewhere', '2026-11-24T10:00:00Z')],
        ['n1', own('s1', 'first', '2026-11-24T10:00:01Z')],
      ]),
      [worker('d1', 's1', 'to codex', '2026-11-24T10:00:03Z'), worker('d2', 'other', 'x', '2026-11-24T10:00:00Z')],
      's1',
    );
    expect(rows.map((r) => r.key)).toEqual(['n:n1', 'n:n2', 'd:d1']);
    expect(rows[2]).toMatchObject({ kind: 'worker', handle: 'codex', text: 'to codex' });
  });

  it('no session, no rows', () => {
    expect(queueRows(new Map([['n', own('s1', 'a', 't')]]), [], undefined)).toEqual([]);
  });

  it('send now goes into the running turn of our own agent, and of a worker that takes one mid-turn', () => {
    const rows = queueRows(
      new Map([['n1', own('s1', 'to my agent', '2026-11-24T10:00:01Z')]]),
      [
        worker('d1', 's1', 'to cursor', '2026-11-24T10:00:02Z'),
        { ...worker('d2', 's1', 'to codex', '2026-11-24T10:00:03Z'), steers: true },
      ],
      's1',
    );
    expect(rows.map((r) => [r.key, r.sendNowSteers])).toEqual([
      ['n:n1', true], ['d:d1', false], ['d:d2', true],
    ]);
  });
});

describe('fromPendingWire', () => {
  it('uses the typed words and the exact attachments the daemon kept', () => {
    const out = fromPendingWire({
      content: '<attached_files>\n- uploads/a.png (image/png, 3 B)\n</attached_files>\n\nlook',
      text: 'look',
      attachments: [{ path: 'uploads/a.png', mime: 'image/png', size: 3 }],
    });
    expect(out).toEqual({
      text: 'look',
      chips: [{ filename: 'a.png', mime: 'image/png', size: 3, uploadedPath: 'uploads/a.png' }],
      editable: true,
    });
  });

  it('falls back to the wire words for an entry without them', () => {
    expect(fromPendingWire({ content: 'plain words' })).toEqual({ text: 'plain words', chips: [], editable: true });
  });

  it('an old entry whose chips cannot be rebuilt is not editable, but still shows its words', () => {
    const out = fromPendingWire({
      content: '<attached_files>\n- /tmp/a.png (image/png, 1.2 KB)\n</attached_files>\n\nplease look',
    });
    expect(out.text).toBe('please look');
    expect(out.editable).toBe(false);
  });

  it('an upload shows the name the user picked, not its stored name', () => {
    expect(chipsFromWire([{ path: 'uploads/2026-11-24T210316-shot.png', mime: 'image/png', size: 3 }])[0].filename)
      .toBe('shot.png');
  });

  it('a local file comes back as a local chip', () => {
    expect(chipsFromWire([{ path: '/Users/me/r.pdf', mime: 'application/pdf', size: 9, local: true }])).toEqual([
      { filename: 'r.pdf', mime: 'application/pdf', size: 9, localPath: '/Users/me/r.pdf' },
    ]);
  });
});

describe('fromPendingWire — pasted texts', () => {
  it('a reloaded row gets its pasted texts back as chips, its words without them', () => {
    const text = appendPastedBlocks('look at this', ['trace\nline 2']);
    const out = fromPendingWire({ content: text, text });
    expect(out.text).toBe('look at this');
    expect(out.chips).toEqual([
      { filename: 'Pasted text', mime: 'text/plain', size: 12, pastedText: 'trace\nline 2' },
    ]);
    expect(out.editable).toBe(true);
  });
});

describe('mergeIntoDraft', () => {
  it('fills an empty composer', () => {
    expect(mergeIntoDraft('', 'queued')).toBe('queued');
    expect(mergeIntoDraft('  ', 'queued')).toBe('queued');
  });
  it('keeps a draft and puts the message on a new line after it', () => {
    expect(mergeIntoDraft('half typed ', 'queued')).toBe('half typed\nqueued');
  });
});

describe('sendNowOutcome', () => {
  it('sent or steered: the row waits for its dispatch event, nothing to say', () => {
    expect(sendNowOutcome({ status: 'sent', sent: true })).toEqual({ dropRow: false, notice: null });
    expect(sendNowOutcome({ status: 'sent', sent: true, steered: true })).toEqual({ dropRow: false, notice: null });
  });
  it('gone: the row just leaves', () => {
    expect(sendNowOutcome({ status: 'gone', sent: false })).toEqual({ dropRow: true, notice: null });
  });
  it('an old daemon without `queued`: sent false still drops the row', () => {
    expect(sendNowOutcome({ sent: false })).toEqual({ dropRow: true, notice: null });
  });
  it('refused but still queued: the row stays and the user is told why', () => {
    expect(sendNowOutcome({ status: 'refused', sent: false, queued: true, reason: 'turn_ended' }))
      .toEqual({ dropRow: false, notice: 'chat.queued.refused.turnEnded' });
    expect(sendNowOutcome({ status: 'refused', sent: false, queued: true, reason: 'timeout' }))
      .toEqual({ dropRow: false, notice: 'chat.queued.refused.timeout' });
    expect(sendNowOutcome({ status: 'refused', sent: false, queued: true, reason: 'not_steerable' }))
      .toEqual({ dropRow: false, notice: 'chat.queued.refused.command' });
    expect(sendNowOutcome({ sent: false, status: 'refused', queued: true, reason: 'updating' }))
      .toEqual({ dropRow: false, notice: 'chat.queued.refused.updating' });
    // A reason this build does not know reads as the common one.
    expect(sendNowOutcome({ status: 'refused', sent: false, queued: true, reason: 'new_reason' }))
      .toEqual({ dropRow: false, notice: 'chat.queued.refused.turnEnded' });
  });
  it('fell back to stop-and-send: sent, and the user is told the task was stopped', () => {
    expect(sendNowOutcome({ status: 'sent', sent: true, fallback: 'stop_and_send' }))
      .toEqual({ dropRow: false, notice: 'chat.queued.fellBack' });
  });
  it('no answer at all changes nothing', () => {
    expect(sendNowOutcome(null)).toEqual({ dropRow: false, notice: null });
    expect(sendNowOutcome(undefined)).toEqual({ dropRow: false, notice: null });
  });
  it('every notice has English and Chinese text', () => {
    for (const key of ['chat.queued.refused.turnEnded', 'chat.queued.refused.timeout',
      'chat.queued.refused.command', 'chat.queued.refused.updating', 'chat.queued.fellBack'] as const) {
      expect(STRINGS[key].en).toBeTruthy();
      expect(STRINGS[key].zh).toBeTruthy();
    }
  });
});

describe('takeAnswersBack', () => {
  const answers = [{ id: 'aaaaaa', words: 'Hall' }, { id: 'bbbbbb', words: '40' }];
  const wire = '[Answer to ask aaaaaa, already closed: "Q1?"]\nHall\n\n[Answer to ask bbbbbb, already closed: "Q2?"]\n40';

  it('splits the answers by what is open again', () => {
    expect(takeAnswersBack(answers, ['aaaaaa', 'bbbbbb'], wire)).toEqual({ card: answers, composer: '' });
    expect(takeAnswersBack(answers, ['bbbbbb'], wire)).toEqual({ card: [answers[1]], composer: 'Hall' });
    expect(takeAnswersBack(answers, [], wire)).toEqual({ card: [], composer: 'Hall\n40' });
  });

  it('keeps the annotations the message carried', () => {
    const quotes = `${QUOTES_HEADING}\n[1] notes.md lines 3–4\n    > first`;
    expect(takeAnswersBack(answers, ['aaaaaa', 'bbbbbb'], `${wire}\n\n${quotes}`).card[1].words).toBe(`40\n\n${quotes}`);
  });
});
