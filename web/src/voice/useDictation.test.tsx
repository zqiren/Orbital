// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, renderHook, waitFor } from '@testing-library/react';

const rec = { stop: vi.fn(), cancel: vi.fn() };
const startRecording = vi.fn();
vi.mock('./recorder', () => ({ startRecording: (...a: unknown[]) => startRecording(...a) }));

import { useDictation } from './useDictation';
import { __resetVoiceStore, type VoiceSnapshot } from './voiceStore';

const READY: VoiceSnapshot = {
  available: true, max_seconds: 120, active: 'whisper',
  models: [
    { id: 'whisper', size: 1, state: 'ready', progress: 100, error: null },
    { id: 'sensevoice', size: 1, state: 'absent', progress: 0, error: null },
  ],
};

let calls: { url: string; init?: RequestInit }[] = [];
let transcribeAnswer: { status: number; body: unknown } = { status: 200, body: { text: 'hello world' } };

function setup(initial = 'Say ', caret = 4) {
  const ta = document.createElement('textarea');
  ta.value = initial;
  document.body.appendChild(ta);
  ta.setSelectionRange(caret, caret);
  let value = initial;
  const setValue = vi.fn((v: string) => { value = v; ta.value = v; });
  const hook = renderHook(() => useDictation({
    textareaRef: { current: ta }, getValue: () => value, setValue, enabled: true,
  }));
  return { hook, setValue, ta, value: () => value };
}

beforeEach(() => {
  calls = [];
  transcribeAnswer = { status: 200, body: { text: 'hello world' } };
  rec.stop.mockReset().mockResolvedValue(new Float32Array(16000).fill(0.1));
  rec.cancel.mockReset();
  startRecording.mockReset().mockResolvedValue(rec);
  vi.stubGlobal('fetch', (url: string, init?: RequestInit) => {
    calls.push({ url, init });
    if (url.endsWith('/voice/transcribe')) {
      return Promise.resolve({
        ok: transcribeAnswer.status < 400, status: transcribeAnswer.status,
        json: () => Promise.resolve(transcribeAnswer.body),
      } as Response);
    }
    if (url.endsWith('/api/v2/voice')) {
      return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve(READY) } as Response);
    }
    return Promise.resolve({ ok: true, status: 204, json: () => Promise.resolve({}) } as Response);
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
  document.body.innerHTML = '';
});

describe('useDictation', () => {
  it('with no model chosen, the mic opens the model card and records nothing', () => {
    __resetVoiceStore({ ...READY, active: null });
    const { hook } = setup();
    act(() => hook.result.current.toggle());
    expect(hook.result.current.offerOpen).toBe(true);
    expect(startRecording).not.toHaveBeenCalled();
  });

  it('records, then puts the words at the caret, and never sends', async () => {
    __resetVoiceStore(READY);
    const { hook, setValue, ta } = setup();
    await act(async () => hook.result.current.toggle());
    expect(hook.result.current.phase).toBe('recording');
    expect(calls.some((c) => c.url.endsWith('/voice/prepare'))).toBe(true);
    await act(async () => hook.result.current.toggle());
    await waitFor(() => expect(setValue).toHaveBeenCalledWith('Say hello world'));
    expect(hook.result.current.phase).toBe('idle');
    const post = calls.find((c) => c.url.endsWith('/voice/transcribe'))!;
    expect((post.init!.headers as Record<string, string>)['Content-Type']).toBe('audio/wav');
    expect((post.init!.body as Blob).size).toBe(44 + 16000 * 2);
    await waitFor(() => expect(ta.selectionStart).toBe(15));
    // Only the transcription went out: nothing was sent to a chat.
    expect(calls.every((c) => c.url.includes('/api/v2/voice'))).toBe(true);
  });

  it('Esc while recording cancels and inserts nothing', async () => {
    __resetVoiceStore(READY);
    const { hook, setValue } = setup();
    await act(async () => hook.result.current.toggle());
    const esc = new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true });
    act(() => { window.dispatchEvent(esc); });
    expect(esc.defaultPrevented).toBe(true);
    expect(rec.cancel).toHaveBeenCalled();
    expect(hook.result.current.phase).toBe('idle');
    expect(setValue).not.toHaveBeenCalled();
    expect(calls.some((c) => c.url.endsWith('/voice/transcribe'))).toBe(false);
  });

  it('is not recording until the microphone hears; Esc or leaving then closes it', async () => {
    __resetVoiceStore(READY);
    const signals: AbortSignal[] = [];
    let ready: (r: typeof rec) => void = () => {};
    startRecording.mockImplementation((o: { signal: AbortSignal }) => {
      signals.push(o.signal);
      return new Promise((res) => { ready = res; });
    });
    const { hook } = setup();
    await act(async () => hook.result.current.toggle());
    expect(hook.result.current.phase).toBe('starting');
    act(() => hook.result.current.cancel());
    expect(hook.result.current.phase).toBe('idle');
    expect(signals[0].aborted).toBe(true);
    const late = ready;
    await act(async () => hook.result.current.toggle());
    // The cancelled take arriving late is dropped, not taken for the new one.
    await act(async () => late(rec));
    expect(rec.cancel).toHaveBeenCalledTimes(1);
    expect(hook.result.current.phase).toBe('starting');
    await act(async () => ready(rec));
    expect(hook.result.current.phase).toBe('recording');
    act(() => hook.result.current.cancel());
    await act(async () => hook.result.current.toggle());
    hook.unmount();
    expect(signals[2].aborted).toBe(true);
  });

  it('Esc when not recording is left alone (it stops a running turn)', () => {
    __resetVoiceStore(READY);
    setup();
    const esc = new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true });
    window.dispatchEvent(esc);
    expect(esc.defaultPrevented).toBe(false);
  });

  it('the shortcut starts and stops', async () => {
    __resetVoiceStore(READY);
    const { hook, setValue } = setup('', 0);
    const press = () => new KeyboardEvent('keydown', {
      code: 'Space', key: ' ', ctrlKey: true, shiftKey: true, bubbles: true, cancelable: true,
    });
    await act(async () => { window.dispatchEvent(press()); });
    expect(hook.result.current.phase).toBe('recording');
    await act(async () => { window.dispatchEvent(press()); });
    await waitFor(() => expect(setValue).toHaveBeenCalledWith('hello world'));
  });

  it('a blocked microphone says so and stays idle', async () => {
    __resetVoiceStore(READY);
    startRecording.mockRejectedValue(Object.assign(new Error('no'), { name: 'NotAllowedError' }));
    const { hook } = setup();
    await act(async () => hook.result.current.toggle());
    expect(hook.result.current.phase).toBe('idle');
    expect(hook.result.current.error).toBe('micBlocked');
  });

  it('a model deleted meanwhile (409) brings the card back', async () => {
    __resetVoiceStore(READY);
    transcribeAnswer = { status: 409, body: { detail: { code: 'no_model' } } };
    const { hook, setValue } = setup();
    await act(async () => hook.result.current.toggle());
    await act(async () => hook.result.current.toggle());
    await waitFor(() => expect(hook.result.current.offerOpen).toBe(true));
    expect(setValue).not.toHaveBeenCalled();
  });

  it('a failed transcription says so and inserts nothing', async () => {
    __resetVoiceStore(READY);
    transcribeAnswer = { status: 500, body: { detail: { code: 'failed' } } };
    const { hook, setValue } = setup();
    await act(async () => hook.result.current.toggle());
    await act(async () => hook.result.current.toggle());
    await waitFor(() => expect(hook.result.current.error).toBe('failed'));
    expect(setValue).not.toHaveBeenCalled();
  });

  it('a take shorter than a quarter second is dropped quietly', async () => {
    __resetVoiceStore(READY);
    rec.stop.mockResolvedValue(new Float32Array(1000));
    const { hook } = setup();
    await act(async () => hook.result.current.toggle());
    await act(async () => hook.result.current.toggle());
    expect(hook.result.current.phase).toBe('idle');
    expect(calls.some((c) => c.url.endsWith('/voice/transcribe'))).toBe(false);
  });

  it('two composers on screen: the shortcut goes to the one last focused', async () => {
    __resetVoiceStore(READY);
    const a = setup('', 0);
    const b = setup('', 0);
    act(() => { a.ta.focus(); });
    const press = () => new KeyboardEvent('keydown', {
      code: 'Space', key: ' ', ctrlKey: true, shiftKey: true, bubbles: true, cancelable: true,
    });
    await act(async () => { window.dispatchEvent(press()); });
    expect(a.hook.result.current.phase).toBe('recording');
    expect(b.hook.result.current.phase).toBe('idle');
    // Focus moving away mid-take does not steal the stop.
    act(() => { b.ta.focus(); });
    await act(async () => { window.dispatchEvent(press()); });
    await waitFor(() => expect(a.setValue).toHaveBeenCalledWith('hello world'));
    expect(b.setValue).not.toHaveBeenCalled();
    expect(startRecording).toHaveBeenCalledTimes(1);
  });
});
