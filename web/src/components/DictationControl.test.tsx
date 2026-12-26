// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { ReactNode } from 'react';

import DictationControl from './DictationControl';
import VoiceSettings from './VoiceSettings';
import { LocaleProvider } from '../i18n/LocaleContext';
import type { Dictation } from '../voice/useDictation';
import { __resetVoiceStore, type VoiceSnapshot } from '../voice/voiceStore';

const FRESH: VoiceSnapshot = {
  available: true, max_seconds: 120, active: null,
  models: [
    { id: 'whisper', size: 1036613791, state: 'absent', progress: 0, error: null },
    { id: 'sensevoice', size: 239549735, state: 'absent', progress: 0, error: null },
  ],
};

let calls: { url: string; init?: RequestInit }[] = [];
let answer: VoiceSnapshot = FRESH;

beforeEach(() => {
  calls = [];
  answer = FRESH;
  localStorage.clear();
  vi.stubGlobal('fetch', (url: string, init?: RequestInit) => {
    calls.push({ url, init });
    return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve(answer) } as Response);
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  __resetVoiceStore();
});

function dictation(over: Partial<Dictation> = {}): Dictation {
  return {
    phase: 'idle', level: 0, offerOpen: false, setOfferOpen: vi.fn(), error: null,
    toggle: vi.fn(), cancel: vi.fn(), ...over,
  };
}

function withLocale(node: ReactNode, locale: 'en' | 'zh' = 'en') {
  localStorage.setItem('orbital.locale', locale);
  return <LocaleProvider>{node}</LocaleProvider>;
}

const rowIds = () => Array.from(document.querySelectorAll('[data-testid^="voice-model-"]'))
  .map((el) => el.getAttribute('data-testid'));

describe('the composer mic', () => {
  it('idle: a mic that toggles, named with its shortcut', () => {
    const d = dictation();
    render(withLocale(<DictationControl dictation={d} snapshot={FRESH} />));
    const mic = screen.getByTestId('composer-mic');
    expect(mic.getAttribute('aria-label')).toMatch(/^Dictate \(/);
    fireEvent.click(mic);
    expect(d.toggle).toHaveBeenCalled();
    expect(screen.queryByTestId('voice-offer')).toBeNull();
  });

  it('recording shows the live level; transcribing is busy', () => {
    const { rerender } = render(withLocale(
      <DictationControl dictation={dictation({ phase: 'recording', level: 0.5 })} snapshot={FRESH} />));
    expect(screen.getByTestId('composer-mic').getAttribute('aria-pressed')).toBe('true');
    expect(screen.getByTestId('composer-mic-level').style.transform).toBe('scale(1.225)');
    rerender(withLocale(<DictationControl dictation={dictation({ phase: 'transcribing' })} snapshot={FRESH} />));
    expect((screen.getByTestId('composer-mic') as HTMLButtonElement).disabled).toBe(true);
  });

  it('starting: a spinner, not the recording look, until the mic hears', () => {
    render(withLocale(<DictationControl dictation={dictation({ phase: 'starting' })} snapshot={FRESH} />));
    const mic = screen.getByTestId('composer-mic');
    expect(mic.querySelector('.animate-spin')).toBeTruthy();
    expect(mic.getAttribute('aria-pressed')).toBe('false');
    expect(screen.queryByTestId('composer-mic-level')).toBeNull();
  });

  it('first use: the card offers Whisper first in English, each with its size', () => {
    render(withLocale(<DictationControl dictation={dictation({ offerOpen: true })} snapshot={FRESH} />));
    expect(screen.getByTestId('voice-offer')).toBeTruthy();
    expect(rowIds()).toEqual(['voice-model-whisper', 'voice-model-sensevoice']);
    expect(screen.getByTestId('voice-model-whisper').textContent).toContain('1.0 GB');
    expect(screen.getByTestId('voice-lang-whisper').textContent).toBe('English');
    expect(screen.getByTestId('voice-lang-sensevoice').textContent).toBe('Chinese');
    expect(screen.getByTestId('voice-model-sensevoice').textContent).toContain('240 MB');
    // Download only in the card: no choose / delete controls.
    expect(document.querySelector('[role="radio"]')).toBeNull();
  });

  it('first use in Chinese: SenseVoice first, downloads through the China region', async () => {
    render(withLocale(<DictationControl dictation={dictation({ offerOpen: true })} snapshot={FRESH} />, 'zh'));
    expect(rowIds()).toEqual(['voice-model-sensevoice', 'voice-model-whisper']);
    expect(screen.getByTestId('voice-lang-sensevoice').textContent).toBe('中文');
    expect(screen.getByTestId('voice-lang-whisper').textContent).toBe('英文');
    await act(async () => { fireEvent.click(screen.getByTestId('voice-download-sensevoice')); });
    const post = calls.find((c) => c.url.endsWith('/api/v2/voice/models/sensevoice/download'))!;
    expect(post.init!.method).toBe('POST');
    expect(JSON.parse(post.init!.body as string)).toEqual({ region: 'china' });
  });

  it('the card closes itself once a model is in place', () => {
    const setOfferOpen = vi.fn();
    render(withLocale(<DictationControl dictation={dictation({ offerOpen: true, setOfferOpen })}
      snapshot={{ ...FRESH, active: 'whisper' }} />));
    expect(screen.queryByTestId('voice-offer')).toBeNull();
    expect(setOfferOpen).toHaveBeenCalledWith(false);
  });

  it('a download in flight shows its percentage and can be cancelled', async () => {
    const snap: VoiceSnapshot = { ...FRESH, models: [
      { ...FRESH.models[0], state: 'downloading', progress: 42 }, FRESH.models[1]] };
    render(withLocale(<DictationControl dictation={dictation({ offerOpen: true })} snapshot={snap} />));
    expect(screen.getByTestId('voice-progress-whisper').textContent).toBe('42%');
    await act(async () => { fireEvent.click(screen.getByTestId('voice-cancel-whisper')); });
    const del = calls.find((c) => c.url.endsWith('/api/v2/voice/models/whisper/download'))!;
    expect(del.init!.method).toBe('DELETE');
  });

  it('a blocked microphone is said in one line', () => {
    render(withLocale(<DictationControl dictation={dictation({ error: 'micBlocked' })} snapshot={FRESH} />));
    expect(screen.getByTestId('composer-mic-error').textContent).toBe('Microphone access is off');
  });
});

describe('Settings → Voice input', () => {
  it('nothing until the daemon answers, nothing on a daemon without voice', async () => {
    __resetVoiceStore(false);
    const { container } = render(withLocale(<VoiceSettings />));
    expect(container.innerHTML).toBe('');
  });

  it('choose, delete and download from the list', async () => {
    const both: VoiceSnapshot = { ...FRESH, active: 'whisper', models: [
      { ...FRESH.models[0], state: 'ready', progress: 100 },
      { ...FRESH.models[1], state: 'ready', progress: 100 }] };
    __resetVoiceStore(both);
    answer = { ...both, active: 'sensevoice' };
    render(withLocale(<VoiceSettings />));
    const radios = screen.getAllByRole('radio');
    expect(radios.map((r) => r.getAttribute('aria-checked'))).toEqual(['true', 'false']);
    await act(async () => { fireEvent.click(screen.getByTestId('voice-use-sensevoice')); });
    const put = calls.find((c) => c.url.endsWith('/api/v2/voice/active'))!;
    expect(JSON.parse(put.init!.body as string)).toEqual({ model: 'sensevoice' });
    await act(async () => { fireEvent.click(screen.getByTestId('voice-delete-whisper')); });
    expect(calls.some((c) => c.url.endsWith('/api/v2/voice/models/whisper') && c.init?.method === 'DELETE')).toBe(true);
  });

  it('a failed download says why and offers a retry', async () => {
    __resetVoiceStore({ ...FRESH, models: [
      { ...FRESH.models[0], state: 'failed', progress: 37, error: 'hash' }, FRESH.models[1]] });
    render(withLocale(<VoiceSettings />));
    expect(screen.getByTestId('voice-error-whisper').textContent).toBe('File check failed');
    await act(async () => { fireEvent.click(screen.getByTestId('voice-download-whisper')); });
    expect(calls.some((c) => c.url.endsWith('/models/whisper/download') && c.init?.method === 'POST')).toBe(true);
  });

  it('polls while a download runs and stops when it is done', async () => {
    vi.useFakeTimers();
    try {
      __resetVoiceStore({ ...FRESH, models: [
        { ...FRESH.models[0], state: 'downloading', progress: 10 }, FRESH.models[1]] });
      answer = { ...FRESH, active: 'whisper', models: [
        { ...FRESH.models[0], state: 'ready', progress: 100 }, FRESH.models[1]] };
      render(withLocale(<VoiceSettings />));
      await act(async () => { await vi.advanceTimersByTimeAsync(1100); });
      expect(calls.filter((c) => c.url.endsWith('/api/v2/voice')).length).toBe(1);
      await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
      expect(calls.filter((c) => c.url.endsWith('/api/v2/voice')).length).toBe(1);
    } finally {
      vi.useRealTimers();
    }
    await waitFor(() => expect(screen.getAllByRole('radio')[0].getAttribute('aria-checked')).toBe('true'));
  });
});
