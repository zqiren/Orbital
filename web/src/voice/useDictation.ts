// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Dictation for one composer: click (or the shortcut) to record, click again
 * to stop; the daemon's model turns the take into text, which lands at the
 * caret exactly as if typed. Nothing is ever sent. Esc while recording (or
 * transcribing) cancels and inserts nothing. With no model chosen the mic
 * opens the model card instead of recording.
 */

import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import { BASE_URL } from '../config';
import { encodeWav, TARGET_RATE } from './audio';
import { isDictationShortcut } from './capability';
import { insertDictation } from './dictationText';
import { startRecording, type ActiveRecording } from './recorder';
import { getVoiceSnapshot, refreshVoice } from './voiceStore';

export type DictationPhase = 'idle' | 'starting' | 'recording' | 'transcribing';
export type DictationError = 'micBlocked' | 'failed';

/**
 * Two composers can be on screen at once (the Workbench and a chat pane
 * beside it). The shortcut belongs to one: the one recording, else the one
 * last focused, else the one mounted last.
 */
const owners: symbol[] = [];
let lastFocused: symbol | null = null;
let recordingOwner: symbol | null = null;

function shortcutOwner(): symbol | null {
  if (recordingOwner && owners.includes(recordingOwner)) return recordingOwner;
  if (lastFocused && owners.includes(lastFocused)) return lastFocused;
  return owners[owners.length - 1] ?? null;
}

/** A take this short is a mis-click: dropped without asking the model. */
const MIN_SAMPLES = TARGET_RATE / 4;
const ERROR_MS = 4000;

export interface DictationOptions {
  textareaRef: RefObject<HTMLTextAreaElement | null>;
  /** The draft as it is now (read when the words arrive). */
  getValue: () => string;
  setValue: (value: string) => void;
  /** False hides the mic: no shortcut either. */
  enabled: boolean;
}

export interface Dictation {
  phase: DictationPhase;
  level: number;
  offerOpen: boolean;
  setOfferOpen: (open: boolean) => void;
  error: DictationError | null;
  toggle: () => void;
  cancel: () => void;
}

export function useDictation({ textareaRef, getValue, setValue, enabled }: DictationOptions): Dictation {
  const [phase, setPhase] = useState<DictationPhase>('idle');
  const [level, setLevel] = useState(0);
  const [offerOpen, setOfferOpen] = useState(false);
  const [error, setError] = useState<DictationError | null>(null);
  // Refs, not state, for what the event handlers read (React 19 batching).
  const phaseRef = useRef<DictationPhase>('idle');
  const recRef = useRef<ActiveRecording | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const startRef = useRef<AbortController | null>(null);
  const selRef = useRef<[number, number]>([0, 0]);
  const opts = useRef({ getValue, setValue, textareaRef });
  opts.current = { getValue, setValue, textareaRef };
  const errTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const self = useRef(Symbol('dictation')).current;

  // Read through a function: the ref changes across awaits.
  const now = (): DictationPhase => phaseRef.current;
  const go = (p: DictationPhase) => {
    phaseRef.current = p;
    if (p === 'idle') {
      if (recordingOwner === self) recordingOwner = null;
    } else {
      recordingOwner = self;
    }
    setPhase(p);
    if (p !== 'recording') setLevel(0);
  };

  const fail = (e: DictationError) => {
    setError(e);
    if (errTimer.current) clearTimeout(errTimer.current);
    errTimer.current = setTimeout(() => setError(null), ERROR_MS);
  };

  const insert = (text: string) => {
    const { getValue: get, setValue: set, textareaRef: ref } = opts.current;
    const [s, e] = selRef.current;
    const next = insertDictation(get(), s, e, text);
    set(next.value);
    requestAnimationFrame(() => {
      const ta = ref.current;
      if (!ta) return;
      ta.focus();
      ta.setSelectionRange(next.caret, next.caret);
    });
  };

  const finish = useCallback(async () => {
    const rec = recRef.current;
    if (!rec || now() !== 'recording') return;
    recRef.current = null;
    go('transcribing');
    const samples = await rec.stop();
    if (now() !== 'transcribing') return; // cancelled meanwhile
    if (samples.length < MIN_SAMPLES) {
      go('idle');
      return;
    }
    const ac = new AbortController();
    abortRef.current = ac;
    try {
      const r = await fetch(`${BASE_URL}/api/v2/voice/transcribe`, {
        method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: encodeWav(samples), signal: ac.signal,
      });
      if (now() !== 'transcribing') return;
      if (r.status === 409) {
        void refreshVoice();
        setOfferOpen(true);
      } else if (!r.ok) {
        fail('failed');
      } else {
        const { text } = (await r.json()) as { text: string };
        if (now() === 'transcribing' && text) insert(text);
      }
    } catch {
      if (!ac.signal.aborted) fail('failed');
    } finally {
      if (abortRef.current === ac) abortRef.current = null;
      if (now() === 'transcribing') go('idle');
    }
  }, []);

  const begin = useCallback(async () => {
    const snap = getVoiceSnapshot();
    if (!snap || !snap.active) {
      setOfferOpen(true);
      return;
    }
    const ta = opts.current.textareaRef.current;
    const len = opts.current.getValue().length;
    selRef.current = ta ? [ta.selectionStart ?? len, ta.selectionEnd ?? len] : [len, len];
    setError(null);
    go('starting');
    const ac = new AbortController();
    startRef.current = ac;
    // Load the model while the user speaks.
    void fetch(`${BASE_URL}/api/v2/voice/prepare`, { method: 'POST' }).catch(() => {});
    try {
      const rec = await startRecording({
        maxSeconds: snap.max_seconds,
        onLevel: setLevel,
        onLimit: () => { void finish(); },
        signal: ac.signal,
      });
      if (ac.signal.aborted) {
        rec.cancel(); // Esc, or the composer left, while the mic was starting
        return;
      }
      recRef.current = rec;
      go('recording');
    } catch (err) {
      if (ac.signal.aborted) return; // cancelled: already idle
      go('idle');
      const name = (err as { name?: string })?.name;
      fail(name === 'NotAllowedError' || name === 'SecurityError' ? 'micBlocked' : 'failed');
    }
  }, [finish]);

  const toggle = useCallback(() => {
    const p = phaseRef.current;
    if (p === 'idle') void begin();
    else if (p === 'recording') void finish();
  }, [begin, finish]);

  const cancel = useCallback(() => {
    const p = phaseRef.current;
    if (p === 'idle') return;
    startRef.current?.abort();
    recRef.current?.cancel();
    recRef.current = null;
    abortRef.current?.abort();
    abortRef.current = null;
    go('idle');
  }, []);

  // Esc cancels (capture phase, ahead of the composer's Esc-stops-the-turn);
  // the shortcut toggles from anywhere in the window.
  useEffect(() => {
    if (!enabled) return;
    owners.push(self);
    const ta = opts.current.textareaRef.current;
    const onFocus = () => { lastFocused = self; };
    ta?.addEventListener('focus', onFocus);
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !e.isComposing && phaseRef.current !== 'idle') {
        e.preventDefault();
        e.stopPropagation();
        cancel();
        return;
      }
      if (isDictationShortcut(e) && shortcutOwner() === self) {
        e.preventDefault();
        e.stopPropagation();
        toggle();
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => {
      window.removeEventListener('keydown', onKey, true);
      ta?.removeEventListener('focus', onFocus);
      owners.splice(owners.indexOf(self), 1);
      if (lastFocused === self) lastFocused = null;
    };
  }, [enabled, cancel, toggle, self]);

  // Unmount: a live take and an answer in flight are dropped.
  useEffect(() => () => {
    startRef.current?.abort();
    recRef.current?.cancel();
    abortRef.current?.abort();
    if (errTimer.current) clearTimeout(errTimer.current);
  }, []);

  return { phase, level, offerOpen, setOfferOpen, error, toggle, cancel };
}
