// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The machine's dictation models (GET /api/v2/voice), shared by the composer
 * mic and Settings → Voice input. Fetched once when first needed, refreshed
 * by every action's answer, and polled once a second while a download runs
 * (the same rule as the update pill: the poll survives a reconnect).
 *
 * `null` until the first answer; `false` when the daemon has no voice routes
 * (an older daemon) or answered with an error: the mic then stays hidden.
 */

import { useSyncExternalStore } from 'react';
import { BASE_URL } from '../config';

export type VoiceModelId = 'whisper' | 'sensevoice';
export type VoiceModelPhase = 'absent' | 'downloading' | 'verifying' | 'ready' | 'failed';

export interface VoiceModelState {
  id: VoiceModelId;
  size: number;
  state: VoiceModelPhase;
  progress: number;
  error: string | null;
}

export interface VoiceSnapshot {
  available: boolean;
  max_seconds: number;
  active: VoiceModelId | null;
  models: VoiceModelState[];
}

export const VOICE_POLL_MS = 1000;
export const MODEL_NAMES: Record<VoiceModelId, string> = { whisper: 'Whisper', sensevoice: 'SenseVoice' };

let snapshot: VoiceSnapshot | null | false = null;
let started = false;
let timer: ReturnType<typeof setTimeout> | null = null;
const listeners = new Set<() => void>();

function emit() {
  listeners.forEach((l) => l());
}

function inFlight(s: VoiceSnapshot | null | false): boolean {
  return !!s && s.models.some((m) => m.state === 'downloading' || m.state === 'verifying');
}

function schedule() {
  if (timer || !inFlight(snapshot) || listeners.size === 0) return;
  timer = setTimeout(() => {
    timer = null;
    void refreshVoice();
  }, VOICE_POLL_MS);
}

function adopt(next: VoiceSnapshot | false) {
  snapshot = next;
  emit();
  schedule();
}

async function call(path: string, init?: RequestInit): Promise<VoiceSnapshot | false> {
  try {
    const r = await fetch(`${BASE_URL}/api/v2/voice${path}`, init);
    if (!r.ok) return false;
    return (await r.json()) as VoiceSnapshot;
  } catch {
    return false;
  }
}

export async function refreshVoice(): Promise<void> {
  const next = await call('');
  // A failed poll keeps what is on screen; only the first fetch decides
  // whether voice exists at all.
  if (next === false && snapshot) {
    schedule();
    return;
  }
  adopt(next);
}

const JSON_HEADERS = { 'Content-Type': 'application/json' };

async function act(path: string, init: RequestInit) {
  const next = await call(path, init);
  if (next) adopt(next);
  else void refreshVoice();
}

export const voiceActions = {
  download: (id: VoiceModelId, region: 'global' | 'china') =>
    act(`/models/${id}/download`, { method: 'POST', headers: JSON_HEADERS, body: JSON.stringify({ region }) }),
  cancel: (id: VoiceModelId) => act(`/models/${id}/download`, { method: 'DELETE' }),
  remove: (id: VoiceModelId) => act(`/models/${id}`, { method: 'DELETE' }),
  choose: (id: VoiceModelId) =>
    act('/active', { method: 'PUT', headers: JSON_HEADERS, body: JSON.stringify({ model: id }) }),
};

function subscribe(l: () => void) {
  listeners.add(l);
  if (!started) {
    started = true;
    void refreshVoice();
  } else {
    schedule();
  }
  return () => {
    listeners.delete(l);
    if (listeners.size === 0 && timer) {
      clearTimeout(timer);
      timer = null;
    }
  };
}

export function useVoice(): VoiceSnapshot | null | false {
  return useSyncExternalStore(subscribe, () => snapshot, () => null);
}

export function getVoiceSnapshot(): VoiceSnapshot | null | false {
  return snapshot;
}

/** A download size in decimal units, as Finder and the model hosts show it. */
export function formatModelSize(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  return `${Math.max(1, Math.round(bytes / 1e6))} MB`;
}

/** Suggested first: SenseVoice for a Chinese UI, Whisper otherwise. */
export function suggestedOrder(locale: string): VoiceModelId[] {
  return locale === 'zh' ? ['sensevoice', 'whisper'] : ['whisper', 'sensevoice'];
}

/** Tests only. */
export function __resetVoiceStore(next: VoiceSnapshot | null | false = null) {
  if (timer) clearTimeout(timer);
  timer = null;
  snapshot = next;
  started = next !== null;
  listeners.clear();
}
