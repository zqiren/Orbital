// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { LIVE_WAIT_MS, startRecording, type ActiveRecording } from './recorder';

type Node = { onaudioprocess: ((e: unknown) => void) | null; connect: () => void; disconnect: () => void };
let node: Node;
const stopTrack = vi.fn();

class FakeContext {
  sampleRate = 16000;
  destination = {};
  resume() { return Promise.resolve(); }
  close() { return Promise.resolve(); }
  createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
  createScriptProcessor() {
    node = { onaudioprocess: null, connect() {}, disconnect() {} };
    return node;
  }
}

const feed = (value: number) => node.onaudioprocess?.({
  inputBuffer: { getChannelData: () => new Float32Array(4096).fill(value) },
});
const flush = () => vi.advanceTimersByTimeAsync(0);

beforeEach(() => {
  vi.useFakeTimers();
  stopTrack.mockReset();
  vi.stubGlobal('AudioContext', FakeContext);
  vi.stubGlobal('navigator', {
    mediaDevices: { getUserMedia: () => Promise.resolve({ getTracks: () => [{ stop: stopTrack }] }) },
  });
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe('startRecording', () => {
  it('is ready only when sound arrives, and keeps that first block', async () => {
    let rec: ActiveRecording | null = null;
    void startRecording({ maxSeconds: 120 }).then((r) => { rec = r; });
    await flush();
    feed(0);
    feed(0);
    await flush();
    expect(rec).toBeNull();
    feed(0.5);
    await flush();
    expect(rec).not.toBeNull();
    feed(0); // a silent block mid-take is part of the take
    const take = await rec!.stop();
    expect(take.length).toBe(4096 * 2);
    expect(take[0]).toBe(0.5);
    expect(stopTrack).toHaveBeenCalled();
  });

  it('a microphone that sends only zeros still starts after the wait', async () => {
    let rec: ActiveRecording | null = null;
    void startRecording({ maxSeconds: 120 }).then((r) => { rec = r; });
    await vi.advanceTimersByTimeAsync(LIVE_WAIT_MS - 1);
    expect(rec).toBeNull();
    await vi.advanceTimersByTimeAsync(1);
    expect(rec).not.toBeNull();
  });

  it('aborting while it starts closes the microphone', async () => {
    const ac = new AbortController();
    const p = startRecording({ maxSeconds: 120, signal: ac.signal });
    const failed = expect(p).rejects.toMatchObject({ name: 'AbortError' });
    await flush();
    expect(stopTrack).not.toHaveBeenCalled();
    ac.abort();
    await failed;
    expect(stopTrack).toHaveBeenCalledTimes(1);
  });
});
