// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The microphone, recorded in memory only. A ScriptProcessorNode (deprecated,
 * but the one capture path every engine here runs: Chromium, WebKit in the
 * macOS app and on iOS, WebView2) copies each block; `stop` resamples the
 * whole take to 16 kHz. Nothing is written anywhere.
 *
 * The AudioContext is created before the first await, inside the click (or
 * key press): iOS Safari only lets a context run when it starts in a gesture.
 *
 * An open microphone is not yet a listening one: in the macOS app the stream
 * opens in ~50-100 ms, then delivers ~0.7-0.9 s of exact zeros while the
 * hardware starts (measured 2026-12-26). Words spoken then are lost, so
 * `startRecording` resolves only once sound arrives, and the caller shows
 * "recording" from there.
 */

import { concatChunks, downsample, rms } from './audio';

export interface ActiveRecording {
  /** Stop and return the take at 16 kHz mono. */
  stop(): Promise<Float32Array>;
  /** Stop and drop the take. */
  cancel(): void;
}

export interface RecordOptions {
  /** 0..1, about 20 times a second. */
  onLevel?: (level: number) => void;
  /** The recording cap (seconds): `onLimit` fires once when reached. */
  maxSeconds: number;
  onLimit?: () => void;
  /** Aborting while the microphone is still starting closes it at once. */
  signal?: AbortSignal;
}

/** A muted or fully silent microphone may send zeros for ever: after this
 *  long the recording starts anyway. */
export const LIVE_WAIT_MS = 2000;

const aborted = () => new DOMException('Recording cancelled', 'AbortError');

type AudioContextCtor = typeof AudioContext;

export async function startRecording(opts: RecordOptions): Promise<ActiveRecording> {
  const Ctx: AudioContextCtor = window.AudioContext
    ?? (window as unknown as { webkitAudioContext: AudioContextCtor }).webkitAudioContext;
  const ctx = new Ctx();
  let stream: MediaStream;
  try {
    const resumed = ctx.resume();
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    await resumed;
  } catch (err) {
    void ctx.close();
    throw err;
  }
  if (opts.signal?.aborted) {
    stream.getTracks().forEach((t) => t.stop());
    void ctx.close();
    throw aborted();
  }
  const source = ctx.createMediaStreamSource(stream);
  const node = ctx.createScriptProcessor(4096, 1, 1);
  const chunks: Float32Array[] = [];
  let frames = 0;
  let limited = false;
  let live = false;
  let markLive = () => {};
  const maxFrames = opts.maxSeconds * ctx.sampleRate;
  node.onaudioprocess = (e) => {
    if (limited) return;
    const block = e.inputBuffer.getChannelData(0);
    if (!live) {
      if (!block.some((x) => x !== 0)) return; // the hardware is still starting
      markLive();
    }
    chunks.push(new Float32Array(block));
    frames += block.length;
    // Speech sits around 0.02-0.2 RMS: scale so normal speech fills the ring.
    opts.onLevel?.(Math.min(1, rms(block) * 6));
    if (frames >= maxFrames) {
      limited = true;
      opts.onLimit?.();
    }
  };
  source.connect(node);
  // The node only runs while connected to the output; it writes silence.
  node.connect(ctx.destination);

  let closed = false;
  const close = () => {
    if (closed) return;
    closed = true;
    node.onaudioprocess = null;
    try { source.disconnect(); node.disconnect(); } catch { /* already gone */ }
    stream.getTracks().forEach((t) => t.stop());
    void ctx.close();
  };
  await new Promise<void>((resolve, reject) => {
    const settle = () => {
      clearTimeout(timer);
      opts.signal?.removeEventListener('abort', onAbort);
    };
    const onAbort = () => { settle(); close(); reject(aborted()); };
    markLive = () => { live = true; settle(); resolve(); };
    const timer = setTimeout(() => markLive(), LIVE_WAIT_MS);
    opts.signal?.addEventListener('abort', onAbort);
  });
  return {
    async stop() {
      const rate = ctx.sampleRate;
      close();
      return downsample(concatChunks(chunks), rate);
    },
    cancel() {
      close();
      chunks.length = 0;
    },
  };
}
