// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, expect, it } from 'vitest';
import { concatChunks, downsample, encodeWav, rms } from './audio';

describe('downsample', () => {
  it('48 kHz to 16 kHz keeps the duration and averages each window', () => {
    const input = new Float32Array(48000).fill(0.5);
    const out = downsample(input, 48000, 16000);
    expect(out.length).toBe(16000);
    expect(out[0]).toBeCloseTo(0.5);
    expect(out[15999]).toBeCloseTo(0.5);
  });

  it('44.1 kHz to 16 kHz', () => {
    const out = downsample(new Float32Array(44100), 44100, 16000);
    expect(out.length).toBe(16000);
  });

  it('a 16 kHz input is copied as is', () => {
    const input = Float32Array.from([0.1, 0.2, 0.3]);
    const out = downsample(input, 16000, 16000);
    expect(Array.from(out)).toEqual(Array.from(input));
    expect(out).not.toBe(input);
  });

  it('a lower rate (a Bluetooth headset at 8 kHz) is interpolated up', () => {
    const out = downsample(Float32Array.from([0, 1, 0, 1]), 8000, 16000);
    expect(out.length).toBe(8);
    expect(out[1]).toBeCloseTo(0.5);
  });

  it('averaging removes a tone above the new Nyquist rate', () => {
    // 24 kHz at 48 kHz: +1, -1, +1, ... must not alias into the 16 kHz output.
    const input = new Float32Array(4800).map((_, i) => (i % 2 ? -1 : 1));
    const out = downsample(input, 48000, 16000);
    expect(Math.max(...Array.from(out).map(Math.abs))).toBeLessThan(0.34);
  });
});

describe('encodeWav', () => {
  it('writes a 16 kHz mono 16-bit PCM WAV, clamped', async () => {
    const blob = encodeWav(Float32Array.from([0, 0.5, -1, 2]), 16000);
    expect(blob.type).toBe('audio/wav');
    const buf = new DataView(await blob.arrayBuffer());
    const tag = (o: number) => String.fromCharCode(...[0, 1, 2, 3].map((i) => buf.getUint8(o + i)));
    expect(tag(0)).toBe('RIFF');
    expect(tag(8)).toBe('WAVE');
    expect(buf.getUint16(20, true)).toBe(1); // PCM
    expect(buf.getUint16(22, true)).toBe(1); // mono
    expect(buf.getUint32(24, true)).toBe(16000);
    expect(buf.getUint16(34, true)).toBe(16);
    expect(buf.getUint32(40, true)).toBe(8); // 4 samples x 2 bytes
    expect(buf.byteLength).toBe(44 + 8);
    expect(buf.getInt16(44, true)).toBe(0);
    expect(buf.getInt16(46, true)).toBe(16384);
    expect(buf.getInt16(48, true)).toBe(-32768);
    expect(buf.getInt16(50, true)).toBe(32767);
  });
});

describe('concatChunks / rms', () => {
  it('joins recorded chunks in order', () => {
    const out = concatChunks([Float32Array.from([1, 2]), Float32Array.from([3])]);
    expect(Array.from(out)).toEqual([1, 2, 3]);
  });

  it('rms of a full-scale square wave is 1, of silence 0', () => {
    expect(rms(Float32Array.from([1, -1, 1, -1]))).toBeCloseTo(1);
    expect(rms(new Float32Array(4))).toBe(0);
    expect(rms(new Float32Array(0))).toBe(0);
  });
});
