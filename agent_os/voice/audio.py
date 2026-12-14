# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The audio the composer sends: a WAV, 16 kHz mono 16-bit PCM (the browser
resamples before sending). Parsed in memory only; never written anywhere.

Standard library only (no numpy in the bundle): samples travel as
``array('f')``, which sherpa-onnx accepts directly.
"""

from __future__ import annotations

import array
import io
import sys
import wave

SAMPLE_RATE = 16000
#: The longest recording the composer sends (it stops itself there). Whisper
#: hears it in ~28 s pieces; 2 minutes is ~3.8 MB on the wire.
MAX_SECONDS = 120
#: Peak level under which a recording is treated as silence (no model run:
#: Whisper invents "Thank you." for silence).
SILENCE_PEAK = 0.01


class AudioError(ValueError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code  # bad_audio | too_long


def max_body_bytes(max_seconds: int = MAX_SECONDS) -> int:
    """Request body cap: the PCM at the recording cap, a header, some slack."""
    return 1024 + (max_seconds + 2) * SAMPLE_RATE * 2


def decode_wav(data: bytes, *, max_seconds: float = MAX_SECONDS) -> array.array:
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, SAMPLE_RATE):
                raise AudioError("bad_audio")
            frames = w.getnframes()
            if frames > max_seconds * SAMPLE_RATE:
                raise AudioError("too_long")
            raw = w.readframes(frames)
    except AudioError:
        raise
    except (wave.Error, EOFError, ValueError):
        raise AudioError("bad_audio") from None
    pcm = array.array("h")
    pcm.frombytes(raw[: len(raw) - len(raw) % 2])
    if sys.byteorder == "big":
        pcm.byteswap()
    scale = 1.0 / 32768.0
    return array.array("f", (s * scale for s in pcm))


def is_silent(samples: array.array) -> bool:
    if not samples:
        return True
    return max(max(samples), -min(samples)) < SILENCE_PEAK


def split_for_whisper(samples: array.array, *, sr: int = SAMPLE_RATE,
                      max_s: float = 28.0, min_s: float = 20.0,
                      frame_s: float = 0.1) -> list[array.array]:
    """Whisper hears 30 s at a time (sherpa-onnx drops the rest). Cut longer
    audio into pieces of at most ``max_s``, each at the quietest
    ``frame_s`` frame between ``min_s`` and ``max_s`` into the piece, so a cut
    lands in a pause rather than inside a word."""
    out: list[array.array] = []
    n = len(samples)
    start = 0
    max_n, min_n, frame = int(max_s * sr), int(min_s * sr), max(1, int(frame_s * sr))
    while n - start > max_n:
        best, best_cut = None, start + max_n
        pos = start + min_n
        while pos + frame <= start + max_n:
            # Every 4th sample is plenty to rank loudness.
            seg = samples[pos:pos + frame:4]
            energy = sum(x * x for x in seg)
            # <=: among equally quiet frames take the latest (longer pieces).
            if best is None or energy <= best:
                best, best_cut = energy, pos + frame // 2
            pos += frame
        out.append(samples[start:best_cut])
        start = best_cut
    out.append(samples[start:])
    return out
