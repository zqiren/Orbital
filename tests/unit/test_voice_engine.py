# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Dictation engine (agent_os/voice/audio.py, engine.py): the WAV the browser
sends, Whisper's 30-second window, and the recognizer kept loaded off the
event loop. A stub recognizer stands in for sherpa-onnx; no real model."""

from __future__ import annotations

import array
import asyncio
import io
import math
import threading
import time
import wave

import pytest

from agent_os.voice import audio
from agent_os.voice.audio import AudioError, decode_wav, is_silent, split_for_whisper
from agent_os.voice.engine import NoModel, Transcriber

SR = 16000


def wav_bytes(samples, *, rate=SR, channels=1, width=2) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        if width == 2:
            w.writeframes(array.array("h", samples).tobytes())
        else:
            w.writeframes(bytes(len(samples) * width))
    return buf.getvalue()


def tone(seconds, amp=0.5, freq=220.0):
    n = int(seconds * SR)
    return [int(amp * 32767 * math.sin(2 * math.pi * freq * i / SR)) for i in range(n)]


class TestDecodeWav:
    def test_16k_mono_pcm16_becomes_floats(self):
        out = decode_wav(wav_bytes([0, 16384, -32768, 32767]))
        assert isinstance(out, array.array) and out.typecode == "f"
        assert list(out) == pytest.approx([0.0, 0.5, -1.0, 32767 / 32768])

    @pytest.mark.parametrize("kw", [{"rate": 44100}, {"channels": 2}, {"width": 1}])
    def test_any_other_format_is_refused(self, kw):
        with pytest.raises(AudioError) as err:
            decode_wav(wav_bytes([0] * 100, **kw))
        assert err.value.code == "bad_audio"

    def test_garbage_is_refused(self):
        with pytest.raises(AudioError) as err:
            decode_wav(b"not a wav at all")
        assert err.value.code == "bad_audio"

    def test_longer_than_the_cap_is_refused(self):
        with pytest.raises(AudioError) as err:
            decode_wav(wav_bytes([0] * (SR * 3 + 1)), max_seconds=3)
        assert err.value.code == "too_long"

    def test_the_byte_cap_covers_the_recording_cap(self):
        assert audio.max_body_bytes(audio.MAX_SECONDS) >= 44 + audio.MAX_SECONDS * SR * 2


class TestSilence:
    def test_silence_and_noise_floor_are_silent(self):
        assert is_silent(array.array("f", [0.0] * SR))
        assert is_silent(array.array("f", [0.004, -0.004] * SR))
        assert is_silent(array.array("f"))

    def test_speech_level_is_not(self):
        assert not is_silent(array.array("f", [0.0] * SR + [0.2] + [0.0] * SR))


class TestWhisperWindow:
    def test_short_audio_is_one_piece(self):
        a = array.array("f", [0.1] * (SR * 25))
        assert [len(c) for c in split_for_whisper(a)] == [len(a)]

    def test_long_audio_is_cut_at_the_quietest_moment_under_30_s(self):
        # Loud everywhere except a short pause at 24 s and 50 s.
        loud = [0.3 if i % 2 else -0.3 for i in range(SR)]
        secs = []
        for s in range(70):
            secs += [0.0] * SR if s in (24, 50) else loud
        a = array.array("f", secs)
        chunks = split_for_whisper(a)
        assert sum(len(c) for c in chunks) == len(a)
        assert all(len(c) <= 28 * SR for c in chunks)
        assert 24 * SR <= len(chunks[0]) <= 25 * SR
        assert 50 * SR <= len(chunks[0]) + len(chunks[1]) <= 51 * SR


class FakeRec:
    def __init__(self, model_id, delay=0.0):
        self.model_id = model_id
        self.delay = delay
        self.calls: list[int] = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def decode(self, samples):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        self.calls.append(len(samples))
        with self._lock:
            self.active -= 1
        return f" {self.model_id}:{len(samples)} "


class FakeModels:
    def __init__(self, kind="sense_voice"):
        from agent_os.voice.manifest import SENSEVOICE, WHISPER
        self.by_id = {"whisper": WHISPER, "sensevoice": SENSEVOICE}
        self.current = "sensevoice" if kind == "sense_voice" else "whisper"

    def active_model(self):
        return self.by_id[self.current] if self.current else None

    def dir_of(self, model_id):
        return f"/models/{model_id}"


def speech(seconds):
    return array.array("f", [0.2, -0.2] * int(seconds * SR / 2))


@pytest.fixture
def loads():
    return []


def loader_for(loads, delay=0.0):
    recs = {}

    def load(model, model_dir):
        loads.append((model.id, threading.current_thread() is threading.main_thread()))
        recs[model.id] = FakeRec(model.id, delay)
        return recs[model.id]
    load.recs = recs
    return load


class TestTranscriber:
    async def test_no_model_chosen(self, loads):
        m = FakeModels()
        m.current = None
        t = Transcriber(m, loader=loader_for(loads))
        with pytest.raises(NoModel):
            await t.transcribe(speech(1))

    async def test_loads_once_off_the_loop_and_keeps_the_model(self, loads):
        t = Transcriber(FakeModels(), loader=loader_for(loads))
        assert await t.transcribe(speech(1)) == f"sensevoice:{SR}"
        assert await t.transcribe(speech(2)) == f"sensevoice:{2 * SR}"
        assert loads == [("sensevoice", False)]  # one load, in a worker thread

    async def test_decoding_never_blocks_the_event_loop(self, loads):
        t = Transcriber(FakeModels(), loader=loader_for(loads, delay=0.4))
        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.02)
                ticks += 1
        tk = asyncio.create_task(ticker())
        await t.transcribe(speech(1))
        tk.cancel()
        assert ticks >= 10

    async def test_one_decode_at_a_time(self, loads):
        load = loader_for(loads, delay=0.1)
        t = Transcriber(FakeModels(), loader=load)
        await asyncio.gather(*(t.transcribe(speech(1)) for _ in range(3)))
        assert load.recs["sensevoice"].max_active == 1
        assert len(load.recs["sensevoice"].calls) == 3

    async def test_silence_returns_nothing_without_loading(self, loads):
        t = Transcriber(FakeModels(), loader=loader_for(loads))
        assert await t.transcribe(array.array("f", [0.0] * SR)) == ""
        assert loads == []

    async def test_whisper_hears_long_audio_in_pieces(self, loads):
        load = loader_for(loads)
        t = Transcriber(FakeModels(kind="whisper"), loader=load)
        text = await t.transcribe(speech(70))
        calls = load.recs["whisper"].calls
        assert len(calls) == 3 and sum(calls) == 70 * SR
        assert text == " ".join(f"whisper:{n}" for n in calls)

    async def test_sensevoice_takes_long_audio_whole(self, loads):
        load = loader_for(loads)
        t = Transcriber(FakeModels(), loader=load)
        await t.transcribe(speech(70))
        assert load.recs["sensevoice"].calls == [70 * SR]

    async def test_a_switched_model_is_loaded_in_place_of_the_old(self, loads):
        m = FakeModels()
        t = Transcriber(m, loader=loader_for(loads))
        await t.transcribe(speech(1))
        m.current = "whisper"
        assert (await t.transcribe(speech(1))).startswith("whisper:")
        assert [mid for mid, _ in loads] == ["sensevoice", "whisper"]

    async def test_release_drops_only_the_named_model(self, loads):
        t = Transcriber(FakeModels(), loader=loader_for(loads))
        await t.transcribe(speech(1))
        t.release("whisper")
        assert t.loaded_id == "sensevoice"
        t.release("sensevoice")
        assert t.loaded_id is None

    async def test_released_after_idle(self, loads):
        t = Transcriber(FakeModels(), loader=loader_for(loads), idle_s=0.05)
        await t.transcribe(speech(1))
        assert t.loaded_id == "sensevoice"
        await asyncio.sleep(0.15)
        assert t.loaded_id is None

    async def test_prepare_loads_ahead_of_the_first_words(self, loads):
        t = Transcriber(FakeModels(), loader=loader_for(loads))
        await t.prepare()
        assert t.loaded_id == "sensevoice"
        await t.transcribe(speech(1))
        assert len(loads) == 1

    async def test_prepare_without_a_model_is_a_no_op(self, loads):
        m = FakeModels()
        m.current = None
        t = Transcriber(m, loader=loader_for(loads))
        await t.prepare()
        assert loads == []
