# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Speech to text with the chosen local model.

The recognizer is loaded in a worker thread on first use (or when the mic
starts, ``prepare``), kept loaded between dictations, and dropped after
``idle_s`` without use, when its model is deleted, or when the choice
changes. Decoding runs in a worker thread too, one at a time; the event loop
never waits on the model. Audio and text are never logged or stored.

sherpa-onnx is imported only here and only when a model loads, so a daemon
that never dictates never loads it.
"""

from __future__ import annotations

import array
import asyncio
import importlib.util
import logging
import os
from pathlib import Path
from typing import Any, Callable

from agent_os.voice.audio import is_silent, split_for_whisper
from agent_os.voice.manifest import VoiceModel

logger = logging.getLogger(__name__)

IDLE_RELEASE_S = 600.0
#: Whisper guesses the language per piece; Orbital's users speak English and
#: Chinese, so the guess is between those two (an English sentence with a few
#: Chinese words stays English, a Chinese one stays Chinese).
WHISPER_LANGUAGES = "en,zh"


class NoModel(Exception):
    """No model chosen (or its files are gone)."""


def runtime_available() -> bool:
    try:
        return importlib.util.find_spec("sherpa_onnx") is not None
    except (ImportError, ValueError):
        return False


def _threads() -> int:
    return max(1, min(8, (os.cpu_count() or 4) - 2))


class _SherpaRecognizer:
    def __init__(self, rec: Any, kind: str) -> None:
        self._rec = rec
        self._kind = kind

    def decode(self, samples: array.array) -> str:
        stream = self._rec.create_stream()
        if self._kind == "whisper":
            stream.set_option("language_candidates", WHISPER_LANGUAGES)
            # Chinese runs ~2x the tokens per second of English; the default
            # cap (6/s) can cut fast Chinese speech short.
            stream.set_option("max_tokens_per_second", "12")
        stream.accept_waveform(16000, samples)
        self._rec.decode_stream(stream)
        return stream.result.text


def sherpa_loader(model: VoiceModel, model_dir: Path) -> _SherpaRecognizer:
    import sherpa_onnx

    d = Path(model_dir)
    if model.kind == "whisper":
        rec = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(d / model.path_of("encoder")), decoder=str(d / model.path_of("decoder")),
            tokens=str(d / model.path_of("tokens")), language="", task="transcribe",
            num_threads=_threads())
    elif model.kind == "sense_voice":
        rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(d / model.path_of("model")), tokens=str(d / model.path_of("tokens")),
            num_threads=_threads(), use_itn=True, language="auto")
    else:
        raise ValueError(model.kind)
    return _SherpaRecognizer(rec, model.kind)


def _decode_all(rec: Any, pieces: list[array.array]) -> str:
    texts = [rec.decode(p).strip() for p in pieces]
    return " ".join(t for t in texts if t)


class Transcriber:
    def __init__(self, models: Any, *, loader: Callable[[VoiceModel, Any], Any] | None = None,
                 idle_s: float = IDLE_RELEASE_S) -> None:
        self._models = models
        self._loader = loader or sherpa_loader
        self._idle_s = idle_s
        self._lock = asyncio.Lock()
        self._loaded: tuple[str, Any] | None = None
        self._idle: asyncio.TimerHandle | None = None

    @property
    def loaded_id(self) -> str | None:
        return self._loaded[0] if self._loaded else None

    async def _ensure(self, model: VoiceModel) -> Any:
        if self._loaded and self._loaded[0] == model.id:
            return self._loaded[1]
        self._loaded = None  # the old model goes before the new one loads
        rec = await asyncio.to_thread(self._loader, model, self._models.dir_of(model.id))
        self._loaded = (model.id, rec)
        logger.info("voice model %s loaded", model.id)
        return rec

    async def prepare(self) -> None:
        """The mic just started: load the model while the user speaks."""
        model = self._models.active_model()
        if model is None:
            return
        async with self._lock:
            await self._ensure(model)
        self._arm_idle()

    async def transcribe(self, samples: array.array) -> str:
        model = self._models.active_model()
        if model is None:
            raise NoModel()
        if is_silent(samples):
            return ""
        async with self._lock:
            rec = await self._ensure(model)
            if model.kind == "whisper":
                pieces = await asyncio.to_thread(split_for_whisper, samples)
            else:
                pieces = [samples]
            text = await asyncio.to_thread(_decode_all, rec, pieces)
        self._arm_idle()
        return text

    def release(self, model_id: str | None = None) -> None:
        if self._loaded and (model_id is None or self._loaded[0] == model_id):
            logger.info("voice model %s released", self._loaded[0])
            self._loaded = None

    def _arm_idle(self) -> None:
        if self._idle is not None:
            self._idle.cancel()
        self._idle = asyncio.get_running_loop().call_later(self._idle_s, self._idle_release)

    def _idle_release(self) -> None:
        self._idle = None
        if not self._lock.locked():
            self.release()
