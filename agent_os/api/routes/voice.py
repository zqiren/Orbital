# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Dictation (agent_os/voice): the composer's mic.

``GET    /api/v2/voice``                       the models on this machine, the
                                               choice, the recording cap, and
                                               whether the runtime is present
``POST   /api/v2/voice/models/{id}/download``  start or resume (``{region}``)
``DELETE /api/v2/voice/models/{id}/download``  cancel; partial files removed
``DELETE /api/v2/voice/models/{id}``           delete a downloaded model
``PUT    /api/v2/voice/active``                choose (``{model}``)
``POST   /api/v2/voice/prepare``               the mic started: load the model
``POST   /api/v2/voice/transcribe``            body = WAV, 16 kHz mono 16-bit;
                                               returns ``{text}``

The model belongs to the machine (the daemon): a phone, on the Wi-Fi or
through the anywhere address, records on the phone and is transcribed here.
Every mutating call answers with the full ``GET`` snapshot. Errors carry
``{"code": ...}``: no_model, not_downloaded, bad_audio, too_long,
runtime_missing, failed.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel

from agent_os.voice import audio
from agent_os.voice.engine import NoModel, Transcriber, runtime_available
from agent_os.voice.manifest import MODELS
from agent_os.voice.models import VoiceModels

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2")

_models: VoiceModels | None = None
_transcriber: Transcriber | None = None
_prepare_task: asyncio.Task | None = None


def configure(data_dir: str, *, models=MODELS, sources=None, client_factory=None,
              loader=None) -> None:
    global _models, _transcriber
    transcriber_box: list[Transcriber] = []
    _models = VoiceModels(Path(data_dir) / "voice", models=models, sources=sources,
                          client_factory=client_factory,
                          on_release=lambda mid: transcriber_box[0].release(mid))
    _transcriber = Transcriber(_models, loader=loader)
    transcriber_box.append(_transcriber)


def _reset() -> None:
    global _models, _transcriber
    _models = _transcriber = None


async def shutdown() -> None:
    if _models is not None:
        await _models.shutdown()


def _vm() -> VoiceModels:
    if _models is None:
        raise HTTPException(status_code=503, detail={"code": "runtime_missing"})
    return _models


def _snapshot() -> dict:
    return {"available": runtime_available(), "max_seconds": audio.MAX_SECONDS,
            **_vm().snapshot()}


def _known(model_id: str) -> None:
    try:
        _vm().model(model_id)
    except KeyError:
        raise HTTPException(status_code=404, detail={"code": "unknown_model"}) from None


class DownloadRequest(BaseModel):
    region: Literal["global", "china"] | None = None


class ActiveRequest(BaseModel):
    model: str


@router.get("/voice")
async def get_voice():
    return _snapshot()


@router.post("/voice/models/{model_id}/download")
async def start_download(model_id: str, req: DownloadRequest | None = None):
    _known(model_id)
    await _vm().start_download(model_id, req.region if req else None)
    return _snapshot()


@router.delete("/voice/models/{model_id}/download")
async def cancel_download(model_id: str):
    _known(model_id)
    await _vm().cancel_download(model_id)
    return _snapshot()


@router.delete("/voice/models/{model_id}")
async def delete_model(model_id: str):
    _known(model_id)
    try:
        await _vm().delete(model_id)
    except OSError:
        logger.warning("voice model %s could not be deleted", model_id, exc_info=True)
        raise HTTPException(status_code=500, detail={"code": "failed"}) from None
    return _snapshot()


@router.put("/voice/active")
async def set_active(req: ActiveRequest):
    _known(req.model)
    try:
        _vm().set_active(req.model)
    except ValueError:
        raise HTTPException(status_code=409, detail={"code": "not_downloaded"}) from None
    return _snapshot()


@router.post("/voice/prepare", status_code=204)
async def prepare():
    global _prepare_task
    t = _transcriber
    if t is not None and runtime_available() and (_prepare_task is None or _prepare_task.done()):
        async def run():
            try:
                await t.prepare()
            except Exception:
                logger.warning("voice model failed to load", exc_info=True)
        _prepare_task = asyncio.create_task(run(), name="voice-prepare")
    return Response(status_code=204)


async def _read_capped(request: Request, cap: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > cap:
        raise HTTPException(status_code=413, detail={"code": "too_long"})
    buf = bytearray()
    async for chunk in request.stream():
        buf += chunk
        if len(buf) > cap:
            raise HTTPException(status_code=413, detail={"code": "too_long"})
    return bytes(buf)


@router.post("/voice/transcribe")
async def transcribe(request: Request):
    if not runtime_available():
        raise HTTPException(status_code=503, detail={"code": "runtime_missing"})
    vm, t = _vm(), _transcriber
    assert t is not None
    if vm.active_model() is None:
        raise HTTPException(status_code=409, detail={"code": "no_model"})
    body = await _read_capped(request, audio.max_body_bytes(audio.MAX_SECONDS))
    try:
        samples = await asyncio.to_thread(audio.decode_wav, body, max_seconds=audio.MAX_SECONDS)
    except audio.AudioError as exc:
        status = 413 if exc.code == "too_long" else 400
        raise HTTPException(status_code=status, detail={"code": exc.code}) from None
    del body
    try:
        text = await t.transcribe(samples)
    except NoModel:
        raise HTTPException(status_code=409, detail={"code": "no_model"}) from None
    except Exception as exc:
        # The type only: never the audio or any text.
        logger.warning("voice transcription failed: %s", type(exc).__name__)
        raise HTTPException(status_code=500, detail={"code": "failed"}) from None
    return {"text": text}
