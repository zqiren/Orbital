# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Dictation routes (agent_os/api/routes/voice.py). Real VoiceModels against
a loopback HTTP stub; a stub recognizer instead of sherpa-onnx."""

from __future__ import annotations

import array
import hashlib
import io
import time
import wave

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_os.api.routes import voice as voice_routes
from agent_os.voice import audio
from agent_os.voice.manifest import ModelFile, VoiceModel
from tests.unit._update_http_stub import StubServer

BLOB = bytes(range(256)) * 512
TOK = b"tok\n" * 50
M1 = VoiceModel(id="whisper", kind="whisper", repo="o/w", revision="r",
                files=(ModelFile("m.onnx", len(BLOB), hashlib.sha256(BLOB).hexdigest()),
                       ModelFile("t.txt", len(TOK), hashlib.sha256(TOK).hexdigest())),
                roles={"encoder": "m.onnx", "decoder": "m.onnx", "tokens": "t.txt"})
M2 = VoiceModel(id="sensevoice", kind="sense_voice", repo="o/s", revision="r",
                files=(ModelFile("m.onnx", len(BLOB), hashlib.sha256(BLOB).hexdigest()),
                       ModelFile("t.txt", len(TOK), hashlib.sha256(TOK).hexdigest())),
                roles={"model": "m.onnx", "tokens": "t.txt"})


class Rec:
    def __init__(self, mid):
        self.mid = mid

    def decode(self, samples):
        return f"heard {len(samples)} on {self.mid}"


def wav(seconds, amp=0.3):
    n = int(seconds * 16000)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(array.array("h", [int(amp * 32767) if i % 2 else -int(amp * 32767)
                                        for i in range(n)]).tobytes())
    return buf.getvalue()


@pytest.fixture
def stub():
    s = StubServer().start()
    for m in (M1, M2):
        for f, blob in zip(m.files, (BLOB, TOK)):
            s.files[f"{m.repo}/resolve/{m.revision}/{f.name}"] = blob
    yield s
    s.stop()


@pytest.fixture
def client(tmp_path, stub):
    app = FastAPI()
    app.include_router(voice_routes.router)
    voice_routes.configure(
        str(tmp_path), models=(M1, M2), sources={"global": stub.base, "china": stub.base},
        client_factory=lambda: httpx.AsyncClient(trust_env=False, timeout=10, follow_redirects=True),
        loader=lambda model, d: Rec(model.id))
    with TestClient(app) as c:
        yield c
    voice_routes._reset()


def wait_ready(c, mid, timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        m = next(x for x in c.get("/api/v2/voice").json()["models"] if x["id"] == mid)
        if m["state"] not in ("downloading", "verifying"):
            return m
        time.sleep(0.02)
    raise AssertionError("download did not finish")


def test_fresh_machine_reports_both_models_and_no_choice(client):
    snap = client.get("/api/v2/voice").json()
    assert snap["active"] is None
    assert [m["id"] for m in snap["models"]] == ["whisper", "sensevoice"]
    assert snap["max_seconds"] == audio.MAX_SECONDS
    assert snap["available"] is True  # sherpa-onnx is installed in the dev venv


def test_transcribe_without_a_model_is_409(client):
    r = client.post("/api/v2/voice/transcribe", content=wav(1), headers={"content-type": "audio/wav"})
    assert r.status_code == 409 and r.json()["detail"] == {"code": "no_model"}


def test_download_then_transcribe(client):
    r = client.post("/api/v2/voice/models/sensevoice/download", json={"region": "global"})
    assert r.status_code == 200
    assert wait_ready(client, "sensevoice")["state"] == "ready"
    assert client.get("/api/v2/voice").json()["active"] == "sensevoice"
    r = client.post("/api/v2/voice/transcribe", content=wav(2), headers={"content-type": "audio/wav"})
    assert r.status_code == 200
    assert r.json() == {"text": "heard 32000 on sensevoice"}


def test_switch_and_delete(client):
    for mid in ("whisper", "sensevoice"):
        client.post(f"/api/v2/voice/models/{mid}/download", json={"region": "china"})
        wait_ready(client, mid)
    assert client.get("/api/v2/voice").json()["active"] == "whisper"
    r = client.put("/api/v2/voice/active", json={"model": "sensevoice"})
    assert r.status_code == 200 and r.json()["active"] == "sensevoice"
    r = client.delete("/api/v2/voice/models/sensevoice")
    assert r.status_code == 200 and r.json()["active"] == "whisper"
    assert r.json()["models"][1]["state"] == "absent"


def test_choosing_a_model_that_is_not_downloaded_is_409(client):
    r = client.put("/api/v2/voice/active", json={"model": "sensevoice"})
    assert r.status_code == 409 and r.json()["detail"] == {"code": "not_downloaded"}


def test_unknown_model_is_404(client):
    assert client.post("/api/v2/voice/models/nope/download", json={}).status_code == 404
    assert client.delete("/api/v2/voice/models/nope").status_code == 404
    assert client.put("/api/v2/voice/active", json={"model": "nope"}).status_code == 404


def test_cancel(client):
    r = client.delete("/api/v2/voice/models/whisper/download")
    assert r.status_code == 200
    assert r.json()["models"][0]["state"] == "absent"


@pytest.mark.parametrize("body,code,status", [
    (b"garbage", "bad_audio", 400),
])
def test_bad_audio(client, body, code, status):
    client.post("/api/v2/voice/models/sensevoice/download", json={})
    wait_ready(client, "sensevoice")
    r = client.post("/api/v2/voice/transcribe", content=body, headers={"content-type": "audio/wav"})
    assert r.status_code == status and r.json()["detail"] == {"code": code}


def test_over_the_cap_is_413_before_reading_it_all(client, monkeypatch):
    monkeypatch.setattr(voice_routes.audio, "MAX_SECONDS", 1)
    client.post("/api/v2/voice/models/sensevoice/download", json={})
    wait_ready(client, "sensevoice")
    r = client.post("/api/v2/voice/transcribe", content=wav(5), headers={"content-type": "audio/wav"})
    assert r.status_code == 413 and r.json()["detail"] == {"code": "too_long"}


def test_silence_is_empty_text(client):
    client.post("/api/v2/voice/models/sensevoice/download", json={})
    wait_ready(client, "sensevoice")
    r = client.post("/api/v2/voice/transcribe", content=wav(1, amp=0.0))
    assert r.status_code == 200 and r.json() == {"text": ""}


def test_prepare_is_accepted_with_or_without_a_model(client):
    assert client.post("/api/v2/voice/prepare").status_code == 204


def test_runtime_missing_is_reported(client, monkeypatch):
    monkeypatch.setattr(voice_routes, "runtime_available", lambda: False)
    assert client.get("/api/v2/voice").json()["available"] is False
    r = client.post("/api/v2/voice/transcribe", content=wav(1))
    assert r.status_code == 503 and r.json()["detail"] == {"code": "runtime_missing"}
