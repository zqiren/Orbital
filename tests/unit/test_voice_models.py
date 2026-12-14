# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Voice dictation models (agent_os/voice/models.py): the per-machine choice,
the resumable, hash-checked downloads with an ordered mirror fallback, cancel
and delete. Downloads go through a real loopback HTTP server
(tests/unit/_update_http_stub.py); no network, no real model."""

from __future__ import annotations

import asyncio
import hashlib
import json

import httpx
import pytest

from agent_os.voice import manifest
from agent_os.voice.manifest import ModelFile, VoiceModel
from agent_os.voice.models import VoiceModels
from tests.unit._update_http_stub import StubServer

ENC = bytes(range(256)) * 2048          # 512 KiB
DEC = bytes(reversed(range(256))) * 1024  # 256 KiB
TOK = b"tokens\n" * 100


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def client():
    return httpx.AsyncClient(trust_env=False, timeout=10.0, follow_redirects=True)


WHISPER = VoiceModel(
    id="whisper", kind="whisper", repo="org/whisper-x", revision="rev1",
    files=(ModelFile("enc.onnx", len(ENC), sha(ENC)), ModelFile("dec.onnx", len(DEC), sha(DEC)),
           ModelFile("tokens.txt", len(TOK), sha(TOK))),
    roles={"encoder": "enc.onnx", "decoder": "dec.onnx", "tokens": "tokens.txt"})
SENSE = VoiceModel(
    id="sensevoice", kind="sense_voice", repo="org/sv", revision="rev2",
    files=(ModelFile("model.onnx", len(DEC), sha(DEC)), ModelFile("tokens.txt", len(TOK), sha(TOK))),
    roles={"model": "model.onnx", "tokens": "tokens.txt"})


@pytest.fixture
def servers():
    a, b = StubServer().start(), StubServer().start()
    yield a, b
    a.stop()
    b.stop()


def serve(stub, model, blobs):
    for f, blob in zip(model.files, blobs):
        stub.files[f"{model.repo}/resolve/{model.revision}/{f.name}"] = blob


def make(tmp_path, servers, retry_delay=0.0, **kw):
    a, b = servers
    return VoiceModels(tmp_path / "voice", models=(WHISPER, SENSE),
                       sources={"global": a.base, "china": b.base},
                       client_factory=client, retry_delay=retry_delay, **kw)


async def finish(vm, model_id, timeout=10.0):
    async def wait():
        while vm.snapshot_model(model_id)["state"] in ("downloading", "verifying"):
            await asyncio.sleep(0.01)
    await asyncio.wait_for(wait(), timeout)
    return vm.snapshot_model(model_id)


class TestManifest:
    def test_both_models_pin_size_and_sha256_for_every_file(self):
        ids = [m.id for m in manifest.MODELS]
        assert ids == ["whisper", "sensevoice"]
        for m in manifest.MODELS:
            assert m.revision and len(m.revision) == 40  # a commit, not a moving branch
            for f in m.files:
                assert f.size > 0 and len(f.sha256) == 64
            assert set(m.roles.values()) == {f.name for f in m.files}

    def test_sources_are_ordered_by_ui_region(self):
        assert manifest.source_order("china") == ["china", "global"]
        assert manifest.source_order("global") == ["global", "china"]
        assert manifest.source_order(None) == ["global", "china"]

    def test_urls_are_pinned_to_the_revision(self):
        m = manifest.MODELS[0]
        url = manifest.file_url(manifest.SOURCES["china"], m, m.files[0])
        assert url.startswith("https://hf-mirror.com/")
        assert f"/resolve/{m.revision}/" in url


class TestState:
    def test_nothing_chosen_on_a_fresh_machine(self, tmp_path, servers):
        snap = make(tmp_path, servers).snapshot()
        assert snap["active"] is None
        assert [m["id"] for m in snap["models"]] == ["whisper", "sensevoice"]
        assert all(m["state"] == "absent" and m["progress"] == 0 for m in snap["models"])
        assert snap["models"][0]["size"] == len(ENC) + len(DEC) + len(TOK)
        # Nothing is written until the user downloads something.
        assert not (tmp_path / "voice").exists()


class TestDownload:
    async def test_download_verifies_every_file_and_becomes_the_active_model(self, tmp_path, servers):
        a, _ = servers
        serve(a, WHISPER, [ENC, DEC, TOK])
        vm = make(tmp_path, servers)
        await vm.start_download("whisper", "global")
        snap = await finish(vm, "whisper")
        assert snap["state"] == "ready" and snap["progress"] == 100
        d = tmp_path / "voice" / "whisper"
        assert (d / "enc.onnx").read_bytes() == ENC
        assert sorted(p.name for p in d.iterdir()) == ["dec.onnx", "enc.onnx", "tokens.txt"]
        assert vm.snapshot()["active"] == "whisper"
        state = json.loads((tmp_path / "voice" / "state.json").read_text(encoding="utf-8"))
        assert state == {"active": "whisper"}

    async def test_a_second_download_does_not_take_over_the_active_model(self, tmp_path, servers):
        a, _ = servers
        serve(a, WHISPER, [ENC, DEC, TOK])
        serve(a, SENSE, [DEC, TOK])
        vm = make(tmp_path, servers)
        await vm.start_download("whisper", "global")
        await finish(vm, "whisper")
        await vm.start_download("sensevoice", "global")
        assert (await finish(vm, "sensevoice"))["state"] == "ready"
        assert vm.snapshot()["active"] == "whisper"

    async def test_the_china_region_asks_the_mirror_first(self, tmp_path, servers):
        a, b = servers
        serve(a, SENSE, [DEC, TOK])
        serve(b, SENSE, [DEC, TOK])
        vm = make(tmp_path, servers)
        await vm.start_download("sensevoice", "china")
        await finish(vm, "sensevoice")
        assert len(b.requests) == 2 and a.requests == []

    async def test_an_unreachable_source_falls_back_to_the_other(self, tmp_path, servers):
        a, b = servers
        serve(b, SENSE, [DEC, TOK])
        vm = make(tmp_path, servers)
        a.stop()  # the first source refuses connections
        await vm.start_download("sensevoice", "global")
        assert (await finish(vm, "sensevoice"))["state"] == "ready"
        assert len(b.requests) == 2

    async def test_a_dropped_connection_resumes_instead_of_restarting(self, tmp_path, servers):
        a, _ = servers
        serve(a, WHISPER, [ENC, DEC, TOK])
        path = f"{WHISPER.repo}/resolve/{WHISPER.revision}/enc.onnx"
        a.cut_after[path] = 200_000
        vm = make(tmp_path, servers)
        await vm.start_download("whisper", "global")
        assert (await finish(vm, "whisper"))["state"] == "ready"
        enc_requests = [h for p, h in a.requests if p == path]
        assert len(enc_requests) == 2
        assert enc_requests[1]["range"].startswith("bytes=")
        kept = int(enc_requests[1]["range"].split("=")[1].rstrip("-"))
        assert 0 < kept <= 200_000
        assert (tmp_path / "voice" / "whisper" / "enc.onnx").read_bytes() == ENC

    async def test_a_part_left_by_a_previous_run_resumes(self, tmp_path, servers):
        a, _ = servers
        serve(a, SENSE, [DEC, TOK])
        d = tmp_path / "voice" / "sensevoice"
        d.mkdir(parents=True)
        (d / "model.onnx.part").write_bytes(DEC[:1000])
        (d / "model.onnx.part.json").write_text(json.dumps(
            {"url": "x", "sha256": sha(DEC), "size": len(DEC), "validator": '"v1"'}), encoding="utf-8")
        vm = make(tmp_path, servers)
        assert vm.snapshot_model("sensevoice")["progress"] == int(1000 * 100 / (len(DEC) + len(TOK)))
        await vm.start_download("sensevoice", "global")
        assert (await finish(vm, "sensevoice"))["state"] == "ready"
        assert a.requests[0][1]["range"] == "bytes=1000-"

    async def test_a_corrupted_file_is_rejected_and_never_used(self, tmp_path, servers):
        a, b = servers
        bad = bytearray(DEC)
        bad[100] ^= 0xFF
        serve(a, SENSE, [bytes(bad), TOK])
        serve(b, SENSE, [bytes(bad), TOK])
        vm = make(tmp_path, servers)
        await vm.start_download("sensevoice", "global")
        snap = await finish(vm, "sensevoice")
        assert snap["state"] == "failed" and snap["error"] == "hash"
        d = tmp_path / "voice" / "sensevoice"
        assert not (d / "model.onnx").exists() and not (d / "model.onnx.part").exists()
        assert vm.snapshot()["active"] is None

    async def test_a_bad_hash_from_one_source_falls_back_to_the_other(self, tmp_path, servers):
        a, b = servers
        bad = bytearray(DEC)
        bad[0] ^= 1
        serve(a, SENSE, [bytes(bad), TOK])
        serve(b, SENSE, [DEC, TOK])
        vm = make(tmp_path, servers)
        await vm.start_download("sensevoice", "global")
        assert (await finish(vm, "sensevoice"))["state"] == "ready"

    async def test_both_sources_down_fails_and_keeps_the_part(self, tmp_path, servers):
        a, b = servers
        serve(a, WHISPER, [ENC, DEC, TOK])
        path = f"{WHISPER.repo}/resolve/{WHISPER.revision}/enc.onnx"
        a.cut_after[path] = 100_000
        # The retry waits long enough for the first source to be gone; the
        # second never had the files.
        vm = make(tmp_path, servers, retry_delay=0.5)
        orig = a.stop

        async def stop_after_first():
            while not a.requests:
                await asyncio.sleep(0.005)
            await asyncio.sleep(0.05)
            orig()
        stopper = asyncio.create_task(stop_after_first())
        await vm.start_download("whisper", "global")
        snap = await finish(vm, "whisper")
        await stopper
        assert snap["state"] == "failed" and snap["error"] == "download"
        assert 0 < snap["progress"] < 100
        assert (tmp_path / "voice" / "whisper" / "enc.onnx.part").exists()

    async def test_starting_twice_is_one_download(self, tmp_path, servers):
        a, _ = servers
        serve(a, SENSE, [DEC, TOK])
        vm = make(tmp_path, servers)
        await vm.start_download("sensevoice", "global")
        await vm.start_download("sensevoice", "global")
        await finish(vm, "sensevoice")
        assert len(a.requests) == 2

    async def test_unknown_model_is_refused(self, tmp_path, servers):
        vm = make(tmp_path, servers)
        with pytest.raises(KeyError):
            await vm.start_download("nope", "global")


class TestCancelAndDelete:
    async def test_cancel_stops_and_removes_the_partial_files(self, tmp_path, servers):
        a, _ = servers
        serve(a, WHISPER, [ENC, DEC, TOK])
        gate = asyncio.Event()
        vm = make(tmp_path, servers)
        real = vm._on_progress

        def slow(model_id, done):
            real(model_id, done)
            if done > 0:
                gate.set()
        vm._on_progress = slow
        await vm.start_download("whisper", "global")
        await asyncio.wait_for(gate.wait(), 5)
        snap = await vm.cancel_download("whisper")
        assert snap["state"] == "absent" and snap["progress"] == 0
        d = tmp_path / "voice" / "whisper"
        assert not d.exists() or not any(d.iterdir())
        assert vm.snapshot()["active"] is None

    async def test_delete_removes_the_files_and_hands_over_the_choice(self, tmp_path, servers):
        a, _ = servers
        serve(a, WHISPER, [ENC, DEC, TOK])
        serve(a, SENSE, [DEC, TOK])
        released = []
        vm = make(tmp_path, servers, on_release=released.append)
        await vm.start_download("whisper", "global")
        await finish(vm, "whisper")
        await vm.start_download("sensevoice", "global")
        await finish(vm, "sensevoice")
        await vm.delete("whisper")
        assert not (tmp_path / "voice" / "whisper").exists()
        assert vm.snapshot_model("whisper")["state"] == "absent"
        assert vm.snapshot()["active"] == "sensevoice"
        assert released == ["whisper"]  # a loaded recognizer is dropped before its files go
        await vm.delete("sensevoice")
        assert vm.snapshot()["active"] is None

    async def test_delete_only_touches_its_own_folder(self, tmp_path, servers):
        a, _ = servers
        serve(a, SENSE, [DEC, TOK])
        vm = make(tmp_path, servers)
        await vm.start_download("sensevoice", "global")
        await finish(vm, "sensevoice")
        other = tmp_path / "voice" / "keep.txt"
        other.write_text("x", encoding="utf-8")
        await vm.delete("sensevoice")
        assert other.exists()


class TestActive:
    async def test_switching_needs_a_downloaded_model(self, tmp_path, servers):
        a, _ = servers
        serve(a, WHISPER, [ENC, DEC, TOK])
        serve(a, SENSE, [DEC, TOK])
        vm = make(tmp_path, servers)
        with pytest.raises(ValueError):
            vm.set_active("sensevoice")
        await vm.start_download("whisper", "global")
        await finish(vm, "whisper")
        await vm.start_download("sensevoice", "global")
        await finish(vm, "sensevoice")
        vm.set_active("sensevoice")
        assert vm.snapshot()["active"] == "sensevoice"
        # Per machine, so a new process reads the same choice.
        again = make(tmp_path, servers)
        assert again.snapshot()["active"] == "sensevoice"
        assert again.active_model().id == "sensevoice"

    def test_a_choice_whose_files_are_gone_reads_as_none(self, tmp_path, servers):
        root = tmp_path / "voice"
        root.mkdir()
        (root / "state.json").write_text(json.dumps({"active": "whisper"}), encoding="utf-8")
        vm = make(tmp_path, servers)
        assert vm.snapshot()["active"] is None
        assert vm.active_model() is None

    def test_an_unreadable_state_file_is_ignored(self, tmp_path, servers):
        root = tmp_path / "voice"
        root.mkdir()
        (root / "state.json").write_text("{nope", encoding="utf-8")
        assert make(tmp_path, servers).snapshot()["active"] is None
