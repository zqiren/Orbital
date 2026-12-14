# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The dictation models on this machine: which one is chosen, downloads,
cancel and delete.

On disk, all new and only under ``<data dir>/voice/`` (an older Orbital never
reads it; deleting the folder is a clean uninstall of the feature):

    voice/state.json             {"active": "whisper"}; written on a choice only
    voice/<model id>/<file>      a verified file
    voice/<model id>/<file>.part (+ .part.json) an unfinished one, resumed

Each file goes through ``updater.download_file`` (the in-app upgrade's
downloader): HTTP Range resume, size check, sha256 check before the file is
renamed into place, a wrong hash deletes it. Sources are tried in the UI
region's order. A failure that still moved bytes (a dropped connection) is
retried on the same source, resuming; a source that gives nothing (refused,
blocked, 404, a bad hash) hands over to the next one. A model is ready when
every file is in place at its pinned size; nothing is read from a ``.part``.

The first model that finishes becomes the chosen one when none is; a second
download never takes the choice over (Settings switches).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Callable

from agent_os.updater import UpdateError, download_file
from agent_os.voice.manifest import MODELS, SOURCES, VoiceModel, file_url, source_order

logger = logging.getLogger(__name__)

STATE_FILE = "state.json"
ABSENT, DOWNLOADING, VERIFYING, READY, FAILED = "absent", "downloading", "verifying", "ready", "failed"
_IN_FLIGHT = (DOWNLOADING, VERIFYING)
#: Attempts on one source while each one still moves bytes.
_MAX_PROGRESSING_ATTEMPTS = 20


def _default_client_factory():
    import httpx

    # identity: the pinned sizes are the bytes on the wire (no gzip of the
    # small tokens files). trust_env: a user's system proxy is honoured.
    return httpx.AsyncClient(
        timeout=httpx.Timeout(30.0, connect=15.0), follow_redirects=True,
        headers={"User-Agent": "Orbital-Voice", "Accept-Encoding": "identity"})


class VoiceModels:
    def __init__(self, root: Path, *, models: tuple[VoiceModel, ...] = MODELS,
                 sources: dict[str, str] | None = None,
                 client_factory: Callable[[], Any] | None = None,
                 retry_delay: float = 2.0,
                 on_release: Callable[[str], None] | None = None) -> None:
        self._root = Path(root)
        self._models = {m.id: m for m in models}
        self._order = [m.id for m in models]
        self._sources = sources or SOURCES
        self._client_factory = client_factory or _default_client_factory
        self._retry_delay = retry_delay
        self._on_release = on_release or (lambda _mid: None)
        self._tasks: dict[str, asyncio.Task] = {}
        self._live: dict[str, dict] = {}
        self._active: str | None = self._read_active()

    # -- disk -------------------------------------------------------------

    def model(self, model_id: str) -> VoiceModel:
        return self._models[model_id]

    def dir_of(self, model_id: str) -> Path:
        return self._root / self._models[model_id].id

    def is_ready(self, model_id: str) -> bool:
        d = self.dir_of(model_id)
        try:
            return all((d / f.name).stat().st_size == f.size for f in self._models[model_id].files)
        except OSError:
            return False

    def _bytes_on_disk(self, model_id: str) -> int:
        d = self.dir_of(model_id)
        total = 0
        for f in self._models[model_id].files:
            for p in (d / f.name, d / (f.name + ".part")):
                try:
                    total += min(p.stat().st_size, f.size)
                    break
                except OSError:
                    continue
        return total

    def _read_active(self) -> str | None:
        try:
            data = json.loads((self._root / STATE_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        active = data.get("active") if isinstance(data, dict) else None
        return active if active in self._models else None

    def _write_active(self) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        path = self._root / STATE_FILE
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps({"active": self._active}), encoding="utf-8")
        os.replace(tmp, path)

    # -- reporting --------------------------------------------------------

    def _pct(self, model_id: str, done: int) -> int:
        size = self._models[model_id].size
        return min(100, int(done * 100 / size)) if size else 0

    def snapshot_model(self, model_id: str) -> dict:
        m = self._models[model_id]
        live = self._live.get(model_id)
        if live is not None:
            return {"id": m.id, "size": m.size, "state": live["state"],
                    "progress": self._pct(model_id, live["done"]), "error": live.get("error")}
        if self.is_ready(model_id):
            return {"id": m.id, "size": m.size, "state": READY, "progress": 100, "error": None}
        return {"id": m.id, "size": m.size, "state": ABSENT,
                "progress": self._pct(model_id, self._bytes_on_disk(model_id)), "error": None}

    def active_id(self) -> str | None:
        return self._active if self._active and self.is_ready(self._active) else None

    def active_model(self) -> VoiceModel | None:
        mid = self.active_id()
        return self._models[mid] if mid else None

    def snapshot(self) -> dict:
        return {"active": self.active_id(),
                "models": [self.snapshot_model(mid) for mid in self._order]}

    # -- choice -----------------------------------------------------------

    def set_active(self, model_id: str) -> dict:
        if model_id not in self._models:
            raise KeyError(model_id)
        if not self.is_ready(model_id):
            raise ValueError(model_id)
        if self._active != model_id:
            self._active = model_id
            self._write_active()
        return self.snapshot()

    # -- download ---------------------------------------------------------

    async def start_download(self, model_id: str, region: str | None) -> dict:
        model = self._models[model_id]  # KeyError: unknown id
        task = self._tasks.get(model_id)
        if task is not None and not task.done():
            return self.snapshot_model(model_id)
        if self.is_ready(model_id):
            self._adopt_if_none(model_id)
            return self.snapshot_model(model_id)
        self._live[model_id] = {"state": DOWNLOADING, "done": self._bytes_on_disk(model_id), "error": None}
        self._tasks[model_id] = asyncio.create_task(self._run(model, region), name=f"voice-{model_id}")
        await asyncio.sleep(0)
        return self.snapshot_model(model_id)

    def _on_progress(self, model_id: str, done: int) -> None:
        live = self._live.get(model_id)
        if live is not None:
            live["done"] = done

    async def _run(self, model: VoiceModel, region: str | None) -> None:
        mid = model.id
        try:
            base = 0
            d = self.dir_of(mid)
            for f in model.files:
                await self._fetch(model, f, d / f.name, region, base)
                base += f.size
                self._on_progress(mid, base)
            self._live.pop(mid, None)
            self._adopt_if_none(mid)
            logger.info("voice model %s downloaded", mid)
        except UpdateError as exc:
            logger.warning("voice model %s download failed: %s", mid, exc)
            self._live[mid] = {"state": FAILED, "done": self._bytes_on_disk(mid), "error": exc.code}
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("voice model %s download failed", mid)
            self._live[mid] = {"state": FAILED, "done": self._bytes_on_disk(mid), "error": "download"}

    async def _fetch(self, model: VoiceModel, f, final: Path, region: str | None, base: int) -> None:
        errors: list[UpdateError] = []
        mid = model.id
        for source in source_order(region):
            url = file_url(self._sources[source], model, f)
            for _attempt in range(_MAX_PROGRESSING_ATTEMPTS):
                before = self._file_bytes(final, f.size)
                if before < f.size:
                    logger.info("voice %s: %s from %s at byte %d of %d", mid, f.name, source,
                                before, f.size)
                try:
                    await download_file(url, f.sha256, f.size, final,
                                        on_progress=lambda r, _t: self._on_progress(mid, base + r),
                                        client_factory=self._client_factory)
                    return
                except UpdateError as exc:
                    errors.append(exc)
                    logger.info("voice %s: %s from %s failed: %s", mid, f.name, source, exc)
                    if exc.code == "space":
                        raise
                    moved = self._file_bytes(final, f.size) > before
                    if exc.code != "download" or not moved:
                        break  # this source gives nothing (or a bad file): next one
                    logger.info("voice %s: %s dropped at %d bytes, resuming", mid, f.name,
                                self._file_bytes(final, f.size))
                    await asyncio.sleep(self._retry_delay)
        for code in ("space", "hash", "download"):
            for exc in errors:
                if exc.code == code:
                    raise exc
        raise errors[-1] if errors else UpdateError("download")

    @staticmethod
    def _file_bytes(final: Path, size: int) -> int:
        for p in (final, final.with_name(final.name + ".part")):
            try:
                return min(p.stat().st_size, size)
            except OSError:
                continue
        return 0

    def _adopt_if_none(self, model_id: str) -> None:
        if self.active_id() is None:
            self._active = model_id
            self._write_active()

    async def _stop(self, model_id: str) -> None:
        task = self._tasks.pop(model_id, None)
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._live.pop(model_id, None)

    async def _remove_dir(self, model_id: str) -> None:
        d = self.dir_of(model_id)
        # Only the model's own folder, which only this module writes.
        if d.parent != self._root or not d.exists():
            return
        await asyncio.to_thread(shutil.rmtree, d)

    async def cancel_download(self, model_id: str) -> dict:
        self._models[model_id]
        await self._stop(model_id)
        if not self.is_ready(model_id):
            await self._remove_dir(model_id)
        return self.snapshot_model(model_id)

    async def delete(self, model_id: str) -> dict:
        self._models[model_id]
        await self._stop(model_id)
        self._on_release(model_id)
        await self._remove_dir(model_id)
        if self._active == model_id:
            others = [mid for mid in self._order if mid != model_id and self.is_ready(mid)]
            self._active = others[0] if others else None
            self._write_active()
        return self.snapshot()

    async def shutdown(self) -> None:
        for mid in list(self._tasks):
            task = self._tasks.pop(mid)
            if not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
