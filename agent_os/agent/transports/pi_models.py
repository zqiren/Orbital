# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pi's own model list, for its Settings and pin-menu dropdowns.

Pi answers the RPC command ``get_available_models`` with every model it has
credentials for ("all configured models": ``data.models[]`` with ``id``,
``name``, ``provider``, ...). Which providers that is depends on the spawn
environment, so the probe is started exactly as a dispatch starts pi: same
binary, argv and env from ``SetupEngine.get_adapter_config`` (the ONE card
key Orbital hands pi for the configured model's provider, plus pi's own
``auth.json`` / env), in a scratch directory, with no session saved, no
startup network, no MCP. Nothing is prompted, so nothing is billed.

What will actually run. Orbital hands pi the card key for the configured
model's provider only, so a model of another provider pi lists merely because
it reads the same env var (OpenCode Zen beside an OpenCode Go key) would run
without its key once picked. When Orbital injected a key, a second probe
without it says which providers pi can serve on its own; the list is those
plus the configured provider. Values are ``provider/id`` (what ``--model``
takes), labels pi's display names.

Cached like the codex list: ten minutes for an answer, one minute for a
failure or an empty answer, keyed by binary and spawn fingerprint, so a new
card, key or model asks again. Any failure returns None and the dropdown
stays free text.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
import time

from agent_os.agent.transports.jsonl_stream import read_jsonl_line
from agent_os.agent.transports.process_kill import kill_spawned_tree
from agent_os.utils.subprocess_flags import win_no_window_flags

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 10.0
_SUCCESS_TTL = 600.0
_FAILURE_TTL = 60.0
_REQUEST_ID = "orbital-models"
# Listing reads pi's local catalogue: no session file, no startup network
# (catalogue refresh), no MCP servers. Extensions still load — one can
# register a provider, and a dispatch would have it.
_PROBE_FLAGS = ("--no-session", "--offline", "--no-mcp")

# key -> (expires_at per time.monotonic(), choices or None)
_cache: dict[tuple, tuple[float, list[dict] | None]] = {}
_cache_lock = asyncio.Lock()


def clear_pi_models_cache() -> None:
    _cache.clear()


def pi_choices(models: list) -> list[dict]:
    """``[{"value": "provider/id", "label": name}]`` from pi's Model
    objects, in pi's order. A name two providers share gets the provider
    after it, so two rows never read the same."""
    rows = []
    for m in models or []:
        if not isinstance(m, dict):
            continue
        provider, model_id = m.get("provider"), m.get("id")
        if not (isinstance(provider, str) and provider
                and isinstance(model_id, str) and model_id):
            continue
        name = m.get("name") if isinstance(m.get("name"), str) and m.get("name") else model_id
        rows.append((provider, f"{provider}/{model_id}", name))
    counts: dict[str, int] = {}
    for _p, _v, name in rows:
        counts[name] = counts.get(name, 0) + 1
    seen: set[str] = set()
    out = []
    for provider, value, name in rows:
        if value in seen:
            continue
        seen.add(value)
        out.append({"value": value,
                    "label": f"{name} · {provider}" if counts[name] > 1 else name})
    return out


async def fetch_pi_models(argv: list[str], env: dict | None, *,
                          timeout: float = _DEFAULT_TIMEOUT) -> list[dict] | None:
    """Spawn ``argv`` (pi in RPC mode) and return the raw ``models`` list of
    ``get_available_models``, or None on ANY failure. Never raises; the
    process is gone before this returns."""
    proc = None
    scratch = tempfile.mkdtemp(prefix="orbital-pi-models-")
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv, *_PROBE_FLAGS,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            cwd=scratch, env=env,
            limit=1024 * 1024,
            creationflags=win_no_window_flags(),
        )
        proc.stdin.write((json.dumps(
            {"id": _REQUEST_ID, "type": "get_available_models"}) + "\n").encode("utf-8"))
        await proc.stdin.drain()
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("no answer to get_available_models")
            line = await asyncio.wait_for(read_jsonl_line(proc.stdout), remaining)
            if not line:
                raise RuntimeError("pi closed the stream before answering")
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict) or record.get("id") != _REQUEST_ID:
                continue
            data = record.get("data") if isinstance(record.get("data"), dict) else {}
            models = data.get("models")
            if not record.get("success") or not isinstance(models, list):
                raise RuntimeError(f"get_available_models refused: {record.get('error')}")
            return models
    except Exception as exc:  # noqa: BLE001 — display data, never raise
        logger.info("pi model list unavailable (%s: %s); the model stays free text",
                    type(exc).__name__, exc)
        return None
    finally:
        await kill_spawned_tree(proc, label="pi model probe")
        shutil.rmtree(scratch, ignore_errors=True)


def probe_inputs(engine, slug: str = "pi") -> dict | None:
    """What a dispatch of ``slug`` would run with, for the probe: ``argv``,
    the merged ``env``, the same env without the card key Orbital injects
    (``own_env``, None when it injects none), the configured model's
    provider, and a cache ``key``. None when no spawn can be built. Blocking
    (keychain reads): call it off the event loop."""
    try:
        config = engine.get_adapter_config(slug=slug, project_workspace="")
    except ValueError:
        return None
    registry = getattr(engine, "_registry", None)
    manifest = registry.get(slug) if registry is not None else None
    injected_vars = {
        entry.get("env_var")
        for cred in (manifest.setup.credentials if manifest is not None else [])
        if cred.type == "model_provider"
        for entry in cred.provider_keys if entry.get("env_var")
    }
    env = dict(config.get("env") or {})
    injected = sorted(v for v in injected_vars if env.get(v))
    base = dict(os.environ)
    base.pop("CLAUDECODE", None)
    merged = {**base, **env}
    own_env = None
    if injected:
        own_env = {**base, **{k: v for k, v in env.items() if k not in injected}}
        for var in injected:
            if var in os.environ:
                own_env[var] = os.environ[var]
            else:
                own_env.pop(var, None)
    from agent_os.daemon_v2.sub_agent_config_store import resolve_params
    model = resolve_params(slug, getattr(engine, "sub_agent_config_store", None)).get("model") or ""
    fingerprint = None
    fingerprint_of = getattr(engine, "fingerprint_config", None)
    if callable(fingerprint_of):
        fingerprint = fingerprint_of(slug, config)
    return {
        "argv": [config["command"], *(config.get("args") or [])],
        "env": merged,
        "own_env": own_env,
        "provider": model.split("/", 1)[0] if "/" in model else None,
        "key": (config["command"], fingerprint),
    }


async def live_pi_choices(inputs: dict, *, timeout: float = _DEFAULT_TIMEOUT) -> list[dict] | None:
    """The models a dispatch can run (see the module doc), or None."""
    models = await fetch_pi_models(inputs["argv"], inputs["env"], timeout=timeout)
    if not models:
        return None
    if inputs.get("own_env") is not None:
        own = await fetch_pi_models(inputs["argv"], inputs["own_env"], timeout=timeout)
        keep = {m.get("provider") for m in own or [] if isinstance(m, dict)}
        if inputs.get("provider"):
            keep.add(inputs["provider"])
        models = [m for m in models if isinstance(m, dict) and m.get("provider") in keep]
    return pi_choices(models) or None


async def get_pi_models_cached(inputs: dict, *, ttl: float = _SUCCESS_TTL,
                               failure_ttl: float = _FAILURE_TTL,
                               timeout: float = _DEFAULT_TIMEOUT) -> list[dict] | None:
    """TTL-cached :func:`live_pi_choices`, keyed by binary and spawn
    fingerprint. The lock keeps concurrent reads from spawning pi twice."""
    key = inputs["key"]
    async with _cache_lock:
        entry = _cache.get(key)
        if entry is not None and time.monotonic() < entry[0]:
            return entry[1]
        choices = await live_pi_choices(inputs, timeout=timeout)
        _cache[key] = (time.monotonic() + (ttl if choices else failure_ttl), choices)
        return choices
