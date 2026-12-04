# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Batch 1122: workers' model pickers list what the worker itself offers.

Pi, Cursor, Kimi Code and MiniMax Code showed only "Default" and a free-text
model field. Pi is asked over its own RPC (``get_available_models``, no
session) in the environment a dispatch gets. The other ACP agents are never
started just to be asked: the ``model`` option a REAL session advertised is
remembered per agent and binary, across restarts, and served from there.
Nothing known keeps the free-text field, and a saved value the list does not
offer stays visible.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent_os.agents.manifest import ManifestLoader
from agent_os.agents.registry import AgentRegistry
from agent_os.agents.setup_engine import SetupEngine
from agent_os.api.routes import settings as routes
from agent_os.daemon_v2.sub_agent_config_store import SubAgentConfigStore

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MANIFESTS = os.path.join(_REPO, "agent_os", "agents", "manifests")


def _manifest(slug):
    return ManifestLoader.load(os.path.join(_MANIFESTS, f"{slug}.yaml"))


# ---------------------------------------------------------------------------
# Pi: get_available_models -> provider/id values, pi's names as labels
# ---------------------------------------------------------------------------

PI_MODELS = [
    {"id": "glm-5.3", "name": "GLM-5.3", "provider": "opencode-go"},
    {"id": "deepseek-v4.1-flash", "name": "DeepSeek V4.1 Flash", "provider": "opencode-go"},
    {"id": "claude-fable-5", "name": "Claude Fable 5", "provider": "opencode"},
    {"id": "anthropic/claude-fable-5", "name": "Anthropic: Claude Fable 5",
     "provider": "openrouter"},
]


def test_pi_models_map_to_provider_slash_id_with_pis_names():
    from agent_os.agent.transports.pi_models import pi_choices
    assert pi_choices(PI_MODELS) == [
        {"value": "opencode-go/glm-5.3", "label": "GLM-5.3"},
        {"value": "opencode-go/deepseek-v4.1-flash", "label": "DeepSeek V4.1 Flash"},
        {"value": "opencode/claude-fable-5", "label": "Claude Fable 5"},
        # An id with a slash keeps it: pi's --model splits at the first one.
        {"value": "openrouter/anthropic/claude-fable-5", "label": "Anthropic: Claude Fable 5"},
    ]


def test_a_name_two_providers_share_reads_differently():
    from agent_os.agent.transports.pi_models import pi_choices
    rows = pi_choices([{"id": "glm-5.3", "name": "GLM-5.3", "provider": "opencode"},
                       {"id": "glm-5.3", "name": "GLM-5.3", "provider": "opencode-go"},
                       {"id": "x"}, "junk", {"provider": "p", "id": "nameless"}])
    assert [r["label"] for r in rows] == ["GLM-5.3 · opencode", "GLM-5.3 · opencode-go",
                                         "nameless"]


FAKE_PI = textwrap.dedent("""
    import json, os, sys
    log = os.environ["FAKE_PI_LOG"]
    mode = os.environ.get("FAKE_PI_MODE", "ok")
    if mode == "exit":
        sys.exit(1)
    for line in sys.stdin:
        cmd = json.loads(line)
        with open(log, "a") as fh:
            fh.write(json.dumps({"cmd": cmd, "argv": sys.argv[1:], "cwd": os.getcwd()}) + "\\n")
        if mode == "silent":
            continue
        print("a banner line, not JSON", flush=True)
        print(json.dumps({"type": "extension_ui_request", "id": "x"}), flush=True)
        if mode == "refuse":
            print(json.dumps({"id": cmd.get("id"), "type": "response", "success": False,
                              "error": "Unknown command"}), flush=True)
            continue
        models = []
        if os.environ.get("OPENCODE_API_KEY"):
            models += [{"id": "glm-5.3", "name": "GLM-5.3", "provider": "opencode-go"},
                       {"id": "claude-fable-5", "name": "Claude Fable 5", "provider": "opencode"}]
        if os.environ.get("OPENAI_API_KEY"):
            models += [{"id": "gpt-6", "name": "GPT-6", "provider": "openai"}]
        print(json.dumps({"id": cmd.get("id"), "type": "response", "success": True,
                          "command": "get_available_models",
                          "data": {"models": models}}), flush=True)
""")


@pytest.fixture
def fake_pi(tmp_path, monkeypatch):
    script = tmp_path / "fake_pi.py"
    script.write_text(FAKE_PI)
    log = tmp_path / "pi-log.jsonl"
    monkeypatch.setenv("FAKE_PI_LOG", str(log))
    for var in ("OPENCODE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    def calls():
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text().splitlines()]
    return SimpleNamespace(argv=[sys.executable, str(script), "--mode", "rpc"], calls=calls)


def _env(**extra):
    env = dict(os.environ)
    env.update(extra)
    return env


def test_the_probe_asks_only_for_the_model_list_and_cleans_up(fake_pi):
    from agent_os.agent.transports.pi_models import fetch_pi_models
    models = asyncio.run(fetch_pi_models(fake_pi.argv, _env(OPENCODE_API_KEY="k")))
    assert [m["provider"] for m in models] == ["opencode-go", "opencode"]
    [call] = fake_pi.calls()
    assert call["cmd"] == {"id": "orbital-models", "type": "get_available_models"}
    # No session file, no startup network, no MCP servers; a scratch cwd
    # that is gone afterwards.
    assert {"--no-session", "--offline", "--no-mcp"} <= set(call["argv"])
    assert not os.path.exists(call["cwd"])


@pytest.mark.parametrize("mode", ["exit", "refuse"])
def test_a_failed_probe_is_none(fake_pi, monkeypatch, mode):
    from agent_os.agent.transports.pi_models import fetch_pi_models
    monkeypatch.setenv("FAKE_PI_MODE", mode)
    assert asyncio.run(fetch_pi_models(fake_pi.argv, _env())) is None


def test_a_silent_pi_times_out_and_is_killed(fake_pi, monkeypatch):
    from agent_os.agent.transports import pi_models
    monkeypatch.setenv("FAKE_PI_MODE", "silent")
    spawned = []
    real = asyncio.create_subprocess_exec

    async def spy(*a, **kw):
        proc = await real(*a, **kw)
        spawned.append(proc)
        return proc

    with patch.object(pi_models.asyncio, "create_subprocess_exec", spy):
        assert asyncio.run(pi_models.fetch_pi_models(fake_pi.argv, _env(), timeout=0.5)) is None
    assert spawned and spawned[0].returncode is not None


def _inputs(fake_pi, *, env, own_env=None, provider=None, key="k"):
    return {"argv": fake_pi.argv, "env": env, "own_env": own_env,
            "provider": provider, "key": (key, None)}


def test_without_an_orbital_key_the_list_is_pis_own(fake_pi):
    from agent_os.agent.transports.pi_models import live_pi_choices
    choices = asyncio.run(live_pi_choices(_inputs(fake_pi, env=_env(OPENAI_API_KEY="own"))))
    assert choices == [{"value": "openai/gpt-6", "label": "GPT-6"}]
    assert len(fake_pi.calls()) == 1


def test_an_orbital_key_lists_only_its_provider_beside_pis_own(fake_pi):
    """The OpenCode Go card key also makes pi list OpenCode Zen (same env
    var), but a Zen pick would run without a key: Orbital hands the card key
    for the configured model's provider only."""
    from agent_os.agent.transports.pi_models import live_pi_choices
    choices = asyncio.run(live_pi_choices(_inputs(
        fake_pi, env=_env(OPENCODE_API_KEY="card", OPENAI_API_KEY="own"),
        own_env=_env(OPENAI_API_KEY="own"), provider="opencode-go")))
    assert [c["value"] for c in choices] == ["opencode-go/glm-5.3", "openai/gpt-6"]
    assert len(fake_pi.calls()) == 2


def test_no_models_is_none(fake_pi):
    from agent_os.agent.transports.pi_models import live_pi_choices
    assert asyncio.run(live_pi_choices(_inputs(fake_pi, env=_env()))) is None


def test_answers_are_cached_failures_briefly(monkeypatch):
    from agent_os.agent.transports import pi_models
    pi_models.clear_pi_models_cache()
    answers = [None, [{"value": "p/m", "label": "M"}], None]
    calls = []

    async def fake(inputs, *, timeout):
        calls.append(1)
        return answers[len(calls) - 1]

    monkeypatch.setattr(pi_models, "live_pi_choices", fake)
    clock = [1000.0]
    monkeypatch.setattr(pi_models.time, "monotonic", lambda: clock[0])
    inputs = {"key": ("pi", "fp")}

    async def scenario():
        assert await pi_models.get_pi_models_cached(inputs) is None
        assert await pi_models.get_pi_models_cached(inputs) is None   # failure cached
        clock[0] += pi_models._FAILURE_TTL + 1
        assert await pi_models.get_pi_models_cached(inputs) == [{"value": "p/m", "label": "M"}]
        clock[0] += pi_models._FAILURE_TTL + 1                       # an answer lasts longer
        assert await pi_models.get_pi_models_cached(inputs) == [{"value": "p/m", "label": "M"}]
        # Another binary or spawn configuration asks again.
        assert await pi_models.get_pi_models_cached({"key": ("pi", "other")}) is None
    asyncio.run(scenario())
    assert len(calls) == 3
    pi_models.clear_pi_models_cache()


class _Cards:
    def __init__(self, keys):
        self._keys = keys

    def key_for_provider(self, provider, region=None):
        return self._keys.get(provider, "")


def test_probe_inputs_are_the_dispatch_spawn(tmp_path, monkeypatch):
    from agent_os.agent.transports.pi_models import probe_inputs
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "own")
    registry = AgentRegistry()
    registry.register(_manifest("pi"))
    store = SubAgentConfigStore(str(tmp_path / "cfg.json"))
    engine = SetupEngine(registry, sub_agent_config_store=store,
                         data_dir=str(tmp_path / "data"),
                         card_store=_Cards({"opencode-go": "card-key"}))
    engine.resolve_binary = lambda manifest: "/bin/pi"

    plain = probe_inputs(engine)
    assert plain["argv"] == ["/bin/pi", "--mode", "rpc", "--no-approve"]
    assert plain["own_env"] is None and plain["provider"] is None
    assert "OPENCODE_API_KEY" not in plain["env"]

    store.set("pi", {"model": "opencode-go/glm-5.3"})
    keyed = probe_inputs(engine)
    assert keyed["argv"][-2:] == ["--model", "opencode-go/glm-5.3"]
    assert keyed["env"]["OPENCODE_API_KEY"] == "card-key"
    assert "OPENCODE_API_KEY" not in keyed["own_env"]
    assert keyed["own_env"]["OPENAI_API_KEY"] == "own"
    assert keyed["provider"] == "opencode-go"
    assert keyed["key"] != plain["key"]
    assert "card-key" not in repr(keyed["key"])          # only a digest is kept


# ---------------------------------------------------------------------------
# Settings: Pi's list in the schema the pin menu and Settings read
# ---------------------------------------------------------------------------

def _pi_entry(store):
    return {"slug": "pi", "installed": True, "binary_path": "/bin/pi",
            "config": store.get("pi"), "param_schema": store.schema_for("pi")}


def _patch_pi(monkeypatch, answer):
    seen = []

    async def fake(binary=None):
        seen.append(binary)
        return answer
    monkeypatch.setattr(routes, "_pi_live_models", fake)
    return seen


def test_pis_list_fills_the_model_schema(monkeypatch, tmp_path):
    store = SubAgentConfigStore(str(tmp_path / "cfg.json"))
    _patch_pi(monkeypatch, [{"value": "opencode-go/glm-5.3", "label": "GLM-5.3"}])
    [out] = asyncio.run(routes._augment_pi_live_models([_pi_entry(store)]))
    model = out["param_schema"]["model"]
    assert model["allowed"] == ["opencode-go/glm-5.3"]
    assert model["labels"] == {"opencode-go/glm-5.3": "GLM-5.3"}
    # Thinking is untouched.
    assert out["param_schema"]["effort"]["allowed"][0] == "off"


def test_a_saved_pi_model_the_list_lacks_stays_listed(monkeypatch, tmp_path):
    store = SubAgentConfigStore(str(tmp_path / "cfg.json"))
    store.set("pi", {"model": "openrouter/typed-by-hand"})
    _patch_pi(monkeypatch, [{"value": "opencode-go/glm-5.3", "label": "GLM-5.3"}])
    [out] = asyncio.run(routes._augment_pi_live_models([_pi_entry(store)]))
    model = out["param_schema"]["model"]
    assert model["allowed"] == ["opencode-go/glm-5.3", "openrouter/typed-by-hand"]
    assert model["labels"]["openrouter/typed-by-hand"] == "openrouter/typed-by-hand"


@pytest.mark.parametrize("answer", [None, []])
def test_no_pi_list_keeps_free_text(monkeypatch, tmp_path, answer):
    store = SubAgentConfigStore(str(tmp_path / "cfg.json"))
    _patch_pi(monkeypatch, answer)
    [out] = asyncio.run(routes._augment_pi_live_models([_pi_entry(store)]))
    assert out["param_schema"]["model"]["allowed"] is None


def test_pi_not_installed_is_not_probed(monkeypatch, tmp_path):
    store = SubAgentConfigStore(str(tmp_path / "cfg.json"))
    seen = _patch_pi(monkeypatch, [{"value": "p/m", "label": "M"}])
    entry = dict(_pi_entry(store), installed=False)
    [out] = asyncio.run(routes._augment_pi_live_models([entry]))
    assert seen == [] and out["param_schema"]["model"]["allowed"] is None


def test_a_typed_pi_model_still_saves(monkeypatch, tmp_path):
    store = SubAgentConfigStore(str(tmp_path / "cfg.json"))
    monkeypatch.setattr(routes, "_sub_agent_config_store", store)
    monkeypatch.setattr(routes, "_setup_engine", None)
    _patch_pi(monkeypatch, [{"value": "opencode-go/glm-5.3", "label": "GLM-5.3"}])
    out = asyncio.run(routes.put_sub_agent_config(
        "pi", routes.SubAgentConfigRequest(model="openrouter/typed-by-hand")))
    assert out["config"]["model"] == "openrouter/typed-by-hand"


def test_the_settings_read_carries_pis_list_late(monkeypatch, tmp_path):
    """Cold: the read answers at once, the list arrives with
    ``sub_agents.updated`` and is in the next read."""
    store = SubAgentConfigStore(str(tmp_path / "cfg.json"))
    entries = [_pi_entry(store)]

    async def slow(binary=None):
        await asyncio.sleep(0.4)
        return [{"value": "opencode-go/glm-5.3", "label": "GLM-5.3"}]

    async def none(*a, **kw):
        return None

    class _Ws:
        def __init__(self):
            self.sent = []

        def broadcast_global(self, payload):
            self.sent.append(payload)

    ws = _Ws()
    monkeypatch.setattr(routes, "_ws_manager", ws)
    monkeypatch.setattr(routes, "_pi_live_models", slow)
    for seam in ("_codex_live_models", "_claude_live_models", "_acp_live_options"):
        monkeypatch.setattr(routes, seam, none)
    routes._late_model_digests.clear()
    routes._last_live_schemas.clear()

    async def scenario():
        first = await routes._augment_live_models([dict(e) for e in entries])
        assert first[0]["param_schema"]["model"]["allowed"] is None
        await asyncio.sleep(0.6)
        assert {"type": "sub_agents.updated", "reason": "models"} in ws.sent
        # The next read misses the budget again but serves the last list.
        again = await routes._augment_live_models([dict(e) for e in entries], wait=0.0)
        assert again[0]["param_schema"]["model"]["allowed"] == ["opencode-go/glm-5.3"]
    asyncio.run(scenario())
    routes._last_live_schemas.clear()
    routes._late_model_digests.clear()


def test_while_pi_reprobes_a_newly_saved_value_is_listed_under_its_own_name():
    routes._last_live_schemas.clear()
    remembered = {"model": {"allowed": ["opencode-go/glm-5.3"],
                            "labels": {"opencode-go/glm-5.3": "GLM-5.3"}}}
    routes._last_live_schemas["pi"] = {("pi", "/bin/pi"): remembered}
    entry = {"slug": "pi", "binary_path": "/bin/pi",
             "config": {"model": "openrouter/typed"}, "param_schema": {}}
    routes._serve_last_live("pi", [entry])
    model = entry["param_schema"]["model"]
    assert model["allowed"] == ["opencode-go/glm-5.3", "openrouter/typed"]
    assert model["labels"]["openrouter/typed"] == "openrouter/typed"
    routes._last_live_schemas.clear()


# ---------------------------------------------------------------------------
# ACP (Cursor, Kimi Code, MiniMax Code, …): the list a REAL session advertised.
# Never a process or a session just to read it; dsh keeps its own probe.
# ---------------------------------------------------------------------------

KIMI_OPTIONS = [
    {"id": "model", "category": "model", "currentValue": "kimi-code/kimi-for-coding",
     "options": [{"value": "kimi-code/kimi-for-coding", "name": "K2.8 Preview"},
                 {"value": "kimi-code/k3", "name": "K3"}]},
    {"id": "thinking", "category": "thought_level", "options": [{"value": "max", "name": "Max"}]},
]
KIMI_LIST = {"models": [{"value": "kimi-code/kimi-for-coding", "label": "K2.8 Preview"},
                        {"value": "kimi-code/k3", "label": "K3"}],
             "efforts": []}


def _select(option_id, current, values):
    from acp.schema import SessionConfigOptionSelect, SessionConfigSelectOption
    return SessionConfigOptionSelect(
        type="select", id=option_id, name=option_id, current_value=current,
        options=[SessionConfigSelectOption(value=v, name=n) for v, n in values])


def _kimi_select(values=(("kimi-code/kimi-for-coding", "K2.8 Preview"),
                         ("kimi-code/k3", "K3"))):
    return _select("model", values[0][0], list(values))


@pytest.fixture
def memory(tmp_path, monkeypatch):
    """The daemon-wide model-list memory, file under ``tmp_path``; binaries
    ``/bin/kimi`` -> kimi-code and ``/bin/agent`` -> cursor."""
    from agent_os.agents import acp_model_lists
    path = str(tmp_path / "data" / acp_model_lists.FILE_NAME)
    slugs = {"/bin/kimi": "kimi-code", "/bin/agent": "cursor"}
    store = acp_model_lists.ACPModelListStore(path, resolve_slug=slugs.get)
    monkeypatch.setattr(acp_model_lists, "_store", store)
    return SimpleNamespace(path=path, store=store, slugs=slugs, mod=acp_model_lists)


def _opened_transport(command="/bin/kimi", **kwargs):
    from unittest.mock import AsyncMock
    from acp.schema import AgentCapabilities, InitializeResponse, SessionCapabilities
    from agent_os.agent.transports.acp_sdk_transport import ACPSDKTransport
    transport = ACPSDKTransport(**kwargs)
    transport._workspace = "/tmp/ws"
    transport._command = command
    transport._connection = AsyncMock()
    transport._connection.initialize.return_value = InitializeResponse(
        protocol_version=1,
        agent_capabilities=AgentCapabilities(
            load_session=True, session_capabilities=SessionCapabilities()))
    return transport


def test_a_real_session_new_records_the_advertised_models(memory):
    from acp.schema import NewSessionResponse
    transport = _opened_transport()
    transport._connection.new_session.return_value = NewSessionResponse(
        session_id="s1", config_options=[_kimi_select()])
    asyncio.run(transport._initialize_and_open_session())
    assert memory.mod.lookup("kimi-code", "/bin/kimi") == KIMI_LIST


def test_a_loaded_session_records_its_models_too(memory):
    from acp.schema import LoadSessionResponse
    transport = _opened_transport(resume_record={"session_id": "old"})
    transport._connection.load_session.return_value = LoadSessionResponse(
        config_options=[_kimi_select()])
    asyncio.run(transport._initialize_and_open_session())
    assert transport.resume_outcome == ("resumed", None)
    assert memory.mod.lookup("kimi-code", "/bin/kimi") == KIMI_LIST


@pytest.mark.parametrize("in_turn", [False, True])
def test_a_later_config_option_update_replaces_the_list(memory, in_turn):
    from acp.schema import ConfigOptionUpdate, NewSessionResponse
    transport = _opened_transport()
    transport._connection.new_session.return_value = NewSessionResponse(
        session_id="s1", config_options=[_kimi_select()])
    newer = (("kimi-code/k3", "K3"), ("kimi-code/k3-256k", "K3 256k"))

    async def scenario():
        await transport._initialize_and_open_session()
        transport._turn_open = in_turn
        await transport.session_update("s1", ConfigOptionUpdate(
            session_update="config_option_update", config_options=[_kimi_select(newer)]))
    asyncio.run(scenario())
    assert memory.mod.lookup("kimi-code", "/bin/kimi")["models"] == [
        {"value": "kimi-code/k3", "label": "K3"},
        {"value": "kimi-code/k3-256k", "label": "K3 256k"}]


def test_a_session_without_model_choices_keeps_the_stored_list(memory):
    from acp.schema import NewSessionResponse
    memory.store.remember("/bin/kimi", KIMI_OPTIONS)
    transport = _opened_transport()
    transport._connection.new_session.return_value = NewSessionResponse(
        session_id="s2", config_options=[_select("mode", "a", [("a", "A")])])
    asyncio.run(transport._initialize_and_open_session())
    assert memory.mod.lookup("kimi-code", "/bin/kimi") == KIMI_LIST


def test_the_list_survives_a_restart_keyed_by_slug_and_binary(memory, tmp_path):
    assert memory.store.remember("/bin/kimi", KIMI_OPTIONS)
    # The same report again writes nothing new.
    before = os.stat(memory.path).st_mtime_ns
    assert not memory.store.remember("/bin/kimi", KIMI_OPTIONS)
    assert os.stat(memory.path).st_mtime_ns == before
    # A restart: a new store reads the file.
    from agent_os.agents.acp_model_lists import ACPModelListStore
    reborn = ACPModelListStore(memory.path, resolve_slug=memory.slugs.get)
    assert reborn.get("kimi-code", "/bin/kimi") == KIMI_LIST
    # Another binary, or another agent on that binary, has its own entry.
    assert reborn.get("kimi-code", "/opt/other/kimi") is None
    assert reborn.get("cursor", "/bin/kimi") is None
    # Written atomically: no temp file left beside it.
    assert os.listdir(os.path.dirname(memory.path)) == [os.path.basename(memory.path)]


def test_a_binary_no_agent_resolves_to_records_nothing(memory):
    assert not memory.store.remember("/bin/unknown", KIMI_OPTIONS)
    assert not os.path.exists(memory.path)


def test_a_bad_file_is_an_empty_memory(tmp_path):
    from agent_os.agents.acp_model_lists import ACPModelListStore
    path = tmp_path / "acp-model-lists.json"
    path.write_text("{not json")
    assert ACPModelListStore(str(path)).get("kimi-code", "/bin/kimi") is None


def test_the_daemon_resolves_the_binary_to_its_agent(monkeypatch, tmp_path):
    """settings.configure installs the memory under the data dir; the slug a
    transport's binary belongs to comes from the binaries Orbital resolved."""
    from agent_os.agents import acp_model_lists
    registry = AgentRegistry()
    for slug in ("cursor", "kimi-code", "pi"):
        registry.register(_manifest(slug))
    engine = SetupEngine(registry, data_dir=str(tmp_path / "data"))
    engine._resolved_paths.update({"kimi-code": "/bin/kimi", "cursor": "/bin/agent",
                                   "pi": "/bin/pi"})
    monkeypatch.setattr(routes, "_setup_engine", engine)
    routes._install_acp_model_lists(engine)
    store = acp_model_lists.get_store()
    assert store is not None
    assert routes._acp_slug_for_binary("/bin/kimi") == "kimi-code"
    # Pi is not an ACP agent.
    assert routes._acp_slug_for_binary("/bin/pi") is None
    acp_model_lists.publish("/bin/kimi", KIMI_OPTIONS)
    assert os.path.isfile(os.path.join(engine.data_dir, acp_model_lists.FILE_NAME))
    assert acp_model_lists.lookup("kimi-code", "/bin/kimi") == KIMI_LIST


def _acp_entry(slug, store, binary=None):
    return {"slug": slug, "installed": True, "binary_path": binary or f"/bin/{slug}",
            "config": store.get(slug), "param_schema": store.schema_for(slug)}


def _acp_routes(monkeypatch, tmp_path, live):
    registry = AgentRegistry()
    for slug in ("cursor", "kimi-code", "minimax-code", "codebuddy", "dsh", "pi"):
        registry.register(_manifest(slug))
    store = SubAgentConfigStore(str(tmp_path / "cfg.json"))
    monkeypatch.setattr(routes, "_setup_engine",
                        SetupEngine(registry, sub_agent_config_store=store,
                                    data_dir=str(tmp_path / "data")))
    monkeypatch.setattr(routes, "_sub_agent_config_store", store)
    asked = []

    async def fake_live(slug):
        asked.append(slug)
        return live.get(slug)
    monkeypatch.setattr(routes, "_acp_live_options", fake_live)
    return store, asked


_NON_DSH_ACP = ("cursor", "kimi-code", "minimax-code", "codebuddy")


def test_a_settings_read_never_starts_a_non_dsh_acp_agent(monkeypatch, tmp_path):
    """Fresh install, nothing seen: free text, and neither the probe seam nor
    the handshake (an agent start) is touched."""
    store, asked = _acp_routes(monkeypatch, tmp_path, {})
    spawned = []
    monkeypatch.setattr("agent_os.agents.handshake.acp_handshake",
                        lambda *a, **kw: spawned.append(a) or {"state": "failed"})
    monkeypatch.setattr("agent_os.agents.acp_models.live_options",
                        lambda *a, **kw: spawned.append(a))
    routes._last_live_schemas.clear()
    routes._late_model_digests.clear()
    entries = [_acp_entry(s, store) for s in _NON_DSH_ACP]
    out = asyncio.run(routes._augment_live_models(entries, wait=1.0))
    assert asked == [] and spawned == []
    for entry in out:
        assert entry["param_schema"]["model"]["allowed"] is None, entry["slug"]
    routes._last_live_schemas.clear()
    routes._late_model_digests.clear()


def test_a_seen_list_fills_the_picker_and_a_typed_value_stays(monkeypatch, tmp_path, memory):
    store, asked = _acp_routes(monkeypatch, tmp_path, {})
    memory.store.remember("/bin/kimi", KIMI_OPTIONS)
    store.set("kimi-code", {"model": "kimi-code/typed"})
    kimi, cursor = asyncio.run(routes._augment_acp_seen_models(
        [_acp_entry("kimi-code", store, "/bin/kimi"), _acp_entry("cursor", store, "/bin/agent")]))
    assert kimi["param_schema"]["model"]["allowed"] == [
        "kimi-code/kimi-for-coding", "kimi-code/k3", "kimi-code/typed"]
    assert kimi["param_schema"]["model"]["labels"]["kimi-code/k3"] == "K3"
    # Cursor has had no real session yet: free text.
    assert cursor["param_schema"]["model"]["allowed"] is None
    assert asked == []


def test_a_list_seen_for_another_binary_is_not_served(monkeypatch, tmp_path, memory):
    store, _asked = _acp_routes(monkeypatch, tmp_path, {})
    memory.store.remember("/bin/kimi", KIMI_OPTIONS)
    [kimi] = asyncio.run(routes._augment_acp_seen_models(
        [_acp_entry("kimi-code", store, "/opt/elsewhere/kimi")]))
    assert kimi["param_schema"]["model"]["allowed"] is None


def test_dsh_keeps_its_probe(monkeypatch, tmp_path, memory):
    from agent_os.agents.acp_models import effort_choices, model_choices
    dsh_options = [{"id": "model", "options": [{"value": '["deepseek-official","deepseek-v4-flash"]',
                                                "name": "deepseek-v4-flash"}]}]
    store, asked = _acp_routes(monkeypatch, tmp_path, {
        "dsh": {"models": model_choices(dsh_options), "efforts": effort_choices(dsh_options)}})
    entries = [_acp_entry(s, store) for s in ("dsh",) + _NON_DSH_ACP]
    out = asyncio.run(routes._augment_acp_live_models(entries))
    assert asked == ["dsh"]
    assert out[0]["param_schema"]["model"]["allowed"] == ["deepseek-official/deepseek-v4-flash"]
    # The memory never serves dsh, even when a dsh session reported a list.
    memory.slugs["/bin/dsh"] = "dsh"
    memory.store.remember("/bin/dsh", KIMI_OPTIONS)
    [dsh] = asyncio.run(routes._augment_acp_seen_models([_acp_entry("dsh", store)]))
    assert dsh["param_schema"]["model"]["allowed"] == store.schema_for("dsh")["model"]["allowed"]


def test_saving_a_free_text_acp_model_does_not_probe(monkeypatch, tmp_path):
    """Only dsh's whitelist is widened by its live list at save time; a
    free-text agent's save never waits on an agent start."""
    store, asked = _acp_routes(monkeypatch, tmp_path, {})
    out = asyncio.run(routes.put_sub_agent_config(
        "cursor", routes.SubAgentConfigRequest(model="grok-4.7[fast=true]")))
    assert out["config"]["model"] == "grok-4.7[fast=true]" and asked == []
    assert routes._offers_live_acp_models("dsh")
    for slug in _NON_DSH_ACP:
        assert not routes._offers_live_acp_models(slug)
