# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""OpenCode's Fast tiers (2026-12-19) and Kimi K3.1 Pro on Zen in the catalog.

``kimi-k3.1-pro-fast`` and ``glm-5.3-fast`` are faster-serving variants of
``kimi-k3.1-pro`` / ``glm-5.3`` at twice the price, on both OpenCode Zen and
OpenCode Go. Without their own rows they resolved by prefix to the base row and
showed half the real spend; on Zen, which had no ``kimi-k3.1-pro`` row either,
Kimi K3.1 Pro inherited the flagship Claude row's reasoning contract and the
provider ``_default`` price. Values from opencode.ai/zen/v1/models and
opencode.ai/zen/go/v1/models on 2026-12-20, through the real ProviderRegistry
and pricing lookups.
"""

from __future__ import annotations

import pytest

from agent_os.agent.pricing import get_cost_rates, resolve_rates
from agent_os.config.provider_registry import ProviderRegistry, match_model_key

NO_OVERRIDES = "/nonexistent/pricing-overrides.json"

# (provider, id, display name, context, vision, input, cached read, cache write, output)
ROWS = [
    ("opencode-go", "kimi-k3.1-pro-fast", "Kimi K3.1 Pro Fast",
     1_048_576, True, 4.0, 0.4, 4.0, 20.0),
    ("opencode-go", "glm-5.3-fast", "GLM-5.3 Fast",
     1_000_000, False, 2.8, 0.52, 2.8, 8.8),
    ("opencode-zen", "kimi-k3.1-pro", "Kimi K3.1 Pro",
     1_048_576, True, 2.0, 0.2, 2.0, 10.0),
    ("opencode-zen", "kimi-k3.1-pro-fast", "Kimi K3.1 Pro Fast",
     1_048_576, True, 4.0, 0.4, 4.0, 20.0),
    ("opencode-zen", "glm-5.3-fast", "GLM 5.3 Fast",
     1_000_000, False, 2.8, 0.52, 2.8, 8.8),
]

# A fast row carries the same spec as its base row on the same provider.
FAST_BASE = [
    ("opencode-go", "kimi-k3.1-pro-fast", "kimi-k3.1-pro"),
    ("opencode-go", "glm-5.3-fast", "glm-5.3"),
    ("opencode-zen", "kimi-k3.1-pro-fast", "kimi-k3.1-pro"),
    ("opencode-zen", "glm-5.3-fast", "glm-5.3"),
]


@pytest.fixture(scope="module")
def reg():
    return ProviderRegistry()


@pytest.mark.parametrize("provider,model", [(r[0], r[1]) for r in ROWS])
def test_resolves_by_exact_row(reg, provider, model):
    data = reg.get_provider_data(provider)
    assert model in data["models"]
    assert model in data["pricing"]
    assert match_model_key(model, data["models"]) == model
    assert match_model_key(model, data["pricing"]) == model


@pytest.mark.parametrize(
    "provider,model,name,context,vision", [r[:5] for r in ROWS])
def test_specs(reg, provider, model, name, context, vision):
    info = reg.get_model_info(provider, model)
    assert info.display_name == name
    assert info.context_window == context
    assert info.capabilities.vision is vision
    assert info.capabilities.tool_use is True
    # OpenCode's /chat/completions family: reasoning always on, streamed in
    # reasoning_content, no thinking param to send, nothing to echo back.
    assert info.reasoning.supported is True
    assert info.reasoning.field == "reasoning_content"
    assert info.reasoning.enable == "model_only"
    assert info.reasoning.echo_back == "optional"
    assert info.sdk is None and info.base_url is None


@pytest.mark.parametrize(
    "provider,model,_n,_c,_v,inp,cached,write,out", ROWS)
def test_price(provider, model, _n, _c, _v, inp, cached, write, out):
    r = resolve_rates(provider, model, override_path=NO_OVERRIDES)
    assert r.input_per_1m == pytest.approx(inp)
    assert r.cached_input_per_1m == pytest.approx(cached)
    assert r.cache_write_per_1m == pytest.approx(write)
    assert r.output_per_1m == pytest.approx(out)
    assert r.currency == "USD"
    cin, cout = get_cost_rates(model, provider)
    assert (cin * 1000, cout * 1000) == pytest.approx((inp, out))


@pytest.mark.parametrize("provider,fast,base", FAST_BASE)
def test_fast_row_matches_base_spec(reg, provider, fast, base):
    f = reg.get_model_info(provider, fast)
    b = reg.get_model_info(provider, base)
    assert (f.tier, f.context_window, f.max_output) == (
        b.tier, b.context_window, b.max_output)
    assert f.capabilities == b.capabilities
    assert (f.reasoning.supported, f.reasoning.field, f.reasoning.enable,
            f.reasoning.echo_back) == (
        b.reasoning.supported, b.reasoning.field, b.reasoning.enable,
        b.reasoning.echo_back)


# Zen's glm-5.3 is left out: its live price (0.56 / 1.76) no longer sits at
# half of glm-5.3-fast, and that base row is not part of this change.
@pytest.mark.parametrize("provider,fast,base", [
    p for p in FAST_BASE if p != ("opencode-zen", "glm-5.3-fast", "glm-5.3")])
def test_fast_costs_twice_the_base(provider, fast, base):
    f = resolve_rates(provider, fast, override_path=NO_OVERRIDES)
    b = resolve_rates(provider, base, override_path=NO_OVERRIDES)
    assert f.input_per_1m == pytest.approx(2 * b.input_per_1m)
    assert f.output_per_1m == pytest.approx(2 * b.output_per_1m)
    assert f.cached_input_per_1m == pytest.approx(2 * b.cached_input_per_1m)


def test_zen_kimi_k31_pro_is_not_described_as_claude(reg):
    flagship = reg.suggested_models("opencode-zen")[0]
    assert flagship.startswith("claude-")
    kimi = reg.get_model_info("opencode-zen", "kimi-k3.1-pro")
    claude = reg.get_model_info("opencode-zen", flagship)
    assert kimi.reasoning.enable != claude.reasoning.enable
    assert kimi.reasoning.echo_back != claude.reasoning.echo_back
    assert kimi.max_output == reg.get_model_info(
        "opencode-go", "kimi-k3.1-pro").max_output


@pytest.mark.parametrize("provider", ["opencode-zen", "opencode-go"])
def test_suggested_models_unchanged(reg, provider):
    s = reg.suggested_models(provider)
    for model in ("kimi-k3.1-pro-fast", "glm-5.3-fast"):
        assert model not in s
