# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Gemini Helium (GA 2026-12-18) in the bundled catalog.

A Google key card (``gemini-helium``) and an OpenRouter key card
(``google/gemini-helium``) both get Helium's real limits, vision, reasoning
contract and price, through the real ProviderRegistry and pricing lookups.
The new keys must not swallow other ids, and an unrelated unlisted id keeps
pricing at the provider ``_default``.
"""

from __future__ import annotations

import pytest

from agent_os.agent.pricing import get_cost_rates, resolve_rates
from agent_os.config.provider_registry import ProviderRegistry, match_model_key

NO_OVERRIDES = "/nonexistent/pricing-overrides.json"

# (provider, id, reasoning field, echo_back, enable)
HELIUM = [
    ("google", "gemini-helium", "reasoning_content", "required",
     "param:reasoning_effort=medium"),
    ("openrouter", "google/gemini-helium", "reasoning", "optional",
     "param:reasoning.max_tokens=N"),
]


@pytest.fixture(scope="module")
def reg():
    return ProviderRegistry()


@pytest.mark.parametrize("provider,model,field,echo_back,enable", HELIUM)
def test_helium_specs(reg, provider, model, field, echo_back, enable):
    models = reg.get_provider_data(provider)["models"]
    assert match_model_key(model, models) == model
    info = reg.get_model_info(provider, model)
    assert info.display_name == "Gemini Helium"
    assert info.context_window == 1_048_576
    assert info.max_output == 65_536
    assert info.capabilities.vision is True
    assert info.capabilities.tool_use is True
    assert info.reasoning.supported is True
    assert info.reasoning.field == field
    assert info.reasoning.echo_back == echo_back
    assert info.reasoning.enable == enable
    assert info.sdk is None and info.base_url is None


@pytest.mark.parametrize("provider,model", [(p, m) for p, m, *_ in HELIUM])
def test_helium_price(provider, model):
    r = resolve_rates(provider, model, override_path=NO_OVERRIDES)
    assert r.input_per_1m == pytest.approx(1.5)
    assert r.output_per_1m == pytest.approx(7.5)
    cin, cout = get_cost_rates(model, provider)
    assert (cin * 1000, cout * 1000) == pytest.approx((1.5, 7.5))


@pytest.mark.parametrize("provider,model", [(p, m) for p, m, *_ in HELIUM])
def test_helium_is_suggested(reg, provider, model):
    assert model in reg.suggested_models(provider)


def test_google_default_model_is_unchanged(reg):
    # Helium is offered, but a new Google card keeps its old default: the
    # direct Google route was not run live when the row was added.
    s = reg.suggested_models("google")
    assert s[0] == "gemini-3.1-pro-preview"
    assert s[1] == "gemini-helium"


def test_openrouter_helium_next_to_the_other_gemini(reg):
    s = reg.suggested_models("openrouter")
    assert s.index("google/gemini-helium") + 1 == s.index(
        "google/gemini-3-flash-preview")


@pytest.mark.parametrize("provider,model,want", [
    ("google", "gemini-helium-001", "gemini-helium"),        # snapshot
    ("google", "gemini-helium-preview", "gemini-helium"),    # variant
    ("openrouter", "google/gemini-helium:free", "google/gemini-helium"),  # tag
])
def test_helium_variants_resolve_to_helium(reg, provider, model, want):
    assert match_model_key(model, reg.get_provider_data(provider)["models"]) == want


@pytest.mark.parametrize("provider,model", [
    ("google", "gemini-helium2"),
    ("google", "gemini-helium.5"),
    ("google", "gemini-helium-2"),
    ("openrouter", "google/gemini-helium-2"),
    ("openrouter", "google/gemini-hydrogen"),
])
def test_helium_keys_do_not_swallow_other_ids(reg, provider, model):
    models = reg.get_provider_data(provider)["models"]
    pricing = reg.get_provider_data(provider)["pricing"]
    assert match_model_key(model, models) is None
    assert match_model_key(model, pricing) is None


@pytest.mark.parametrize("provider,model,default_in,default_out", [
    ("google", "gemini-unlisted-test-model", 1.0, 5.0),
    ("openrouter", "google/gemini-unlisted-test-model", 2.0, 8.0),
])
def test_unrelated_unlisted_id_prices_at_default(provider, model,
                                                 default_in, default_out):
    r = resolve_rates(provider, model, override_path=NO_OVERRIDES)
    assert r.input_per_1m == pytest.approx(default_in)
    assert r.output_per_1m == pytest.approx(default_out)


def test_unrelated_unlisted_openrouter_id_gets_no_helium_specs(reg):
    # An unknown id inherits suggested_models[0] (the flagship), never Helium.
    flagship = reg.suggested_models("openrouter")[0]
    got = reg.get_model_info("openrouter", "google/gemini-unlisted-test-model")
    want = reg.get_model_info("openrouter", flagship)
    assert flagship != "google/gemini-helium"
    assert (got.context_window, got.max_output) == (
        want.context_window, want.max_output)
