# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Catalog rows for Claude Opus 5.6 and Claude Sonnet 5.6 (released 2026-12-21).

1. ``anthropic``: price + spec rows for ``claude-opus-5-6`` and
   ``claude-sonnet-5-6``. Before, neither id matched a key: cost fell to the
   provider ``_default`` ($3 / $15) and the specs to the Fable 5 flagship.
2. ``anthropic``: ``claude-opus-5-5`` gets its own price row ($4 / $20; it
   was ``_default``) and spec row (display name was "Claude Fable 5").
3. ``openrouter``: ``anthropic/claude-opus-5.6`` and
   ``anthropic/claude-sonnet-5.6`` (were ``_default`` $2 / $8, specs of
   Claude Opus 4.7).
4. Thinking is always on for all of them, so no reasoning-off switch.
5. Neighbouring ids resolve exactly as before.

Sources (read 2026-12-22): platform.claude.com/docs/en/about-claude/pricing,
/docs/en/about-claude/models/overview, openrouter.ai/api/v1/models.
OpenCode Zen's live list has no 5.6 model, so opencode-zen gets no row.
"""

from __future__ import annotations

import pytest

from agent_os.agent.pricing import get_cost_rates, resolve_rates
from agent_os.agent.providers.openai_compat import LLMProvider
from agent_os.config.provider_registry import ProviderRegistry, match_model_key

NO_OVERRIDES = "/nonexistent/pricing-overrides.json"


@pytest.fixture(scope="module")
def reg():
    return ProviderRegistry()


# (provider, id, display, input, output, cache read, cache write 5m)
NEW_ROWS = [
    ("anthropic", "claude-opus-5-6", "Claude Opus 5.6", 4.0, 20.0, 0.2, 5.0),
    ("anthropic", "claude-sonnet-5-6", "Claude Sonnet 5.6", 2.0, 10.0, 0.1, 2.5),
    ("anthropic", "claude-opus-5-5", "Claude Opus 5.5", 4.0, 20.0, 0.2, 5.0),
    ("openrouter", "anthropic/claude-opus-5.6", "Claude Opus 5.6",
     4.0, 20.0, 0.2, 5.0),
    ("openrouter", "anthropic/claude-sonnet-5.6", "Claude Sonnet 5.6",
     2.0, 10.0, 0.1, 2.5),
]


@pytest.mark.parametrize("provider,mid,display,inp,out,cread,cwrite", NEW_ROWS)
def test_row_exists_with_its_own_price(reg, provider, mid, display, inp, out,
                                       cread, cwrite):
    pdata = reg.get_provider_data(provider)
    assert mid in pdata["pricing"] and mid in pdata["models"]
    rates = resolve_rates(provider, mid, override_path=NO_OVERRIDES)
    assert (rates.input_per_1m, rates.output_per_1m,
            rates.cached_input_per_1m, rates.cache_write_per_1m) == \
        pytest.approx((inp, out, cread, cwrite))
    assert rates.currency == "USD"
    # The legacy per-1K interface the cost meter uses agrees.
    assert get_cost_rates(mid, provider) == pytest.approx((inp / 1000, out / 1000))


@pytest.mark.parametrize("provider,mid,display,inp,out,cread,cwrite", NEW_ROWS)
def test_specs_through_the_registry(reg, provider, mid, display, inp, out,
                                    cread, cwrite):
    # get_model_info is what AgentManager._build_llm_providers calls: its
    # context_window becomes ContextManager.model_context_limit and its
    # max_output becomes LLMProvider.max_output (the request's max_tokens).
    info = reg.get_model_info(provider, mid)
    assert info.display_name == display
    assert info.context_window == 1_000_000
    assert info.max_output == 128_000
    assert info.capabilities.vision is True
    assert info.capabilities.tool_use is True


def test_opus_5_5_no_longer_falls_to_the_default_price(reg):
    default = reg.get_provider_data("anthropic")["pricing"]["_default"]
    assert (default["input_per_1m"], default["output_per_1m"]) == (3.0, 15.0)
    assert get_cost_rates("claude-opus-5-5", "anthropic") == \
        pytest.approx((0.004, 0.020))


def _provider_for(reg, provider, mid):
    info = reg.get_model_info(provider, mid)
    sdk = info.sdk or reg.get_provider_data(provider).get("sdk", "openai")
    return LLMProvider(mid, "sk-test", "https://example.invalid/v1",
                       provider=provider, sdk=sdk,
                       max_output=info.max_output, capabilities=info.capabilities,
                       reasoning=info.reasoning)


@pytest.mark.parametrize("provider,mid", [(r[0], r[1]) for r in NEW_ROWS])
def test_thinking_is_locked_on(reg, provider, mid):
    info = reg.get_model_info(provider, mid)
    assert info.reasoning.supported is True
    assert info.reasoning.enable == "model_only"
    assert info.reasoning.echo_back == "required"
    llm = _provider_for(reg, provider, mid)
    assert llm.reasoning_locked_on is True
    assert llm.max_output == 128_000


# --- dated snapshots and neighbours ---------------------------------------

@pytest.mark.parametrize("mid,key", [
    ("claude-opus-5-6-20261221", "claude-opus-5-6"),
    ("claude-sonnet-5-6-20261221", "claude-sonnet-5-6"),
])
def test_dated_5_6_id_resolves_to_its_row(reg, mid, key):
    pdata = reg.get_provider_data("anthropic")
    assert match_model_key(mid, pdata["pricing"]) == key
    assert match_model_key(mid, pdata["models"]) == key


# (provider, id, key it must still resolve to — None means no key)
NEIGHBOURS = [
    ("anthropic", "claude-sonnet-5-5", "claude-sonnet-5-5"),
    ("anthropic", "claude-sonnet-5", "claude-sonnet-5"),
    ("anthropic", "claude-fable-5-2", "claude-fable-5-2"),
    ("anthropic", "claude-opus-4-8", "claude-opus-4-8"),
    ("anthropic", "claude-opus-5", None),
    ("anthropic", "claude-opus-5-7", None),
    ("anthropic", "claude-sonnet-5-7", None),
    ("opencode-zen", "claude-opus-5-5", "claude-opus-5-5"),
    ("opencode-zen", "claude-opus-5-6", None),
    ("openrouter", "anthropic/claude-opus-4.7", "anthropic/claude-opus-4.7"),
    ("openrouter", "anthropic/claude-opus-5.5", None),
    ("openrouter", "anthropic/claude-sonnet-5.5", None),
]


@pytest.mark.parametrize("provider,mid,key", NEIGHBOURS)
def test_neighbours_resolve_as_before(reg, provider, mid, key):
    pdata = reg.get_provider_data(provider)
    assert match_model_key(mid, pdata["models"]) == key
    if key is None or key in pdata["pricing"]:
        assert match_model_key(mid, pdata["pricing"]) == key


def test_neighbour_prices_unchanged():
    assert get_cost_rates("claude-sonnet-5-5", "anthropic") == pytest.approx((0.002, 0.010))
    assert get_cost_rates("claude-fable-5-2", "anthropic") == pytest.approx((0.008, 0.040))
    assert get_cost_rates("claude-opus-5-5", "opencode-zen") == pytest.approx((0.004, 0.020))
    # Uncatalogued ids keep falling to the provider default.
    assert get_cost_rates("claude-opus-5-7", "anthropic") == pytest.approx((0.003, 0.015))
    assert get_cost_rates("anthropic/claude-opus-5.5", "openrouter") == \
        pytest.approx((0.002, 0.008))


def test_unknown_anthropic_id_still_inherits_the_flagship(reg):
    # suggested_models is unchanged, so an unknown id keeps Fable 5's specs.
    assert reg.suggested_models("anthropic")[0] == "claude-fable-5"
    assert reg.get_model_info("anthropic", "claude-opus-5-7").display_name == "Claude Fable 5"


def test_opencode_zen_has_no_5_6_row(reg):
    pdata = reg.get_provider_data("opencode-zen")
    for mid in ("claude-opus-5-6", "claude-sonnet-5-6"):
        assert mid not in pdata["pricing"] and mid not in pdata["models"]
