# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regression: a credential named with a hyphen was typed as literal text.

2026-12-09: the agent called request_credential(name="gmail-keanezhou-ai"),
the user filled the card, and the browser then typed the literal string
``<secret:gmail-keanezhou-ai.password>`` into Google's password field
("Wrong password"). SECRET_PATTERN only allowed ``[a-zA-Z0-9_.]``, so the
token was not recognised and passed through silently. Same class as the
earlier dotted-key bug (test_credential_secret_substitution.py).

Fix: the token pattern accepts any name without whitespace or angle brackets,
request_credential refuses a name or field that could not form a token, and
the browser refuses to type leftover ``<secret:`` text into a page.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_os.agent.tools.browser import BrowserTool
from agent_os.agent.tools.browser_refs import RefEntry
from agent_os.agent.tools.browser_safety import detect_secrets, substitute_secrets
from agent_os.agent.tools.registry import ToolRegistry
from agent_os.agent.tools.request_credential import RequestCredentialTool


def test_detect_secrets_matches_hyphenated_name():
    assert detect_secrets("<secret:gmail-keanezhou-ai.password>") == [
        "gmail-keanezhou-ai.password"
    ]


def test_detect_secrets_matches_non_ascii_name():
    assert detect_secrets("<secret:微博.密码>") == ["微博.密码"]


def test_substitute_hyphenated_token():
    resolver = lambda key: "hunter2" if key == "gmail-keanezhou-ai.password" else None
    assert substitute_secrets("<secret:gmail-keanezhou-ai.password>", resolver) == "hunter2"


def test_registry_substitutes_hyphenated_token():
    store = MagicMock()
    store.get_value.side_effect = (
        lambda name, field: "hunter2"
        if (name, field) == ("gmail-keanezhou-ai", "password") else None
    )
    registry = ToolRegistry(user_credential_store=store)
    args, scrub = registry._substitute_secrets_in_args(
        {"action": "type", "text": "<secret:gmail-keanezhou-ai.password>"}
    )
    assert args["text"] == "hunter2"
    assert scrub == {"hunter2": "<secret:gmail-keanezhou-ai.password>"}


def _browser(store):
    locator = AsyncMock()
    page = AsyncMock()
    page.url = "https://accounts.google.com/signin"
    page.title = AsyncMock(return_value="Sign in")
    bm = MagicMock()
    bm.get_page = AsyncMock(return_value=page)
    bm.get_ref_map.return_value = {"e2": RefEntry(role="textbox", name="Password", nth=0)}
    tool = BrowserTool(
        browser_manager=bm, project_id="p", workspace="/tmp",
        autonomy_preset="hands_off", user_credential_store=store,
    )
    tool._wait_for_stable = AsyncMock()
    tool._capture = AsyncMock(return_value=None)
    return tool, locator


@pytest.mark.asyncio
async def test_browser_type_resolves_hyphenated_secret():
    store = MagicMock()
    store.get_value.return_value = "hunter2"
    tool, locator = _browser(store)
    with patch("agent_os.agent.tools.browser.resolve_ref",
               new=AsyncMock(return_value=locator)):
        result = await tool.execute_async(
            action="type", ref="e2", text="<secret:gmail-keanezhou-ai.password>")
    locator.fill.assert_awaited_once_with("hunter2")
    assert "hunter2" not in result.content


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [
    "<secret:my site.password>",   # whitespace: cannot be a token
    "<secret:gmail.password",      # unterminated
])
async def test_browser_type_refuses_leftover_secret_text(text):
    store = MagicMock()
    store.get_value.return_value = "hunter2"
    tool, locator = _browser(store)
    with patch("agent_os.agent.tools.browser.resolve_ref",
               new=AsyncMock(return_value=locator)):
        result = await tool.execute_async(action="type", ref="e2", text=text)
    locator.fill.assert_not_awaited()
    assert "request_credential" in result.content


@pytest.mark.asyncio
async def test_browser_fill_refuses_leftover_secret_text():
    store = MagicMock()
    store.get_value.return_value = "hunter2"
    tool, locator = _browser(store)
    with patch("agent_os.agent.tools.browser.resolve_ref",
               new=AsyncMock(return_value=locator)):
        result = await tool.execute_async(
            action="fill",
            fields=[{"ref": "e2", "value": "<secret:my site.password>"}])
    locator.fill.assert_not_awaited()
    assert "request_credential" in result.content


@pytest.mark.parametrize("name,fields", [
    ("my site", ["password"]),
    ("gmail", ["verification code"]),
    ("a<b", ["password"]),
    ("", ["password"]),
])
def test_request_credential_refuses_untokenable_names(name, fields):
    store = MagicMock()
    store.get_metadata.return_value = None
    tool = RequestCredentialTool(credential_store=store)
    result = tool.execute(name=name, domain="example.com", fields=fields, reason="r")
    assert result.content.startswith("Error")
    assert not (result.meta or {}).get("credential_request")


def test_request_credential_hyphenated_name_tokens_are_detectable():
    store = MagicMock()
    store.get_metadata.return_value = None
    tool = RequestCredentialTool(credential_store=store)
    result = tool.execute(name="gmail-keanezhou-ai", domain="accounts.google.com",
                          fields=["password"], reason="r")
    token = json.loads(result.content)["tokens"]["password"]
    assert detect_secrets(token) == ["gmail-keanezhou-ai.password"]
