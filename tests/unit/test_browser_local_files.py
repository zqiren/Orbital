# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""navigate / fetch / tab_new open files inside the project folder.

2026-12-08: a Windows user's agent could not open the HTML report it wrote
(``file:///D:/STOCK/out/…html`` answered "only http/https URLs are allowed").
A file inside the project folder now opens (file URL, absolute or relative
path); anything outside stays refused. tab_new also gets the pre-navigation
check it never had (BrowserManager.new_tab opened any URL).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agent_os.agent.tools.browser import BrowserTool
from tests.unit.test_browser_tool import _make_browser_manager, _make_mock_page


@pytest.fixture
def ws(tmp_path):
    workspace = tmp_path / "project"
    (workspace / "out").mkdir(parents=True)
    (workspace / "out" / "report.html").write_text("<title>Report</title>", encoding="utf-8")
    (tmp_path / "outside.html").write_text("<title>Outside</title>", encoding="utf-8")
    return workspace


def _uri(path) -> str:
    return Path(os.path.realpath(path)).as_uri()


def _tool(workspace, page):
    bm = _make_browser_manager(page)
    tool = BrowserTool(browser_manager=bm, project_id="test-project",
                       workspace=str(workspace), autonomy_preset="hands_off")
    return tool, bm


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["file_url", "absolute", "relative"])
async def test_navigate_opens_a_project_file(ws, how):
    target = ws / "out" / "report.html"
    url = {"file_url": target.as_uri(), "absolute": str(target),
           "relative": os.path.join("out", "report.html")}[how]
    page = _make_mock_page(url=_uri(target), title="Report")
    tool, _ = _tool(ws, page)

    result = await tool.execute_async(action="navigate", url=url)

    assert "Navigated to: Report" in result.content
    assert page.goto.await_args_list[0].args[0] == _uri(target)
    assert result.meta["url"] == _uri(target)
    assert result.meta["screenshot_path"]


@pytest.mark.asyncio
async def test_navigate_refuses_a_file_outside_the_project(ws, tmp_path):
    page = _make_mock_page(url="about:blank")
    tool, _ = _tool(ws, page)

    for url in [(tmp_path / "outside.html").as_uri(), str(tmp_path / "outside.html"),
                os.path.join("..", "outside.html"), "file:///etc/passwd"]:
        result = await tool.execute_async(action="navigate", url=url)
        assert "only files inside the project folder" in result.content
    page.goto.assert_not_awaited()


@pytest.mark.asyncio
async def test_navigate_refuses_a_missing_project_file(ws):
    page = _make_mock_page(url="about:blank")
    tool, _ = _tool(ws, page)
    result = await tool.execute_async(action="navigate", url=(ws / "nope.html").as_uri())
    assert "no such file" in result.content
    page.goto.assert_not_awaited()


@pytest.mark.asyncio
async def test_project_file_that_ends_outside_the_project_is_blanked(ws, tmp_path):
    # e.g. the page's own script or meta refresh moved it to another file.
    page = _make_mock_page(url=(tmp_path / "outside.html").as_uri())
    tool, _ = _tool(ws, page)

    result = await tool.execute_async(action="navigate", url=(ws / "out" / "report.html").as_uri())

    assert "redirected to a blocked address" in result.content
    page.goto.assert_any_await("about:blank")


@pytest.mark.asyncio
async def test_http_navigation_that_ends_on_a_file_url_is_refused(ws, monkeypatch):
    import agent_os.agent.tools.browser_safety as safety
    monkeypatch.setattr(safety.socket, "getaddrinfo",
                        lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 0))])
    page = _make_mock_page(url=(ws / "out" / "report.html").as_uri())
    tool, _ = _tool(ws, page)

    result = await tool.execute_async(action="navigate", url="https://example.com")

    assert "redirected to a blocked address" in result.content
    page.goto.assert_any_await("about:blank")


@pytest.mark.asyncio
async def test_fetch_reads_a_project_file(ws):
    page = _make_mock_page(url="about:blank")
    page.evaluate.return_value = "Report text"
    tool, _ = _tool(ws, page)

    result = await tool.execute_async(action="fetch", url=os.path.join("out", "report.html"))

    assert result.content == "Report text"
    assert page.goto.await_args_list[0].args[0] == _uri(ws / "out" / "report.html")


@pytest.mark.asyncio
async def test_fetch_refuses_a_file_outside_the_project(ws, tmp_path):
    page = _make_mock_page(url="about:blank")
    tool, _ = _tool(ws, page)
    result = await tool.execute_async(action="fetch", url=(tmp_path / "outside.html").as_uri())
    assert "URL blocked" in result.content
    assert "only files inside the project folder" in result.content
    page.goto.assert_not_awaited()


@pytest.mark.asyncio
async def test_tab_new_opens_a_project_file_by_its_file_url(ws):
    target = ws / "out" / "report.html"
    page = _make_mock_page(url=_uri(target), title="Report")
    tool, bm = _tool(ws, page)

    result = await tool.execute_async(action="tab_new", url=str(target))

    assert "New tab opened" in result.content
    bm.new_tab.assert_awaited_once_with(tool._scope, _uri(target))


@pytest.mark.asyncio
async def test_tab_new_runs_the_pre_navigation_check(ws, tmp_path):
    page = _make_mock_page()
    tool, bm = _tool(ws, page)

    for url in [(tmp_path / "outside.html").as_uri(), "file:///etc/passwd",
                "http://127.0.0.1:8000/api", "javascript:alert(1)"]:
        result = await tool.execute_async(action="tab_new", url=url)
        assert "Cannot navigate" in result.content, url
    bm.new_tab.assert_not_awaited()


@pytest.mark.asyncio
async def test_tab_new_without_url_is_unchanged(ws):
    page = _make_mock_page(url="about:blank", title="")
    tool, bm = _tool(ws, page)
    result = await tool.execute_async(action="tab_new")
    assert "New tab opened" in result.content
    bm.new_tab.assert_awaited_once_with(tool._scope, None)


def test_url_parameter_says_project_files_are_allowed():
    desc = BrowserTool.parameters["properties"]["url"]["description"]
    assert desc.startswith("navigate, fetch:")
    assert "file in the project folder" in desc
