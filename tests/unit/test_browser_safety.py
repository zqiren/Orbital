# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Unit tests for agent_os.agent.tools.browser_safety."""

from unittest.mock import patch

import pytest

from agent_os.agent.tools.browser_safety import (
    detect_secrets,
    substitute_secrets,
    validate_url_post_navigation,
    validate_url_pre_navigation,
    wrap_untrusted_content,
)

# ---------------------------------------------------------------------------
# URL pre-navigation validation
# ---------------------------------------------------------------------------


def test_valid_http_url():
    assert validate_url_pre_navigation("https://example.com") is None


def test_valid_http_with_path():
    assert validate_url_pre_navigation("https://example.com/page?q=1") is None


def test_block_file_scheme():
    result = validate_url_pre_navigation("file:///etc/passwd")
    assert result is not None
    assert "only http/https" in result


def test_block_javascript_scheme():
    result = validate_url_pre_navigation("javascript:alert(1)")
    assert result is not None


def test_block_data_scheme():
    result = validate_url_pre_navigation("data:text/html,<h1>hi</h1>")
    assert result is not None


def test_block_blob_scheme():
    result = validate_url_pre_navigation("blob:http://example.com/abc")
    assert result is not None


def test_block_private_ip_127():
    result = validate_url_pre_navigation("http://127.0.0.1")
    assert result is not None
    assert "private" in result.lower()


def test_block_private_ip_10():
    result = validate_url_pre_navigation("http://10.0.0.1")
    assert result is not None
    assert "private" in result.lower()


def test_block_private_ip_172():
    result = validate_url_pre_navigation("http://172.16.0.1")
    assert result is not None
    assert "private" in result.lower()


def test_block_private_ip_192():
    result = validate_url_pre_navigation("http://192.168.1.1")
    assert result is not None
    assert "private" in result.lower()


def test_block_ipv6_localhost():
    result = validate_url_pre_navigation("http://[::1]")
    assert result is not None
    assert "private" in result.lower()


def test_block_dns_resolving_private():
    """Hostname that resolves to a private IP should be blocked."""
    fake_addrinfo = [(2, 1, 6, "", ("127.0.0.1", 0))]
    with patch("agent_os.agent.tools.browser_safety.socket.getaddrinfo", return_value=fake_addrinfo):
        result = validate_url_pre_navigation("http://evil.example.com")
    assert result is not None
    assert "private" in result.lower()


def test_allow_dns_resolving_public():
    """Hostname that resolves to a public IP should be allowed."""
    fake_addrinfo = [(2, 1, 6, "", ("93.184.216.34", 0))]
    with patch("agent_os.agent.tools.browser_safety.socket.getaddrinfo", return_value=fake_addrinfo):
        result = validate_url_pre_navigation("http://example.com")
    assert result is None


def test_invalid_url():
    result = validate_url_pre_navigation("not a url")
    assert result is not None


# ---------------------------------------------------------------------------
# URL post-navigation validation
# ---------------------------------------------------------------------------


def test_post_nav_blocks_redirected_private():
    result = validate_url_post_navigation("http://192.168.1.1/admin")
    assert result is not None
    assert "redirected" in result.lower()


def test_post_nav_allows_public():
    assert validate_url_post_navigation("https://example.com") is None


# ---------------------------------------------------------------------------
# Untrusted content wrapping
# ---------------------------------------------------------------------------


def test_wrap_untrusted():
    wrapped = wrap_untrusted_content("hello", "https://example.com")
    assert wrapped.startswith("[BROWSER CONTENT")
    assert "UNTRUSTED" in wrapped
    assert "https://example.com" in wrapped
    assert wrapped.endswith("[/BROWSER CONTENT]")


def test_wrap_preserves_content():
    content = "Some <b>html</b> content\nwith newlines"
    wrapped = wrap_untrusted_content(content, "https://example.com")
    assert content in wrapped


# ---------------------------------------------------------------------------
# Secret detection and substitution
# ---------------------------------------------------------------------------


def test_detect_secrets():
    text = "Login with <secret:username> and <secret:password>"
    keys = detect_secrets(text)
    assert keys == ["username", "password"]


def test_detect_secrets_dotted():
    text = "Login with <secret:gmail.email> and <secret:gmail.password>"
    keys = detect_secrets(text)
    assert keys == ["gmail.email", "gmail.password"]


def test_detect_no_secrets():
    assert detect_secrets("plain text with no secrets") == []


def test_substitute_secrets():
    text = "pw is <secret:gmail.password>"
    resolver = lambda key: "abc" if key == "gmail.password" else None
    result = substitute_secrets(text, resolver)
    assert result == "pw is abc"


def test_substitute_missing_secret():
    # Error text updated by TASK-credential-contract-fixes: states the required
    # <secret:name.field> shape and that tokens come from request_credential.
    resolver = lambda key: None
    with pytest.raises(ValueError, match="Unknown secret token"):
        substitute_secrets("<secret:missing>", resolver)


def test_substitute_multiple():
    text = "user=<secret:site.user> pass=<secret:site.pass>"
    store = {"site.user": "alice", "site.pass": "s3cret"}
    resolver = lambda key: store.get(key)
    result = substitute_secrets(text, resolver)
    assert result == "user=alice pass=s3cret"


def test_secret_pattern_edge_cases():
    # Valid pattern with underscores and numbers
    assert detect_secrets("<secret:a_b_1>") == ["a_b_1"]
    # Dotted name.field format
    assert detect_secrets("<secret:gmail.email>") == ["gmail.email"]
    # Empty key does not match
    assert detect_secrets("<secret:>") == []
    # Spaces in key do not match
    assert detect_secrets("<secret:has space>") == []


# ---------------------------------------------------------------------------
# Local files in the project folder (2026-12-08: a Windows user could not
# open file:///D:/STOCK/out/x.html, an HTML file the agent wrote there)
# ---------------------------------------------------------------------------

import ntpath  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from agent_os.agent.tools.browser_safety import (  # noqa: E402
    _file_url_to_path,
    resolve_workspace_file_url,
)


@pytest.fixture
def ws(tmp_path):
    workspace = tmp_path / "project"
    (workspace / "out").mkdir(parents=True)
    (workspace / "out" / "report.html").write_text("<title>Report</title>", encoding="utf-8")
    (tmp_path / "outside.html").write_text("<title>Outside</title>", encoding="utf-8")
    return workspace


def _uri(path) -> str:
    return Path(os.path.realpath(path)).as_uri()


def _inside_ok(url, workspace, expected):
    file_url, error = resolve_workspace_file_url(url, str(workspace))
    assert error is None
    assert file_url == _uri(expected)
    assert validate_url_pre_navigation(url, str(workspace)) is None


def test_local_file_url_inside_workspace_passes(ws):
    target = ws / "out" / "report.html"
    _inside_ok(target.as_uri(), ws, target)


def test_local_absolute_path_inside_workspace_passes(ws):
    target = ws / "out" / "report.html"
    _inside_ok(str(target), ws, target)


def test_local_relative_existing_path_passes(ws):
    _inside_ok(os.path.join("out", "report.html"), ws, ws / "out" / "report.html")


def test_relative_name_that_is_not_a_file_keeps_todays_answer(ws):
    assert resolve_workspace_file_url("example.com", str(ws)) == (None, None)
    with_ws = validate_url_pre_navigation("not a url", str(ws))
    assert with_ws == validate_url_pre_navigation("not a url") == "Invalid URL format."


def test_http_urls_are_not_local_files(ws):
    assert resolve_workspace_file_url("https://example.com/out/report.html", str(ws)) == (None, None)
    assert "private" in validate_url_pre_navigation("http://127.0.0.1", str(ws)).lower()
    assert validate_url_pre_navigation("javascript:alert(1)", str(ws)) is not None
    assert validate_url_pre_navigation("data:text/html,<h1>hi</h1>", str(ws)) is not None
    assert validate_url_pre_navigation("blob:http://example.com/abc", str(ws)) is not None


def _refused(url, workspace):
    file_url, error = resolve_workspace_file_url(url, str(workspace))
    assert file_url is None
    assert error and "only files inside the project folder" in error.lower()
    assert "\n" not in error
    assert validate_url_pre_navigation(url, str(workspace)) == error
    return error


def test_local_file_outside_workspace_refused(ws, tmp_path):
    outside = tmp_path / "outside.html"
    error = _refused(outside.as_uri(), ws)
    assert outside.as_uri() in error
    _refused(str(outside), ws)
    _refused("file:///etc/passwd", ws)


def test_dotdot_escape_refused(ws):
    _refused(os.path.join("..", "outside.html"), ws)
    _refused(str(ws / "out" / ".." / ".." / "outside.html"), ws)
    _refused((ws / "out").as_uri() + "/../../outside.html", ws)


def test_symlink_pointing_outside_refused(ws, tmp_path):
    link = ws / "out" / "link.html"
    try:
        os.symlink(tmp_path / "outside.html", link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    _refused(link.as_uri(), ws)
    _refused(os.path.join("out", "link.html"), ws)


def test_sibling_folder_with_workspace_prefix_refused(ws, tmp_path):
    sibling = tmp_path / "project-other"
    sibling.mkdir()
    (sibling / "x.html").write_text("x", encoding="utf-8")
    _refused((sibling / "x.html").as_uri(), ws)


def test_missing_file_refused(ws):
    error = _refused((ws / "out" / "missing.html").as_uri(), ws)
    assert "no such file" in error


def test_directory_refused(ws):
    error = _refused((ws / "out").as_uri(), ws)
    assert "not a file" in error
    _refused(str(ws), ws)


def test_file_url_with_another_host_refused(ws):
    error = _refused("file://otherhost/out/report.html", ws)
    assert "another host" in error


def test_file_url_with_localhost_passes(ws):
    target = ws / "out" / "report.html"
    url = "file://localhost" + target.as_uri()[len("file://"):]
    _inside_ok(url, ws, target)


def test_percent_encoded_and_chinese_names_pass(ws):
    target = ws / "out" / "概念 MACD 报告%.html"
    target.write_text("<title>中文</title>", encoding="utf-8")
    uri = target.as_uri()
    assert "%E6" in uri and "%20" in uri and "%25" in uri
    _inside_ok(uri, ws, target)
    _inside_ok(str(target), ws, target)
    _inside_ok(os.path.join("out", "概念 MACD 报告%.html"), ws, target)


def test_file_url_fragment_is_kept(ws):
    target = ws / "out" / "report.html"
    file_url, error = resolve_workspace_file_url(target.as_uri() + "#chart", str(ws))
    assert error is None and file_url == _uri(target) + "#chart"


def test_without_workspace_file_urls_stay_blocked(ws):
    assert "only http/https" in validate_url_pre_navigation("file:///etc/passwd")
    assert "only http/https" in validate_url_pre_navigation((ws / "out" / "report.html").as_uri())
    assert resolve_workspace_file_url((ws / "out" / "report.html").as_uri(), None) == (None, None)


def test_post_nav_file_url_inside_workspace_passes(ws):
    assert validate_url_post_navigation((ws / "out" / "report.html").as_uri(), str(ws)) is None


def test_post_nav_file_url_outside_workspace_refused(ws, tmp_path):
    result = validate_url_post_navigation((tmp_path / "outside.html").as_uri(), str(ws))
    assert result is not None and "redirected to a blocked address" in result


def test_post_nav_file_url_without_workspace_refused(ws):
    # An http navigation (caller passes no workspace) that ends on file: is refused.
    result = validate_url_post_navigation((ws / "out" / "report.html").as_uri())
    assert result is not None and "redirected to a blocked address" in result


def test_post_nav_http_unchanged_with_workspace(ws):
    assert validate_url_post_navigation("https://example.com", str(ws)) is None
    assert "redirected" in validate_url_post_navigation("http://192.168.1.1/admin", str(ws)).lower()


# Drive-letter handling, exercised on every OS through ntpath.

@pytest.mark.parametrize("url, expected", [
    ("file:///D:/STOCK/out/concept_macd_obs_20261208.html",
     r"D:\STOCK\out\concept_macd_obs_20261208.html"),
    ("file:///d:/STOCK/out/a%20b.html", r"d:\STOCK\out\a b.html"),
    ("file:///D:/%E6%A6%82%E5%BF%B5.html", "D:\\概念.html"),
    ("file://localhost/D:/x.html", r"D:\x.html"),
    ("file://D:/STOCK/x.html", r"D:\STOCK\x.html"),
])
def test_windows_file_url_to_path(url, expected):
    assert _file_url_to_path(url, ntpath) == (expected, None)


@pytest.mark.parametrize("url", ["file://server/share/x.html", "file:////server/share/x.html"])
def test_windows_network_share_urls_refused(url):
    path, error = _file_url_to_path(url, ntpath)
    assert path is None and "only files inside the project folder" in error


def test_posix_file_url_to_path():
    import posixpath
    assert _file_url_to_path("file:///tmp/a%20b/%E4%B8%AD.html", posixpath) == ("/tmp/a b/中.html", None)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows drive paths")
def test_windows_drive_url_and_backslash_path(ws):
    target = ws / "out" / "report.html"
    drive_url = "file:///" + str(target).replace("\\", "/")  # file:///D:/.../report.html
    _inside_ok(drive_url, ws, target)
    _inside_ok("file://" + str(target).replace("\\", "/"), ws, target)  # file://D:/...
    _inside_ok(str(target), ws, target)                      # D:\...\report.html
    _inside_ok(str(target).replace("\\", "/"), ws, target)   # D:/.../report.html
    _inside_ok("out\\report.html", ws, target)
    _refused("\\\\server\\share\\x.html", ws)
