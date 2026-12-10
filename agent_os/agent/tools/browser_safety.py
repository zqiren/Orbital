# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Browser safety module: URL validation, SSRF prevention, untrusted content wrapping, secret masking."""

import ipaddress
import ntpath
import os
import re
import socket
from pathlib import Path
from urllib.parse import unquote, urlparse

# A token is `<secret:name.field>`. The name and field are chosen by the model
# in request_credential, so the pattern accepts anything that cannot break the
# token's own delimiters (no whitespace, no angle brackets). A narrower class
# has twice let a real token through as literal text: dots first, then hyphens
# (`gmail-keanezhou-ai` typed into Google's password field, 2026-12-09).
SECRET_KEY_PART = r"[^\s<>]+"
SECRET_PATTERN = re.compile(rf"<secret:({SECRET_KEY_PART})>")
_SECRET_KEY_PART_RE = re.compile(SECRET_KEY_PART)
_SECRET_MARKER = "<secret:"

LEFTOVER_SECRET_ERROR = (
    "Error: the text still contains '<secret:' that is not a valid secret "
    "token, so nothing was typed. Use exactly the <secret:name.field> tokens "
    "request_credential returns; do not construct or alter token names."
)


def is_token_safe(part: object) -> bool:
    """True when ``part`` can be a credential name or field inside a token."""
    return isinstance(part, str) and _SECRET_KEY_PART_RE.fullmatch(part) is not None


def has_leftover_secret_marker(text: str) -> bool:
    """True when ``text`` (after substitution) still carries `<secret:`: a
    malformed token that would otherwise be typed into the page literally."""
    return isinstance(text, str) and _SECRET_MARKER in text

_PRIVATE_NETWORKS_V4 = [
    ipaddress.IPv4Network("127.0.0.0/8"),
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.168.0.0/16"),
    ipaddress.IPv4Network("169.254.0.0/16"),
]

_PRIVATE_NETWORKS_V6 = [
    ipaddress.IPv6Network("::1/128"),
    ipaddress.IPv6Network("fc00::/7"),
]


def _is_private_ip(ip_str: str) -> bool:
    """Check whether an IP address string falls in a private/reserved range."""
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv4Address):
        return any(addr in net for net in _PRIVATE_NETWORKS_V4)
    if isinstance(addr, ipaddress.IPv6Address):
        return any(addr in net for net in _PRIVATE_NETWORKS_V6)
    return False


def _extract_host_ip(hostname: str) -> str | None:
    """If hostname is a literal IP (possibly bracketed IPv6), return it. Otherwise None."""
    # Strip IPv6 brackets
    stripped = hostname.strip("[]")
    try:
        ipaddress.ip_address(stripped)
        return stripped
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Local files in the project folder (2026-12-08)
# ---------------------------------------------------------------------------
# navigate / fetch / tab_new may open a file the agent wrote in the project
# folder, given as a file:// URL, an absolute path, or a path relative to the
# folder. The file must exist, be a regular file, and its realpath must sit
# inside realpath(workspace) (same containment pattern as upload_file).

_WIN_DRIVE_PATH = re.compile(r"^[A-Za-z]:[\\/]")
_WIN_DRIVE_URL_PATH = re.compile(r"^/[A-Za-z]:(/|$)")
_WIN_DRIVE_NETLOC = re.compile(r"^[A-Za-z]:$")


def _file_url_to_path(url: str, flavor=os.path) -> tuple[str | None, str | None]:
    """Turn a ``file:`` URL into a filesystem path for ``flavor`` (os.path,
    or ntpath/posixpath in tests). Returns (path, error)."""
    windows = flavor is ntpath
    parsed = urlparse(url)
    host = parsed.netloc
    path = unquote(parsed.path, encoding="utf-8", errors="strict")
    if windows and _WIN_DRIVE_NETLOC.match(host):
        # file://D:/dir/x.html — the drive landed in the netloc.
        path, host = "/" + host + path, ""
    if host.lower() not in ("", "localhost"):
        return None, (f"Cannot navigate to {url}: only files inside the project "
                      "folder can be opened, not files on another host.")
    if windows:
        if path.startswith("//"):
            return None, (f"Cannot navigate to {url}: only files inside the project "
                          "folder can be opened, not network shares.")
        if _WIN_DRIVE_URL_PATH.match(path):
            path = path[1:]
        path = path.replace("/", "\\")
    return path, None


def resolve_workspace_file_url(url: str, workspace: str | None) -> tuple[str | None, str | None]:
    """Decide whether ``url`` names a local file and, if so, whether it may be opened.

    Returns ``(file_url, error)``:
    - ``(None, None)``: not a local-file target; the http/https rules apply.
    - ``(None, error)``: a local file that may not be opened.
    - ``(file_url, None)``: open this ``file://`` URL (from ``Path.as_uri()``).
    """
    if not workspace or not isinstance(url, str):
        return None, None
    target = url.strip()
    if not target:
        return None, None
    windows = os.name == "nt"
    suffix = ""  # query and fragment of a file: URL, kept

    try:
        if (windows and _WIN_DRIVE_PATH.match(target)) or os.path.isabs(target):
            # Checked before the scheme: urlparse("D:\\x.html").scheme == "d".
            if windows and target[:2] in ("\\\\", "//"):
                return None, (f"Cannot navigate to {url}: only files inside the project "
                              "folder can be opened, not network shares.")
            path = target
        else:
            parsed = urlparse(target)
            if parsed.scheme.lower() == "file":
                path, error = _file_url_to_path(target)
                if error:
                    return None, error
                if parsed.query:
                    suffix += "?" + parsed.query
                if parsed.fragment:
                    suffix += "#" + parsed.fragment
            elif not parsed.scheme:
                path = os.path.join(workspace, target)
                if not os.path.lexists(path):
                    return None, None  # e.g. "example.com": answered as today
            else:
                return None, None
    except (ValueError, UnicodeDecodeError):
        return None, f"Cannot navigate to {url}: not a valid file path."

    try:
        resolved = os.path.realpath(path)
        workspace_real = os.path.realpath(workspace)
    except (OSError, ValueError):
        return None, f"Cannot navigate to {url}: not a valid file path."
    r, w = os.path.normcase(resolved), os.path.normcase(workspace_real)
    inside = r.startswith(w.rstrip(os.sep) + os.sep) and r != w
    if not inside:
        return None, (f"Cannot navigate to {url}: only files inside the project "
                      f"folder ({workspace}) can be opened.")
    if not os.path.exists(resolved):
        return None, (f"Cannot navigate to {url}: no such file in the project folder. "
                      "Only files inside the project folder can be opened.")
    if not os.path.isfile(resolved):
        return None, (f"Cannot navigate to {url}: not a file. Only files inside the "
                      "project folder can be opened.")
    return Path(resolved).as_uri() + suffix, None


def validate_url_pre_navigation(url: str, workspace: str | None = None) -> str | None:
    """Validate a URL before navigation. Returns None if allowed, or an error string if blocked.

    With ``workspace``, a file inside the project folder is also allowed
    (see ``resolve_workspace_file_url``); with ``None`` only http/https.
    """
    if workspace:
        file_url, error = resolve_workspace_file_url(url, workspace)
        if error:
            return error
        if file_url:
            return None
    try:
        parsed = urlparse(url)
    except Exception:
        return "Invalid URL format."

    if not parsed.scheme:
        return "Invalid URL format."

    if parsed.scheme not in ("http", "https"):
        return f"Cannot navigate to {url}: only http/https URLs are allowed."

    if not parsed.netloc:
        return "Invalid URL format."

    hostname = parsed.hostname or ""
    if not hostname:
        return "Invalid URL format."

    # Check if hostname is a literal IP
    literal_ip = _extract_host_ip(hostname)
    if literal_ip is not None:
        if _is_private_ip(literal_ip):
            return f"Cannot navigate to {url}: private/internal addresses are blocked."
        return None

    # DNS resolution check for hostnames
    try:
        addrinfos = socket.getaddrinfo(hostname, None)
    except socket.gaierror:
        # DNS failure — let Playwright handle the error naturally
        return None

    resolved_ips = {info[4][0] for info in addrinfos}
    if resolved_ips and all(_is_private_ip(ip) for ip in resolved_ips):
        return f"Cannot navigate to {url}: hostname resolves to a private address."

    return None


def validate_url_post_navigation(final_url: str, workspace: str | None = None) -> str | None:
    """Validate the final URL after redirects. Returns None if allowed, or an error string if blocked.

    With ``workspace``, a final ``file:`` URL is allowed only when it is a
    file inside the project folder. Callers pass ``workspace`` only when the
    navigation itself started at a project file, so an http page that ends on
    a ``file:`` URL is refused.
    """
    try:
        parsed = urlparse(final_url)
    except Exception:
        return f"Navigation was redirected to a blocked address ({final_url}). The target site may have an open redirect vulnerability."

    if workspace and parsed.scheme.lower() == "file":
        file_url, error = resolve_workspace_file_url(final_url, workspace)
        if file_url and not error:
            return None
        return f"Navigation was redirected to a blocked address ({final_url}). Only files inside the project folder can be opened."

    if not parsed.scheme or not parsed.netloc:
        return f"Navigation was redirected to a blocked address ({final_url}). The target site may have an open redirect vulnerability."

    hostname = parsed.hostname or ""
    if not hostname:
        return f"Navigation was redirected to a blocked address ({final_url}). The target site may have an open redirect vulnerability."

    literal_ip = _extract_host_ip(hostname)
    if literal_ip is not None:
        if _is_private_ip(literal_ip):
            return f"Navigation was redirected to a blocked address ({final_url}). The target site may have an open redirect vulnerability."
        return None

    try:
        addrinfos = socket.getaddrinfo(hostname, None)
    except socket.gaierror:
        return None

    resolved_ips = {info[4][0] for info in addrinfos}
    if resolved_ips and all(_is_private_ip(ip) for ip in resolved_ips):
        return f"Navigation was redirected to a blocked address ({final_url}). The target site may have an open redirect vulnerability."

    return None


def wrap_untrusted_content(content: str, source_url: str) -> str:
    """Wrap browser-fetched content with untrusted content markers."""
    return (
        f"[BROWSER CONTENT \u2014 UNTRUSTED \u2014 from: {source_url}]\n"
        f"{content}\n"
        f"[/BROWSER CONTENT]"
    )


def detect_secrets(text: str) -> list[str]:
    """Find all <secret:KEY> patterns in text. Return list of KEY names."""
    return SECRET_PATTERN.findall(text)


def substitute_secrets(text: str, resolver: "Callable[[str], str]") -> str:
    """Replace each <secret:KEY> with the actual value via resolver callable."""

    def replacer(match: re.Match) -> str:
        key = match.group(1)
        value = resolver(key)
        if value is None:
            raise ValueError(
                f"Unknown secret token '<secret:{key}>'. Secret tokens must "
                "have the form <secret:name.field> and come from a "
                "request_credential call — use exactly the tokens it returns; "
                "do not construct token names."
            )
        return value

    return SECRET_PATTERN.sub(replacer, text)
