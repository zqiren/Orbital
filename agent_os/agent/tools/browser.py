# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""BrowserTool — async browser automation tool with 23 action handlers.

Dispatches browser actions via Playwright through BrowserManager,
translates errors to human-friendly messages, handles batching,
captures screenshots, and wraps results with safety.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from collections import OrderedDict, namedtuple
from dataclasses import asdict
from urllib.parse import quote_plus as _url_encode

from .base import Tool, ToolResult
from .browser_refs import serialize_snapshot, resolve_ref, RefMap, SnapshotStats
from .browser_safety import (
    resolve_workspace_file_url,
    validate_url_pre_navigation,
    validate_url_post_navigation,
    wrap_untrusted_content,
    LEFTOVER_SECRET_ERROR,
    detect_secrets,
    has_leftover_secret_marker,
    substitute_secrets,
)

logger = logging.getLogger(__name__)


def _pre_navigation_check(url: str, workspace: str | None) -> tuple[str | None, str | None, bool]:
    """The check navigate, fetch and tab_new run before opening ``url``.

    Returns ``(url_to_open, error, is_local_file)``. A file inside the project
    folder resolves to its ``file://`` URL; anything else goes through the
    http/https rules unchanged. Blocking (DNS, file stats): run it in a thread.
    """
    file_url, error = resolve_workspace_file_url(url, workspace)
    if error:
        return None, error, True
    if file_url:
        return file_url, None, True
    error = validate_url_pre_navigation(url)
    if error:
        return None, error, False
    return url, None, False


async def _get_ax_tree(page) -> dict | None:
    """Get the accessibility tree as a dict using CDP.

    Playwright >= 1.49 removed page.accessibility.snapshot(). This function
    uses the Chrome DevTools Protocol to retrieve the full accessibility tree
    and convert it into the same dict structure that serialize_snapshot expects.
    """
    try:
        client = await page.context.new_cdp_session(page)
        result = await client.send("Accessibility.getFullAXTree")
        await client.detach()
    except Exception:
        return None

    nodes = result.get("nodes", [])
    if not nodes:
        return None

    node_map = {n["nodeId"]: n for n in nodes}

    def _build(node_id: str) -> dict | None:
        n = node_map.get(node_id)
        if not n:
            return None
        if n.get("ignored"):
            children = []
            for cid in n.get("childIds", []):
                child = _build(cid)
                if child:
                    children.append(child)
            if len(children) == 1:
                return children[0]
            if children:
                return {"role": "generic", "children": children}
            return None

        role_val = n.get("role", {}).get("value", "")
        # Skip internal Chrome text nodes
        if role_val in ("StaticText", "InlineTextBox"):
            return None

        entry: dict = {
            "role": role_val,
            "name": n.get("name", {}).get("value") or None,
        }
        props = {}
        for p in n.get("properties", []):
            pval = p.get("value", {})
            if isinstance(pval, dict):
                props[p["name"]] = pval.get("value", "")
            else:
                props[p["name"]] = pval
        if "level" in props:
            entry["level"] = props["level"]
        if "checked" in props:
            entry["checked"] = props["checked"] == "true"
        if "pressed" in props:
            entry["pressed"] = props["pressed"] == "true"
        if "value" in props:
            entry["value"] = props["value"]

        children = []
        for cid in n.get("childIds", []):
            child = _build(cid)
            if child:
                children.append(child)
        if children:
            entry["children"] = children
        return entry

    root = _build(nodes[0]["nodeId"]) if nodes else None
    return root


# Screenshot dedup (spec 066 phase 1a). The same unchanged page is captured
# over and over — one worker stored one image 43 times. Per screenshot folder,
# remember the hash of each file THIS process captured (bounded like the
# folder's own 50-file retention); a new capture with identical bytes is
# dropped and the result points at the stored copy. Files that existed before
# this process started are never reused or removed.
_SEEN_SCREENSHOTS: dict[str, OrderedDict] = {}
_SEEN_PER_DIR = 64


def _file_bytes(path) -> bytes | None:
    try:
        with open(path, "rb") as f:
            return f.read()
    except (OSError, TypeError, ValueError):
        return None


def _dedup_screenshot(path: str) -> str:
    """Return the path to keep for a just-captured screenshot at ``path``."""
    data = _file_bytes(path)
    if data is None:
        return path  # nothing on disk (failed/mocked capture) — pass through
    digest = hashlib.sha256(data).hexdigest()
    seen = _SEEN_SCREENSHOTS.setdefault(os.path.dirname(path), OrderedDict())
    prior = seen.get(digest)
    if prior is not None and prior != path and _file_bytes(prior) == data:
        try:
            os.remove(path)
        except OSError:
            return path
        seen.move_to_end(digest)
        return prior
    seen[digest] = path
    seen.move_to_end(digest)
    while len(seen) > _SEEN_PER_DIR:
        seen.popitem(last=False)
    return path


BROWSER_WRITE_ACTIONS = frozenset({
    "click", "type", "fill", "press", "hover", "select",
    "drag", "upload_file",
})

BROWSER_OBSERVATION_ACTIONS = frozenset({
    "snapshot", "screenshot", "extract", "search_page", "wait",
    "go_back", "go_forward", "scroll", "navigate", "reload",
    "tab_new", "tab_switch", "tab_close", "done", "pdf",
    "search", "fetch",
})

_EXTRACT_MAX_CHARS = 10_000
_WAIT_TIMEOUT_MS = 30_000
BROWSER_ACTION_TIMEOUT = 60

# JS to extract Google search results.
# NOTE: Google changes DOM structure regularly. If extraction returns empty,
# the agent can fall back to navigate → snapshot → read accessibility tree.
_SEARCH_EXTRACT_JS = """
() => {
    const results = [];
    // Google organic results
    const items = document.querySelectorAll('div.g');
    for (const item of items) {
        const titleEl = item.querySelector('h3');
        const linkEl = item.querySelector('a[href]');
        const snippetEl = item.querySelector('[data-sncf], .VwiC3b, [style*="-webkit-line-clamp"]');
        if (titleEl && linkEl) {
            results.push({
                title: titleEl.textContent || '',
                url: linkEl.href || '',
                snippet: snippetEl ? snippetEl.textContent || '' : '',
            });
        }
    }
    return results.slice(0, 10);
}
"""

# JS to extract readable text content from a page.
_FETCH_EXTRACT_JS = """
() => {
    // Remove non-content elements
    const remove = ['script', 'style', 'nav', 'footer', 'header', 'aside', 'noscript'];
    for (const tag of remove) {
        document.querySelectorAll(tag).forEach(el => el.remove());
    }
    // Try article/main first, fall back to body
    const main = document.querySelector('article') || document.querySelector('main') || document.body;
    return main ? main.innerText : '';
}
"""

# JS to extract Bing (cn.bing.com) organic results. Same {title,url,snippet}
# shape as the Google extractor so the result-formatting code stays
# engine-agnostic.
_BING_EXTRACT_JS = """
() => {
    const results = [];
    const items = document.querySelectorAll('li.b_algo');
    for (const item of items) {
        const titleEl = item.querySelector('h2 a, h2');
        const linkEl = item.querySelector('h2 a[href], a[href]');
        const snippetEl = item.querySelector('.b_caption p, .b_algoSlug, .b_lineclamp2, p');
        if (titleEl && linkEl) {
            results.push({
                title: titleEl.textContent || '',
                url: linkEl.href || '',
                snippet: snippetEl ? snippetEl.textContent || '' : '',
            });
        }
    }
    return results.slice(0, 10);
}
"""

# A search engine: display name, a "{q}"-templated query URL, the JS that
# extracts its organic results into the common {title,url,snippet} shape, and
# an optional CSS selector to wait for before extracting (for engines that
# hydrate results via JS after networkidle). None = extract immediately.
SearchEngine = namedtuple("SearchEngine", "name url_template extract_js results_selector")

# www.bing.com (not cn.bing.com): renders results when tested from outside
# China and, inside China, redirects to cn.bing.com/search — so it works
# without a VPN in both. setmkt forces the China market. Bing hydrates results
# via JS just after networkidle, hence the results_selector to wait for.
_GOOGLE = SearchEngine(
    "google", "https://www.google.com/search?q={q}", _SEARCH_EXTRACT_JS, None
)
_BING_CN = SearchEngine(
    "bing-cn",
    "https://www.bing.com/search?q={q}&setmkt=zh-CN",
    _BING_EXTRACT_JS,
    "li.b_algo",
)


def _is_china_locale(locale) -> bool:
    """True when the locale indicates mainland China, where ``www.google.com``
    is unreachable without a VPN.

    Traditional-Chinese regions (``zh-TW`` / ``zh-HK``) deliberately do NOT
    match — Google is reachable there, so they keep the default. Accepts both
    BCP-47 (``zh-CN``) and POSIX (``zh_CN``) separators, case-insensitively.
    """
    if not locale:
        return False
    norm = str(locale).replace("_", "-").lower()
    return norm == "zh" or norm.startswith("zh-cn") or norm.startswith("zh-hans")


def _pick_search_engine(locale) -> SearchEngine:
    """Auto-pick the primary search engine from the browser-detected locale.

    Mainland-China locales get Bing China (reachable without a VPN and
    scrapeable); every other (and unknown) locale keeps Google.
    """
    return _BING_CN if _is_china_locale(locale) else _GOOGLE


def _search_engine_order(locale) -> list:
    """Engines to try, in order: the locale-picked primary, then the OTHER
    engine as a fallback for when the primary is unreachable — e.g. google.com
    from mainland China without a VPN, or Bing when it's down.
    """
    primary = _pick_search_engine(locale)
    fallback = _GOOGLE if primary is _BING_CN else _BING_CN
    return [primary, fallback]


class BrowserTool(Tool):
    """Async browser automation tool with flat action-discriminated schema."""

    name = "browser"
    is_async = True
    description = (
        # 1109 R3: the retry advice, short. `_track_result` backs it: an
        # advisory note at 3 consecutive failures of one action and a hard
        # BLOCKED refusal at 5 for element actions (6235a11f).
        # 1203 batch 2: search/fetch are said here, not in a prompt block.
        "Full browser automation. search is a quick web search (top results); fetch "
        "returns the text of one URL without interactive browsing. For anything "
        "interactive, call snapshot to see the page, then target elements by ref. "
        "If an action fails twice, change approach (another URL, element, search or fetch); "
        "if a site blocks automation, tell the user and use other sources."
    )

    # Each parameter's description starts with the action(s) that read it
    # (the handlers below: ``args.get(...)`` per ``_action_<name>``).
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "navigate", "click", "type", "fill", "press", "hover",
                    "select", "scroll", "drag", "upload_file", "snapshot",
                    "screenshot", "extract", "search_page", "evaluate",
                    "go_back", "go_forward", "reload", "wait", "pdf",
                    "tab_new", "tab_switch", "tab_close", "done",
                    "search", "fetch",
                ],
            },
            "url": {"type": "string",
                    "description": "navigate, fetch: the URL, or a file in the project folder. "
                                   "tab_new: optional URL to open."},
            "query": {"type": "string", "description": "search: the search terms."},
            "ref": {"type": "string",
                    "description": "click, type, hover, select, upload_file, scroll: element ref "
                                   "from the latest snapshot (e.g. 'e5'); scroll brings it into view."},
            "text": {"type": "string",
                     "description": "type: text to enter (replaces the field's content). "
                                    "search_page: text to find. wait: text to wait for. "
                                    "done: your closing note."},
            "key": {"type": "string",
                    "description": "press: key or chord, e.g. 'Enter', 'Control+A'."},
            "value": {"type": "string", "description": "select: the option's value or label."},
            "direction": {"type": "string", "enum": ["up", "down", "left", "right"],
                          "description": "scroll: default down."},
            "amount": {"type": "integer",
                       "description": "scroll: steps of 100 px, default 3."},
            "fields": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"ref": {"type": "string"}, "value": {"type": "string"}},
                    "required": ["ref", "value"],
                },
                "description": "fill: several fields at once, [{ref, value}].",
            },
            "start_ref": {"type": "string", "description": "drag: ref of the element to drag."},
            "end_ref": {"type": "string", "description": "drag: ref of the element to drop on."},
            "file_path": {"type": "string",
                          "description": "upload_file: workspace file to upload (click the upload "
                                         "button first, or pass the file input's ref). pdf: leave "
                                         "unset to save under orbital/output/pdfs/."},
            "javascript": {"type": "string",
                           "description": "evaluate: JavaScript run in the page; its return "
                                          "value is returned."},
            "seconds": {"type": "number",
                        "description": "wait: seconds to sleep. Give wait one condition (seconds, "
                                       "text, text_gone, selector, url_pattern or load_state); "
                                       "each waits up to 30 s."},
            "text_gone": {"type": "string", "description": "wait: text to wait to disappear."},
            "selector": {"type": "string", "description": "wait: CSS selector to wait for."},
            "url_pattern": {"type": "string", "description": "wait: URL glob to wait for."},
            "load_state": {
                "type": "string",
                "enum": ["load", "domcontentloaded", "networkidle"],
                "description": "wait: page load state to wait for.",
            },
            "tab_id": {"type": "string",
                       "description": "tab_switch, tab_close: id returned by tab_new; tab_close "
                                      "without it closes the last tab."},
            "interactive_only": {"type": "boolean",
                                 "description": "snapshot: only interactive elements, for "
                                                "large pages."},
            "annotate": {"type": "boolean",
                         "description": "screenshot: draw the latest snapshot's refs on the image."},
            "actions": {
                "type": "array",
                "items": {"type": "object"},
                "description": 'batch: with action "batch", calls run in order, each shaped '
                               'like a single call, e.g. [{"action": "click", "ref": "e5"}, '
                               '{"action": "press", "key": "Enter"}].',
            },
        },
        "required": ["action"],
    }

    def __init__(
        self,
        browser_manager,
        project_id: str,
        workspace: str,
        autonomy_preset: str,
        screenshot_namespace: str = "default",
        user_credential_store=None,
        vision_enabled: bool = False,
        session_id: str | None = None,
    ):
        self._bm = browser_manager
        self._project_id = project_id
        # Spec 155 §5.4: the BrowserManager key for this tool's pages. A
        # manager session's tool gets its own (``page_scope``), so two
        # sessions of one project never drive the same tab; a worker scope
        # ("worker:…") or a session-less tool keeps the bare key.
        from agent_os.daemon_v2.browser_manager import page_scope
        self._scope = page_scope(project_id, session_id)
        self._workspace = workspace
        self._autonomy_preset = autonomy_preset
        # Namespace key for ``output/screenshots/<ns>/`` and the screenshot
        # counter — NOT a session_id (despite the old parameter name). Renamed
        # to disambiguate from F1/F2 session identifiers (see F7 audit).
        self._screenshot_namespace = screenshot_namespace
        self._vision_enabled = vision_enabled
        self._resolver = self._make_resolver(user_credential_store)
        self._action_failure_tracker: dict[str, list[str]] = {}

    async def _capture(self, page) -> str:
        """Capture a screenshot into this tool's namespace folder; an exact
        repeat of one already captured there is stored once (see
        ``_dedup_screenshot``)."""
        path = await self._bm.capture_screenshot(
            page, self._workspace, self._screenshot_namespace,
        )
        return _dedup_screenshot(path)

    def on_run_start(self) -> None:
        """Reset per-run state. Called by ToolRegistry.reset_run_state()."""
        self._action_failure_tracker = {}

    def _track_result(self, action: str, result: ToolResult) -> ToolResult:
        """Track consecutive failures per action and append advisory note at threshold."""
        is_success = self._is_successful_result(action, result)

        if is_success:
            self._action_failure_tracker.pop(action, None)
            return result

        tracker = self._action_failure_tracker.setdefault(action, [])
        summary = self._summarize_result(action, result)
        tracker.append(summary)

        consecutive = len(tracker)

        # HARD REFUSAL at 5+ failures — stop executing this action type
        if consecutive >= 5 and self._is_element_action(action):
            recent = "; ".join(tracker[-3:])
            self._action_failure_tracker.pop(action, None)  # Reset so agent can try later if strategy changes
            return ToolResult(
                content=(
                    f"BLOCKED: browser:{action} has failed {consecutive} consecutive times. "
                    f"This action is not working on this page. Recent failures: {recent}\n\n"
                    f"Do NOT retry {action} on this page. Instead:\n"
                    f"- Navigate directly to the target URL if you know it\n"
                    f"- Use search to find the content via a different route\n"
                    f"- Use fetch to read the page content as text\n"
                    f"- Report to the user that this content is not accessible via browser interaction\n\n"
                    f"If you need to interact with this page, try scroll to find different elements, "
                    f"or navigate away and come back."
                ),
                meta={"blocked_action": action, "failure_count": consecutive},
            )

        # Existing advisory at 3+ failures (kept as early warning)
        if consecutive >= 3:
            recent = "; ".join(tracker[-3:])
            content = result.content if isinstance(result.content, str) else str(result.content)
            result = ToolResult(
                content=content + (
                    f"\n\n[Note: browser:{action} has failed {consecutive} consecutive "
                    f"times this session. Recent results: {recent}. "
                    f"This action may not be working. Consider a different approach.]"
                ),
                meta=result.meta,
            )

        return result

    @staticmethod
    def _is_successful_result(action: str, result: ToolResult) -> bool:
        """Determine if a tool result represents success for the given action type."""
        content = result.content if isinstance(result.content, str) else str(result.content)
        meta = result.meta or {}

        if content.startswith("Error"):
            return False
        if "timed out" in content.lower():
            return False

        if action == "search":
            if meta.get("search_fallback"):
                return bool(content and len(content) > 100)
            if meta.get("result_count", 0) > 0:
                return True
            if "No results found" in content:
                return False
            return True

        if action == "navigate":
            return "Error" not in content
        if action in ("click", "type", "fill", "press", "select"):
            return "not found" not in content.lower() and "Error" not in content
        if action in ("snapshot", "screenshot"):
            return bool(content) and "empty" not in content.lower()

        return "Error" not in content

    @staticmethod
    def _summarize_result(action: str, result: ToolResult) -> str:
        """Extract a short failure summary from the result."""
        content = result.content if isinstance(result.content, str) else str(result.content)
        first_line = content.split("\n")[0][:80]
        return first_line

    @staticmethod
    def _is_element_action(action: str) -> bool:
        """Actions that target specific DOM elements."""
        return action in (
            "click", "type", "fill", "press", "hover",
            "select", "drag", "check", "uncheck", "upload_file",
        )

    @staticmethod
    def _make_resolver(store):
        """Build a callable that resolves secret keys like 'gmail.email' from the credential store."""
        if store is None:
            def _noop(key: str) -> str | None:
                return None
            return _noop

        def _resolve(key: str) -> str | None:
            if "." in key:
                name, field = key.split(".", 1)
                return store.get_value(name, field)
            return None
        return _resolve

    async def _collect_page_signals(self, page, requested_url: str | None = None) -> dict:
        """Collect objective page signals after navigation/snapshot."""
        signals = {}
        try:
            # Has password field
            signals["has_password_field"] = await page.evaluate(
                '!!document.querySelector("input[type=password]:not([hidden])")'
            )
            # Captcha detection
            captcha = await page.evaluate('''() => {
                const frames = document.querySelectorAll("iframe");
                for (const f of frames) {
                    const src = (f.src || "").toLowerCase();
                    if (src.includes("recaptcha")) return "recaptcha";
                    if (src.includes("hcaptcha")) return "hcaptcha";
                    if (src.includes("turnstile")) return "turnstile";
                }
                return null;
            }''')
            signals["has_captcha_iframe"] = captcha
            # Visible text snippet (first 200 chars)
            signals["visible_text_snippet"] = (await page.evaluate(
                '(document.body && document.body.innerText || "").substring(0, 200)'
            )) or ""
            # Input and form counts
            signals["input_count"] = await page.evaluate(
                'document.querySelectorAll("input:not([type=hidden])").length'
            )
            signals["form_count"] = await page.evaluate(
                'document.querySelectorAll("form").length'
            )
            # Redirect detection
            current_url = page.url
            if requested_url:
                from urllib.parse import urlparse
                req_host = urlparse(requested_url).netloc
                cur_host = urlparse(current_url).netloc
                signals["was_redirected"] = req_host != cur_host or current_url != requested_url
                signals["redirected_from"] = requested_url if signals["was_redirected"] else None
            else:
                signals["was_redirected"] = False
                signals["redirected_from"] = None
            # HTTP status (not reliably available after page load, set None)
            signals["http_status"] = None
        except Exception:
            # If page is crashed or navigating, return partial signals
            pass
        return signals

    @staticmethod
    async def _wait_for_stable(page, timeout_ms: int = 5000) -> None:
        """Wait for networkidle to let JS-rendered content settle.

        Capped by timeout to avoid hanging on sites with persistent
        connections (WebSockets, analytics, long-polling).
        """
        try:
            await page.wait_for_load_state("networkidle", timeout=timeout_ms)
        except Exception:
            pass  # partial page is better than failing

    async def execute(self, **arguments) -> ToolResult:
        action = arguments.get("action", "")
        # `is True`: warmup_active is a real bool on BrowserManager; the strict
        # check keeps spec-less mock managers (truthy auto-attrs) inert.
        if self._bm.warmup_active is True:
            # The headed sign-in browser holds the shared profile — any launch
            # attempt would fail and mislead the agent into "install Chrome".
            return ToolResult(
                content=(
                    "Browser is temporarily unavailable: the user has a sign-in "
                    "browser window open, and it holds the shared browser profile. "
                    "It becomes available again once they finish and fully quit "
                    "that window. Ask the user to close the sign-in browser, or "
                    "continue without the browser."
                ),
                meta={"error": "signin_in_progress", "action": action},
            )
        if action == "batch":
            return await self._execute_batch(arguments.get("actions", []))
        return await self._dispatch(action, arguments)

    # Alias so callers using the old name still work
    execute_async = execute

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    async def _dispatch(self, action: str, args: dict) -> ToolResult:
        try:
            handler = getattr(self, f"_action_{action}", None)
            if handler is None:
                return ToolResult(content=f"Unknown browser action: {action}")
            result = await asyncio.wait_for(handler(args), timeout=BROWSER_ACTION_TIMEOUT)
            return self._track_result(action, result)
        except asyncio.TimeoutError:
            result = ToolResult(
                content=f"Browser action '{action}' timed out after {BROWSER_ACTION_TIMEOUT}s. "
                        f"The page may be unresponsive or waiting for user interaction.",
                meta={"error": "timeout", "action": action}
            )
            return self._track_result(action, result)
        except Exception as e:
            result = self._translate_error(e, action, args)
            return self._track_result(action, result)

    # ------------------------------------------------------------------
    # Navigation actions
    # ------------------------------------------------------------------

    async def _action_navigate(self, args: dict) -> ToolResult:
        url = args.get("url", "")
        # getaddrinfo blocks; off the event loop (spec 171 A1).
        target, error, local = await asyncio.to_thread(
            _pre_navigation_check, url, self._workspace)
        if error:
            return ToolResult(content=error)

        page = await self._bm.get_page(self._scope)
        await page.goto(target, wait_until="domcontentloaded", timeout=30000)
        await self._wait_for_stable(page, timeout_ms=10000)

        final_url = page.url
        # A final file: URL passes only when the navigation began at a
        # project file and still ends inside the project folder.
        error = await asyncio.to_thread(
            validate_url_post_navigation, final_url, self._workspace if local else None)
        if error:
            await page.goto("about:blank")
            return ToolResult(content=error)

        self._bm.clear_ref_map(self._scope, id(page))
        title = await page.title()
        screenshot_path = await self._capture(page)
        signals = await self._collect_page_signals(page, url)

        # Blocker detection: flag pages requiring authentication or verification
        is_blocker = bool(
            signals.get("has_password_field") or signals.get("has_captcha_iframe")
        )
        if is_blocker:
            return ToolResult(
                content=f"Navigated to: {title} ({final_url}) — ⚠ Page appears to require authentication or verification.",
                meta={"url": final_url, "title": title, "screenshot_path": screenshot_path,
                      "page_signals": signals, "blocker_detected": True},
            )

        return ToolResult(
            content=f"Navigated to: {title} ({final_url})",
            meta={"url": final_url, "title": title, "screenshot_path": screenshot_path,
                  "page_signals": signals},
        )

    async def _action_go_back(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)
        await page.go_back()
        await self._wait_for_stable(page, timeout_ms=10000)
        self._bm.clear_ref_map(self._scope, id(page))
        url = page.url
        title = await page.title()
        screenshot_path = await self._capture(page)
        return ToolResult(
            content=f"Went back to: {title} ({url})",
            meta={"url": url, "title": title, "screenshot_path": screenshot_path},
        )

    async def _action_go_forward(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)
        await page.go_forward()
        await self._wait_for_stable(page, timeout_ms=10000)
        self._bm.clear_ref_map(self._scope, id(page))
        url = page.url
        title = await page.title()
        screenshot_path = await self._capture(page)
        return ToolResult(
            content=f"Went forward to: {title} ({url})",
            meta={"url": url, "title": title, "screenshot_path": screenshot_path},
        )

    async def _action_reload(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)
        await page.reload()
        await self._wait_for_stable(page, timeout_ms=10000)
        self._bm.clear_ref_map(self._scope, id(page))
        url = page.url
        title = await page.title()
        screenshot_path = await self._capture(page)
        return ToolResult(
            content=f"Reloaded: {title} ({url})",
            meta={"url": url, "title": title, "screenshot_path": screenshot_path},
        )

    # ------------------------------------------------------------------
    # Interaction actions
    # ------------------------------------------------------------------

    async def _action_click(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)
        ref_map = self._bm.get_ref_map(self._scope, id(page))
        if not ref_map:
            return ToolResult(content="No snapshot taken yet. Run snapshot first to see the page.")
        locator = await resolve_ref(ref_map, args.get("ref", ""), page)
        if args.get("double_click"):
            await locator.dblclick()
        else:
            await locator.click()
        await self._wait_for_stable(page)
        screenshot_path = await self._capture(page)
        return ToolResult(
            content=f"Clicked element ref={args.get('ref', '')}",
            meta={"url": page.url, "title": await page.title(), "screenshot_path": screenshot_path},
        )

    async def _action_type(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)
        ref_map = self._bm.get_ref_map(self._scope, id(page))
        if not ref_map:
            return ToolResult(content="No snapshot taken yet. Run snapshot first to see the page.")
        locator = await resolve_ref(ref_map, args.get("ref", ""), page)
        text = args.get("text", "")
        display_text = text
        if detect_secrets(text):
            text = substitute_secrets(text, self._resolver)
        if has_leftover_secret_marker(text):
            return ToolResult(content=LEFTOVER_SECRET_ERROR)
        await locator.fill(text)
        await self._wait_for_stable(page)
        screenshot_path = await self._capture(page)
        return ToolResult(
            content=f"Typed '{display_text}' into element",
            meta={"url": page.url, "title": await page.title(), "screenshot_path": screenshot_path},
        )

    async def _action_fill(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)
        ref_map = self._bm.get_ref_map(self._scope, id(page))
        if not ref_map:
            return ToolResult(content="No snapshot taken yet. Run snapshot first.")
        # Loud shape validation (F1): a missing/empty/malformed `fields` arg
        # must be an explicit error, never a "Filled 0 fields" success-looking
        # no-op. Error text references entry KEYS only — values may contain
        # substituted secrets and must never be echoed.
        shape_help = (
            "Error: fill requires fields=[{ref, value}, ...] — a non-empty "
            "list of objects, each with 'ref' (element ref from snapshot) "
            "and 'value' (the text to fill in). "
        )
        fields = args.get("fields")
        if not isinstance(fields, list) or not fields:
            got = (
                "Got no 'fields' argument." if fields is None
                else "Got an empty list." if isinstance(fields, list)
                else f"Got {type(fields).__name__} instead of a list."
            )
            return ToolResult(content=shape_help + got)
        malformed = [
            (i, sorted(f.keys()) if isinstance(f, dict) else type(f).__name__)
            for i, f in enumerate(fields)
            if not isinstance(f, dict) or "ref" not in f or "value" not in f
        ]
        if malformed:
            details = "; ".join(
                f"entry {i} has keys {shape}" if isinstance(shape, list)
                else f"entry {i} is a {shape}, not an object"
                for i, shape in malformed
            )
            return ToolResult(content=shape_help + f"Malformed entries: {details}.")
        results = []
        for field in fields:
            try:
                locator = await resolve_ref(ref_map, field["ref"], page)
                value = field["value"]
                display_value = value
                if detect_secrets(value):
                    value = substitute_secrets(value, self._resolver)
                if has_leftover_secret_marker(value):
                    results.append(f"  {field['ref']}: {LEFTOVER_SECRET_ERROR}")
                    continue
                await locator.fill(value)
                results.append(f"  {field['ref']}: filled with '{display_value}'")
            except Exception as e:
                results.append(
                    f"  {field['ref']}: ERROR — "
                    f"{self._translate_error_message(e, {'ref': field['ref']})}"
                )
        await self._wait_for_stable(page)
        screenshot_path = await self._capture(page)
        return ToolResult(
            content=f"Filled {len(fields)} fields:\n" + "\n".join(results),
            meta={"url": page.url, "title": await page.title(), "screenshot_path": screenshot_path},
        )

    async def _action_press(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)
        key = args.get("key", "")
        await page.keyboard.press(key)
        await self._wait_for_stable(page)
        screenshot_path = await self._capture(page)
        return ToolResult(
            content=f"Pressed key: {key}",
            meta={"url": page.url, "title": await page.title(), "screenshot_path": screenshot_path},
        )

    async def _action_hover(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)
        ref_map = self._bm.get_ref_map(self._scope, id(page))
        if not ref_map:
            return ToolResult(content="No snapshot taken yet. Run snapshot first to see the page.")
        locator = await resolve_ref(ref_map, args.get("ref", ""), page)
        await locator.hover()
        screenshot_path = await self._capture(page)
        return ToolResult(
            content=f"Hovered over element ref={args.get('ref', '')}",
            meta={"url": page.url, "title": await page.title(), "screenshot_path": screenshot_path},
        )

    async def _action_select(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)
        ref_map = self._bm.get_ref_map(self._scope, id(page))
        if not ref_map:
            return ToolResult(content="No snapshot taken yet. Run snapshot first to see the page.")
        locator = await resolve_ref(ref_map, args.get("ref", ""), page)
        value = args.get("value", "")
        await locator.select_option(value)
        await self._wait_for_stable(page)
        screenshot_path = await self._capture(page)
        return ToolResult(
            content=f"Selected '{value}' in element ref={args.get('ref', '')}",
            meta={"url": page.url, "title": await page.title(), "screenshot_path": screenshot_path},
        )

    async def _action_scroll(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)
        ref = args.get("ref")
        if ref:
            ref_map = self._bm.get_ref_map(self._scope, id(page))
            if not ref_map:
                return ToolResult(content="No snapshot taken yet. Run snapshot first to see the page.")
            locator = await resolve_ref(ref_map, ref, page)
            await locator.scroll_into_view_if_needed()
        else:
            direction = args.get("direction", "down")
            amount = args.get("amount", 3)
            pixels = amount * 100
            dx, dy = 0, 0
            if direction == "down":
                dy = pixels
            elif direction == "up":
                dy = -pixels
            elif direction == "right":
                dx = pixels
            elif direction == "left":
                dx = -pixels
            await page.mouse.wheel(dx, dy)
        screenshot_path = await self._capture(page)
        return ToolResult(
            content=f"Scrolled {args.get('direction', 'down')}",
            meta={"url": page.url, "title": await page.title(), "screenshot_path": screenshot_path},
        )

    async def _action_drag(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)
        ref_map = self._bm.get_ref_map(self._scope, id(page))
        if not ref_map:
            return ToolResult(content="No snapshot taken yet. Run snapshot first to see the page.")
        start_locator = await resolve_ref(ref_map, args.get("start_ref", ""), page)
        end_locator = await resolve_ref(ref_map, args.get("end_ref", ""), page)
        await start_locator.drag_to(end_locator)
        await self._wait_for_stable(page)
        screenshot_path = await self._capture(page)
        return ToolResult(
            content=f"Dragged from ref={args.get('start_ref', '')} to ref={args.get('end_ref', '')}",
            meta={"url": page.url, "title": await page.title(), "screenshot_path": screenshot_path},
        )

    def _resolve_upload_path(self, file_path: str) -> str | None:
        """Resolve file_path to an absolute path within the workspace.

        Accepts both relative paths and absolute paths (if within workspace).
        Returns None if outside workspace.
        """
        if os.path.isabs(file_path):
            resolved = os.path.realpath(file_path)
        else:
            resolved = os.path.realpath(os.path.join(self._workspace, file_path))
        workspace_real = os.path.realpath(self._workspace)
        if not resolved.startswith(workspace_real + os.sep) and resolved != workspace_real:
            return None
        return resolved

    async def _action_upload_file(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)
        file_path = args.get("file_path", "")

        # 1. Path validation (workspace confinement)
        resolved = self._resolve_upload_path(file_path)
        if resolved is None:
            return ToolResult(
                content=f"Error: file path outside workspace: {file_path}. "
                        f"Only files within the project workspace can be uploaded."
            )
        if not os.path.isfile(resolved):
            return ToolResult(content=f"Error: file not found: {file_path}")

        # 2. Check for pending FileChooser (from a prior click on upload button)
        chooser = self._bm.consume_file_chooser(self._scope)
        if chooser:
            await chooser.set_files(resolved)
            await self._wait_for_stable(page)
            screenshot_path = await self._capture(page)
            return ToolResult(
                content=f"Uploaded {os.path.basename(resolved)} via file chooser",
                meta={"url": page.url, "title": await page.title(),
                      "screenshot_path": screenshot_path},
            )

        # 3. Fallback: locator-based upload (for hidden <input type="file">)
        ref = args.get("ref", "")
        if not ref:
            return ToolResult(
                content="Error: no pending file chooser and no ref provided. "
                        "Click the upload button first, then call upload_file."
            )
        ref_map = self._bm.get_ref_map(self._scope, id(page))
        if not ref_map:
            return ToolResult(content="No snapshot taken yet. Run snapshot first.")
        locator = await resolve_ref(ref_map, ref, page)
        await locator.set_input_files(resolved)
        await self._wait_for_stable(page)
        screenshot_path = await self._capture(page)
        return ToolResult(
            content=f"Uploaded {os.path.basename(resolved)} to input ref={ref}",
            meta={"url": page.url, "title": await page.title(),
                  "screenshot_path": screenshot_path},
        )

    # ------------------------------------------------------------------
    # Observation actions
    # ------------------------------------------------------------------

    async def _action_snapshot(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)
        interactive_only = args.get("interactive_only", False)
        ax_tree = await _get_ax_tree(page)
        text, ref_map, stats = serialize_snapshot(ax_tree, interactive_only=interactive_only)
        self._bm.store_ref_map(self._scope, id(page), ref_map)
        url = page.url
        wrapped = wrap_untrusted_content(text, url) if text else "(empty page)"
        signals = await self._collect_page_signals(page)
        return ToolResult(
            content=wrapped,
            meta={"url": url, "title": await page.title(), "snapshot_stats": asdict(stats),
                  "page_signals": signals},
        )

    async def _action_screenshot(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)
        annotate = args.get("annotate", False)
        if annotate:
            screenshot_path = await self._annotate_screenshot(page)
            if not screenshot_path:
                screenshot_path = await self._capture(page)
        else:
            screenshot_path = await self._capture(page)
        signals = await self._collect_page_signals(page)
        title = await page.title()
        url = page.url

        # Return multimodal content with embedded image for vision-capable models
        if self._vision_enabled:
            import base64
            try:
                with open(screenshot_path, "rb") as f:
                    img_data = base64.b64encode(f.read()).decode("ascii")
                content = [
                    {"type": "text", "text": f"Screenshot of {url}. Title: {title}"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_data}"}},
                ]
            except OSError:
                content = f"Screenshot saved to {screenshot_path}"
        else:
            content = f"Screenshot saved to {screenshot_path}"

        return ToolResult(
            content=content,
            meta={"url": url, "title": title, "screenshot_path": screenshot_path,
                  "page_signals": signals},
        )

    async def _action_extract(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)
        text = await page.inner_text("body")
        if len(text) > _EXTRACT_MAX_CHARS:
            text = text[:_EXTRACT_MAX_CHARS] + "\n[TRUNCATED at 10,000 characters]"
        url = page.url
        wrapped = wrap_untrusted_content(text, url)
        return ToolResult(
            content=wrapped,
            meta={"url": url, "title": await page.title()},
        )

    async def _action_search_page(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)
        query = args.get("text", "").lower()
        if not query:
            return ToolResult(content="No search query provided.")

        ref_map = self._bm.get_ref_map(self._scope, id(page))
        matches = []
        if ref_map:
            for ref_id, entry in ref_map.items():
                name = entry.name or ""
                if query in name.lower():
                    matches.append(f"  [ref={ref_id}] {entry.role} \"{name}\"")

        if matches:
            return ToolResult(content=f"Found {len(matches)} matching elements:\n" + "\n".join(matches))

        body_text = await page.inner_text("body")
        idx = body_text.lower().find(query)
        if idx >= 0:
            start = max(0, idx - 50)
            end = min(len(body_text), idx + len(query) + 50)
            context = body_text[start:end]
            return ToolResult(content=f"Text found in page content: ...{context}...")

        return ToolResult(content=f"No matches found for '{args.get('text', '')}'")

    # ------------------------------------------------------------------
    # Web search / fetch (single-call, background tab)
    # ------------------------------------------------------------------

    async def _action_search(self, args: dict) -> ToolResult:
        query = args.get("query", "").strip()
        if not query:
            return ToolResult(content="Error: query is required for search action.")

        original_page = await self._bm.get_page(self._scope)

        # Detect the browser locale to pick the primary engine.
        # navigator.language reflects the locale the context was launched with.
        locale = None
        try:
            locale = await original_page.evaluate("() => navigator.language")
        except Exception:
            pass

        # Try the locale-picked engine, then fall back to the other one when the
        # primary is unreachable — e.g. google.com from mainland China without a
        # VPN (ERR_CONNECTION_CLOSED), or Bing when it's down. A reachable engine
        # that merely returns 0 results does NOT trigger cross-engine fallback;
        # it uses the per-engine accessibility-tree snapshot below.
        engines = _search_engine_order(locale)
        last_error = None
        for engine in engines:
            search_page = None
            try:
                search_url = engine.url_template.format(q=_url_encode(query))
                search_page = await original_page.context.new_page()

                await search_page.goto(search_url, wait_until="domcontentloaded", timeout=30000)
                try:
                    await search_page.wait_for_load_state("networkidle", timeout=10000)
                except Exception:
                    pass  # take what we have

                # Some engines (Bing) hydrate results via JS just after
                # networkidle; wait for the first result so extraction doesn't
                # fire on an empty container. On timeout we still extract +
                # use the AX-tree fallback below.
                if engine.results_selector:
                    try:
                        await search_page.wait_for_selector(
                            engine.results_selector, timeout=6000
                        )
                    except Exception:
                        pass

                results = await search_page.evaluate(engine.extract_js)

                if not results:
                    # Structured extraction failed (selectors may be stale).
                    # Fall back to accessibility tree of the already-loaded page.
                    try:
                        ax_tree = await _get_ax_tree(search_page)
                        if ax_tree:
                            text, _, _ = serialize_snapshot(ax_tree)
                            if text and text.strip():
                                await search_page.close()
                                search_page = None
                                await original_page.bring_to_front()
                                return ToolResult(
                                    content=(
                                        f"Search extraction returned 0 results (selectors may be stale). "
                                        f"Falling back to page snapshot:\n\n{text}"
                                    ),
                                    meta={"search_fallback": True, "query": query, "engine": engine.name},
                                )
                    except Exception:
                        pass  # If snapshot also fails, fall through to original path

                    await search_page.close()
                    search_page = None
                    await original_page.bring_to_front()
                    return ToolResult(
                        content=f"No results found for: {query}",
                        meta={"query": query, "engine": engine.name},
                    )

                await search_page.close()
                search_page = None
                await original_page.bring_to_front()

                formatted = []
                for i, r in enumerate(results[:10], 1):
                    title = r.get("title", "")
                    url = r.get("url", "")
                    snippet = r.get("snippet", "")
                    formatted.append(f"{i}. {title}\n   {url}\n   {snippet}")

                return ToolResult(
                    content=f"Search results for: {query}\n\n" + "\n\n".join(formatted),
                    meta={"query": query, "result_count": len(results), "engine": engine.name},
                )

            except Exception as e:
                # This engine was unreachable / errored mid-load. Clean up its
                # tab and try the next engine in the fallback order.
                last_error = e
                try:
                    if search_page is not None and not search_page.is_closed():
                        await search_page.close()
                except Exception:
                    pass

        # Every engine failed to load.
        try:
            await original_page.bring_to_front()
        except Exception:
            pass
        tried = " then ".join(e.name for e in engines)
        return ToolResult(content=f"Error searching (tried {tried}): {last_error}")

    async def _action_fetch(self, args: dict) -> ToolResult:
        url = args.get("url", "").strip()
        if not url:
            return ToolResult(content="Error: url is required for fetch action.")

        # getaddrinfo blocks; off the event loop (spec 171 A1, 3 of 6 hang dumps).
        target, error, _local = await asyncio.to_thread(
            _pre_navigation_check, url, self._workspace)
        if error:
            return ToolResult(content=f"Error: URL blocked: {error}")

        original_page = await self._bm.get_page(self._scope)

        # Spec 078: when the agent's current page is blank (fresh session, or
        # nothing opened yet), read the URL IN that page so the workspace
        # panel's live view shows what was read instead of a white page. A
        # page the agent is already using is left untouched — fetch keeps its
        # side tab and returns to it, as before.
        current_url = getattr(original_page, "url", "")
        in_place = isinstance(current_url, str) and current_url in ("", "about:blank")

        fetch_page = None
        try:
            fetch_page = original_page if in_place else await original_page.context.new_page()

            await fetch_page.goto(target, wait_until="domcontentloaded", timeout=30000)
            try:
                await fetch_page.wait_for_load_state("networkidle", timeout=10000)
            except Exception:
                pass

            text = await fetch_page.evaluate(_FETCH_EXTRACT_JS)

            if in_place:
                fetch_page = None  # it is the agent's page now; leave it open
            else:
                await fetch_page.close()
                fetch_page = None
                await original_page.bring_to_front()

            if not text or not text.strip():
                return ToolResult(content=f"No readable content extracted from {url}")

            if len(text) > 50000:
                text = text[:50000] + "\n[TRUNCATED at 50,000 characters]"

            return ToolResult(
                content=text,
                meta={"url": url, "chars": len(text)},
            )

        except Exception as e:
            try:
                if (fetch_page is not None and fetch_page is not original_page
                        and not fetch_page.is_closed()):
                    await fetch_page.close()
            except Exception:
                pass
            return ToolResult(content=f"Error fetching {url}: {str(e)}")

    async def _action_evaluate(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)
        javascript = args.get("javascript", "")
        result = await page.evaluate(javascript)
        await self._wait_for_stable(page)
        screenshot_path = await self._capture(page)
        content = str(result) if result is not None else "(no return value)"
        return ToolResult(
            content=f"JavaScript result: {content}",
            meta={"url": page.url, "title": await page.title(), "screenshot_path": screenshot_path},
        )

    # ------------------------------------------------------------------
    # Wait action (6 modes)
    # ------------------------------------------------------------------

    async def _action_wait(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)

        if "seconds" in args:
            await asyncio.sleep(args["seconds"])
            return ToolResult(content=f"Waited {args['seconds']} seconds.")

        if "text" in args:
            text = args["text"]
            await page.wait_for_selector(f"text={text}", timeout=_WAIT_TIMEOUT_MS)
            return ToolResult(content=f"Text '{text}' appeared on the page.")

        if "text_gone" in args:
            text = args["text_gone"]
            await page.wait_for_selector(f"text={text}", state="hidden", timeout=_WAIT_TIMEOUT_MS)
            return ToolResult(content=f"Text '{text}' disappeared from the page.")

        if "selector" in args:
            selector = args["selector"]
            await page.wait_for_selector(selector, timeout=_WAIT_TIMEOUT_MS)
            return ToolResult(content=f"Selector '{selector}' appeared on the page.")

        if "url_pattern" in args:
            pattern = args["url_pattern"]
            await page.wait_for_url(pattern, timeout=_WAIT_TIMEOUT_MS)
            return ToolResult(content=f"URL matched pattern '{pattern}'.")

        if "load_state" in args:
            state = args["load_state"]
            await page.wait_for_load_state(state, timeout=_WAIT_TIMEOUT_MS)
            return ToolResult(content=f"Page reached load state '{state}'.")

        return ToolResult(content="No wait condition specified. Provide seconds, text, text_gone, selector, url_pattern, or load_state.")

    # ------------------------------------------------------------------
    # PDF
    # ------------------------------------------------------------------

    async def _action_pdf(self, args: dict) -> ToolResult:
        page = await self._bm.get_page(self._scope)
        file_path = args.get("file_path")
        if not file_path:
            from agent_os.agent.project_paths import ProjectPaths
            pdf_dir = ProjectPaths(self._workspace).pdfs_dir
            os.makedirs(pdf_dir, exist_ok=True)
            title = await page.title()
            safe_title = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in (title or "page"))
            file_path = os.path.join(pdf_dir, f"{safe_title}.pdf")
        await page.pdf(path=file_path)
        return ToolResult(
            content=f"PDF saved to {file_path}",
            meta={"file_path": file_path},
        )

    # ------------------------------------------------------------------
    # Tab management
    # ------------------------------------------------------------------

    async def _action_tab_new(self, args: dict) -> ToolResult:
        url = args.get("url")
        if url:
            # Same check as navigate (BrowserManager.new_tab opens any URL).
            url, error, _local = await asyncio.to_thread(
                _pre_navigation_check, url, self._workspace)
            if error:
                return ToolResult(content=error)
        page = await self._bm.new_tab(self._scope, url)
        tab_id = str(id(page))
        page_url = page.url
        title = await page.title()
        return ToolResult(
            content=f"New tab opened (tab_id={tab_id}): {title} ({page_url})",
            meta={"tab_id": tab_id, "url": page_url, "title": title},
        )

    async def _action_tab_switch(self, args: dict) -> ToolResult:
        tab_id = args.get("tab_id", "")
        pages = await self._bm.get_all_pages(self._scope)
        for page in pages:
            if str(id(page)) == tab_id:
                await page.bring_to_front()
                title = await page.title()
                return ToolResult(
                    content=f"Switched to tab: {title} ({page.url})",
                    meta={"tab_id": tab_id, "url": page.url, "title": title},
                )
        return ToolResult(content=f"Tab {tab_id} not found. Use tab_new to open a new tab.")

    async def _action_tab_close(self, args: dict) -> ToolResult:
        tab_id = args.get("tab_id")
        pages = await self._bm.get_all_pages(self._scope)
        if tab_id:
            for page in pages:
                if str(id(page)) == tab_id:
                    await page.close()
                    return ToolResult(content=f"Closed tab {tab_id}.")
            return ToolResult(content=f"Tab {tab_id} not found.")
        elif pages:
            page = pages[-1]
            await page.close()
            return ToolResult(content="Closed current tab.")
        return ToolResult(content="No tabs to close.")

    # ------------------------------------------------------------------
    # Done
    # ------------------------------------------------------------------

    async def _action_done(self, args: dict) -> ToolResult:
        text = args.get("text", "Browser task complete.")
        return ToolResult(content=text)

    # ------------------------------------------------------------------
    # Annotated screenshot
    # ------------------------------------------------------------------

    async def _annotate_screenshot(self, page) -> str | None:
        """Inject element overlays, screenshot, remove overlays."""
        ref_map = self._bm.get_ref_map(self._scope, id(page))
        if not ref_map:
            return None

        await page.evaluate("""() => {
            const overlay = document.createElement('div');
            overlay.id = '__agent_os_annotation_overlay__';
            overlay.style.position = 'fixed';
            overlay.style.top = '0';
            overlay.style.left = '0';
            overlay.style.width = '100%';
            overlay.style.height = '100%';
            overlay.style.pointerEvents = 'none';
            overlay.style.zIndex = '999999';
            document.body.appendChild(overlay);
        }""")

        for ref_id, entry in ref_map.items():
            try:
                locator = await resolve_ref(ref_map, ref_id, page)
                box = await locator.bounding_box()
                if box:
                    await page.evaluate(
                        """([refId, x, y, w, h]) => {
                            const overlay = document.getElementById('__agent_os_annotation_overlay__');
                            const label = document.createElement('div');
                            label.style.cssText = `position:absolute;border:2px solid red;left:${x}px;top:${y}px;width:${w}px;height:${h}px;`;
                            const tag = document.createElement('span');
                            tag.textContent = refId;
                            tag.style.cssText = 'position:absolute;top:-16px;left:0;background:red;color:white;font-size:11px;padding:1px 3px;';
                            label.appendChild(tag);
                            overlay.appendChild(label);
                        }""",
                        [ref_id, box["x"], box["y"], box["width"], box["height"]],
                    )
            except Exception:
                continue

        screenshot_path = await self._capture(page)

        await page.evaluate("() => document.getElementById('__agent_os_annotation_overlay__')?.remove()")

        return screenshot_path

    # ------------------------------------------------------------------
    # Batch execution
    # ------------------------------------------------------------------

    async def _execute_batch(self, actions: list[dict]) -> ToolResult:
        results = []
        for i, action_args in enumerate(actions):
            action = action_args.get("action", "")

            if (self._autonomy_preset in ("check_in", "supervised")
                    and action in BROWSER_WRITE_ACTIONS):
                pending = actions[i:]
                results.append(
                    f"\n[PAUSED] Action '{action}' requires approval. "
                    f"{len(pending)} actions pending."
                )
                return ToolResult(
                    content="Batch execution:\n" + "\n".join(results),
                    meta={"pending_actions": pending, "paused_at_action": action},
                )

            result = await self._dispatch(action, action_args)
            results.append(f"  [{action}] {result.content[:100]}")

        return ToolResult(content="Batch execution:\n" + "\n".join(results))

    # ------------------------------------------------------------------
    # Error translation
    # ------------------------------------------------------------------

    ERROR_TRANSLATIONS = {
        "Timeout": "Page or element did not respond within the timeout period. The site may be slow.",
        "Target closed": "The page was closed. Use navigate to open a new page.",
        "frame was detached": "The page frame was removed. The page may have been redirected.",
    }

    def _invalidate_stale_ref(self, ref: str) -> None:
        """Remove a stale ref from the current RefMap.

        Called when an action against ``ref`` hits a "waiting for locator" /
        timeout error. Mutating the ref_map in place forces the next
        interaction to fail fast and snapshot before retrying.

        ``BrowserManager.get_ref_map()`` returns a live dict reference (not a
        copy), so ``del current_map[ref]`` removes the ref for subsequent
        calls. If the mock/stub doesn't expose the same object on repeat
        calls, we also mutate any accessible ``_page_state`` ref_maps as a
        best-effort fallback.
        """
        if not ref:
            return
        try:
            # Primary: fetch the live ref_map via the public getter and
            # mutate in place. We probe any page_state that exists for this
            # project so we don't need to re-await get_page() from a sync
            # context.
            page_state = getattr(self._bm, "_page_state", None)
            if isinstance(page_state, dict):
                for state in page_state.values():
                    rm = getattr(state, "ref_map", None)
                    if isinstance(rm, dict) and ref in rm:
                        del rm[ref]
        except Exception:
            pass

        # Fallback for tests/mocks that return a single dict from get_ref_map
        # without exposing ``_page_state``. We pass sentinel values because
        # the signature requires them, but mocks typically ignore args.
        try:
            getter = getattr(self._bm, "get_ref_map", None)
            if callable(getter):
                rm = getter(self._scope, 0)
                if isinstance(rm, dict) and ref in rm:
                    del rm[ref]
        except Exception:
            pass

    def _translate_error(self, error: Exception, action: str, args: dict) -> ToolResult:
        msg = str(error)
        if "strict mode violation" in msg.lower():
            return ToolResult(content="Multiple elements matched. Run snapshot to see current refs.")
        if "waiting for locator" in msg.lower() or "timeout" in msg.lower():
            ref = args.get("ref", "")
            # Invalidate the stale ref so the agent is forced to re-snapshot
            # before retrying. Non-timeout errors (strict mode, overlay) do
            # NOT hit this branch, so they correctly leave the map untouched.
            self._invalidate_stale_ref(ref)
            return ToolResult(
                content=(
                    f"Element ref {ref} did not become actionable. "
                    f"This element may be disabled, hidden, or removed by page scripts. "
                    f"Try a different element or approach. Run snapshot to get fresh refs."
                )
            )
        if "intercept" in msg.lower() or "pointer" in msg.lower():
            return ToolResult(
                content="Element blocked by overlay or modal. Try dismissing the overlay first (close button or Escape key)."
            )
        for pattern, translation in self.ERROR_TRANSLATIONS.items():
            if pattern.lower() in msg.lower():
                return ToolResult(content=translation)
        return ToolResult(
            content=f"Browser action '{action}' failed: {msg[:200]}. Try a different approach or run snapshot to see current page state."
        )

    def _translate_error_message(self, error: Exception, args: dict | None = None) -> str:
        """Short error message for inline use (e.g., in fill results).

        Accepts optional ``args`` so callers like ``_action_fill`` can pass
        the per-field ``{"ref": "..."}`` dict through to ``_translate_error``.
        That lets timeout errors on a specific field invalidate just that
        ref in the live ref_map.
        """
        result = self._translate_error(error, "", args or {})
        return result.content[:100]
