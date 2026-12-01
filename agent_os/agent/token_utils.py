# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Token estimation utilities shared across context, session and memory.

One estimator (``estimate_text_tokens``) for every budget the daemon keeps:
the Layer-1 memory budgets and their injected view, the over-budget trigger,
the sliding window and the compaction projection. ASCII counts a quarter of
a token per character, exactly the ``len / 4`` this codebase always used, so
English text and the prefix bytes built from it are unchanged. Every other
character counts one token: Chinese, Japanese and Korean run at roughly one
token per character, where ``len / 4`` read a Chinese file as a quarter of
its real size (1130 item 1). The estimate is additive per character, so the
cost of a joined text is the sum of the costs of its lines.
"""

from __future__ import annotations

import json


def estimate_text_tokens(text: str | None) -> float:
    """Estimated tokens in ``text``: ASCII ``/ 4``, any other character 1."""
    if not text:
        return 0.0
    n = len(text)
    if text.isascii():
        return n / 4
    ascii_chars = len(text.encode("ascii", "ignore"))
    return ascii_chars / 4 + (n - ascii_chars)


def _json_tokens(value) -> float:
    # ensure_ascii=False: a Chinese character is one character for the
    # estimator, not a six-character \\uXXXX escape (ASCII JSON is the same
    # bytes either way).
    return estimate_text_tokens(json.dumps(value, ensure_ascii=False))


def estimate_message_tokens(msg: dict) -> float:
    """Estimate token count for a message, handling multimodal content correctly.

    For detail:low images, count 85 tokens flat instead of len(base64)/4.
    """
    content = msg.get("content")
    if isinstance(content, list):
        tokens = 0.0
        for block in content:
            if isinstance(block, dict):
                if block.get("type") in ("image_url", "image"):
                    tokens += 85  # detail:low = 85 tokens flat
                elif block.get("type") == "text":
                    tokens += estimate_text_tokens(block.get("text", ""))
                else:
                    tokens += _json_tokens(block)
            else:
                tokens += estimate_text_tokens(str(block))
        # Add overhead for role, meta, etc.
        msg_copy = {k: v for k, v in msg.items() if k != "content"}
        tokens += _json_tokens(msg_copy)
        return tokens
    return _json_tokens(msg)
