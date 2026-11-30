# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""1130 item 1: one token estimator for memory budgets, the over-budget
trigger, the injected view and the context/compaction estimate.

ASCII-only text keeps today's ``len / 4`` exactly (English projects and the
bytes of their prefix do not move); every non-ASCII character counts as one
token, which is about right for Chinese, Japanese and Korean (roughly one
token per character) where ``len / 4`` read a Chinese file as a quarter of
its real size.
"""

from __future__ import annotations

import json

from agent_os.agent import memory_entries as M
from agent_os.agent import token_utils as T
from agent_os.agent.context import ContextManager


ASCII_SAMPLES = [
    "",
    "a",
    "- Vite over CRA because the build is faster.\n  detail line\n",
    "x" * 4001,
    "# INDEX\n\n- agent_output/ - reports\n- src/ - code {braces} \"quotes\" \\ back\n",
]


def test_ascii_text_is_exactly_len_over_four():
    for text in ASCII_SAMPLES:
        assert T.estimate_text_tokens(text) == len(text) / 4, text[:30]
        assert M.est_tokens(text) == len(text) / 4
        assert ContextManager._estimate_tokens(text) == len(text) / 4
    assert M.est_tokens(None) == 0.0


def test_cjk_characters_count_one_token_each():
    zh = "吉祥物已定，参考包齐全。"          # 12 characters, all non-ASCII
    assert T.estimate_text_tokens(zh) == 12
    assert M.est_tokens(zh) == 12 and ContextManager._estimate_tokens(zh) == 12
    mixed = "- v0.18.0 发版：无密钥模式"      # ASCII part + 8 non-ASCII chars
    ascii_part = "- v0.18.0 "
    assert T.estimate_text_tokens(mixed) == len(ascii_part) / 4 + 8
    # additive, so a sum of line costs equals the cost of the joined text
    lines = ["## 品牌资产", "- 吉祥物 v5 已定", "", "- next: copy"]
    assert sum(T.estimate_text_tokens(ln + "\n") for ln in lines) == \
        T.estimate_text_tokens("\n".join(lines) + "\n")


def test_message_estimate_ascii_parity_and_cjk_not_escaped():
    ascii_msg = {"role": "user", "content": "hello there, nothing but ascii"}
    assert T.estimate_message_tokens(ascii_msg) == len(json.dumps(ascii_msg)) / 4
    block_msg = {"role": "user", "content": [{"type": "text", "text": "plain"},
                                             {"type": "image_url", "image_url": {"url": "x"}}]}
    expected = len("plain") / 4 + 85 + len(json.dumps({"role": "user"})) / 4
    assert T.estimate_message_tokens(block_msg) == expected
    # Chinese is counted per character, not as six-character \\uXXXX escapes
    zh_msg = {"role": "user", "content": "吉祥物已定"}
    skeleton = len(json.dumps({"role": "user", "content": ""})) / 4
    assert T.estimate_message_tokens(zh_msg) == skeleton + 5


def test_memory_budgets_measure_chinese_in_real_tokens():
    # 16 bullet lines of 130 Chinese characters: ~2,090 tokens (len/4 read 530)
    line = "- " + "竞品动态扫描第十二轮已跑完" * 10       # 2 + 130 chars
    text = "\n".join([line] * 16)
    assert 2080 < M.est_tokens(M._budget_text(text, "decisions")) < 2100
    assert M.over_soft_budget(text, "index")                 # INDEX soft 1,500
    assert not M.over_soft_budget(text, "lessons")           # LESSONS soft 5,000
    assert M.over_soft_budget("\n".join([text] * 3), "lessons")
