# SPDX-License-Identifier: GPL-3.0-or-later
"""Check a backend's project page answer against ``sample.json`` (beside this
file): the same keys, the same JSON types, null only where ``_shape.nullable``
allows it, absent only where ``_shape.optional`` does. A key the sample does
not have fails too, unless the caller lists it among its own extras (paths in
the sample's notation: ``sessions[].turns``). Standard library only; each
backend's test loads this file by its path and calls ``problems``.

    problems(answer, extras={"status", "sessions[].turns"}) -> ["…", …]   # [] when it matches
"""

from __future__ import annotations

import json
import os

SAMPLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample.json")


def load_sample() -> tuple[dict, dict]:
    with open(SAMPLE, encoding="utf-8") as fh:
        sample = json.load(fh)
    return {k: v for k, v in sample.items() if k != "_shape"}, sample["_shape"]


def _kind(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "list"
    if isinstance(v, dict):
        return "object"
    return type(v).__name__


def problems(answer, extras=()) -> list[str]:
    sample, shape = load_sample()
    nullable, optional, maps = set(shape["nullable"]), set(shape["optional"]), set(shape["maps"])
    extras = set(extras)
    out: list[str] = []

    def walk(want, got, path: str) -> None:
        k_want, k_got = _kind(want), _kind(got)
        if k_got == "null":
            if path not in nullable:
                out.append(f"{path or '.'}: null, not allowed")
            return
        if k_want != k_got:
            out.append(f"{path or '.'}: {k_got}, the sample has {k_want}")
            return
        if k_want == "list":
            for item in got:
                walk(want[0], item, path + "[]")
            return
        if k_want != "object":
            return
        if path in maps:
            proto = next(iter(want.values()))
            for v in got.values():
                walk(proto, v, path + "{}")
            return
        pre = path + "." if path else ""
        for key, w in want.items():
            if key not in got:
                if pre + key not in optional:
                    out.append(f"{pre + key}: missing")
                continue
            walk(w, got[key], pre + key)
        for key in got:
            if key not in want and pre + key not in extras:
                out.append(f"{pre + key}: not in the sample (add it there, or to this backend's extras)")

    walk(sample, answer, "")
    return list(dict.fromkeys(out))   # once each, in order
