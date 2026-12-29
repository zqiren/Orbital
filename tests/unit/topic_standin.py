"""A scripted stand-in for the model that keeps topics in order.

It answers every question of ``topic_tidy`` in the right form, choosing at
random (seeded): ids it was shown, now and then one that does not exist, and
splits at sentence ends. Tests use it to move many notes and then check that
none is lost; it says nothing about how well a real model files.
"""
import json
import os
import random
import re
from collections import Counter

from agent_os.agent import topic_move, topic_tidy, topics


def inventory(ws):
    """Every note of the project as ``(id, words)``, and how often it stands,
    read from all files."""
    notes = Counter()
    for path in (*(os.path.join(topics.orbital_dir(ws), f) for f in (*topic_move.LIVE, *topic_move.ARCHIVES)),
                 *topics.note_files(ws)):
        notes += topic_tidy._notes_of(path, topics._read_bytes(path) or b"")
    return notes


def compared(ws, ids):
    """These notes were compared with the others of their topic."""
    waiting = topics.read_state(ws).get("fresh") or {}
    left = {n: kept for n, had in waiting.items() if (kept := [i for i in had if i not in ids])}
    topics.update_state(ws, fresh=left or None)


def restart(ws):
    """Orbital was started again."""
    topics._tables.pop(os.path.realpath(ws), None)
    topic_move._used.discard(os.path.realpath(ws))


class StandIn:
    def __init__(self, seed=0, topics=6, bad_every=0, splits=True):
        self.r = random.Random(seed)
        self.topics = topics
        self.bad_every = bad_every
        self.asked = []
        self.splits = splits

    async def __call__(self, prompt):
        self.asked.append(prompt)
        if self.bad_every and len(self.asked) % self.bad_every == 0:
            return self.r.choice(["", "I could not do it.", "{\"notes\": 3}", "{broken", None])
        return "Here it is:\n```json\n" + json.dumps(self.answer(prompt), ensure_ascii=False) + "\n```"

    def answer(self, prompt):
        r = self.r
        data = re.findall(r"^=====\n(.*?)\n=====$", prompt, re.S | re.M)
        notes = dict(re.findall(r"^\[([^\]\s]+)\][^\n]*\n(.*?)(?=\n\n\[[^\]\s]+\] |\Z)", data[-1], re.S | re.M))
        if '"topics": [' in prompt:
            return {"topics": [{"name": f"t{i}", "title": f"Doing thing {i}", "when": f"Before thing {i}"}
                               for i in range(self.topics)] + [{"name": "", "title": ""}, 7]}
        known = re.findall(r"^([\w-]+): ", data[0], re.M)
        if '"repeated": [[' in prompt:
            n = [int(x) for x in re.findall(r"^\[(\d+)\] ", data[-1], re.M)]
            return {"move": {str(i): r.choice([*known, "none"]) for i in n if r.random() < 0.4},
                    "repeated": [r.sample(n, 2)] if len(n) > 1 else []}
        if '"facts"' in prompt:
            lines = [ln.strip("#- ") for ln in data[-1].split("\n") if len(ln) > 12]
            return {"facts": [{"text": "Fact: " + " ".join(ln.split()[:30]), "topic": r.choice([*known, "tray", "none"]),
                               "kind": "fact", "day": r.choice(["", "2026-03-04", "yesterday"]),
                               "rule": "always" in ln.lower()} for ln in lines[:4]] + [3]}
        if '"leave_out"' in prompt and '"unconfirmed"' in prompt:
            return {"notes": {i: {"topic": r.choice([*known, "tray"]), "kind": "lesson",
                                  "leave_out": "personal" if "birthday" in text else "",
                                  "rule": "always" in text.lower(), "unconfirmed": "seems to like" in text}
                              for i, text in notes.items() if r.random() > 0.1}}
        if '"new_topics"' in prompt:
            ids = list(notes)
            new = [{"name": "from tray", "title": "From the tray", "when": "Before tray things"}]
            return {"new_topics": new, "notes": {
                i: {"topic": "from tray" if n < 4 else r.choice([*known, "tray"])} for n, i in enumerate(ids)}}
        if '"new_parts"' in prompt:
            ids = list(notes)
            r.shuffle(ids)
            names = [*known, "Early things", "late"]
            return {"new_parts": [{"name": "Early things", "when": "Before the first"}, {"name": "late", "when": "Before the last"},
                                  {"name": "no when"}, 7],
                    "notes": {"no-such-id": "late", **{i: r.choice(names) for i in ids if r.random() < 0.9}}}
        if '"notes"' in prompt:
            out = {"no-such-id": {"topic": "t1"}}
            for i, text in notes.items():
                if r.random() < 0.05:
                    continue
                body = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", text)
                cuts = [m.end() for m in re.finditer(r"[.。;:] ", body)]
                if '"parts"' in prompt and self.splits and cuts and r.random() < 0.3:
                    c = r.choice(cuts)
                    out[i] = {"parts": [{"text": body[:c], "topic": r.choice(known), "kind": "lesson"},
                                        {"text": body[c:], "topic": r.choice(known), "before": "doing it"}]}
                    if r.random() < 0.2:
                        out[i]["parts"][1]["text"] += " and more"      # reworded: must be refused
                    continue
                out[i] = {"topic": r.choice([*known, "tray"] if r.random() < 0.3 else known or ["tray"]),
                          "kind": r.choice(["lesson", "decision", "fact", "odd"]),
                          "before": r.choice(["", "", "running \"it\" --> now"]),
                          "also": r.sample(known, min(1, len(known)))}
                if '"leave_out"' in prompt and r.random() < 0.4:
                    out[i].update(leave_out=r.choice(["empty", "repeat", "passing", "odd", 3]),
                                  same_as=r.choice([*notes, "nope", None]), before="", also=[])
            return {"notes": out}
        if '"replaced"' in prompt:
            ids = list(notes)
            r.shuffle(ids)
            ids += re.findall(r"^\[([^\]\s]+)\] ", data[-2], re.M) + ["nope"] * 5
            return {"replaced": [{"id": ids[0], "by": ids[1]}], "repeated": [{"id": ids[2], "same_as": ids[0]},
                    {"id": ids[3], "same_as": ids[1]}], "disagree": [[ids[1], ids[4]]], "when": "Before all of it",
                    "parts": {i: r.choice([*re.findall(r"^([\w-]+): ", data[0], re.M), "nope"]) for i in ids}}
        if '"move": {' in prompt:
            return {"move": {"1": known[0], "99": known[0]}}
        if '"join"' in prompt:
            names = re.findall(r"^([\w-]+) \(list of", data[-1], re.M)
            return {"join": [{"into": names[i], "from": names[i + 1:i + 3], "title": f"Joined {i}", "when": f"Before {i}"}
                             for i in range(0, len(names) - 1, 3)]}
        return {}
