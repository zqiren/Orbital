# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""The one form shape every agent's question is translated into."""

from __future__ import annotations

import json

from agent_os.agent.transports.user_form import (
    describe_for_manager,
    form_from_json_schema,
    missing_required,
    resolve_answers,
)

SCHEMA = {
    "type": "object",
    "properties": {
        "color": {"type": "string", "title": "Which colour?",
                  "oneOf": [{"const": "r", "title": "Red"}, {"const": "b", "title": "Blue"}]},
        "legacy": {"type": "string", "enum": ["x", "y"], "enumNames": ["Ex", "Why"]},
        "tags": {"type": "array", "title": "Tags",
                 "items": {"anyOf": [{"const": "a", "title": "Alpha"}, {"const": "c", "title": "Charlie"}]}},
        "plain": {"type": "array", "items": {"type": "string", "enum": ["one", "two"]}},
        "note": {"type": "string", "description": "Anything else", "format": "email", "default": "hi"},
        "count": {"type": "integer", "minimum": 1, "maximum": 9},
        "ratio": {"type": "number"},
        "ok": {"type": "boolean", "title": "Go ahead?", "default": True},
    },
    "required": ["color", "tags", "note"],
}


def _field(form, fid):
    return next(f for f in form["fields"] if f["id"] == fid)


def test_every_schema_property_becomes_a_field_in_order():
    form = form_from_json_schema(SCHEMA, title="The agent has 3 questions.")
    assert form["title"] == "The agent has 3 questions."
    assert [f["id"] for f in form["fields"]] == list(SCHEMA["properties"])
    color = _field(form, "color")
    assert color["type"] == "choice" and color["label"] == "Which colour?"
    assert color["options"] == [{"id": "r", "label": "Red"}, {"id": "b", "label": "Blue"}]
    assert color["required"] is True
    assert _field(form, "legacy")["options"] == [{"id": "x", "label": "Ex"}, {"id": "y", "label": "Why"}]
    assert _field(form, "tags")["type"] == "multi"
    assert _field(form, "tags")["options"][1] == {"id": "c", "label": "Charlie"}
    assert _field(form, "plain")["options"] == [{"id": "one", "label": "one"}, {"id": "two", "label": "two"}]
    note = _field(form, "note")
    assert note["type"] == "text" and note["format"] == "email" and note["default"] == "hi"
    assert note["description"] == "Anything else" and note["label"] == "note"
    count = _field(form, "count")
    assert count["type"] == "number" and count["integer"] is True
    assert (count["minimum"], count["maximum"]) == (1, 9) and count["required"] is False
    assert _field(form, "ok")["type"] == "boolean" and _field(form, "ok")["default"] is True


def test_answers_are_coerced_to_each_field_type():
    form = form_from_json_schema(SCHEMA)
    answers = resolve_answers(form, answers={
        "color": "Blue",          # a label is matched to its id
        "tags": ["a", "Charlie"],
        "note": "x@y.z",
        "count": "3",
        "ratio": 0.5,
        "ok": "false",
        "unknown": "dropped",
    })
    assert answers == {"color": "b", "tags": ["a", "c"], "note": "x@y.z",
                       "count": 3, "ratio": 0.5, "ok": False}
    assert missing_required(form, answers) == []
    assert missing_required(form, {"color": "r"}) == ["Tags [id tags]", "note [id note]"]


def test_a_value_that_does_not_fit_is_not_an_answer():
    form = form_from_json_schema(SCHEMA)
    assert resolve_answers(form, answers={"color": "green", "count": 2.5, "note": "  "}) == {}


def test_management_selection_and_message_fill_the_form():
    form = form_from_json_schema(SCHEMA)
    assert resolve_answers(form, selection={"color": "r", "Tags": ["c"]}) == {"color": "r", "tags": ["c"]}
    one = {"title": "", "fields": [{"id": "name", "label": "Name?", "type": "text"}]}
    assert resolve_answers(one, text="小明") == {"name": "小明"}
    pick = {"title": "", "fields": [{"id": "q", "label": "Q", "type": "choice",
                                     "options": [{"id": "en", "label": "English"}]}]}
    assert resolve_answers(pick, selection="en") == {"q": "en"}
    assert resolve_answers(pick, selection=["en"]) == {"q": "en"}
    assert resolve_answers(pick, text="please choose") == {}
    other = {"title": "", "fields": [{"id": "q", "label": "Q", "type": "choice", "other": True,
                                      "options": [{"id": "en", "label": "English"}]}]}
    assert resolve_answers(other, text="Klingon") == {"q": "Klingon"}


def test_the_manager_reads_every_field_id_label_and_option():
    form = form_from_json_schema(SCHEMA)
    text = describe_for_manager(form)
    assert text.startswith("Fields: ")
    fields = json.loads(text[len("Fields: "):])
    assert fields[0] == {"id": "color", "label": "Which colour?", "type": "choice",
                         "options": [{"id": "r", "label": "Red"}, {"id": "b", "label": "Blue"}],
                         "required": True}
    assert {f["id"] for f in fields} == set(SCHEMA["properties"])


def test_a_selection_sent_as_json_text_is_read_as_the_object_it_spells():
    """Live 2026-12-09 (DeepSeek v4.1 flash as the management agent): the
    model passed ``selection`` as a JSON string, and every shape it tried was
    refused, so the worker was stopped. The string is the object."""
    form = form_from_json_schema(SCHEMA)
    sent = '{"color": "b", "tags": ["a", "c"], "note": "offline first"}'
    assert resolve_answers(form, selection=sent) == {"color": "b", "tags": ["a", "c"], "note": "offline first"}
    wrapped = '{"color": {"id": "r"}, "tags": [{"id": "a"}], "note": "x"}'
    assert resolve_answers(form, selection=wrapped) == {"color": "r", "tags": ["a"], "note": "x"}
