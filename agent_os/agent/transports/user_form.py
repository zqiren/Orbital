# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""One form shape for every agent's question to its user.

A worker that wants the user to choose or fill something asks in its own
protocol: ACP ``elicitation/create`` (a flat JSON Schema), Cursor's
``ask_question`` extension, Claude Code's ``AskUserQuestion`` tool, Codex's
``item/tool/requestUserInput`` and ``mcpServer/elicitation/request``. Each
transport translates its ask INTO the shape below and the answers BACK into
its native reply; the card, the management agent's wake text and the answer
route only ever see this shape.

    form = {
      "title": str,                 # the agent's intro line ("" when none)
      "fields": [{
        "id": str,                  # the key the answer comes back under
        "label": str,               # the question itself
        "header": str,              # optional short tag (Claude Code, Codex)
        "description": str,         # optional
        "type": "text" | "secret" | "number" | "boolean" | "choice" | "multi",
        "integer": bool,            # number fields only
        "format": str,              # text only: email | uri | date | date-time
        "options": [{"id", "label", "description"?}],   # choice / multi
        "other": bool,              # free text allowed beside the options
        "required": bool,
        "default": ...,             # optional
      }],
      "url": str,                   # optional: open this, then Done (url mode)
    }

Answers are ``{field_id: value}``: a string for text / secret, a number, a
bool, an option id (or the typed text when ``other``) for a choice, a list of
option ids (plus typed text) for a multi choice.
"""

from __future__ import annotations

import json
from typing import Any

FIELD_TYPES = ("text", "secret", "number", "boolean", "choice", "multi")


def _str(value: Any) -> str:
    return value if isinstance(value, str) else ""


# ----------------------------------------------------------------------
# JSON Schema (ACP elicitation/create, MCP elicitation via Codex)
# ----------------------------------------------------------------------

def _schema_options(prop: dict) -> list[dict] | None:
    """The choices a string property offers: ``oneOf`` titled consts, or
    ``enum`` (with the legacy ``enumNames`` titles)."""
    one_of = prop.get("oneOf") or prop.get("anyOf")
    if isinstance(one_of, list) and one_of:
        out = []
        for item in one_of:
            if isinstance(item, dict) and isinstance(item.get("const"), str):
                out.append({"id": item["const"],
                            "label": _str(item.get("title")) or item["const"]})
        return out or None
    enum = prop.get("enum")
    if isinstance(enum, list) and enum:
        names = prop.get("enumNames")
        names = names if isinstance(names, list) else []
        return [{"id": str(v),
                 "label": (names[i] if i < len(names) and isinstance(names[i], str)
                           and names[i] else str(v))}
                for i, v in enumerate(enum)]
    return None


def form_from_json_schema(schema: Any, *, title: str = "") -> dict:
    """A form from a flat elicitation schema (primitive properties only, the
    subset both ACP and MCP allow). A property it cannot draw becomes a
    text field, so nothing the agent asked for is silently dropped."""
    schema = schema if isinstance(schema, dict) else {}
    props = schema.get("properties")
    props = props if isinstance(props, dict) else {}
    required = schema.get("required")
    required = set(required) if isinstance(required, list) else set()
    fields: list[dict] = []
    for key, prop in props.items():
        prop = prop if isinstance(prop, dict) else {}
        field: dict = {
            "id": str(key),
            "label": _str(prop.get("title")) or str(key),
            "required": key in required,
        }
        if _str(prop.get("description")):
            field["description"] = prop["description"]
        kind = prop.get("type")
        if kind == "array":
            items = prop.get("items") if isinstance(prop.get("items"), dict) else {}
            field["type"] = "multi"
            field["options"] = _schema_options(items) or []
        elif kind in ("number", "integer"):
            field["type"] = "number"
            if kind == "integer":
                field["integer"] = True
            for bound in ("minimum", "maximum"):
                if isinstance(prop.get(bound), (int, float)):
                    field[bound] = prop[bound]
        elif kind == "boolean":
            field["type"] = "boolean"
        else:
            options = _schema_options(prop)
            if options:
                field["type"] = "choice"
                field["options"] = options
            else:
                field["type"] = "text"
                if _str(prop.get("format")):
                    field["format"] = prop["format"]
        if "default" in prop and prop["default"] is not None:
            field["default"] = prop["default"]
        fields.append(field)
    return {"title": title or _str(schema.get("title")), "fields": fields}


def url_form(url: str, *, title: str = "") -> dict:
    """URL-mode elicitation: the user opens the link and says Done."""
    return {"title": title, "fields": [], "url": url}


# ----------------------------------------------------------------------
# answers
# ----------------------------------------------------------------------

def _option_id(field: dict, value: Any) -> str | None:
    """``value`` as one of the field's option ids, matching an id first, then
    a label (the management agent may answer with what it read, or echo an
    option object back)."""
    if isinstance(value, dict):
        value = value.get("id") or value.get("label")
    if not isinstance(value, str):
        return None
    options = field.get("options") or []
    for option in options:
        if option.get("id") == value:
            return value
    for option in options:
        if option.get("label") == value:
            return option.get("id")
    folded = value.strip().casefold()
    for option in options:
        if str(option.get("label", "")).strip().casefold() == folded:
            return option.get("id")
    return None


def _coerce(field: dict, value: Any) -> Any:
    """One field's answer in its type, or None when it is not an answer."""
    kind = field.get("type")
    if value is None:
        return None
    if kind in ("text", "secret"):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = str(value)
        return value if isinstance(value, str) and value.strip() else None
    if kind == "number":
        if isinstance(value, bool):
            return None
        if isinstance(value, str):
            try:
                value = float(value.strip())
            except ValueError:
                return None
        if not isinstance(value, (int, float)):
            return None
        if field.get("integer"):
            if float(value) != int(value):
                return None
            return int(value)
        return value
    if kind == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in ("true", "yes", "1"):
            return True
        if isinstance(value, str) and value.strip().lower() in ("false", "no", "0"):
            return False
        return None
    if kind == "choice":
        if isinstance(value, list):
            value = value[0] if len(value) == 1 else None
        option = _option_id(field, value)
        if option is not None:
            return option
        if field.get("other") and isinstance(value, str) and value.strip():
            return value.strip()
        return None
    if kind == "multi":
        values = value if isinstance(value, list) else [value]
        out: list[str] = []
        for item in values:
            option = _option_id(field, item)
            if option is not None:
                out.append(option)
            elif field.get("other") and isinstance(item, str) and item.strip():
                out.append(item.strip())
        return out or None
    return None


def resolve_answers(form: dict, *, answers: Any = None, text: Any = None,
                    selection: Any = None) -> dict:
    """The answers ``{field_id: value}`` from whatever the answerer sent.

    The user's card sends ``answers`` (a dict keyed by field id). The
    management agent sends ``selection`` (a dict keyed by field id, or an
    option id / ids when the form has one choice) and ``message`` (``text``,
    the answer when the form has one field). Values are coerced to each
    field's type; anything that does not fit is left out.
    """
    fields = [f for f in form.get("fields") or [] if isinstance(f, dict)]
    by_id = {f.get("id"): f for f in fields}
    if isinstance(selection, str) and selection.strip()[:1] in ("{", "["):
        # Models often pass the object as its JSON text (live, 2026-12-09).
        try:
            selection = json.loads(selection)
        except ValueError:
            pass
    raw: dict = {}
    for source in (answers, selection):
        if isinstance(source, dict):
            for key, value in source.items():
                if key in by_id and key not in raw:
                    raw[key] = value
                    continue
                # A field named by its question text.
                for f in fields:
                    if f.get("label") == key and f["id"] not in raw:
                        raw[f["id"]] = value
                        break
    if selection is not None and not isinstance(selection, dict):
        choice_fields = [f for f in fields if f.get("type") in ("choice", "multi")]
        if len(choice_fields) == 1 and choice_fields[0]["id"] not in raw:
            raw[choice_fields[0]["id"]] = selection
    if isinstance(text, str) and text.strip():
        open_fields = [f for f in fields if f["id"] not in raw]
        if len(fields) == 1 and open_fields:
            raw[fields[0]["id"]] = text
        elif len(open_fields) == 1 and open_fields[0].get("type") in ("text", "secret"):
            raw[open_fields[0]["id"]] = text
    out: dict = {}
    for key, value in raw.items():
        coerced = _coerce(by_id[key], value)
        if coerced is not None:
            out[key] = coerced
    return out


def missing_required(form: dict, answers: dict) -> list[str]:
    """The required fields ``answers`` leaves empty, each as its label and
    id (the id is what an answer is keyed by)."""
    return [f"{f.get('label') or f.get('id')} [id {f.get('id')}]"
            for f in form.get("fields") or []
            if isinstance(f, dict) and f.get("required") and f.get("id") not in answers]


def option_label(field: dict, value: str) -> str:
    """The label of option ``value`` (typed text stays as it is)."""
    for option in field.get("options") or []:
        if option.get("id") == value:
            return str(option.get("label") or value)
    return value


def schema_content(form: dict, answers: dict) -> dict:
    """Elicitation ``content`` from answers: option ids are the schema's own
    enum values, so the answers are already the wire values."""
    return {key: value for key, value in answers.items()
            if any(f.get("id") == key for f in form.get("fields") or [])}


# ----------------------------------------------------------------------
# the management agent's view
# ----------------------------------------------------------------------

def describe_for_manager(form: dict) -> str:
    """The form as the management agent reads it in its wake text: every
    field with its id, label, type, options (id and label) and whether it is
    required, compact JSON so nothing is lost or paraphrased."""
    fields = []
    for f in form.get("fields") or []:
        if not isinstance(f, dict):
            continue
        item: dict = {"id": f.get("id"), "label": f.get("label"), "type": f.get("type")}
        for key in ("header", "description", "integer", "format", "default"):
            if key in f:
                item[key] = f[key]
        if f.get("options"):
            item["options"] = [
                {"id": o.get("id"), "label": o.get("label")} if o.get("id") != o.get("label")
                else {"id": o.get("id")}
                for o in f["options"]]
        if f.get("other"):
            item["other_text_allowed"] = True
        if f.get("required"):
            item["required"] = True
        fields.append(item)
    out = f"Fields: {json.dumps(fields, ensure_ascii=False)}"
    if form.get("url"):
        out = f"Link to open: {form['url']}. " + out
    return out


def respond_guidance(form: dict) -> str:
    """How the management agent answers this form with
    ``agent_message(action="respond")``."""
    if form.get("url"):
        return ("The user must open the link themselves; pass selection=\"accept\" "
                "once they say it is done, or selection=\"decline\".")
    return ("Answer every field in one call: selection={\"<field id>\": value, ...}; "
            "a choice takes an option id, a multi choice a list of option ids, "
            "other_text_allowed fields also take your own words, text fields a "
            "string, number fields a number, boolean fields true or false. "
            "For a form with one field you may put the answer in message instead.")
