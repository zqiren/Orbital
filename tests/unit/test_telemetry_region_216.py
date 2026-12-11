# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Spec 216 — a coarse region signal in the daily ping.

``counters.ui_lang`` (``zh`` | ``en`` | null) and ``counters.tz_offset``
(whole-hour UTC offset, -12…14, half-hour zones floored, or null) ride in
``counters`` like ``history_sessions_bucket``: the day's latest value, not a
sum. They come from an ``environment`` row in the local spool, recorded at
daemon start, on the first send cycle of a UTC day and when the interface
language changes, so a past day that is rebuilt and resent carries THAT
day's values. Nothing here depends on this machine's real timezone: the
offset is always injected.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent_os import telemetry
from agent_os.telemetry.identity import InstallIdentity
from agent_os.telemetry.rollup import build_ping
from agent_os.telemetry.sender import TelemetrySender
from agent_os.telemetry.spool import Spool

DAY1 = "2026-10-01"
DAY2 = "2026-10-02"
DAY3 = "2026-10-03"


@pytest.fixture(autouse=True)
def _clean_runtime():
    telemetry.reset_for_tests()
    yield
    telemetry.reset_for_tests()


class FakePost:
    def __init__(self, status: int = 200):
        self.status = status
        self.calls: list[tuple[str, dict, dict]] = []

    async def __call__(self, url, payload, headers):
        self.calls.append((url, payload, headers))
        return self.status


def seed(tmp_path: Path, rows: list[dict]) -> Spool:
    path = tmp_path / "telemetry" / "events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return Spool(tmp_path)


def row(day: str, event: str, hh: str = "12", **fields) -> dict:
    return {"event": event, "ts": f"{day}T{hh}:00:00+00:00", **fields}


def env(day: str, hh: str = "12", **fields) -> dict:
    return row(day, "environment", hh, **fields)


def spool_rows(tmp_path: Path) -> list[dict]:
    path = tmp_path / "telemetry" / "events.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def counters_for(tmp_path: Path, spool: Spool, day: str) -> dict:
    return build_ping(InstallIdentity(tmp_path), spool, day,
                      version="0.28.0", os_name="darwin")["counters"]


def make_sender(tmp_path, post=None, *, enabled=True, ui=None,
                offset=timedelta(hours=8)) -> TelemetrySender:
    flag = {"on": enabled}
    lang = {"value": ui}
    tz = {"value": offset}
    sender = TelemetrySender(
        tmp_path, InstallIdentity(tmp_path), Spool(tmp_path),
        is_enabled=lambda: flag["on"],
        endpoint="https://example.invalid/ingest",
        post=post or FakePost(),
        ui_language=lambda: lang["value"],
        utc_offset=lambda: tz["value"],
    )
    sender._test_flag, sender._test_lang, sender._test_tz = flag, lang, tz
    return sender


def today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


# ---------------------------------------------------------------------------
# §5.1 — offsets and the interface language
# ---------------------------------------------------------------------------

class TestOffsetAndLanguage:

    @pytest.mark.parametrize("offset, expected", [
        (timedelta(hours=8), 8),                      # China, Singapore, Perth
        (timedelta(hours=-5), -5),                    # US East (winter)
        (timedelta(hours=5, minutes=30), 5),          # India: floored
        (-timedelta(hours=3, minutes=30), -4),        # Newfoundland: floored
    ])
    def test_build_ping_carries_the_whole_hour_offset(self, tmp_path, offset, expected):
        sender = make_sender(tmp_path, ui="en", offset=offset)
        sender.record_environment()
        c = counters_for(tmp_path, Spool(tmp_path), today())
        assert c["tz_offset"] == expected
        assert isinstance(c["tz_offset"], int)

    @pytest.mark.parametrize("offset, expected", [
        (timedelta(0), 0),
        (timedelta(hours=5, minutes=45), 5),          # Nepal
        (timedelta(hours=13, minutes=45), 13),        # Chatham (summer)
        (timedelta(hours=14), 14),                    # Kiribati
        (timedelta(hours=-12), -12),
        (-timedelta(minutes=30), -1),                 # a half hour west of UTC floors to -1
        (timedelta(hours=15), None),                  # outside the enum: never sent
        (timedelta(hours=-13), None),
        (None, None),                                 # cannot be read
    ])
    def test_offset_floor_and_range(self, offset, expected):
        from agent_os.telemetry.environment import tz_offset_hours
        assert tz_offset_hours(offset) == expected

    def test_ui_lang_is_null_before_the_app_reports_one(self, tmp_path):
        sender = make_sender(tmp_path, ui=None, offset=timedelta(hours=-5))
        sender.record_environment()
        c = counters_for(tmp_path, Spool(tmp_path), today())
        assert c["ui_lang"] is None
        assert c["tz_offset"] == -5

    def test_a_language_switch_gives_the_days_latest_value(self, tmp_path):
        sender = make_sender(tmp_path, ui="en")
        sender.record_environment()
        sender._test_lang["value"] = "zh"
        sender.record_environment()
        c = counters_for(tmp_path, Spool(tmp_path), today())
        assert c["ui_lang"] == "zh"

    @pytest.mark.parametrize("stored", ["zh-CN", "fr", "EN", "", "x" * 40, 7])
    def test_an_unexpected_stored_language_becomes_null(self, tmp_path, stored):
        sender = make_sender(tmp_path, ui=stored)
        sender.record_environment()
        c = counters_for(tmp_path, Spool(tmp_path), today())
        assert c["ui_lang"] is None
        # Nor does the raw value sit in the spool row.
        envs = [r for r in spool_rows(tmp_path) if r["event"] == "environment"]
        assert envs and all(r["ui_lang"] is None for r in envs)

    def test_spool_rows_outside_the_enums_are_never_sent(self, tmp_path):
        """A hand-edited or future-format row still cannot put anything but
        the enums on the wire."""
        for bad in ({"ui_lang": "fr", "tz_offset": 99},
                    {"ui_lang": ["zh"], "tz_offset": "8"},
                    {"ui_lang": None, "tz_offset": True},
                    {"tz_offset": 8.5}):
            sub = tmp_path / str(abs(hash(json.dumps(bad))))
            spool = seed(sub, [env(DAY1, **bad)])
            c = counters_for(sub, spool, DAY1)
            assert c["ui_lang"] is None
            assert c["tz_offset"] is None

    def test_only_the_two_fields_are_recorded(self, tmp_path):
        """No IANA zone name, no city or country, no ``ui_languages``."""
        sender = make_sender(tmp_path, ui="zh", offset=timedelta(hours=8))
        sender.record_environment()
        envs = [r for r in spool_rows(tmp_path) if r["event"] == "environment"]
        assert len(envs) == 1
        assert set(envs[0]) == {"event", "ts", "ui_lang", "tz_offset"}

    def test_the_same_values_on_the_same_day_are_recorded_once(self, tmp_path):
        sender = make_sender(tmp_path, ui="zh")
        sender.record_environment()
        sender.record_environment()
        sender._test_tz["value"] = timedelta(hours=9)   # e.g. a trip, or DST
        sender.record_environment()
        envs = [r for r in spool_rows(tmp_path) if r["event"] == "environment"]
        assert [(r["ui_lang"], r["tz_offset"]) for r in envs] == [("zh", 8), ("zh", 9)]


# ---------------------------------------------------------------------------
# §5.2 — a past day carries THAT day's values
# ---------------------------------------------------------------------------

class TestPastDay:

    def test_the_days_last_environment_row_wins(self, tmp_path):
        spool = seed(tmp_path, [
            env(DAY1, "01", ui_lang="en", tz_offset=8),
            row(DAY1, "turn_completed", "02"),
            env(DAY1, "05", ui_lang="zh", tz_offset=8),
            env(DAY2, "05", ui_lang="en", tz_offset=-5),   # a later day: ignored for DAY1
        ])
        c = counters_for(tmp_path, spool, DAY1)
        assert (c["ui_lang"], c["tz_offset"]) == ("zh", 8)

    def test_a_day_without_one_uses_the_nearest_earlier(self, tmp_path):
        spool = seed(tmp_path, [
            env(DAY1, "01", ui_lang="en", tz_offset=1),
            env(DAY1, "20", ui_lang="zh", tz_offset=8),
            row(DAY2, "session_created"),
            env(DAY3, "05", ui_lang="en", tz_offset=-5),
        ])
        c = counters_for(tmp_path, spool, DAY2)
        assert (c["ui_lang"], c["tz_offset"]) == ("zh", 8)

    def test_a_later_row_never_reaches_back(self, tmp_path):
        spool = seed(tmp_path, [
            row(DAY1, "session_created"),
            env(DAY2, ui_lang="zh", tz_offset=8),
        ])
        c = counters_for(tmp_path, spool, DAY1)
        assert c["ui_lang"] is None and c["tz_offset"] is None

    async def test_rebuild_resends_each_past_day_with_its_own_values(self, tmp_path):
        """The resend happens today, with today's values in memory (en, +1):
        every past day must still carry what was recorded on it."""
        seed(tmp_path, [
            env(DAY1, ui_lang="zh", tz_offset=8),
            row(DAY1, "turn_completed", "13"),
            row(DAY2, "turn_completed"),                  # no environment row
            env(DAY3, ui_lang="en", tz_offset=-5),
            row(DAY3, "turn_completed", "13"),
        ])
        post = FakePost()
        sender = make_sender(tmp_path, post, ui="en", offset=timedelta(hours=1))
        await sender.run_cycle()

        sent = {p["date"]: p["counters"] for _, p, _ in post.calls}
        assert (sent[DAY1]["ui_lang"], sent[DAY1]["tz_offset"]) == ("zh", 8)
        assert (sent[DAY2]["ui_lang"], sent[DAY2]["tz_offset"]) == ("zh", 8)
        assert (sent[DAY3]["ui_lang"], sent[DAY3]["tz_offset"]) == ("en", -5)
        # Today's ping carries today's values, recorded by this first cycle.
        assert (sent[today()]["ui_lang"], sent[today()]["tz_offset"]) == ("en", 1)


# ---------------------------------------------------------------------------
# Upgrade safety
# ---------------------------------------------------------------------------

class TestUpgradeSafety:

    def test_an_old_spool_without_environment_rows_gives_nulls(self, tmp_path):
        spool = seed(tmp_path, [row(DAY1, "app_start"), row(DAY1, "turn_completed")])
        ping = build_ping(InstallIdentity(tmp_path), spool, DAY1,
                          version="0.28.0", os_name="darwin")
        assert ping["schema"] == 1
        assert ping["counters"]["turns"] == 1
        assert ping["counters"]["ui_lang"] is None
        assert ping["counters"]["tz_offset"] is None
        json.dumps(ping)  # still plain JSON

    def test_empty_spool_gives_nulls(self, tmp_path):
        c = counters_for(tmp_path, Spool(tmp_path), DAY1)
        assert c["ui_lang"] is None and c["tz_offset"] is None

    def test_nothing_new_at_the_top_level(self, tmp_path):
        ping = build_ping(InstallIdentity(tmp_path), Spool(tmp_path), DAY1,
                          version="0.28.0", os_name="darwin")
        assert set(ping) == {"schema", "install_id", "account_id", "version", "os",
                             "date", "first_seen", "milestones", "counters"}

    def test_a_settings_file_without_ui_language_reads_null(self, tmp_path):
        from agent_os.daemon_v2.settings_store import SettingsStore

        data = tmp_path / "data"
        data.mkdir()
        (data / "settings.json").write_text(json.dumps({"telemetry_enabled": True}))
        store = SettingsStore(str(data), migrate=False)
        telemetry.configure(data, is_enabled=lambda: True,
                            ui_language=lambda: store.get().ui_language)
        telemetry.record_environment()
        envs = [r for r in spool_rows(data) if r["event"] == "environment"]
        assert len(envs) == 1 and envs[0]["ui_lang"] is None


# ---------------------------------------------------------------------------
# §5.3 — telemetry off, or a send guard: neither produced nor sent
# ---------------------------------------------------------------------------

class TestOffAndGuards:

    def test_toggle_off_records_nothing(self, tmp_path):
        sender = make_sender(tmp_path, enabled=False, ui="zh")
        sender.record_environment()
        assert spool_rows(tmp_path) == []

    async def test_toggle_off_cycle_records_and_sends_nothing(self, tmp_path):
        post = FakePost()
        sender = make_sender(tmp_path, post, enabled=False, ui="zh")
        await sender.run_cycle()
        assert post.calls == []
        assert spool_rows(tmp_path) == []

    def test_runtime_toggle_off_records_nothing(self, tmp_path):
        telemetry.configure(tmp_path, is_enabled=lambda: False,
                            ui_language=lambda: "zh")
        telemetry.record_environment()
        assert spool_rows(tmp_path) == []

    def test_unconfigured_runtime_is_a_noop(self, tmp_path):
        telemetry.record_environment()  # must not raise
        assert spool_rows(tmp_path) == []

    async def test_temp_dir_guard_sends_nothing(self, tmp_path):
        post = FakePost()
        sender = make_sender(tmp_path, post, ui="zh")   # tmp_path → structural guard
        assert await sender.flush_now(timeout=3.0) == "skipped"
        sender.start()
        assert sender._task is None
        assert post.calls == []

    async def test_env_var_guard_sends_nothing(self, tmp_path, monkeypatch):
        from agent_os.telemetry import sender as sender_mod

        monkeypatch.setenv("AGENT_OS_TELEMETRY_DISABLED", "1")
        monkeypatch.setattr(sender_mod, "is_temp_path", lambda p: False)
        post = FakePost()
        sender = make_sender(tmp_path, post, ui="zh")
        assert await sender.flush_now(timeout=3.0) == "skipped"
        sender.start()
        assert sender._task is None
        assert post.calls == []


# ---------------------------------------------------------------------------
# Wiring: daemon start and the interface-language route record a row
# ---------------------------------------------------------------------------

class TestWiring:

    def test_language_change_through_the_route_is_recorded(self, tmp_path):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from agent_os.api.routes import settings as settings_routes
        from agent_os.daemon_v2.settings_store import SettingsStore

        data = tmp_path / "data"
        store = SettingsStore(str(data), migrate=False)
        settings_routes.configure(store)
        telemetry.configure(data, is_enabled=lambda: True,
                            ui_language=lambda: store.get().ui_language)
        app = FastAPI()
        app.include_router(settings_routes.router)
        c = TestClient(app)

        assert c.put("/api/v2/settings/ui-language",
                     json={"ui_language": "en", "ui_languages": ["en-US"]}).status_code == 200
        assert c.put("/api/v2/settings/ui-language",
                     json={"ui_language": "zh", "ui_languages": ["zh-CN"]}).status_code == 200
        # A page load that reports the same language again adds nothing.
        assert c.put("/api/v2/settings/ui-language",
                     json={"ui_language": "zh", "ui_languages": ["zh-CN"]}).status_code == 200

        envs = [r for r in spool_rows(data) if r["event"] == "environment"]
        assert [r["ui_lang"] for r in envs] == ["en", "zh"]
        c_today = counters_for(data, Spool(data), today())
        assert c_today["ui_lang"] == "zh"
        # The device language list stays on the machine.
        assert "zh-CN" not in (data / "telemetry" / "events.jsonl").read_text()

    def test_daemon_start_records_an_environment_row(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient

        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
        (tmp_path / "home").mkdir()

        from agent_os.api.app import create_app
        data = tmp_path / "data"
        app = create_app(data_dir=str(data))
        with TestClient(app) as client:
            payload = client.get("/api/v2/settings/telemetry-payload").json()
        envs = [r for r in spool_rows(data) if r["event"] == "environment"]
        assert len(envs) == 1
        assert envs[0]["ui_lang"] is None          # the app has not reported yet
        assert "tz_offset" in envs[0]
        # The settings viewer's data source shows both fields.
        assert "ui_lang" in payload["next_pending"]["counters"]
        assert "tz_offset" in payload["next_pending"]["counters"]


# ---------------------------------------------------------------------------
# §5.6 — the published schema matches
# ---------------------------------------------------------------------------

def test_published_schema_documents_both_fields():
    import re

    doc = (Path(__file__).resolve().parents[2] / "docs" / "TELEMETRY.md").read_text(
        encoding="utf-8")
    example = json.loads(re.search(r"```json\n(\{.*?\n\})\n```", doc, re.S).group(1))
    assert example["counters"]["ui_lang"] in ("zh", "en", None)
    assert isinstance(example["counters"]["tz_offset"], int)
    assert "| `counters.ui_lang` |" in doc
    assert "| `counters.tz_offset` |" in doc
    assert "UTC offsets" in doc
