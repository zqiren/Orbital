# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Push subscriptions, one per paired phone (spec 211).

``<data dir>/phone_push_subscriptions.json``: ``{phone_id: {endpoint, keys:
{p256dh, auth}, subscribed_at}}``. Keyed by the paired-device id from spec
210's device record; a subscription is only ever used while that record
exists, and is deleted the first time the sender finds the phone gone (Remove
on the Mac). Kept beside the device file rather than inside it so the pairing
store's format is untouched.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


class PushSubscriptions:
    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._subs: dict[str, dict] = self._read()

    def _read(self) -> dict[str, dict]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, UnicodeDecodeError):
            logger.warning("phone_push: %s unreadable; starting empty", self.path)
            return {}
        if not isinstance(data, dict):
            return {}
        return {k: v for k, v in data.items()
                if isinstance(k, str) and isinstance(v, dict) and isinstance(v.get("endpoint"), str)}

    def _save(self) -> None:
        from agent_os.utils.atomic_write import atomic_write_text
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(str(self.path), json.dumps(self._subs, indent=2), encoding="utf-8")

    def all(self) -> dict[str, dict]:
        return dict(self._subs)

    def get(self, phone_id: str) -> dict | None:
        return self._subs.get(phone_id)

    def put(self, phone_id: str, sub: dict) -> None:
        record = {
            "endpoint": sub["endpoint"],
            "keys": {"p256dh": sub["keys"]["p256dh"], "auth": sub["keys"]["auth"]},
            "subscribed_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self._subs[phone_id] = record
            self._save()

    def remove(self, phone_id: str) -> bool:
        with self._lock:
            if self._subs.pop(phone_id, None) is None:
                return False
            try:
                self._save()
            except OSError:
                logger.warning("phone_push: could not drop %s's subscription on disk", phone_id)
            return True
