"""Write-ahead store for coalesced webhook deliveries pending at an adapter flush.

A coalesced delivery is answered 202 before it is admitted. The disconnect flush runs after the
shutdown drain has withdrawn admission (``AuthorityRefusal('not_found')`` / ``runtime_draining``),
so without this store a restart dropped the batch (live 2026-12-03). The flush writes each pending
group here before admitting it; a successful admission deletes the file; ``connect()`` replays what
is left. Replay is bounded (``MAX_RESTORES`` boots, ``MAX_AGE_SECONDS``), and the file holds the
delivery as it would be committed (payload, rendered prompt, ids) — never the route config, which
carries the HMAC secret: replay re-resolves the route by name. One file per delivery, written
atomically with owner-only permissions; any I/O or parse failure is logged and skipped so a restart
is never blocked.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

STORE_DIRNAME = "webhook_coalesce_pending"
MAX_RESTORES = 3  # boots a delivery may be replayed on before it is dropped as poisoned
MAX_AGE_SECONDS = 24 * 3600.0


class CoalesceStore:
    def __init__(self, home: Path):
        self._dir = Path(home) / STORE_DIRNAME

    def _path(self, profile: Optional[str], route_name: str, delivery_id: str) -> Path:
        key = json.dumps([profile, route_name, delivery_id], separators=(",", ":"))
        return self._dir / (hashlib.sha256(key.encode()).hexdigest()[:32] + ".json")

    def save(self, record: dict[str, Any]) -> None:
        """Persist one pending delivery (``restores`` / ``saved_at`` default for a first write)."""
        record = {"restores": 0, "saved_at": time.time(), **record}
        path = self._path(record.get("profile"), record["route_name"], record["delivery_id"])
        try:
            self._dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self._dir, prefix=".pending-", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(record, handle)
                os.replace(tmp, path)
            except BaseException:
                with suppress(OSError):
                    os.unlink(tmp)
                raise
        except Exception:
            logger.exception("[webhook] could not persist coalesced delivery %s on route %s",
                             record.get("delivery_id"), record.get("route_name"))

    def discard(self, profile: Optional[str], route_name: str, delivery_ids: Iterable[str]) -> None:
        for delivery_id in delivery_ids:
            with suppress(OSError):
                self._path(profile, route_name, delivery_id).unlink()

    def load(self) -> list[dict[str, Any]]:
        """Records to replay on this boot, each with ``restores`` already counted on disk (so a crash
        loop still converges); poisoned, expired and unreadable files are removed."""
        try:
            paths = sorted(self._dir.glob("*.json"))
        except OSError:
            return []
        now, records = time.time(), []
        for path in paths:
            try:
                record = json.loads(path.read_text(encoding="utf-8-sig"))
                route_name, delivery_id = record["route_name"], record["delivery_id"]
                restores, saved_at = int(record.get("restores", 0)), float(record.get("saved_at", 0))
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                logger.warning("[webhook] removing unreadable coalesced-delivery file %s", path.name)
                with suppress(OSError):
                    path.unlink()
                continue
            if restores >= MAX_RESTORES or now - saved_at > MAX_AGE_SECONDS:
                logger.error("[webhook] dropping coalesced delivery %s on route %s: not admitted after %d "
                             "restart(s)", delivery_id, route_name, restores)
                with suppress(OSError):
                    path.unlink()
                continue
            record["restores"] = restores + 1
            self.save(record)
            records.append(record)
        return records

