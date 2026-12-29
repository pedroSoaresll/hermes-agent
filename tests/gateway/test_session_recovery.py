"""Tests for SessionRecoveryMixin.resolve_session_id_for_key — flush-recovery
session_key → session_id resolution (profile aware), as a three-way outcome."""

import json
import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.config import GatewayConfig
from gateway.session import SessionStore
from gateway.shutdown_flush import QUARANTINE_SUFFIX, UNCLAIMED_SPOOL_MAX_AGE_DAYS, _recover_one_payload
from persistence import ProfileScope
from persistence.sqlite import SQLiteBackend
from persistence.sqlite.conversation._store.sessions import create_session, end_session


class _FakeGatewayDB:
    """Minimal store stand-in (legacy handle and storage handle) exposing only the peer finder.
    ``error`` makes the finder raise, as a locked or unreadable database does."""

    def __init__(self, rows_by_key, error=None):
        self.rows_by_key, self.queries, self.routing, self.error = rows_by_key, [], self, error

    def latest_session_for_peer(self, *, source, session_key=None, **kwargs):
        self.queries.append(session_key)
        if self.error is not None:
            raise self.error
        row = self.rows_by_key.get(session_key)
        return row and SimpleNamespace(has_messages=False, session=SimpleNamespace(
            session_id=row["id"], session_key=session_key, started_at=row.get("started_at"),
            last_activity_at=None, message_count=0, origin=None))


def _store(tmp_path, db):
    config = GatewayConfig(multiplex_profiles=True)
    with patch("gateway.session.SessionStore._ensure_loaded"):
        store = SessionStore(sessions_dir=tmp_path, config=config)
    store._loaded = True
    store._db = db  # pin: _persistence_for_key returns the handle beside this db for every key (no profile I/O)
    store._persistence_beside = lambda pinned: pinned
    return store


@pytest.fixture
def real_db(tmp_path):
    """A real SQLite state store, so the finder's ended-row fences and the store's latest row are the real ones."""
    scope = ProfileScope(profile_dir=tmp_path, name="test")
    backend = SQLiteBackend({scope.hermes_home_key: tmp_path / "state.db"})
    handle = backend.open(scope)
    try:
        yield handle
    finally:
        backend.close()


def test_resolve_profile_namespaced_key_does_not_adopt_main_row(tmp_path):
    """A profile-namespaced key must never resolve into the root store's ``agent:main`` row: the
    exact-key finder only matches the namespaced key, so the answer is a plain miss."""
    from gateway.session_recovery import SessionLookup
    db = _FakeGatewayDB({"agent:main:whatsapp:dm:15551234567": {"id": "main-row"}})
    store = _store(tmp_path, db)
    assert store.resolve_session_id_for_key("agent:test-bot:whatsapp:dm:15551234567").outcome is SessionLookup.MISS
    assert db.queries and all("agent:test-bot" in q for q in db.queries)
    assert not any(q.startswith("agent:main") for q in db.queries)


def test_resolve_db_fallback_rejects_row_started_after_flush(tmp_path):
    """A row created after the flush timestamp cannot be the message's origin; only a row that
    already existed at flush time is adopted, and it comes back with its owning db."""
    from gateway.session_recovery import SessionLookup
    key = "agent:main:telegram:dm:42"
    db = _FakeGatewayDB({key: {"id": "late-row", "started_at": 1700000100.0}})
    store = _store(tmp_path, db)
    assert store.resolve_session_id_for_key(key, not_after=1700000000).outcome is SessionLookup.MISS
    found = store.resolve_session_id_for_key(key, not_after=1700000100)
    assert (found.outcome, found.session_id, found.store) == (SessionLookup.FOUND, "late-row", db)
    # The flush ``ts`` is a whole second while ``started_at`` is a REAL: a row minted later in the
    # SAME second as the flush is still a valid origin, not a post-flush row.
    same_second = _FakeGatewayDB({key: {"id": "same-sec", "started_at": 1700000000.818}})
    same = _store(tmp_path / "b", same_second).resolve_session_id_for_key(key, not_after=1700000000)
    assert (same.outcome, same.session_id, same.store) == (SessionLookup.FOUND, "same-sec", same_second)


def test_open_adoptable_row_resolves_to_found(tmp_path):
    """An open row the finder returns is FOUND, with its session id and the store that owns it."""
    from gateway.session_recovery import SessionLookup
    key = "agent:main:telegram:dm:42"
    db = _FakeGatewayDB({key: {"id": "open-row", "started_at": 1700000000.0}})
    resolution = _store(tmp_path, db).resolve_session_id_for_key(key, not_after=1700000100)
    assert (resolution.outcome, resolution.session_id, resolution.store) == (SessionLookup.FOUND, "open-row", db)


def test_injected_db_error_in_the_finder_is_a_lookup_error_not_a_miss(tmp_path):
    """A read error while the finder runs is unknown, not 'no session': a miss would let the boot
    set the flush file aside, though the session may well exist."""
    from gateway.session_recovery import SessionLookup
    key = "agent:main:telegram:dm:42"
    db = _FakeGatewayDB({key: {"id": "open-row"}}, error=RuntimeError("database is locked"))
    assert _store(tmp_path, db).resolve_session_id_for_key(key).outcome is SessionLookup.LOOKUP_ERROR


def test_webhook_miss_whose_newest_row_cannot_be_read_is_a_lookup_error(tmp_path):
    """T11: the webhook check reads the key's newest row. When that read fails the answer is unknown, so the
    result is a lookup error and the file is kept; a miss would age it out after seven days instead."""
    from gateway.session_recovery import SessionLookup

    class _FailingSessions:
        def list_gateway_sessions(self, **_kwargs):
            raise RuntimeError("database is locked")

    db = _FakeGatewayDB({})
    db.sessions = _FailingSessions()
    assert _store(tmp_path, db).resolve_session_id_for_key("agent:main:webhook:alert:3").outcome is SessionLookup.LOOKUP_ERROR


def test_store_that_cannot_be_opened_is_a_lookup_error_not_a_miss(tmp_path, monkeypatch):
    """Fail-closed store: when the profile's home is unresolvable, _persistence_for_key returns None and
    the answer is LOOKUP_ERROR even with a routing-map hit, so the flush file is kept instead of being
    appended to the ambient root store (#66887/#102157 split-identity class)."""
    from gateway.session_recovery import SessionLookup
    key = "agent:test-bot:whatsapp:dm:15551234567"
    store = _store(tmp_path, _FakeGatewayDB({}))
    monkeypatch.setattr(store, "peek_session_id", lambda session_key: "routed-sid")
    monkeypatch.setattr(store, "_persistence_for_key", lambda session_key: None)
    for not_after in (None, 1700000000):
        assert store.resolve_session_id_for_key(key, not_after=not_after).outcome is SessionLookup.LOOKUP_ERROR


def test_key_with_no_row_is_a_plain_miss(tmp_path, real_db):
    from gateway.session_recovery import SessionLookup
    resolution = _store(tmp_path, real_db).resolve_session_id_for_key("agent:main:webhook:alert:2")
    assert (resolution.outcome, resolution.webhook_completed) == (SessionLookup.MISS, False)


def test_webhook_key_whose_latest_row_ended_webhook_complete_is_an_already_processed_miss(tmp_path, real_db):
    """The webhook session ended ``webhook_complete`` is not adoptable (P3), so the answer is a miss
    that carries the fact the message was already processed; the boot sets the file aside at once."""
    from gateway.session_recovery import SessionLookup
    key = "agent:main:webhook:alert:1"
    holder = real_db.holder()
    create_session(holder, "hook-1", "webhook", session_key=key)
    end_session(holder, "hook-1", "webhook_complete")
    resolution = _store(tmp_path, real_db).resolve_session_id_for_key(key)
    assert (resolution.outcome, resolution.webhook_completed) == (SessionLookup.MISS, True)


def test_local_key_whose_row_has_another_source_is_a_miss_not_an_error(tmp_path, real_db):
    """A row written by another source (kanban, ended ws_orphan_reap) is no match for a local key: a
    plain miss, never a lookup error."""
    from gateway.session_recovery import SessionLookup
    key = "agent:main:local:dm:7"
    holder = real_db.holder()
    create_session(holder, "kanban-1", "kanban", session_key=key)
    end_session(holder, "kanban-1", "ws_orphan_reap")
    resolution = _store(tmp_path, real_db).resolve_session_id_for_key(key)
    assert (resolution.outcome, resolution.webhook_completed) == (SessionLookup.MISS, False)


def test_webhook_row_started_after_the_flush_does_not_mark_the_message_processed(tmp_path, real_db):
    """T12: a webhook session created after the flush cannot have processed the flushed message, so its
    webhook_complete end must not set the file aside as already processed. The FOUND path fences the same way."""
    from gateway.session_recovery import SessionLookup
    key = "agent:main:webhook:alert:4"
    holder = real_db.holder()
    create_session(holder, "hook-late", "webhook", session_key=key)
    end_session(holder, "hook-late", "webhook_complete")
    store = _store(tmp_path, real_db)
    late = store.resolve_session_id_for_key(key, not_after=1000)
    assert (late.outcome, late.webhook_completed) == (SessionLookup.MISS, False)
    # The same row, flushed after it started, did process the message.
    assert store.resolve_session_id_for_key(key, not_after=4102444800).webhook_completed is True


def test_webhook_with_unparseable_flush_time_is_kept_then_set_aside_after_seven_days(tmp_path, real_db):
    """T-F1a (OPS-77 F1): a webhook whose session ended webhook_complete cannot be fenced when the flush time does
    not parse, so the boot does not set its file aside at once; it keeps the ordinary seven-day rule."""
    key = "agent:main:webhook:alert:5"
    holder = real_db.holder()
    create_session(holder, "hook-5", "webhook", session_key=key)
    end_session(holder, "hook-5", "webhook_complete")
    store = _store(tmp_path, real_db)
    path = tmp_path / "pending-unparseable.json"
    payload = {"session_key": key, "reason": "adapter_shutdown", "ts": "not-a-number",
               "data": {"text": "alert text"}}
    path.write_text(json.dumps(payload))

    def boot(age_days):
        old = time.time() - age_days * 86400
        os.utime(path, (old, old))
        return _recover_one_payload(
            None, path, payload, blocked_sessions={},
            session_resolver=lambda session_key, not_after=None: store.resolve_session_id_for_key(
                session_key, not_after=not_after))

    assert boot(0) is False
    assert path.exists()
    assert boot(UNCLAIMED_SPOOL_MAX_AGE_DAYS + 1) is False
    assert not path.exists()
    assert path.with_name(path.name + QUARANTINE_SUFFIX).exists()


def test_non_numeric_flush_time_is_a_miss_not_a_lookup_error(tmp_path, real_db):
    """T-F1b (OPS-77 F1): a flush time that does not parse is a MISS, not a LOOKUP_ERROR: the store answered, and
    the fence simply cannot be read, so no row is adopted and the file is not parked as unanswerable."""
    from gateway.session_recovery import SessionLookup
    ended = "agent:main:webhook:alert:7"
    holder = real_db.holder()
    create_session(holder, "hook-7", "webhook", session_key=ended)
    end_session(holder, "hook-7", "webhook_complete")
    webhook = _store(tmp_path, real_db).resolve_session_id_for_key(ended, not_after="not-a-number")
    assert (webhook.outcome, webhook.webhook_completed) == (SessionLookup.MISS, False)
    key = "agent:main:telegram:dm:42"
    db = _FakeGatewayDB({key: {"id": "open-row", "started_at": 1700000000.0}})
    open_row = _store(tmp_path / "b", db).resolve_session_id_for_key(key, not_after="not-a-number")
    assert open_row.outcome is SessionLookup.MISS


def test_lookup_error_names_the_store_exception_for_the_boot_warning(tmp_path):
    """F2 (OPS-77): a LOOKUP_ERROR carries the store's exception as ``ClassName: message`` so the boot WARNING can
    name the cause. The payload text never travels with it."""
    from gateway.session_recovery import SessionLookup
    key = "agent:main:telegram:dm:42"
    db = _FakeGatewayDB({key: {"id": "open-row"}}, error=RuntimeError("database is locked"))
    resolution = _store(tmp_path, db).resolve_session_id_for_key(key)
    assert resolution.outcome is SessionLookup.LOOKUP_ERROR
    assert "RuntimeError" in resolution.error and "database is locked" in resolution.error
