"""Tests for SessionRecoveryMixin.resolve_session_id_for_key — flush-recovery
session_key → session_id resolution (profile aware), as a three-way outcome."""

import json
import logging
import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.config import GatewayConfig
from gateway.session import SessionStore
from gateway.session_recovery import SessionLookup, SessionResolution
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


class _FakeSessions:
    """The session listing the webhook check reads (``list_gateway_sessions``), over rows the test supplies."""

    def __init__(self, rows):
        self.rows = rows

    def list_gateway_sessions(self, *, platform, active_only):
        return [SimpleNamespace(session=row) for row in self.rows]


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
    db = _FakeGatewayDB({"agent:main:whatsapp:dm:15551234567": {"id": "main-row"}})
    store = _store(tmp_path, db)
    assert store.resolve_session_id_for_key("agent:test-bot:whatsapp:dm:15551234567").outcome is SessionLookup.MISS
    assert db.queries and all("agent:test-bot" in q for q in db.queries)
    assert not any(q.startswith("agent:main") for q in db.queries)


def test_resolve_db_fallback_rejects_row_started_after_flush(tmp_path):
    """A row created after the flush timestamp cannot be the message's origin; only a row that
    already existed at flush time is adopted, and it comes back with its owning db."""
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
    key = "agent:main:telegram:dm:42"
    db = _FakeGatewayDB({key: {"id": "open-row", "started_at": 1700000000.0}})
    resolution = _store(tmp_path, db).resolve_session_id_for_key(key, not_after=1700000100)
    assert (resolution.outcome, resolution.session_id, resolution.store) == (SessionLookup.FOUND, "open-row", db)


def test_open_adoptable_row_without_flush_time_is_adopted(tmp_path):
    """With no flush time there is no start-time fence to read, so an open row the finder returns is FOUND,
    as on origin/main (its adoption check is skipped when ``not_after`` is None)."""
    key = "agent:main:telegram:dm:42"
    db = _FakeGatewayDB({key: {"id": "open-row", "started_at": 1700000000.0}})
    resolution = _store(tmp_path, db).resolve_session_id_for_key(key, not_after=None)
    assert (resolution.outcome, resolution.session_id, resolution.store) == (SessionLookup.FOUND, "open-row", db)


def test_injected_db_error_in_the_finder_is_a_lookup_error_not_a_miss(tmp_path):
    """A read error while the finder runs is unknown, not 'no session': a miss would let the boot
    set the flush file aside, though the session may well exist."""
    key = "agent:main:telegram:dm:42"
    db = _FakeGatewayDB({key: {"id": "open-row"}}, error=RuntimeError("database is locked"))
    assert _store(tmp_path, db).resolve_session_id_for_key(key).outcome is SessionLookup.LOOKUP_ERROR


def test_webhook_miss_whose_newest_row_cannot_be_read_is_a_lookup_error(tmp_path):
    """T11: the webhook check reads the key's newest row. When that read fails the answer is unknown, so the
    result is a lookup error and the file is kept; a miss would age it out after seven days instead."""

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
    key = "agent:test-bot:whatsapp:dm:15551234567"
    store = _store(tmp_path, _FakeGatewayDB({}))
    monkeypatch.setattr(store, "peek_session_id", lambda session_key: "routed-sid")
    monkeypatch.setattr(store, "_persistence_for_key", lambda session_key: None)
    for not_after in (None, 1700000000):
        assert store.resolve_session_id_for_key(key, not_after=not_after).outcome is SessionLookup.LOOKUP_ERROR


def test_key_with_no_row_is_a_plain_miss(tmp_path, real_db):
    resolution = _store(tmp_path, real_db).resolve_session_id_for_key("agent:main:webhook:alert:2")
    assert (resolution.outcome, resolution.webhook_completed) == (SessionLookup.MISS, False)


def test_webhook_key_whose_latest_row_ended_webhook_complete_is_an_already_processed_miss(tmp_path, real_db):
    """The webhook session ended ``webhook_complete`` is not adoptable (P3), so the answer is a miss
    that carries the claim that its session ended webhook_complete; the boot sets the file aside unreplayed at once.
    The claim needs a flush time to fence the row against (R1), so the flush time here is one the row started before."""
    key = "agent:main:webhook:alert:1"
    holder = real_db.holder()
    create_session(holder, "hook-1", "webhook", session_key=key)
    end_session(holder, "hook-1", "webhook_complete")
    resolution = _store(tmp_path, real_db).resolve_session_id_for_key(key, not_after=4102444800)
    assert (resolution.outcome, resolution.webhook_completed) == (SessionLookup.MISS, True)


def test_local_key_whose_row_has_another_source_is_a_miss_not_an_error(tmp_path, real_db):
    """A row written by another source (kanban, ended ws_orphan_reap) is no match for a local key: a
    plain miss, never a lookup error."""
    key = "agent:main:local:dm:7"
    holder = real_db.holder()
    create_session(holder, "kanban-1", "kanban", session_key=key)
    end_session(holder, "kanban-1", "ws_orphan_reap")
    resolution = _store(tmp_path, real_db).resolve_session_id_for_key(key)
    assert (resolution.outcome, resolution.webhook_completed) == (SessionLookup.MISS, False)


def test_webhook_row_started_after_the_flush_does_not_mark_the_message_processed(tmp_path, real_db):
    """T12: a webhook session created after the flush cannot have processed the flushed message, so its
    webhook_complete end must not set the file aside as its session ended webhook_complete. The FOUND path fences the same way."""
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
    key = "agent:main:telegram:dm:42"
    db = _FakeGatewayDB({key: {"id": "open-row"}}, error=RuntimeError("database is locked"))
    resolution = _store(tmp_path, db).resolve_session_id_for_key(key)
    assert resolution.outcome is SessionLookup.LOOKUP_ERROR
    assert "RuntimeError" in resolution.error and "database is locked" in resolution.error


def test_boot_warning_for_a_multiline_lookup_error_stays_on_one_line(tmp_path, caplog):
    """The boot WARNING carries the lookup failure on one line: newlines in the store's message become spaces
    before the cap, so a multi-line error cannot split the log record. The flush file is still kept."""
    key = "agent:main:telegram:dm:42"
    path = tmp_path / "pending-multiline.json"
    payload = {"session_key": key, "reason": "adapter_shutdown", "ts": 1700000000, "data": {"text": "alert text"}}
    path.write_text(json.dumps(payload))
    failing = SessionResolution(SessionLookup.LOOKUP_ERROR, error="OperationalError: database is\nlocked")
    with caplog.at_level(logging.WARNING):
        kept = _recover_one_payload(
            None, path, payload, blocked_sessions={},
            session_resolver=lambda session_key, not_after=None: failing)
    assert kept is False and path.exists()
    [warning] = [record.getMessage() for record in caplog.records if "session lookup failed" in record.getMessage()]
    assert "OperationalError: database is locked" in warning and "\n" not in warning


def test_webhook_without_flush_time_is_kept_then_set_aside_after_seven_days(tmp_path, real_db):
    """T-R1 (OPS-77 R1): a webhook row ended webhook_complete makes no webhook_completed claim without a flush time, since
    there is no fence to read. The answer is an ordinary MISS, so the boot keeps the file for seven days, as on base."""
    key = "agent:main:webhook:alert:9"
    holder = real_db.holder()
    create_session(holder, "hook-9", "webhook", session_key=key)
    end_session(holder, "hook-9", "webhook_complete")
    store = _store(tmp_path, real_db)
    resolution = store.resolve_session_id_for_key(key)
    assert (resolution.outcome, resolution.webhook_completed) == (SessionLookup.MISS, False)
    path = tmp_path / "pending-no-ts.json"
    payload = {"session_key": key, "reason": "adapter_shutdown", "data": {"text": "alert text"}}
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


def test_row_with_unknown_start_is_not_adopted(tmp_path):
    """T-R3 (OPS-77 R3): a row whose start is unknown cannot be shown to be the origin of the flushed message, so the
    FOUND path does not adopt it. The schema keeps started_at NOT NULL, so the row is a stand-in."""
    key = "agent:main:telegram:dm:42"
    db = _FakeGatewayDB({key: {"id": "null-start", "started_at": None}})
    adopted = _store(tmp_path, db).resolve_session_id_for_key(key, not_after=1700000000)
    assert adopted.outcome is SessionLookup.MISS


def test_webhook_row_with_unknown_start_is_not_claimed_as_processed(tmp_path):
    """T-R3 (OPS-77 R3): a webhook row ended webhook_complete with an unknown start cannot be shown to have started
    before the flush, so the webhook check does not claim the flushed message processed. A stand-in row, as above."""
    ended = "agent:main:webhook:alert:8"
    db = _FakeGatewayDB({})
    db.sessions = _FakeSessions([SimpleNamespace(session_key=ended, end_reason="webhook_complete", started_at=None)])
    claimed = _store(tmp_path, db).resolve_session_id_for_key(ended, not_after=1700000000)
    assert (claimed.outcome, claimed.webhook_completed) == (SessionLookup.MISS, False)


@pytest.mark.parametrize("started_at", [float("nan"), float("inf")])
def test_row_with_unreadable_start_is_a_miss_not_an_error(tmp_path, started_at):
    """A start that cannot be read (NaN or infinite) cannot be compared with the flush time, so the row counts as
    started after it: a MISS, not an exception out of the boot path."""
    key = "agent:main:telegram:dm:42"
    db = _FakeGatewayDB({key: {"id": "unreadable-start", "started_at": started_at}})
    assert _store(tmp_path, db).resolve_session_id_for_key(key, not_after=1700000000).outcome is SessionLookup.MISS


def test_webhook_row_ended_agent_close_is_set_aside_unreplayed(tmp_path, real_db):
    """The finder adopts a webhook row ended agent_close, so the store resolves its key to FOUND. The webhook
    message is still never replayed: the flush file is set aside with its bytes, and no row is written."""
    key = "agent:main:webhook:alert:10"
    flush_ts = 4102444800
    holder = real_db.holder()
    create_session(holder, "hook-10", "webhook", session_key=key)
    end_session(holder, "hook-10", "agent_close")
    store = _store(tmp_path, real_db)
    assert store.resolve_session_id_for_key(key, not_after=flush_ts).outcome is SessionLookup.FOUND
    path = tmp_path / "pending-hook-10.json"
    payload = {"session_key": key, "reason": "adapter_shutdown", "ts": flush_ts, "data": {"text": "alert text"}}
    path.write_text(json.dumps(payload))
    before_bytes, before_rows = path.read_bytes(), real_db.messages.count_all()

    def resolve(session_key, not_after=None):
        return store.resolve_session_id_for_key(session_key, not_after=not_after)

    assert _recover_one_payload(None, path, payload, session_resolver=resolve, blocked_sessions={}) is False
    assert not path.exists()
    assert path.with_name(path.name + QUARANTINE_SUFFIX).read_bytes() == before_bytes
    assert real_db.messages.count_all() == before_rows
