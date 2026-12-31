"""A flush file no session claims is set aside after a week, not warned about at every start. A file the
store could not answer for is kept whatever its age. A webhook message is never replayed: one whose session ended
webhook_complete is set aside at once, and so is one the store resolves to an open session."""

import json
import os
import time
from types import SimpleNamespace

from gateway import shutdown_flush
from gateway.session_recovery import SessionLookup, SessionResolution
from gateway.shutdown_flush import QUARANTINE_SUFFIX, UNCLAIMED_SPOOL_MAX_AGE_DAYS, _recover_one_payload

WEBHOOK_KEY = "agent:main:webhook:alert:1"
TELEGRAM_KEY = "agent:main:telegram:dm:42"


def _spool(tmp_path, age_days, name="pending-abc.json", session_key=WEBHOOK_KEY):
    path = tmp_path / name
    payload = {"session_key": session_key, "reason": "adapter_shutdown",
               "ts": 1, "data": {"text": "alert text"}}
    path.write_text(json.dumps(payload))
    old = time.time() - age_days * 86400
    os.utime(path, (old, old))
    return path, payload


def _resolver(resolution):
    """A session resolver that answers the same resolution for every key."""
    return lambda session_key, not_after=None: resolution


def test_old_unresolvable_file_is_moved_aside_with_its_text(tmp_path):
    path, payload = _spool(tmp_path, UNCLAIMED_SPOOL_MAX_AGE_DAYS + 1)
    assert _recover_one_payload(None, path, payload, blocked_sessions={}) is False
    assert not path.exists()
    assert "alert text" in path.with_name(path.name + QUARANTINE_SUFFIX).read_text()


def test_recent_unresolvable_file_stays_for_the_next_start(tmp_path):
    path, payload = _spool(tmp_path, 1)
    assert _recover_one_payload(None, path, payload, blocked_sessions={}) is False
    assert path.exists()
    assert not path.with_name(path.name + QUARANTINE_SUFFIX).exists()


def test_lookup_error_keeps_the_file_past_seven_days(tmp_path, caplog):
    """T7: a failed lookup says nothing about the session, so the file is never set aside, however old."""
    path, payload = _spool(tmp_path, UNCLAIMED_SPOOL_MAX_AGE_DAYS + 1)
    resolver = _resolver(SessionResolution(SessionLookup.LOOKUP_ERROR))
    assert _recover_one_payload(None, path, payload, session_resolver=resolver, blocked_sessions={}) is False
    assert path.exists()
    assert not path.with_name(path.name + QUARANTINE_SUFFIX).exists()
    assert "session lookup failed" in caplog.text


def test_webhook_ended_webhook_complete_is_set_aside_at_once_with_its_bytes(tmp_path, caplog):
    """T8: a webhook whose session ended webhook_complete is moved aside now, unchanged, and the warning says why."""
    path, payload = _spool(tmp_path, 1)
    before = path.read_bytes()
    resolver = _resolver(SessionResolution(SessionLookup.MISS, webhook_completed=True))
    assert _recover_one_payload(None, path, payload, session_resolver=resolver, blocked_sessions={}) is False
    target = path.with_name(path.name + QUARANTINE_SUFFIX)
    assert not path.exists()
    assert target.read_bytes() == before
    assert "its session ended webhook_complete, so the message is not replayed" in caplog.text


def test_other_miss_is_kept_under_seven_days_and_set_aside_after(tmp_path):
    """T9: an unclaimed file keeps its age-based life; only a week-old one is set aside."""
    resolver = _resolver(SessionResolution(SessionLookup.MISS))
    recent, recent_payload = _spool(tmp_path, 1, name="recent.json")
    assert _recover_one_payload(None, recent, recent_payload, session_resolver=resolver, blocked_sessions={}) is False
    assert recent.exists()
    old, old_payload = _spool(tmp_path, UNCLAIMED_SPOOL_MAX_AGE_DAYS + 1, name="old.json")
    assert _recover_one_payload(None, old, old_payload, session_resolver=resolver, blocked_sessions={}) is False
    assert not old.exists()
    assert old.with_name("old.json" + QUARANTINE_SUFFIX).exists()


def test_boot_lookup_error_warning_names_the_exception_class(tmp_path, caplog):
    """F2 (OPS-77): a boot LOOKUP_ERROR keeps the file, and its WARNING names the exception class the store raised.
    The warning never carries the payload text."""
    path, payload = _spool(tmp_path, 1)

    def failing_resolver(session_key, not_after=None):
        raise RuntimeError("database is locked")

    assert _recover_one_payload(None, path, payload, session_resolver=failing_resolver, blocked_sessions={}) is False
    assert path.exists()
    assert "RuntimeError" in caplog.text
    assert "alert text" not in caplog.text


def test_lookup_error_without_detail_warns_no_detail(tmp_path, caplog):
    """T-R4 (OPS-77 R4): a LOOKUP_ERROR that carries no error detail says so in the boot WARNING, not ``None``."""
    path, payload = _spool(tmp_path, 1)
    resolver = _resolver(SessionResolution(SessionLookup.LOOKUP_ERROR))
    assert _recover_one_payload(None, path, payload, session_resolver=resolver, blocked_sessions={}) is False
    assert path.exists()
    assert "no detail" in caplog.text
    assert "(None)" not in caplog.text


def test_lookup_error_detail_is_capped_at_200_characters_in_the_boot_warning(tmp_path, caplog):
    """T-R4 (OPS-77 R4): a long store error is cut to 200 characters in the boot WARNING, and the rest is not logged."""
    path, payload = _spool(tmp_path, 1)
    detail = "RuntimeError: " + "q" * 300
    resolver = _resolver(SessionResolution(SessionLookup.LOOKUP_ERROR, error=detail))
    assert _recover_one_payload(None, path, payload, session_resolver=resolver, blocked_sessions={}) is False
    assert detail[:200] in caplog.text
    assert "q" * 201 not in caplog.text


def test_found_session_replays_the_text_into_that_session(tmp_path):
    """T10: a FOUND resolution replays the flush text into the resolved session, through the resolved store."""
    path, payload = _spool(tmp_path, 1, session_key=TELEGRAM_KEY)
    appended = []
    store = SimpleNamespace(messages=SimpleNamespace(
        append=lambda session_id, message: appended.append((session_id, message.content))))
    resolver = _resolver(SessionResolution(SessionLookup.FOUND, "open-sid", store))
    assert _recover_one_payload(None, path, payload, session_resolver=resolver, blocked_sessions={}) is True
    assert appended == [("open-sid", "alert text")]


def test_webhook_found_session_is_set_aside_unreplayed_with_its_bytes(tmp_path, caplog):
    """A webhook is never replayed, even when the store resolves its key to an open session: the FOUND resolution
    sets the file aside with its bytes unchanged, and appends nothing."""
    path, payload = _spool(tmp_path, 1)
    before = path.read_bytes()
    appended = []
    store = SimpleNamespace(messages=SimpleNamespace(
        append=lambda session_id, message: appended.append(session_id)))
    resolver = _resolver(SessionResolution(SessionLookup.FOUND, "open-sid", store))
    assert _recover_one_payload(None, path, payload, session_resolver=resolver, blocked_sessions={}) is False
    assert not path.exists()
    assert path.with_name(path.name + QUARANTINE_SUFFIX).read_bytes() == before
    assert appended == []
    assert "webhook messages are not replayed by design" in caplog.text


def test_webhook_payload_naming_a_session_is_set_aside_unreplayed(tmp_path):
    """A webhook payload that carries its own session_id is not appended either, on the same terms as a resolved one."""
    path, payload = _spool(tmp_path, 1)
    payload["data"]["session_id"] = "open-sid"
    path.write_text(json.dumps(payload))
    before = path.read_bytes()
    appended = []
    persistence = SimpleNamespace(messages=SimpleNamespace(
        append=lambda session_id, message: appended.append(session_id)))
    assert _recover_one_payload(persistence, path, payload, blocked_sessions={}) is False
    assert not path.exists()
    assert path.with_name(path.name + QUARANTINE_SUFFIX).read_bytes() == before
    assert appended == []
