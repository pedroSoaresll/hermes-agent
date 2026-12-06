"""Active /goal rows must not be orphaned by a gateway restart or a failed turn (audit R5); quiet status notices (R9)."""
from __future__ import annotations

import asyncio
from itertools import pairwise
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.run_goal_rekick import (
    MAX_BACKOFF_SECONDS, MAX_FUTILE_REKICKS, MAX_IDLE_SECONDS, STALE_AFTER_SECONDS, is_stalled, rekick_backoff,
    rekick_candidates, rekick_stalled_goals,
)
from gateway.run_goals import goal_notice_allowed
from persistence.core.errors import AuthorityRefusal

NOW = 10_000.0


def state(**kw):
    base = dict(status="active", last_turn_at=NOW - 3600, created_at=NOW - 7200, waiting_until=0.0,
                waiting_on_pid=None, waiting_on_session=None)
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.mark.parametrize("st,expected", [
    (state(), True),
    (state(last_turn_at=NOW - 60), False),                    # a turn just ran
    (state(status="paused"), False),
    (state(status="done"), False),
    (state(waiting_until=NOW + 300), False),                  # parked on a timer
    (state(waiting_on_pid=4242), False),                      # parked on a process
    (state(waiting_on_session="s2"), False),
    (state(last_turn_at=0.0, created_at=NOW - 3600), True),   # armed, never ran a turn
    (None, False),
])
def test_is_stalled(st, expected):
    assert is_stalled(st, NOW) is expected


def test_rekick_candidates_skip_busy_suspended_and_originless():
    entries = [
        SimpleNamespace(session_id="a", origin=object(), suspended=False, session_key="ka"),
        SimpleNamespace(session_id="b", origin=object(), suspended=True, session_key="kb"),
        SimpleNamespace(session_id="c", origin=None, suspended=False, session_key="kc"),
        SimpleNamespace(session_id="d", origin=object(), suspended=False, session_key="kd"),
    ]
    got = rekick_candidates(entries, lambda sid: state(), NOW, is_busy=lambda e: e.session_id == "d")
    assert [e.session_id for e in got] == ["a"]


@pytest.mark.parametrize("mode,decision,expected", [
    ("all", {"should_continue": True}, True),
    ("all", {"should_continue": False}, True),
    ("final_only", {"should_continue": True}, False),
    ("final_only", {"should_continue": False}, True),
    ("off", {"should_continue": False}, False),
    ("bogus", {"should_continue": True}, True),               # unknown value behaves like the default
])
def test_goal_notice_allowed(mode, decision, expected):
    assert goal_notice_allowed(mode, decision) is expected


def test_default_config_has_status_notices_all():
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    assert DEFAULT_CONFIG["goals"]["status_notices"] == "all"


class FakeStore:
    def __init__(self, entries, rows=None):
        self._e = entries
        self.rows = rows or {}  # session id -> its state.db row (end_reason); a session not listed has a live row

    def _persistence_for_session_id(self, sid):
        return SimpleNamespace(sessions=SimpleNamespace(get=self.rows.get))

    def _is_session_ended_in_db(self, sid, session_key=None):  # the real store's verdict: ended or missing row
        if sid not in self.rows:
            return False
        row = self.rows[sid]
        return row is None or row.end_reason is not None

    def list_sessions(self):
        return self._e

    def peek_session_id(self, key):
        return next(e.session_id for e in self._e if e.session_key == key)


class FakeRunner:
    def __init__(self, entries, busy=(), outcome=True):
        self.session_store = FakeStore(entries)
        self.enqueued = []
        self.outcome = outcome  # what the admission returns, or the refusal it raises
        self._busy = set(busy)
        self.adapter = SimpleNamespace(_active_sessions={k: object() for k in self._busy})

    def _restored_source(self, entry):
        return SimpleNamespace(chat_id=entry.session_key)

    def _delivery_adapter_for(self, source):
        return self.adapter

    def _synthetic_prompt_event(self, source, prompt):
        return ("event", prompt)

    def _profile_scope_for_source(self, source):
        return nullcontext()

    def _profile_scope_key_for_source(self, source):
        return None

    async def _run_in_executor_with_context(self, fn):
        return fn()


def _entry(sid):
    return SimpleNamespace(session_id=sid, origin=object(), suspended=False, session_key=f"key-{sid}")


class FakeManager:
    paused = []
    turns_used = 0

    def __init__(self, session_id, **_kw):
        self.sid = session_id
        paused = any(sid == session_id for sid, _ in FakeManager.paused)
        self.state = state(turns_used=FakeManager.turns_used, status="paused" if paused else "active")

    def pause(self, reason="user-paused"):
        FakeManager.paused.append((self.sid, reason))

    def is_active(self):
        return True

    def is_waiting(self):
        return False

    def next_continuation_prompt(self):
        return "[Continuing toward your standing goal]\nGoal: x"


async def _fake_admit(runner, adapter, source, prompt):
    outcome = runner.outcome.get(source.chat_id, True) if isinstance(runner.outcome, dict) else runner.outcome
    if isinstance(outcome, BaseException):
        raise outcome
    if outcome:
        runner.enqueued.append((source.chat_id, ("event", prompt)))
    return outcome


def _run(runner, now=NOW):
    with patch("gateway.run_goal_rekick.GoalManager", FakeManager), \
         patch("gateway.run_goal_rekick._admit_kick", _fake_admit), \
         patch("gateway.run._profile_runtime_scope", lambda home, **kw: nullcontext()):
        return asyncio.run(rekick_stalled_goals(runner, now=now))


def test_rekick_enqueues_one_continuation_per_stalled_goal():
    r = FakeRunner([_entry("a"), _entry("b")])
    assert _run(r) == 2
    assert [k for k, _ in r.enqueued] == ["key-a", "key-b"]
    assert r.enqueued[0][1][1].startswith("[Continuing toward your standing goal]")


def test_rekick_skips_a_session_with_a_turn_in_flight():
    r = FakeRunner([_entry("a"), _entry("b")], busy=("key-a",))
    assert _run(r) == 1 and r.enqueued[0][0] == "key-b"


def test_rekick_does_not_double_kick_within_the_stale_window():
    r = FakeRunner([_entry("a")])
    assert _run(r) == 1 and _run(r) == 0


@pytest.mark.parametrize("count,expected", [
    (0, 0.0), (1, 0.0), (MAX_FUTILE_REKICKS, 0.0),
    (MAX_FUTILE_REKICKS + 1, STALE_AFTER_SECONDS * 2),
    (MAX_FUTILE_REKICKS + 2, STALE_AFTER_SECONDS * 4),
    (MAX_FUTILE_REKICKS + 3, MAX_BACKOFF_SECONDS),
    (MAX_FUTILE_REKICKS + 10, MAX_BACKOFF_SECONDS),
    (10**9, MAX_BACKOFF_SECONDS),  # a huge count must not overflow the exponent
])
def test_rekick_backoff_table(count, expected):
    assert rekick_backoff(count) == expected
    assert MAX_BACKOFF_SECONDS == 3600.0


def _outage(r, scans):
    """Scan every 100s of a fake clock; return the clock times at which a kick happened."""
    return [t for t in range(0, scans * 100, 100) if _run(r, NOW + t)]


def test_an_outage_never_pauses_a_goal_and_the_kick_spacing_backs_off(caplog):
    FakeManager.paused.clear()
    FakeManager.turns_used = 0  # every resumed turn fails: turns_used never moves
    r = FakeRunner([_entry("a")])
    with caplog.at_level("WARNING", logger="gateway.run"):
        times = _outage(r, 160)
    gaps = [b - a for a, b in pairwise(times)]
    assert gaps == [600, 600, 600, 1200, 2400, 3600, 3600]  # 4th kick onward: the backoff
    assert FakeManager.paused == []
    warned = [rec for rec in caplog.records if "no progress after" in rec.getMessage()]
    assert len(warned) == 1 and "backing off" in warned[0].getMessage()


def test_progress_after_backoff_resets_the_spacing():
    FakeManager.paused.clear()
    FakeManager.turns_used = 0
    r = FakeRunner([_entry("a")])
    now = NOW
    for _ in range(MAX_FUTILE_REKICKS + 2):  # deep into backoff
        assert _run(r, now) == 1
        now += max(STALE_AFTER_SECONDS, rekick_backoff(r.__dict__["_goal_rekick_futile"]["a"][0])) + 1
    FakeManager.turns_used = 7  # the outage ended: a turn ran
    assert _run(r, now) == 1 and r.__dict__["_goal_rekick_futile"]["a"][0] == 1
    assert _run(r, now + STALE_AFTER_SECONDS - 1) == 0
    assert _run(r, now + STALE_AFTER_SECONDS + 1) == 1


def test_a_goal_idle_past_the_limit_is_still_retired_during_backoff():
    FakeManager.paused.clear()
    FakeManager.turns_used = 0
    r = FakeRunner([_entry("a")])
    now = NOW
    for _ in range(MAX_FUTILE_REKICKS + 2):
        assert _run(r, now) == 1
        now += max(STALE_AFTER_SECONDS, rekick_backoff(r.__dict__["_goal_rekick_futile"]["a"][0])) + 1
    assert _run(r, NOW + MAX_IDLE_SECONDS - 3600 + 1) == 0  # last turn NOW-3600: now idle past the limit
    assert FakeManager.paused and FakeManager.paused[0][1].startswith("rekick: idle")
    assert "a" not in r.__dict__["_goal_rekick_futile"]


def test_backoff_is_per_session():
    FakeManager.paused.clear()
    FakeManager.turns_used = 0
    r = FakeRunner([_entry("a")])
    now = NOW
    for _ in range(MAX_FUTILE_REKICKS + 2):  # "a" is deep in backoff
        assert _run(r, now) == 1
        now += max(STALE_AFTER_SECONDS, rekick_backoff(r.__dict__["_goal_rekick_futile"]["a"][0])) + 1
    r.session_store._e.append(_entry("b"))
    assert _run(r, now - 100) == 1 and r.enqueued[-1][0] == "key-b"  # "b" is kicked at once, "a" still waits
    assert _run(r, now) == 1 and r.enqueued[-1][0] == "key-a"  # and "a" runs once its own spacing elapsed


def test_rekick_budget_resets_when_the_goal_made_progress():
    FakeManager.paused.clear()
    r = FakeRunner([_entry("a")])
    total = 0
    for i in range(6):
        FakeManager.turns_used = i  # a turn ran between kicks
        total += _run(r, NOW + i * 700)
    assert total == 6 and FakeManager.paused == []


def test_rekick_retries_an_undriveable_session_then_pauses_without_burning_the_cap(caplog):
    """No route to admit to can be a transient refusal ``admit_route_wake`` suppressed: retried, paused after the cap."""
    FakeManager.paused.clear()
    FakeManager.turns_used = 0
    r = FakeRunner([_entry("a")], outcome=False)
    with caplog.at_level("INFO", logger="gateway.run"):
        kicks = [_run(r, NOW + i * 300) for i in range(5)]
    assert kicks == [0, 0, 0, 0, 0] and "resumed" not in caplog.text
    assert FakeManager.paused == [("a", "rekick: undriveable (refused 4x: no route to admit to)")]
    assert r.__dict__["_goal_rekick_futile"] == {}


def test_rekick_pauses_on_a_permanent_refusal():
    from persistence.core.errors import AuthorityRefusal
    FakeManager.paused.clear()
    r = FakeRunner([_entry("a")], outcome=AuthorityRefusal("not_found"))
    assert _run(r) == 0
    assert FakeManager.paused == [("a", "rekick: undriveable (not_found)")]


def test_rekick_retries_a_retryable_refusal_then_gives_up_visibly(caplog):
    from persistence.core.errors import AuthorityRefusal
    FakeManager.paused.clear()
    FakeManager.turns_used = 0
    r = FakeRunner([_entry("a")], outcome=AuthorityRefusal("runtime_draining"))
    with caplog.at_level("INFO", logger="gateway.run"):
        kicks = [_run(r, NOW + i * 300) for i in range(5)]
    assert kicks == [0, 0, 0, 0, 0] and "resumed" not in caplog.text
    assert r.__dict__["_goal_rekick_futile"] == {}  # a refusal is not a futile resume
    assert FakeManager.paused == [("a", "rekick: undriveable (refused 4x: runtime_draining)")]


def test_rekick_refusal_count_resets_once_admitted():
    from persistence.core.errors import AuthorityRefusal
    FakeManager.paused.clear()
    r = FakeRunner([_entry("a")], outcome=AuthorityRefusal("runtime_draining"))
    assert _run(r) == 0 and r.__dict__["_goal_rekick_refused"] == {"a": 1}
    r.outcome = True
    assert _run(r, NOW + 300) == 1 and r.__dict__["_goal_rekick_refused"] == {}
    assert FakeManager.paused == []


def test_rekick_does_nothing_while_the_emergency_stop_is_engaged(monkeypatch):
    import agent.estop
    FakeManager.paused.clear()
    FakeManager.turns_used = 0
    r = FakeRunner([_entry("a")], outcome=AuthorityRefusal("runtime_draining"))
    monkeypatch.setattr(agent.estop, "is_engaged", lambda: True)
    assert [_run(r, NOW + i * 700) for i in range(5)] == [0, 0, 0, 0, 0]
    assert r.enqueued == [] and FakeManager.paused == []
    assert not r.__dict__.get("_goal_rekick_futile") and not r.__dict__.get("_goal_rekick_refused")
    monkeypatch.setattr(agent.estop, "is_engaged", lambda: False)
    r.outcome = True
    assert _run(r, NOW + 5 * 700) == 1


def test_rekick_pauses_a_goal_whose_session_ended_instead_of_reviving_it():
    """A webhook one-shot or a closed CLI session ended on purpose: a kick would run on a new goal-less session."""
    FakeManager.paused.clear()
    FakeManager.turns_used = 0
    r = FakeRunner([_entry("a"), _entry("b"), _entry("c")])
    r.session_store.rows = {"a": SimpleNamespace(ended_at=NOW - 60, end_reason="webhook_complete"),
                            "b": SimpleNamespace(ended_at=None, end_reason=None),  # a restart mid-turn
                            "c": None}  # hard-deleted: routing would re-home it onto a new session
    assert _run(r) == 1 and [k for k, _ in r.enqueued] == ["key-b"]
    assert FakeManager.paused == [("a", "rekick: session ended (webhook_complete)"),
                                  ("c", "rekick: session ended (no session row)")]


def test_rekick_never_revives_a_goal_idle_over_a_day():
    FakeManager.paused.clear()
    FakeManager.turns_used = 0
    r = FakeRunner([_entry("a")])
    assert _run(r, NOW + 86400) == 0 and r.enqueued == []  # last turn NOW - 3600: idle 25h
    assert FakeManager.paused == [("a", "rekick: idle 25h, past the 24h revival limit")]


def test_rekick_isolates_an_unexpected_error_to_its_session(caplog):
    FakeManager.paused.clear()
    FakeManager.turns_used = 0
    r = FakeRunner([_entry("a"), _entry("b")], outcome={"key-a": RuntimeError("boom")})
    with caplog.at_level("WARNING", logger="gateway.run"):
        assert _run(r) == 1
    assert [k for k, _ in r.enqueued] == ["key-b"]
    assert r.__dict__["_goal_rekick_refused"] == {"a": 1} and FakeManager.paused == []
    assert any(rec.levelname == "WARNING" and "a" in rec.getMessage() for rec in caplog.records)


def test_busy_check_sees_a_local_admission_stored_under_the_receipt_id(monkeypatch):
    """A rotated local transcript's automation rows sit under the receipt id, not the lineage root."""
    from gateway import run_goal_rekick, session_authorities, session_persistence, session_viewer_automation
    rows = {"receipt-1": ["queued row"]}
    authority = SimpleNamespace(logical_owner=lambda sid: sid)
    persistence = SimpleNamespace(admissions=SimpleNamespace(list=lambda session_id: rows.get(session_id, [])))
    monkeypatch.setattr(session_authorities, "active_authority", lambda runner: authority)
    monkeypatch.setattr(session_persistence, "authority_persistence", lambda a: persistence)
    monkeypatch.setattr(session_viewer_automation, "viewer_driven", lambda a, chat_id: False)
    assert run_goal_rekick._driven_elsewhere(object(), "rotated-transcript", "receipt-1") is True
    assert run_goal_rekick._driven_elsewhere(object(), "rotated-transcript", "other-receipt") is False


def test_rekick_skips_a_session_whose_turn_started_during_the_scan():
    """A message that arrived during the executor hop owns the session: its turn's goal hook continues the goal."""
    r = FakeRunner([_entry("a"), _entry("b")])

    async def scan_then_a_turn_starts(fn):
        found = fn()
        r.adapter._active_sessions["key-a"] = object()
        return found

    r._run_in_executor_with_context = scan_then_a_turn_starts
    assert _run(r) == 1 and [k for k, _ in r.enqueued] == ["key-b"]
    assert "a" not in r.__dict__["_goal_rekick_futile"]
