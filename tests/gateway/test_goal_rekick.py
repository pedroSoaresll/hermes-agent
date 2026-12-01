"""Active /goal rows must not be orphaned by a gateway restart or a failed turn (audit R5); quiet status notices (R9)."""
from __future__ import annotations

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.run_goal_rekick import is_stalled, rekick_candidates, rekick_stalled_goals
from gateway.run_goals import goal_notice_allowed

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
    def __init__(self, entries):
        self._e = entries

    def list_sessions(self):
        return self._e

    def peek_session_id(self, key):
        return next(e.session_id for e in self._e if e.session_key == key)


class FakeRunner:
    def __init__(self, entries, busy=()):
        self.session_store = FakeStore(entries)
        self.enqueued = []
        self._busy = set(busy)
        self.adapter = SimpleNamespace(_active_sessions={k: object() for k in self._busy})

    def _restored_source(self, entry):
        return SimpleNamespace(chat_id=entry.session_key)

    def _delivery_adapter_for(self, source):
        return self.adapter

    def _synthetic_prompt_event(self, source, prompt):
        return ("event", prompt)

    def _enqueue_fifo(self, key, event, adapter):
        self.enqueued.append((key, event))

    async def _run_in_executor_with_context(self, fn):
        return fn()


def _entry(sid):
    return SimpleNamespace(session_id=sid, origin=object(), suspended=False, session_key=f"key-{sid}")


class FakeManager:
    def __init__(self, session_id, **_kw):
        self.state = state()

    def is_active(self):
        return True

    def next_continuation_prompt(self):
        return "[Continuing toward your standing goal]\nGoal: x"


def _run(runner):
    with patch("gateway.run_goal_rekick.GoalManager", FakeManager), \
         patch("gateway.run._profile_runtime_scope", lambda home: nullcontext()):
        return asyncio.run(rekick_stalled_goals(runner, now=NOW))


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
