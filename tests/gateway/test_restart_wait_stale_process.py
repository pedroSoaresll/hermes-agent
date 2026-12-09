"""A restart-when-idle does not wait forever on an old background process nobody is waiting for.

A notify-watched background process (a ``git commit`` left running, say) whose owning session had no
live turn held a SIGUSR1 restart for ~4h. Past ``agent.restart_stale_process_age`` such a unit stops
holding the idle wait (``stop()`` kills it); a young one, or one whose session still has a live
turn, keeps holding it. Status reports still list it, marked ``stale``.
"""
import logging
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import gateway.run as gateway_run
from gateway import restart_when_idle
from tests.gateway.restart_test_helpers import make_restart_runner
from terminal_backends.process_registry import process_registry

SESSION = "agent:main:telegram:dm:123456"


def _runner(*, age_limit=1800.0):
    runner, _adapter = make_restart_runner()
    runner._live_process_watchers = {"proc_git"}
    runner._restart_stale_process_age = age_limit
    runner._session_state(SESSION)  # a known session with no turn running
    return runner


@pytest.fixture
def git_commit(monkeypatch):
    """One watched process, ``proc_git``, owned by ``SESSION``; call it with an age in seconds."""
    proc = SimpleNamespace(pid=4242, command="git commit -m wip", session_key=SESSION, exited=False,
                           started_at=time.time())

    def at_age(seconds):
        proc.started_at = time.time() - seconds
    monkeypatch.setattr(process_registry, "get", lambda pid: proc if pid == "proc_git" else None)
    monkeypatch.setattr(restart_when_idle, "delegation_units", lambda now: [])
    return at_age


def test_an_old_process_whose_session_has_no_live_turn_does_not_hold_the_restart(git_commit, caplog):
    git_commit(4 * 3600)
    runner = _runner()
    with caplog.at_level(logging.INFO, logger="gateway.run"):
        assert restart_when_idle._idle(runner) is True
        assert restart_when_idle._idle(runner) is True  # every poll re-checks; the log is once
    logged = [r.getMessage() for r in caplog.records if "proc_git" in r.getMessage()]
    assert len(logged) == 1, logged
    assert SESSION in logged[0] and "stopped by the restart" in logged[0]
    assert "git commit" not in logged[0]  # commands are user content


def test_status_still_lists_the_stale_process_without_logging_it(git_commit, caplog):
    git_commit(4 * 3600)
    runner = _runner()
    with caplog.at_level(logging.INFO, logger="gateway.run"):
        units = restart_when_idle.background_units(runner)
    assert [(u["process_id"], u.get("stale")) for u in units] == [("proc_git", True)]
    assert not [r for r in caplog.records if "proc_git" in r.getMessage()]


def test_an_old_process_whose_session_has_a_live_turn_still_holds_the_restart(git_commit):
    git_commit(4 * 3600)
    runner = _runner()
    runner._running_agents[SESSION] = MagicMock()
    runner._awaitable_work_count = lambda: 0  # isolate the background-unit check
    assert restart_when_idle._idle(runner) is False


def test_a_young_process_still_holds_the_restart(git_commit):
    git_commit(60)
    assert restart_when_idle._idle(_runner()) is False


def test_a_zero_age_limit_keeps_every_process_holding_the_restart(git_commit):
    git_commit(4 * 3600)
    assert restart_when_idle._idle(_runner(age_limit=0.0)) is False


def test_load_restart_stale_process_age_from_config(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    assert gateway_run.GatewayRunner._load_restart_stale_process_age() == 1800.0
    (tmp_path / "config.yaml").write_text("agent:\n  restart_stale_process_age: 600\n", encoding="utf-8")
    assert gateway_run.GatewayRunner._load_restart_stale_process_age() == 600.0
    (tmp_path / "config.yaml").write_text("agent:\n  restart_stale_process_age: 0\n", encoding="utf-8")
    assert gateway_run.GatewayRunner._load_restart_stale_process_age() == 0.0
