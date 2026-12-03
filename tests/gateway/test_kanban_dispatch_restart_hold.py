"""A pending restart holds new kanban claims so the gateway can reach idle; maintenance goes on.

Restart-when-idle keeps admission open, so a dispatcher that keeps claiming cards back to back
never lets the wait finish.
"""
from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

import pytest

from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def spawned(tmp_path, monkeypatch):
    """A temp board home and an unconstrained host; returns the ids the dispatcher spawned."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.discard(str(kb.kanban_db_path(board="default").resolve()))
    kb.init_db()
    config = {"kanban": {"dispatch_in_gateway": True, "dispatch_interval_seconds": 1,
                         "auto_decompose": False, "max_in_progress": 20}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: config)
    monkeypatch.setattr(kbd, "_memory_pressure_level", lambda: "ok")
    monkeypatch.setattr("gateway.lifecycle_ledger.cpu_pressure_over_limit", lambda: None)
    calls: list[str] = []
    monkeypatch.setattr(kbd, "_default_spawn", lambda task, workspace, board=None: calls.append(task.id))
    return calls


def _run_dispatcher(monkeypatch, runner, after_tick) -> None:
    """Drive the real watcher; ``after_tick(n)`` replaces the inter-tick sleep and returns False to stop."""
    ticks = 0

    async def between_ticks(_interval):
        nonlocal ticks
        ticks += 1
        runner._running = after_tick(ticks)

    async def no_boot_delay(_delay):
        return None

    runner._running = True
    runner._sleep_between_ticks = between_ticks
    monkeypatch.setattr("gateway.kanban_watchers.asyncio.sleep", no_boot_delay)
    asyncio.run(runner._kanban_dispatcher_watcher())


def _card(conn, tid):
    row = conn.execute("SELECT status, claim_lock, consecutive_failures FROM tasks WHERE id = ?", (tid,)).fetchone()
    events = conn.execute("SELECT COUNT(*) FROM task_events WHERE task_id = ?", (tid,)).fetchone()[0]
    runs = conn.execute("SELECT COUNT(*) FROM task_runs WHERE task_id = ?", (tid,)).fetchone()[0]
    return tuple(row), events, runs


@pytest.mark.parametrize("pending_flag", ["_restart_requested", "_draining"])
def test_pending_restart_claims_nothing_but_keeps_reclaiming_until_it_fails(
    spawned, monkeypatch, caplog, pending_flag,
):
    with kbc.connect_closing() as conn:
        ready = kb.create_task(conn, title="ready", assignee="default")
        review = kb.create_task(conn, title="review", assignee="default")
        conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (review,))
        dead = kb.create_task(conn, title="dead claim", assignee="default")
        assert kb.claim_task(conn, dead) is not None
        conn.execute("UPDATE tasks SET claim_expires = ? WHERE id = ?", (int(time.time()) - 60, dead))
        conn.commit()
        before = {tid: _card(conn, tid) for tid in (ready, review)}

    runner = object.__new__(GatewayRunner)
    setattr(runner, pending_flag, True)
    held: dict = {}

    def after_tick(tick):
        if tick == 8:  # past the stuck-dispatcher window; now the restart fails and resets its flag
            with kbc.connect_closing() as conn:
                held.update(cards={tid: _card(conn, tid) for tid in (ready, review)},
                            dead=_card(conn, dead)[0], spawned=list(spawned))
            setattr(runner, pending_flag, False)
        return tick < 9

    with caplog.at_level(logging.INFO, logger="gateway.run"):
        _run_dispatcher(monkeypatch, runner, after_tick)

    assert held["spawned"] == []
    assert held["cards"] == before
    assert held["dead"][:2] == ("ready", None)  # the expired claim was still reclaimed
    messages = [record.getMessage() for record in caplog.records]
    assert sum("restart pending" in message for message in messages) == 1
    assert not any("dispatcher stuck" in message for message in messages)
    assert sorted(spawned) == sorted([ready, review, dead])


def test_restart_requested_mid_tick_holds_the_boards_not_yet_dispatched(spawned, monkeypatch):
    kb.create_board("second")
    cards = {}
    for board in ("default", "second"):
        with kbc.connect_closing(board=board) as conn:
            cards[board] = kb.create_task(conn, title=board, assignee="default")
    runner = object.__new__(GatewayRunner)

    def spawn_then_request_restart(task, workspace, board=None):
        spawned.append(task.id)
        runner._restart_requested = True

    monkeypatch.setattr(kbd, "_default_spawn", spawn_then_request_restart)

    _run_dispatcher(monkeypatch, runner, lambda tick: tick < 2)

    assert len(spawned) == 1
    left = next(board for board, tid in cards.items() if tid not in spawned)
    with kbc.connect_closing(board=left) as conn:
        assert _card(conn, cards[left])[0] == ("ready", None, 0)
