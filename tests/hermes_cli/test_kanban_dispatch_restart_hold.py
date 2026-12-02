"""A pending restart or a drain holds the embedded dispatcher's new workers.

Restart-when-idle serves normally until nothing is in flight. A dispatcher that keeps starting
cards during that wait postpones the restart without bound under a steady queue.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest

from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.kanban_db import write_txn

HOLD_FLAGS = ["_restart_requested", "_draining", "_external_drain_active"]
HELD, RESUMED = "holding new worker spawns", "resuming worker spawns"


@pytest.fixture
def kanban_home(tmp_path, monkeypatch, all_assignees_spawnable):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {
        "kanban": {"dispatch_interval_seconds": 1, "auto_decompose": False, "max_in_progress": 10}})
    monkeypatch.setattr(kbd, "_memory_pressure_level", lambda: "normal")
    monkeypatch.setattr(kbd, "review_dispatch_enabled", lambda: True)
    kb.init_db()
    return home


@pytest.fixture
def spawns(monkeypatch):
    started: list[str] = []
    monkeypatch.setattr(kbd, "_default_spawn", lambda task, workspace, board=None: started.append(task.id))
    return started


def _runner() -> GatewayRunner:
    runner = object.__new__(GatewayRunner)
    runner._running = True
    runner._draining = runner._restart_requested = runner._external_drain_active = False
    return runner


def _card(lane: str = "ready") -> str:
    with kbc.connect() as conn:
        task = kb.create_task(conn, title=lane, assignee="alice")
        if lane == "review":
            with write_txn(conn):
                conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (task,))
    return task


def _snapshot(task: str) -> tuple:
    with kbc.connect() as conn:
        row = conn.execute(
            "SELECT status, claim_lock, consecutive_failures, current_run_id FROM tasks WHERE id = ?",
            (task,)).fetchone()
        events = conn.execute("SELECT COUNT(*) FROM task_events WHERE task_id = ?", (task,)).fetchone()[0]
    return tuple(row), events


def _watch(monkeypatch, runner, ticks: int, after_tick=lambda n: None) -> None:
    """Run the real watcher loop for *ticks* ticks; ``after_tick(n)`` runs between them."""
    done = 0

    async def _between(_interval):
        nonlocal done
        done += 1
        after_tick(done)
        runner._running = done < ticks

    async def _no_boot_delay(_delay):
        return None

    runner._sleep_between_ticks = _between
    monkeypatch.setattr("gateway.kanban_watchers.asyncio.sleep", _no_boot_delay)
    asyncio.run(asyncio.wait_for(runner._kanban_dispatcher_watcher(), timeout=60))


@pytest.mark.parametrize("lane", ["ready", "review"])
@pytest.mark.parametrize("flag", HOLD_FLAGS)
def test_a_held_gateway_starts_no_worker_and_resumes_when_released(
    kanban_home, spawns, monkeypatch, caplog, flag, lane,
):
    task = _card(lane)
    before = _snapshot(task)
    runner = _runner()
    setattr(runner, flag, True)
    while_held: list = []

    def after_tick(n):
        if n == 10:  # well past the stuck-warning window
            while_held.append((list(spawns), _snapshot(task)))
            setattr(runner, flag, False)

    with caplog.at_level(logging.INFO, logger="gateway.run"):
        _watch(monkeypatch, runner, 12, after_tick)

    assert while_held == [([], before)], "a held card is not claimed, charged or written to"
    assert spawns == [task], "spawning resumes once the flag is cleared"
    messages = [record.getMessage() for record in caplog.records]
    assert sum(HELD in m for m in messages) == 1
    assert sum(RESUMED in m for m in messages) == 1
    assert not any("dispatcher stuck" in m for m in messages)


def test_a_held_tick_still_reclaims_a_dead_run(kanban_home, spawns, monkeypatch):
    task = _card()
    with kbc.connect() as conn:
        assert kb.claim_task(conn, task) is not None
        with write_txn(conn):
            conn.execute("UPDATE tasks SET claim_expires = 1 WHERE id = ?", (task,))
    runner = _runner()
    runner._restart_requested = True

    _watch(monkeypatch, runner, 2)

    with kbc.connect() as conn:
        card = kb.get_task(conn, task)
    assert (card.status, card.claim_lock, spawns) == ("ready", None, [])


@pytest.mark.parametrize("lane", ["ready", "review"])
def test_a_restart_requested_mid_tick_stops_the_remaining_cards(kanban_home, monkeypatch, lane):
    _card(lane), _card(lane), _card(lane)
    runner = _runner()
    started: list[str] = []

    def spawn(task, workspace, board=None):
        started.append(task.id)
        runner._restart_requested = True

    monkeypatch.setattr(kbd, "_default_spawn", spawn)

    _watch(monkeypatch, runner, 3)

    assert len(started) == 1
