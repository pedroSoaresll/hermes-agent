"""A pending restart or a drain holds the embedded dispatcher's new workers.

Restart-when-idle serves normally until nothing is in flight. A dispatcher that keeps starting
cards during that wait postpones the restart without bound under a steady queue.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import restart_when_idle
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.kanban import run_slash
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


def _dashboard_dispatch() -> dict:
    """``POST /dispatch``, which Desktop auto-nudges after every board write."""
    name = "hermes_dashboard_plugin_kanban_restart_hold_test"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[2] / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return sys.modules[name].dispatch(dry_run=False, max_n=8, board=None)


def _slash_dispatch() -> dict:
    """``/kanban dispatch`` typed in a chat served by this gateway."""
    return json.loads(run_slash("dispatch --json"))


@pytest.mark.parametrize("lane", ["ready", "review"])
@pytest.mark.parametrize("manual_pass", [_dashboard_dispatch, _slash_dispatch])
def test_an_in_gateway_manual_pass_starts_no_worker_while_held(
    kanban_home, spawns, monkeypatch, manual_pass, lane,
):
    task = _card(lane)
    before = _snapshot(task)
    runner = _runner()
    runner._restart_requested = True
    monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: runner)

    held = manual_pass()

    assert (spawns, _snapshot(task)) == ([], before)
    assert held["spawn_held"] == "restart pending"

    runner._restart_requested = False
    assert manual_pass()["spawn_held"] is None
    assert spawns == [task]


def test_the_slash_output_says_why_nothing_started(kanban_home, spawns, monkeypatch):
    _card()
    runner = _runner()
    runner._external_drain_active = True
    monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: runner)

    assert "Held (external drain engaged): no new worker started" in run_slash("dispatch")
    assert spawns == []


def _fake_clock(monkeypatch) -> list:
    now = [1_000_000.0]
    monkeypatch.setattr("gateway.kanban_watchers.time",
                        SimpleNamespace(time=lambda: now[0], monotonic=lambda: now[0]))
    return now


@pytest.mark.parametrize("queued", [2, 0])
def test_a_long_hold_over_queued_cards_warns_on_an_interval(kanban_home, spawns, monkeypatch, caplog, queued):
    for _ in range(queued):
        _card()
    runner = _runner()
    runner._restart_requested = True
    runner._describe_active_work = lambda: [{"kind": "process", "process_id": "proc_dev", "command": "SECRET"}]
    now = _fake_clock(monkeypatch)
    warned_by_tick: dict = {}

    def warnings():
        return [r.getMessage() for r in caplog.records
                if r.levelno == logging.WARNING and "spawns held" in r.getMessage()]

    def after_tick(n):
        warned_by_tick[n] = len(warnings())
        now[0] += 100  # one tick every 100 s

    with caplog.at_level(logging.INFO, logger="gateway.run"):
        _watch(monkeypatch, runner, 22, after_tick)

    # Held since tick 1: nothing before 900 s, then one at tick 10 and one at tick 19.
    expected = (0, 1, 1, 2) if queued else (0, 0, 0, 0)
    assert tuple(warned_by_tick[n] for n in (9, 10, 18, 19)) == expected
    assert not any("dispatcher stuck" in r.getMessage() for r in caplog.records)
    assert spawns == []
    if queued:
        first = warnings()[0]
        assert "restart pending" in first and "900s" in first and "2 queued card(s)" in first
        assert "process(process_id=proc_dev)" in first and "SECRET" not in first


def test_a_changed_hold_reason_is_logged_once(kanban_home, spawns, monkeypatch, caplog):
    _card()
    runner = _runner()
    runner._restart_requested = True

    def after_tick(n):
        if n == 3:  # the restart failed, but an operator's drain still holds
            runner._restart_requested, runner._external_drain_active = False, True

    with caplog.at_level(logging.INFO, logger="gateway.run"):
        _watch(monkeypatch, runner, 8, after_tick)

    held = [r.getMessage() for r in caplog.records if HELD in r.getMessage()]
    assert ["restart pending" in held[0], "external drain engaged" in held[-1], len(held)] == [True, True, 2]


def test_a_held_tick_still_promotes_and_writes_nothing_for_a_waiting_claim(kanban_home, spawns, monkeypatch):
    waiting = _card()
    with kbc.connect() as conn:
        parent = kb.create_task(conn, title="parent", assignee="alice")
        child = kb.create_task(conn, title="child", assignee="alice", parents=[parent])
        with write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (parent,))
    monkeypatch.setattr("hermes_cli.kanban_owner_recovery._ended_run_still_executing",
                        lambda conn, task_id, now: (1, 4242) if task_id == waiting else None)
    before = _snapshot(waiting)
    runner = _runner()
    runner._restart_requested = True

    _watch(monkeypatch, runner, 2)

    with kbc.connect() as conn:
        assert kb.get_task(conn, child).status == "ready"
    assert (spawns, _snapshot(waiting)) == ([], before)


def test_a_restart_whose_stop_fails_releases_the_hold(kanban_home, spawns, monkeypatch):
    task = _card()
    runner = _runner()
    runner._restart_task_started = False

    async def _failing_stop(**_kwargs):
        raise RuntimeError("stop failed before teardown")

    async def _idle_at_once(_runner):
        return True

    runner.stop = _failing_stop
    runner._scale_to_zero_status = lambda *_a: None
    runner._serving_state = lambda: "running"
    monkeypatch.setattr("gateway.restart_when_idle.await_idle", _idle_at_once)

    async def _restart_and_watch():
        assert restart_when_idle.request_restart(runner, detached=False, via_service=True)
        assert runner._kanban_spawn_hold() == "restart pending"
        await runner._restart_task
        runner._sleep_between_ticks = _one_tick
        await runner._kanban_dispatcher_watcher()

    async def _one_tick(_interval):
        runner._running = False

    real_sleep = asyncio.sleep

    async def _short_sleep(delay):
        await real_sleep(0 if delay >= 1 else delay)

    monkeypatch.setattr("gateway.kanban_watchers.asyncio.sleep", _short_sleep)
    asyncio.run(asyncio.wait_for(_restart_and_watch(), timeout=60))

    assert spawns == [task]
