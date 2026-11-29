"""In-guest CPU pressure holds the dispatcher's spawns back (``kanban.cpu_pressure_max_avg60``).

A starved guest answers its managed workers too late and they exit; spawning more only deepens it.
Above the limit a tick spawns nothing (cards stay ``ready``); below it, with the key off, or with no
``/proc/pressure/cpu`` at all the dispatcher behaves as before.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gateway.lifecycle_ledger import sample_cpu_pressure
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd

PSI = ("some avg10=12.00 avg60={avg60} avg300=9.00 total=123456\n"
       "full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")


def test_the_psi_reader_returns_some_avg60(tmp_path):
    (tmp_path / "cpu").write_text(PSI.format(avg60="52.30"))
    assert sample_cpu_pressure(tmp_path) == 52.3


def test_a_missing_or_garbled_psi_file_is_unknown(tmp_path):
    assert sample_cpu_pressure(tmp_path) is None
    (tmp_path / "cpu").write_text("some avg60=not-a-number\n")
    assert sample_cpu_pressure(tmp_path) is None


@pytest.fixture(autouse=True)
def _fresh_hold_state(monkeypatch):
    monkeypatch.setattr("gateway.lifecycle_ledger._cpu_held", False, raising=False)


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _tick(monkeypatch, avg60, *, configured=None):
    monkeypatch.setattr("gateway.lifecycle_ledger.sample_cpu_pressure", lambda root=None: avg60)
    if configured is not None:
        monkeypatch.setattr("hermes_cli.config.load_config_readonly",
                            lambda: {"kanban": {"cpu_pressure_max_avg60": configured}})
    spawns = []

    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 42

    with kbc.connect() as conn:
        task = kb.create_task(conn, title="a", assignee="alice")
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)
        status = kb.get_task(conn, task).status
    return spawns, res, status


def test_a_tick_above_the_default_limit_spawns_nothing_and_says_why(
    kanban_home, all_assignees_spawnable, monkeypatch, caplog,
):
    spawns, _res, status = _tick(monkeypatch, 55.0)
    assert not spawns and status == "ready"
    assert "CPU pressure is high" in caplog.text
    assert res.cpu_pressure == 55.0
    assert "cpu_pressure=1" in kbd.describe_suppression([res])


def test_a_tick_below_the_limit_spawns(kanban_home, all_assignees_spawnable, monkeypatch):
    assert len(_tick(monkeypatch, 39.0)[0]) == 1


def test_the_limit_is_configurable_and_zero_disables(kanban_home, all_assignees_spawnable, monkeypatch):
    assert _tick(monkeypatch, 55.0, configured=80)[0]
    assert _tick(monkeypatch, 99.0, configured=0)[0]


def test_without_proc_pressure_nothing_changes(kanban_home, all_assignees_spawnable, monkeypatch):
    assert len(_tick(monkeypatch, None)[0]) == 1


def test_a_held_state_is_logged_once_not_every_tick(kanban_home, all_assignees_spawnable, monkeypatch, caplog):
    for _ in range(3):
        _tick(monkeypatch, 55.0)
    assert caplog.text.count("CPU pressure is high") == 1
    _tick(monkeypatch, 5.0)
    assert "CPU pressure is back under" in caplog.text
