"""An exit record settles only the run that spawned that process.

Regression for the 2026-12-02 incident: a worker blocked its own card on a dependency, which kept
``tasks.worker_pid`` on the card. The next claim did not reset it, so the new run's pid was never
recorded, and the next sweep booked the new run as a protocol violation under the OLD pid, with the
old run's exit code and output. A second worker was then spawned beside the first, still running.

Tests only start their own short-lived children and signal nothing else.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("HERMES_DELEGATED_CHILD_CONTEXT", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(kbd, "_recent_worker_exits", {})
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    with kbc.connect() as conn:
        yield conn


@pytest.fixture
def sleeper():
    children: list[subprocess.Popen] = []

    def start() -> subprocess.Popen:
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        children.append(child)
        return child

    yield start
    for child in children:
        child.kill()
        child.wait(timeout=10)


def _end(child: subprocess.Popen) -> None:
    child.kill()
    child.wait(timeout=10)


def _claim(conn, task_id: str) -> int:
    assert kb.claim_task(conn, task_id, claimer=kb._claimer_id()) is not None
    return kb._current_run_id(conn, task_id)


def _run_row(conn, run_id: int):
    return conn.execute("SELECT * FROM task_runs WHERE id = ?", (run_id,)).fetchone()


def _event_kinds(conn, run_id: int) -> list[str]:
    return [r["kind"] for r in conn.execute("SELECT kind FROM task_events WHERE run_id = ? ORDER BY id", (run_id,))]


def test_run_after_a_self_block_is_not_settled_by_the_previous_runs_exit(board, sleeper):
    conn = board
    tid = kb.create_task(conn, title="waits on a dependency", assignee="coder")
    run_a = _claim(conn, tid)
    submitter_a = sleeper()
    kbd._set_worker_pid(conn, tid, submitter_a.pid, run_id=run_a)
    # The bound interpreter is the process calling block_task (this test), so the group stop
    # refuses to signal it and the card keeps run A's pid.
    kb._append_event(conn, tid, "worker_bound", {
        "pid": os.getpid(), "claim_lock": kb._claimer_id(),
        "started_at": kbd._process_fingerprint(os.getpid()),
    }, run_id=run_a)
    parent = kb.create_task(conn, title="blocker", assignee="coder")
    kb.link_tasks(conn, parent, tid, expected_child_run_id=run_a)
    assert kb.block_task(conn, tid, reason="waiting", kind="dependency", expected_run_id=run_a)

    _end(submitter_a)
    kbd._record_worker_exit(submitter_a.pid, 0)
    _claim(conn, parent)
    assert kb.complete_task(conn, parent, result="done")
    kb.recompute_ready(conn)

    run_b = _claim(conn, tid)
    submitter_b = sleeper()
    kbd._set_worker_pid(conn, tid, submitter_b.pid, run_id=run_b)
    assert _run_row(conn, run_b)["worker_pid"] == submitter_b.pid

    assert kbd.detect_crashed_workers(conn) == []

    task = kb.get_task(conn, tid)
    assert (task.status, task.current_run_id, task.worker_pid) == ("running", run_b, submitter_b.pid)
    assert "protocol_violation" not in _event_kinds(conn, run_b)


def test_exit_reaped_before_the_run_started_does_not_settle_it(board, sleeper):
    """A recycled pid: the registry still holds an exit recorded long before this run existed."""
    conn = board
    tid = kb.create_task(conn, title="recycled pid", assignee="coder")
    run_id = _claim(conn, tid)
    child = sleeper()
    kbd._set_worker_pid(conn, tid, child.pid, run_id=run_id)
    _end(child)
    kbd._recent_worker_exits[child.pid] = (0, time.time() - 3600)

    assert kbd.detect_crashed_workers(conn) == [tid]

    assert "protocol_violation" not in _event_kinds(conn, run_id)
    assert "crashed" in _event_kinds(conn, run_id)


def test_log_of_an_earlier_run_does_not_settle_a_later_one(board, tmp_path, monkeypatch):
    """The worker log is per task and appended to. A run that dies without writing its own exit
    trailer must not inherit the previous run's exit code or output."""
    conn = board
    tid = kb.create_task(conn, title="shared log", assignee="default")
    log = kb.worker_log_path(tid)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(f"output of the earlier run\n{KANBAN_WORKER_EXIT_TRAILER}0\n", encoding="utf-8")

    run_id = _claim(conn, tid)
    monkeypatch.setattr(kbd, "_worker_argv", lambda *_a, **_k: [sys.executable, "-c", "print('this run')"])
    monkeypatch.setattr(kbd, "_restart_safe_worker_argv", lambda _task, cmd: cmd)
    pid = kbd._default_spawn(kb.get_task(conn, tid), str(tmp_path))
    os.waitpid(pid, 0)  # reaped here, so the dispatcher's registry never sees it
    kbd._set_worker_pid(conn, tid, pid, run_id=run_id)

    assert kbd.detect_crashed_workers(conn) == [tid]

    assert "protocol_violation" not in _event_kinds(conn, run_id)
    error = _run_row(conn, run_id)["error"]
    assert "this run" in error
    assert "earlier run" not in error
