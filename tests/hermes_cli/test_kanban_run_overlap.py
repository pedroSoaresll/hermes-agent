"""Two processes of one card may overlap: neither may settle, or run beside, the other's run.

Follow-up to the 2026-12-02 incident (``test_kanban_exit_settles_own_run``): an earlier run's
process that is still alive writes into the card's log, a card is claimed again while the previous
run's process still executes, a started child whose pid could not be recorded loses its claim, and an
exit reaped in the same second as a claim settles the new run.

Tests only start their own short-lived children and signal nothing else.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER

pytestmark = pytest.mark.platforms("posix")


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in ("HERMES_DELEGATED_CHILD_CONTEXT", "HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(kbd, "_recent_worker_exits", {})
    kb._INITIALIZED_PATHS.discard(str(kb.kanban_db_path(board="default").resolve()))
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
        _end(child)


def _end(child: subprocess.Popen) -> None:
    child.kill()
    child.wait(timeout=10)


def _wait(pid: int) -> None:
    """Wait for a spawned worker. The spawn drops its ``Popen``, so a later ``Popen`` anywhere in
    this process may already have collected the exit."""
    with contextlib.suppress(ChildProcessError):
        os.waitpid(pid, 0)


def _claim(conn, task_id: str) -> int:
    assert kb.claim_task(conn, task_id, claimer=kb._claimer_id()) is not None
    return kb._current_run_id(conn, task_id)


def _run_row(conn, run_id: int):
    return conn.execute("SELECT * FROM task_runs WHERE id = ?", (run_id,)).fetchone()


def _events(conn, task_id: str, kind: str) -> int:
    return conn.execute(
        "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = ?", (task_id, kind)).fetchone()[0]


def _spawn_script(conn, task_id: str, script: str, cwd: Path, monkeypatch) -> int:
    """The production spawn (log opening included) of a child that runs ``script``."""
    monkeypatch.setattr(kbd, "_worker_argv", lambda *_a, **_k: [sys.executable, "-c", script])
    monkeypatch.setattr(kbd, "_restart_safe_worker_argv", lambda _task, cmd: cmd)
    return kbd._default_spawn(kb.get_task(conn, task_id), str(cwd))


def test_a_live_earlier_process_cannot_write_into_a_newer_runs_record(board, tmp_path, monkeypatch):
    conn = board
    tid = kb.create_task(conn, title="overlap", assignee="default")
    gate = tmp_path / "gate"
    os.mkfifo(gate)
    _claim(conn, tid)
    earlier = _spawn_script(conn, tid, (
        f"import sys; open({str(gate)!r}).read(); print('late words of the earlier process', flush=True); "
        f"print({KANBAN_WORKER_EXIT_TRAILER + '0'!r}, file=sys.stderr)"), tmp_path, monkeypatch)
    assert kb.reclaim_task(conn, tid)  # its pid was never recorded, so nothing holds the card

    run_id = _claim(conn, tid)
    later = _spawn_script(conn, tid, "print('words of this run')", tmp_path, monkeypatch)
    _wait(later)  # outside the dispatcher: its registry never sees the exit
    with open(gate, "w", encoding="utf-8"):
        pass
    _wait(earlier)
    kbd._set_worker_pid(conn, tid, later, run_id=run_id)

    assert kbd.detect_crashed_workers(conn) == [tid]

    assert _events(conn, tid, "protocol_violation") == 0
    error = _run_row(conn, run_id)["error"]
    assert "words of this run" in error
    assert "earlier process" not in error


def test_the_task_log_keeps_the_history_of_earlier_runs(board, tmp_path, monkeypatch):
    conn = board
    tid = kb.create_task(conn, title="history", assignee="default")
    for words in ("first words", "second words"):
        _claim(conn, tid)
        _wait(_spawn_script(conn, tid, f"print({words!r})", tmp_path, monkeypatch))
        assert kb.reclaim_task(conn, tid)

    log = kb.read_worker_log(tid)
    assert log.index("first words") < log.index("second words")


def _self_blocked(conn, tid: str, run_id: int) -> None:
    assert kb.block_task(conn, tid, reason="needs a decision", kind="needs_input", expected_run_id=run_id)
    assert kb.unblock_task(conn, tid)


def _review_requested(conn, tid: str, run_id: int) -> None:
    assert kb.request_review(conn, tid, summary="please review", expected_run_id=run_id)


@pytest.mark.parametrize("end_run, claim_name", [
    (_self_blocked, "claim_task"), (_review_requested, "claim_review_task")])
def test_claim_waits_while_the_ended_runs_worker_still_executes(board, sleeper, end_run, claim_name):
    conn = board
    tid = kb.create_task(conn, title="still running", assignee="coder")
    run_id = _claim(conn, tid)
    worker = sleeper()
    kbd._set_worker_pid(conn, tid, worker.pid, run_id=run_id)
    end_run(conn, tid, run_id)
    claim = getattr(kb, claim_name)

    assert claim(conn, tid, claimer=kb._claimer_id()) is None
    assert claim(conn, tid, claimer=kb._claimer_id()) is None
    assert _events(conn, tid, "claim_deferred") == 1

    _end(worker)
    assert claim(conn, tid, claimer=kb._claimer_id()) is not None


def _ended_run_with_live_pid(conn, sleeper) -> tuple[str, int, subprocess.Popen]:
    tid = kb.create_task(conn, title="ended", assignee="coder")
    run_id = _claim(conn, tid)
    worker = sleeper()
    kbd._set_worker_pid(conn, tid, worker.pid, run_id=run_id)
    _self_blocked(conn, tid, run_id)
    return tid, run_id, worker


def test_claim_waits_for_the_bound_interpreter_after_its_submitter_exited(board, sleeper):
    conn = board
    tid, run_id, submitter = _ended_run_with_live_pid(conn, sleeper)
    interpreter = sleeper()
    with kb.write_txn(conn):
        kb._append_event(conn, tid, "worker_bound", {
            "pid": interpreter.pid, "claim_lock": kb._claimer_id(),
            "started_at": kbd._process_fingerprint(interpreter.pid)}, run_id=run_id)
    _end(submitter)

    assert kb.claim_task(conn, tid, claimer=kb._claimer_id()) is None

    _end(interpreter)
    assert kb.claim_task(conn, tid, claimer=kb._claimer_id()) is not None


@pytest.mark.parametrize("change", [
    pytest.param(f"ended_at = ended_at - {kb.DEFAULT_CLAIM_TTL_SECONDS + 1}", id="wedged-past-the-bound"),
    pytest.param("worker_started_at = 'another-boot|1'", id="pid-reused"),
])
def test_a_wedged_or_reused_pid_does_not_hold_the_card_forever(board, sleeper, change):
    conn = board
    tid, run_id, _worker = _ended_run_with_live_pid(conn, sleeper)
    with kb.write_txn(conn):
        conn.execute(f"UPDATE task_runs SET {change} WHERE id = ?", (run_id,))

    assert kb.claim_task(conn, tid, claimer=kb._claimer_id()) is not None


def test_a_child_whose_pid_could_not_be_recorded_keeps_its_claim(board, sleeper, monkeypatch):
    conn = board
    tid = kb.create_task(conn, title="locked board", assignee="coder")
    worker = sleeper()
    record = kbd._set_worker_pid

    def locked(*_a, **_k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(kbd, "_profile_exists_fn", lambda: None)
    monkeypatch.setattr(kbd, "_set_worker_pid", locked)
    first = kbd.dispatch_once(conn, spawn_fn=lambda _task, _workspace: worker.pid)

    task = kb.get_task(conn, tid)
    assert [spawned[0] for spawned in first.spawned] == [tid]
    assert (task.status, task.claim_lock is not None, task.consecutive_failures) == ("running", True, 0)
    run_id = task.current_run_id

    monkeypatch.setattr(kbd, "_set_worker_pid", record)
    kbd.dispatch_once(conn, spawn_fn=lambda _task, _workspace: pytest.fail("second worker beside the first"))

    assert (kb.get_task(conn, tid).worker_pid, _run_row(conn, run_id)["worker_pid"]) == (worker.pid, worker.pid)


def test_an_exit_reaped_in_the_second_of_the_claim_does_not_settle_the_spawn(board, tmp_path, monkeypatch):
    conn = board
    tid = kb.create_task(conn, title="same second", assignee="default")
    run_id = _claim(conn, tid)
    stale_at = time.time()
    with kb.write_txn(conn):
        conn.execute("UPDATE task_runs SET started_at = ? WHERE id = ?", (int(stale_at), run_id))
    real_popen = subprocess.Popen

    def popen_on_a_recycled_pid(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        kbd._recent_worker_exits[proc.pid] = (0, stale_at)
        return proc

    monkeypatch.setattr(subprocess, "Popen", popen_on_a_recycled_pid)
    pid = _spawn_script(conn, tid, "pass", tmp_path, monkeypatch)
    monkeypatch.setattr(subprocess, "Popen", real_popen)
    _wait(pid)
    kbd._set_worker_pid(conn, tid, pid, run_id=run_id)

    assert kbd.detect_crashed_workers(conn) == [tid]

    assert _events(conn, tid, "protocol_violation") == 0


def test_a_deferred_review_card_does_not_withhold_the_only_spawn_slot(board, sleeper, monkeypatch):
    conn = board
    held = kb.create_task(conn, title="review still running", assignee="coder")
    run_id = _claim(conn, held)
    worker = sleeper()
    kbd._set_worker_pid(conn, held, worker.pid, run_id=run_id)
    _review_requested(conn, held, run_id)
    ready = kb.create_task(conn, title="waiting for the slot", assignee="coder")
    monkeypatch.setattr(kbd, "_profile_exists_fn", lambda: None)

    result = kbd.dispatch_once(conn, spawn_fn=lambda _task, _workspace: None, max_spawn=1)

    assert [spawned[0] for spawned in result.spawned] == [ready]
    assert result.respawn_guarded == [(held, "claim_deferred")]
    assert (_events(conn, held, "claim_deferred"), _events(conn, held, "respawn_guarded")) == (1, 0)


@pytest.mark.parametrize("profiles", [None, lambda _name: True], ids=["no-profiles", "profiles"])
@pytest.mark.parametrize("end_run, probe_name", [
    (_self_blocked, "has_spawnable_ready"), (_review_requested, "has_spawnable_review")])
def test_a_card_whose_claim_would_wait_is_not_spawnable(board, sleeper, monkeypatch, end_run, probe_name, profiles):
    conn = board
    tid = kb.create_task(conn, title="held", assignee="coder")
    run_id = _claim(conn, tid)
    worker = sleeper()
    kbd._set_worker_pid(conn, tid, worker.pid, run_id=run_id)
    end_run(conn, tid, run_id)
    monkeypatch.setattr(kbd, "_profile_exists_fn", lambda: profiles)
    probe = getattr(kbd, probe_name)

    assert probe(conn) is False
    assert _events(conn, tid, "claim_deferred") == 0

    _end(worker)
    assert probe(conn) is True
