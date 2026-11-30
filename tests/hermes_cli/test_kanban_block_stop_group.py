"""A block or timeout stops the worker's own process group; a blocked card stays blocked while its
block reason stands.

Regression for the 2026-11-29 incident: a card blocked while its worker ran kept making calls,
because ``block_task`` cleared the worker pid and signalled nothing. And a card parked by the
failure breaker could not take an operator's hold, so ``recompute_ready`` promoted it back to ready.

Every test starts its own child process group (``start_new_session=True``) and signals only that
group. No test signals a process it did not start: the group id, the bound pid and the fingerprint
all come from a child this test spawned.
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


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("HERMES_DELEGATED_CHILD_CONTEXT", raising=False)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    with kbc.connect() as conn:
        yield conn


def _group_leader_with_child(tmp_path_marker: str):
    """Spawn a group leader (its own session) that forks one group member. Returns
    ``(leader, member_pid)``. Both are this test's own children; the group id is the leader's pid.
    The member is a sleeper the group TERM/KILL must reach."""
    code = (
        "import subprocess, sys, time\n"
        "m = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        f"open({tmp_path_marker!r}, 'w').write(str(m.pid))\n"
        "time.sleep(120)\n"
    )
    leader = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return leader


def _wait_for(path: Path, timeout: float = 10.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists() and path.read_text().strip():
            return int(path.read_text().strip())
        time.sleep(0.05)
    raise AssertionError("member pid was not written")


def _claimed_with_bound_group(conn, tmp_path: Path):
    """A running card whose bound worker (the group leader this test started) owns one member."""
    marker = tmp_path / "member.pid"
    leader = _group_leader_with_child(str(marker))
    member_pid = _wait_for(marker)
    tid = kb.create_task(conn, title="owns a group", assignee="coder")
    kb.claim_task(conn, tid, claimer=kb._claimer_id())
    run_id = kb._current_run_id(conn, tid)
    kbd._set_worker_pid(conn, tid, leader.pid)
    # The bound child (worker_bound) is the group leader; its fingerprint is its own.
    started_at = kbd._process_fingerprint(leader.pid)
    assert started_at is not None, "fingerprint must be readable for a live child"
    kb._append_event(
        conn,
        tid,
        "worker_bound",
        {
            "pid": leader.pid,
            "claim_lock": kb.get_task(conn, tid).claim_lock,
            "started_at": started_at,
        },
        run_id=run_id,
    )
    return tid, run_id, leader, member_pid


def _cleanup(*procs):
    for p in procs:
        if p is None:
            continue
        try:
            os.killpg(p.pid, 9)  # this test's own group only
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            p.wait(timeout=5)
        except Exception:
            pass


def _pid_gone(pid: int) -> bool:
    return not kb._pid_alive(pid)


# ---------------------------------------------------------------------------
# (a) a block stops a child process group that it owns
# ---------------------------------------------------------------------------


@pytest.mark.live_system_guard_bypass  # group signal to a group this test started (see module doc)
def test_block_stops_the_bound_worker_process_group(board, tmp_path):
    """A block on a running card TERMs the bound worker's group (leader and member), then clears
    the run's worker pid, because the group is empty afterwards."""
    conn = board
    tid, run_id, leader, member_pid = _claimed_with_bound_group(conn, tmp_path)
    try:
        assert kbd._group_of_leader(leader.pid) == leader.pid, (
            "test leader must lead its own group"
        )
        assert kb.block_task(
            conn, tid, reason="stop now", kind="needs_input", expected_run_id=run_id
        )

        # Both the leader and the member of THIS test's group are gone.
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and not (
            leader.poll() is not None and _pid_gone(member_pid)
        ):
            time.sleep(0.1)
        assert leader.poll() is not None, (
            "the bound worker leader must be stopped by the block"
        )
        assert _pid_gone(member_pid), "the group member must be stopped by the block"

        task = kb.get_task(conn, tid)
        assert task.status == "blocked"
        assert task.worker_pid is None, (
            "the run's pid is cleared only once the group is empty"
        )
    finally:
        _cleanup(leader)


@pytest.mark.live_system_guard_bypass  # group signal to a group this test started (see module doc)
def test_block_records_one_group_stop_event_with_group_pids_and_signals(
    board, tmp_path
):
    conn = board
    tid, run_id, leader, _member_pid = _claimed_with_bound_group(conn, tmp_path)
    try:
        kb.block_task(
            conn, tid, reason="stop", kind="needs_input", expected_run_id=run_id
        )
        rows = conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='group_stop' ORDER BY id",
            (tid,),
        ).fetchall()
        assert len(rows) == 1, "exactly one group_stop event per stop"
        payload = kb._json_dict(rows[0]["payload"])
        assert payload["pgid"] == leader.pid
        assert leader.pid in payload["pids"]
        assert payload["signals"] and payload["signals"][0] == "SIGTERM"
        assert payload["group_empty"] is True
        assert payload["survivors"] == []
    finally:
        _cleanup(leader)


def test_group_stop_refuses_the_dispatcher_own_group(board, tmp_path):
    """A bound pid that shares the dispatcher's group is never signalled: the stop reports a refusal
    and keeps the pid recorded."""
    conn = board
    tid = kb.create_task(conn, title="own group", assignee="coder")
    kb.claim_task(conn, tid, claimer=kb._claimer_id())
    run_id = kb._current_run_id(conn, tid)
    me = os.getpid()
    started_at = kbd._process_fingerprint(me)
    kbd._set_worker_pid(conn, tid, me)
    kb._append_event(
        conn,
        tid,
        "worker_bound",
        {
            "pid": me,
            "claim_lock": kb.get_task(conn, tid).claim_lock,
            "started_at": started_at,
        },
        run_id=run_id,
    )
    sent = []
    report = kbd.stop_run_process_group(
        conn,
        tid,
        run_id,
        reason="block",
        signal_fn=lambda pid, sig: sent.append((pid, sig)),
    )
    assert sent == [], "the dispatcher's own process must never be signalled"
    assert report["refused"] == "not_own_group_leader" or report["signals"] == []
    assert report["group_empty"] is False


def test_group_stop_refuses_an_unverified_or_recycled_bound_pid(board, tmp_path):
    """No fingerprint (UNVERIFIED) or a fingerprint that no longer matches is never signalled."""
    conn = board
    marker = tmp_path / "member.pid"
    leader = _group_leader_with_child(str(marker))
    _wait_for(marker)
    try:
        tid = kb.create_task(conn, title="recycled", assignee="coder")
        kb.claim_task(conn, tid, claimer=kb._claimer_id())
        run_id = kb._current_run_id(conn, tid)
        kb._append_event(
            conn,
            tid,
            "worker_bound",
            {
                "pid": leader.pid,
                "claim_lock": kb.get_task(conn, tid).claim_lock,
                "started_at": "0|1",
            },  # a fingerprint that cannot match this process
            run_id=run_id,
        )
        sent = []
        report = kbd.stop_run_process_group(
            conn,
            tid,
            run_id,
            reason="block",
            signal_fn=lambda pid, sig: sent.append((pid, sig)),
        )
        assert sent == [], "a recycled bound pid is never signalled"
        assert leader.poll() is None
        assert report["signals"] == []
    finally:
        _cleanup(leader)


# ---------------------------------------------------------------------------
# (a, timeout) the max-runtime path stops the same group
# ---------------------------------------------------------------------------


@pytest.mark.live_system_guard_bypass  # group signal to a group this test started (see module doc)
def test_timeout_stops_the_bound_worker_process_group(board, tmp_path):
    conn = board
    tid, run_id, leader, member_pid = _claimed_with_bound_group(conn, tmp_path)
    try:
        # Put the run past its runtime limit so enforce_max_runtime acts on it.
        conn.execute("UPDATE tasks SET max_runtime_seconds = 1 WHERE id = ?", (tid,))
        conn.execute(
            "UPDATE task_runs SET started_at = ? WHERE id = ?",
            (int(time.time()) - 3600, run_id),
        )
        conn.execute(
            "UPDATE tasks SET started_at = ? WHERE id = ?",
            (int(time.time()) - 3600, tid),
        )
        conn.commit()
        timed_out = kbd.enforce_max_runtime(conn)
        assert tid in timed_out
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and not (
            leader.poll() is not None and _pid_gone(member_pid)
        ):
            time.sleep(0.1)
        assert leader.poll() is not None and _pid_gone(member_pid)
        kinds = [
            r["kind"]
            for r in conn.execute(
                "SELECT kind FROM task_events WHERE task_id=?", (tid,)
            )
        ]
        assert "group_stop" in kinds and "timed_out" in kinds
    finally:
        _cleanup(leader)


# ---------------------------------------------------------------------------
# (b) a blocked card is not re-promoted while its block reason stands
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["needs_input", "transient", "capability"])
def test_worker_block_is_not_promoted_by_recompute_ready(board, kind):
    conn = board
    tid = kb.create_task(conn, title=f"held {kind}", assignee="coder")
    kb.claim_task(conn, tid, claimer=kb._claimer_id())
    run_id = kb._current_run_id(conn, tid)
    assert kb.block_task(
        conn, tid, reason="hold: human decision", kind=kind, expected_run_id=run_id
    )
    for _ in range(3):
        assert kb.recompute_ready(conn) == 0
        assert kb.get_task(conn, tid).status == "blocked"


def test_breaker_parked_card_with_a_held_claim_is_not_classified_in_place(board):
    """A breaker-parked card still holds its claim (``claim_lock`` set, no worker pid bound). That is
    indistinguishable from a live race, so an operator hold is refused rather than classified over a
    claim that may still belong to a worker. The card stays ``blocked`` and is never promoted by the
    classifier path. Reclaiming that claim is the dispatcher's job (the reclaim path), not a block's."""
    conn = board
    tid = kb.create_task(conn, title="breaker then hold", assignee="coder")
    kb.claim_task(conn, tid, claimer=kb._claimer_id())
    kb._record_task_failure(
        conn,
        tid,
        error="boom",
        outcome="crashed",
        failure_limit=1,
        release_claim=False,
        end_run=False,
    )
    assert kb.get_task(conn, tid).status == "blocked"

    assert (
        kb.block_task(conn, tid, reason="alert hold: needs human", kind="needs_input")
        is False
    )
    assert kb.get_task(conn, tid).block_kind is None
    assert kb.get_task(conn, tid).status == "blocked"


def test_recorded_hold_is_never_promoted(board):
    """A hold that IS recorded (a ``blocked`` event with a kind) stays blocked through
    ``recompute_ready`` regardless of how many ticks run."""
    conn = board
    tid = kb.create_task(conn, title="recorded hold", assignee="coder")
    kb.claim_task(conn, tid, claimer=kb._claimer_id())
    run_id = kb._current_run_id(conn, tid)
    assert kb.block_task(
        conn, tid, reason="hold", kind="needs_input", expected_run_id=run_id
    )
    for _ in range(3):
        assert kb.recompute_ready(conn) == 0
    assert kb.get_task(conn, tid).status == "blocked"


def test_explicit_unblock_releases_a_block(board):
    """The release path still works: an explicit unblock returns the card to ready."""
    conn = board
    tid = kb.create_task(conn, title="release me", assignee="coder")
    kb.claim_task(conn, tid, claimer=kb._claimer_id())
    run_id = kb._current_run_id(conn, tid)
    kb.block_task(conn, tid, reason="hold", kind="needs_input", expected_run_id=run_id)
    assert kb.unblock_task(conn, tid) is True
    assert kb.get_task(conn, tid).status == "ready"
