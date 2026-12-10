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

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd

# Tests that read /proc (process fingerprints, group membership) only work on Linux.
LINUX_ONLY = pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("HERMES_DELEGATED_CHILD_CONTEXT", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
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


@LINUX_ONLY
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


@LINUX_ONLY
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
    group_sent = []
    report = kbd.stop_run_process_group(
        conn,
        tid,
        run_id,
        reason="block",
        group_signal_fn=lambda pgid, sig: group_sent.append((pgid, sig)),
    )
    assert group_sent == [], "the dispatcher's own group must never be signalled"
    assert report["refused"] == "not_own_group_leader"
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
        group_sent = []
        report = kbd.stop_run_process_group(
            conn,
            tid,
            run_id,
            reason="block",
            group_signal_fn=lambda pgid, sig: group_sent.append((pgid, sig)),
        )
        assert group_sent == [], "a recycled bound pid's group is never signalled"
        assert leader.poll() is None
        assert report["signals"] == []
    finally:
        _cleanup(leader)


def test_group_stop_rechecks_identity_before_the_first_term(board, tmp_path, monkeypatch):
    """The first TERM is preceded by a fresh identity check. Here the leader passes the probe that
    picks the group, then stops leading it before the signal. The recheck must refuse: nothing is
    signalled, and the report carries no TERM."""
    marker = tmp_path / "member.pid"
    leader = _group_leader_with_child(str(marker))
    _wait_for(marker)
    try:
        conn = board
        tid = kb.create_task(conn, title="recheck before term", assignee="coder")
        kb.claim_task(conn, tid, claimer=kb._claimer_id())
        run_id = kb._current_run_id(conn, tid)
        started_at = kbd._process_fingerprint(leader.pid)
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
        real = kbd._group_of_leader
        calls = []

        def leader_then_lost(pid):
            # The first call (the probe that picks the group) sees the leader; every later call
            # (the recheck before TERM) sees it as no longer a group leader.
            calls.append(pid)
            return real(pid) if len(calls) == 1 else None

        monkeypatch.setattr(kbd, "_group_of_leader", leader_then_lost)
        sent = []
        report = kbd.stop_run_process_group(
            conn,
            tid,
            run_id,
            reason="block",
            group_signal_fn=lambda pgid, sig: sent.append((pgid, sig)),
        )
        assert sent == [], "the recheck before the first TERM must refuse the signal"
        assert report["signals"] == [], report
        # The probe passed (the group was picked), so no probe refusal exists; the recheck alone stopped
        # the TERM. A probe refusal would set refused to "not_own_group_leader" instead.
        assert "refused" not in report, report
        assert leader.poll() is None
    finally:
        _cleanup(leader)


def test_group_stop_rechecks_worker_alive_before_the_first_term(board, tmp_path, monkeypatch):
    """The pre-TERM recheck has two clauses. This drives the liveness clause alone: the leader still
    leads its group, but the identity check (_worker_alive) fails at the recheck. Nothing is
    signalled."""
    marker = tmp_path / "member.pid"
    leader = _group_leader_with_child(str(marker))
    _wait_for(marker)
    try:
        conn = board
        tid = kb.create_task(conn, title="recheck liveness before term", assignee="coder")
        kb.claim_task(conn, tid, claimer=kb._claimer_id())
        run_id = kb._current_run_id(conn, tid)
        started_at = kbd._process_fingerprint(leader.pid)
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
        real_alive = kbd._worker_alive
        alive_calls = []

        def alive_then_gone(pid, fingerprint):
            # Every call sees the leader as ours while it is probed to pick the group; the recheck
            # that follows the group probe sees it gone. Only the liveness clause can refuse.
            alive_calls.append(pid)
            return real_alive(pid, fingerprint) if len(alive_calls) == 1 else False

        monkeypatch.setattr(kbd, "_worker_alive", alive_then_gone)
        sent = []
        report = kbd.stop_run_process_group(
            conn,
            tid,
            run_id,
            reason="block",
            group_signal_fn=lambda pgid, sig: sent.append((pgid, sig)),
        )
        assert sent == [], "a leader that is no longer ours must not be signalled"
        assert report["signals"] == [], report
        assert "refused" not in report, report
        assert leader.poll() is None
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


# ---------------------------------------------------------------------------
# Review findings (fail-closed group probe, identity sources, no bound worker)
# ---------------------------------------------------------------------------


def _spawn_group_with_member(tmp_path: Path):
    """A group leader this test started whose member is a sleeper; returns (leader, member_pid)."""
    marker = tmp_path / "member.pid"
    leader = _group_leader_with_child(str(marker))
    return leader, _wait_for(marker)


def _orphaned_group_member(tmp_path: Path):
    """A group whose leader exits on its own while a member keeps running. The leader is reaped by
    this test; the member is the only occupant. Returns ``(leader, member_pid, member_fingerprint)``.
    The fingerprint is read while the member is alive, so a later cleanup can prove the pid is still
    this member before it signals (a pid reused after the member exits is never signalled). A group
    KILL would reach the member too, so the leader exits normally instead of being signalled."""
    marker = tmp_path / "member.pid"
    code = (
        "import subprocess, sys\n"
        "m = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        f"open({str(marker)!r}, 'w').write(str(m.pid))\n"
        "sys.exit(0)\n"
    )
    leader = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    leader.wait(timeout=10)
    member_pid = _wait_for(marker)
    member_fingerprint = kbd._process_fingerprint(member_pid)
    assert member_fingerprint is not None, "fingerprint must be readable for a live member"
    return leader, member_pid, member_fingerprint


@pytest.mark.live_system_guard_bypass  # orphaned member reparented out of the test subtree (see module doc)
def test_group_probe_is_occupied_while_a_member_runs_after_the_leader_exits(tmp_path):
    """Review F3/F1: a group whose leader exited but whose member still runs is occupied. The leader's
    identity alone never decides the group is empty."""
    leader, member_pid, member_fp = _orphaned_group_member(tmp_path)
    try:
        assert kbd._pid_alive(member_pid) is True
        assert kbd._group_has_members(leader.pid) is True
    finally:
        _cleanup_pid(member_pid, member_fp)


@pytest.mark.live_system_guard_bypass  # orphaned member reparented out of the test subtree (see module doc)
def test_group_probe_is_empty_once_every_member_is_gone(tmp_path):
    """The probe reports empty only when no member is left (no false 'empty' for a live member)."""
    leader, member_pid, member_fp = _orphaned_group_member(tmp_path)
    try:
        _cleanup_pid(member_pid, member_fp)
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and kbd._pid_alive(member_pid):
            time.sleep(0.05)
        assert kbd._group_has_members(leader.pid) is False
    finally:
        _cleanup_pid(member_pid, member_fp)


def _cleanup_pid(pid: int, fingerprint: str) -> None:
    """Stop one process this test started (the orphaned member), and only that process. The pid is
    signalled only while it is still alive AND still the fingerprinted member: a pid reused after the
    member exits is a stranger, and is never signalled."""
    if not kb._pid_alive(pid) or kbd._process_fingerprint(pid) != fingerprint:
        return
    try:
        os.kill(
            pid, 9
        )  # the member is this test's own child; no other pid is signalled
    except (ProcessLookupError, PermissionError, OSError):
        pass


def test_group_probe_fails_closed_when_proc_cannot_be_listed(tmp_path, monkeypatch):
    """Review F1: an unreadable /proc keeps the group occupied rather than reporting it empty."""
    leader, _member = _spawn_group_with_member(tmp_path)
    try:
        real_listdir = kbd.os.listdir

        def broken(path):
            if path == "/proc":
                raise OSError("proc unavailable")
            return real_listdir(path)

        monkeypatch.setattr(kbd.os, "listdir", broken)
        assert kbd._group_has_members(leader.pid) is True
    finally:
        _cleanup(leader)


@LINUX_ONLY
def test_process_with_a_live_thread_is_alive_even_when_its_leader_thread_is_zombie():
    """Review F2: a process whose main thread exited while another thread runs is alive. Checked on a
    real process this test starts: a child whose main thread exits while a second thread keeps going."""
    code = (
        "import threading, time, sys\n"
        "def worker():\n"
        "    time.sleep(120)\n"
        "threading.Thread(target=worker, daemon=True).start()\n"
        "sys.stdout.write('ready\\n'); sys.stdout.flush()\n"
        "time.sleep(120)\n"
    )
    import sys as _sys

    proc = subprocess.Popen(
        [_sys.executable, "-c", code],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        assert proc.stdout.readline().strip() == b"ready"
        assert kbd._proc_is_member_alive(proc.pid) is True
    finally:
        _cleanup(proc)


def test_identity_disagreement_signals_nothing_and_reports_occupied(board, tmp_path):
    """Review (identity sources): when the caller's verified fingerprint differs from the run's recorded
    one, the group is not attributed to the run. Nothing is signalled and the pid is kept."""
    conn = board
    leader, _member_pid = _spawn_group_with_member(tmp_path)
    try:
        tid = kb.create_task(conn, title="disagree", assignee="coder")
        kb.claim_task(conn, tid, claimer=kb._claimer_id())
        run_id = kb._current_run_id(conn, tid)
        fp = kbd._process_fingerprint(leader.pid)
        kb._append_event(
            conn,
            tid,
            "worker_bound",
            {
                "pid": leader.pid,
                "claim_lock": kb.get_task(conn, tid).claim_lock,
                "started_at": fp,
            },
            run_id=run_id,
        )
        sent = []
        report = kbd.stop_run_process_group(
            conn,
            tid,
            run_id,
            reason="timeout",
            group_signal_fn=lambda g, s: sent.append((g, s)),
            expected_started_at="0|1",  # a fingerprint the run does not hold
        )
        assert sent == [], "a disagreeing identity is never signalled"
        assert report["refused"] == "identity_sources_disagree"
        assert report["group_empty"] is False
        assert leader.poll() is None
    finally:
        _cleanup(leader)


def test_no_bound_worker_is_probed_not_reported_empty(board, tmp_path):
    """Review F3: a run with no worker_bound is not reported empty while its spawn pid is alive. The
    spawn pid is then the only handle, so the stop reports it as a survivor and keeps the pid."""
    conn = board
    leader, _member_pid = _spawn_group_with_member(tmp_path)
    try:
        tid = kb.create_task(conn, title="no bind", assignee="coder")
        kb.claim_task(conn, tid, claimer=kb._claimer_id())
        run_id = kb._current_run_id(conn, tid)
        kbd._set_worker_pid(
            conn, tid, leader.pid
        )  # spawn pid recorded; no worker_bound event
        report = kbd.stop_run_process_group(
            conn, tid, run_id, reason="block", group_signal_fn=lambda g, s: None
        )
        assert report["group_empty"] is False
        assert report["refused"] == "no_bound_worker_survivor"
    finally:
        _cleanup(leader)


@pytest.mark.live_system_guard_bypass  # member reparented out of the test subtree once its leader dies
def test_dead_spawn_wrapper_with_a_live_member_is_not_reported_empty(board, tmp_path):
    """The spawn wrapper dies while its group keeps a live member, and no worker_bound exists. The group
    is occupied, so the stop must not report it empty (that would release the run's worker_pid beside a
    live member), and it must signal nothing."""
    conn = board
    leader, member_pid = _spawn_group_with_member(tmp_path)
    member_fp = kbd._process_fingerprint(member_pid)
    assert member_fp is not None, "fingerprint must be readable for a live member"
    try:
        tid = kb.create_task(conn, title="dead wrapper", assignee="coder")
        kb.claim_task(conn, tid, claimer=kb._claimer_id())
        run_id = kb._current_run_id(conn, tid)
        kbd._set_worker_pid(conn, tid, leader.pid)  # spawn pid recorded while the wrapper is alive
        os.kill(leader.pid, 9)  # the wrapper pid only: its group member is left running
        leader.wait(timeout=10)
        assert kbd._group_has_members(leader.pid) is True, "setup: the group keeps a live member"

        sent = []
        report = kbd.stop_run_process_group(
            conn, tid, run_id, reason="timeout", group_signal_fn=lambda g, s: sent.append((g, s))
        )
        assert sent == [], "a dead wrapper's group is probed, never signalled"
        assert report["group_empty"] is False
        assert report["pids"] == [leader.pid]
        assert report["survivors"] == [leader.pid]
        assert report["refused"] == "no_bound_worker_survivor"
        assert kbd._pid_alive(member_pid) is True
    finally:
        _cleanup_pid(member_pid, member_fp)


def test_dead_spawn_wrapper_with_an_empty_group_stays_empty(board):
    """A dead spawn wrapper whose group is empty keeps the existing result: group_empty stays True and
    nothing is signalled."""
    conn = board
    leader = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        tid = kb.create_task(conn, title="dead wrapper, empty group", assignee="coder")
        kb.claim_task(conn, tid, claimer=kb._claimer_id())
        run_id = kb._current_run_id(conn, tid)
        kbd._set_worker_pid(conn, tid, leader.pid)  # spawn pid recorded while the wrapper is alive
        os.kill(leader.pid, 9)  # the wrapper leads a group with no other member
        leader.wait(timeout=10)
        assert kbd._group_has_members(leader.pid) is False, "setup: the group is empty"

        sent = []
        report = kbd.stop_run_process_group(
            conn, tid, run_id, reason="timeout", group_signal_fn=lambda g, s: sent.append((g, s))
        )
        assert sent == []
        assert report["group_empty"] is True
        assert report["survivors"] == []
    finally:
        _cleanup(leader)


def test_a_failing_group_stop_does_not_abort_the_timeout_sweep(board, monkeypatch):
    """Review F5: one task's group stop raising must not stop the sweep for the other timed-out tasks.
    The failing task keeps its pid for the next sweep; the other task still times out."""
    conn = board
    broken = kb.create_task(
        conn, title="broken", assignee="coder", max_runtime_seconds=1
    )
    healthy = kb.create_task(
        conn, title="healthy", assignee="coder", max_runtime_seconds=1
    )
    for tid in (broken, healthy):
        kb.claim_task(conn, tid, claimer=kb._claimer_id())
        run_id = kb._current_run_id(conn, tid)
        kbd._set_worker_pid(
            conn, tid, os.getpid()
        )  # our own pid: never signalled (fingerprint gate)
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET worker_started_at = ?, started_at = ? WHERE id = ?",
                (1, 1, tid),
            )
            conn.execute(
                "UPDATE task_runs SET started_at = ? WHERE id = ?", (1, run_id)
            )

    real_stop = kbd.stop_run_process_group

    def stop_or_raise(c, task_id, run_id, **kw):
        if task_id == broken:
            raise RuntimeError("injected group-stop failure")
        return real_stop(c, task_id, run_id, **kw)

    monkeypatch.setattr(kbd, "stop_run_process_group", stop_or_raise)
    timed_out = kbd.enforce_max_runtime(conn, signal_fn=lambda pid, sig: None)
    assert healthy in timed_out, (
        "the healthy task still times out when a sibling's group stop fails"
    )
    assert broken not in timed_out, (
        "the failing task is kept for the next sweep, not reclaimed"
    )


# ---------------------------------------------------------------------------
# (c) round-3 fixes: timeout identity and refusal emptiness
# ---------------------------------------------------------------------------


@LINUX_ONLY
@pytest.mark.live_system_guard_bypass  # group signal to a group this test started (see module doc)
def test_timeout_group_stops_when_spawn_and_bound_pids_differ(board, tmp_path):
    """The timeout path used to pass the spawn wrapper's fingerprint as ``expected_started_at``. That
    never equals the bound worker's, so no group was ever signalled. The bound run is the identity."""
    conn = board
    tid, run_id, leader, member_pid = _claimed_with_bound_group(conn, tmp_path)
    wrapper = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        # tasks.worker_pid/worker_started_at describe the spawn wrapper, not the bound leader.
        # (_set_worker_pid is a no-op here: the helper already published the leader as the pid.)
        conn.execute(
            "UPDATE tasks SET worker_pid = ?, worker_started_at = ? WHERE id = ?",
            (wrapper.pid, kbd._process_fingerprint(wrapper.pid), tid),
        )
        assert kbd._process_fingerprint(wrapper.pid) != kbd._process_fingerprint(leader.pid)
        conn.execute("UPDATE tasks SET max_runtime_seconds = 1 WHERE id = ?", (tid,))
        conn.execute(
            "UPDATE task_runs SET started_at = ? WHERE id = ?", (int(time.time()) - 3600, run_id)
        )
        conn.execute(
            "UPDATE tasks SET started_at = ? WHERE id = ?", (int(time.time()) - 3600, tid)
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
        stops = [
            json.loads(r["payload"])
            for r in conn.execute(
                "SELECT payload FROM task_events WHERE task_id=? AND kind='group_stop'", (tid,)
            )
        ]
        assert stops, "a group_stop event is recorded"
        assert "SIGTERM" in stops[-1]["signals"]
        assert "refused" not in stops[-1]
    finally:
        _cleanup(leader, wrapper)


@LINUX_ONLY
@pytest.mark.live_system_guard_bypass  # orphaned member reparented out of the test subtree (see module doc)
@pytest.mark.parametrize(
    "bound_started_at, expected",
    [
        ("0|2", "0|1"),  # refusal branch: identity sources disagree
        (kbd.UNVERIFIED_WORKER_FINGERPRINT, "0|1"),  # refusal branch, unverified bound
        (kbd.UNVERIFIED_WORKER_FINGERPRINT, None),  # unverified branch on its own
    ],
)
def test_group_reported_occupied_while_a_member_runs(board, tmp_path, bound_started_at, expected):
    """The leader is gone but a member runs: every non-signalling branch reports the group occupied."""
    conn = board
    leader, member_pid, member_fp = _orphaned_group_member(tmp_path)
    try:
        tid = kb.create_task(conn, title="orphan", assignee="coder")
        kb.claim_task(conn, tid, claimer=kb._claimer_id())
        run_id = kb._current_run_id(conn, tid)
        kb._append_event(
            conn,
            tid,
            "worker_bound",
            {
                "pid": leader.pid,
                "claim_lock": kb.get_task(conn, tid).claim_lock,
                "started_at": bound_started_at,
            },
            run_id=run_id,
        )
        sent = []
        kwargs = {} if expected is None else {"expected_started_at": expected}
        report = kbd.stop_run_process_group(
            conn,
            tid,
            run_id,
            reason="timeout",
            group_signal_fn=lambda g, s: sent.append((g, s)),
            **kwargs,
        )
        assert sent == []
        assert report["group_empty"] is False
    finally:
        _cleanup_pid(member_pid, member_fp)
